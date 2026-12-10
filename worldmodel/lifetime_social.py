"""Private social evidence and deterministic retrieval from authoritative commits."""

from collections import Counter
from hashlib import sha256
import json
import math
from time import perf_counter

import numpy as np

from .observation import action_tensor


INDEX = {"version": 1, "maxRecords": 4096, "maxOffers": 4, "maxDistance": .40}
RETRIEVAL_SPECIMEN_INTERVAL = 100_000
RETRIEVAL_SPECIMEN_COUNT = 10
RETRIEVAL_SPECIMEN_OFFSET = 50_000


def retrieval_specimen(anchor, first, last):
    """The episode crossing each predetermined midpoint is the only eligible slot."""
    slot = (last - anchor - RETRIEVAL_SPECIMEN_OFFSET) // RETRIEVAL_SPECIMEN_INTERVAL
    if 0 <= slot < RETRIEVAL_SPECIMEN_COUNT:
        target = anchor + RETRIEVAL_SPECIMEN_OFFSET + slot * RETRIEVAL_SPECIMEN_INTERVAL
        if first < target <= last:
            return f"socialRetrieval:{target}"
    return None


def detailed_selection(anchor, start, sources, transforms, retrieval, selected):
    """First qualifying episode per stratum in each of ten fixed 100k-decision windows."""
    slot = (start - anchor) // RETRIEVAL_SPECIMEN_INTERVAL
    if not 0 <= slot < RETRIEVAL_SPECIMEN_COUNT:
        return []
    human_seen = False
    human_transform = autonomous_after_human = False
    for source, transformed in zip(sources, transforms, strict=True):
        if source == "human":
            human_seen = True
            human_transform |= transformed
        elif human_seen:
            autonomous_after_human |= transformed
    exclusive_gain = retrieval["informationGainExclusiveSelections"]
    strata = {"encounter": human_seen, "humanTransformation": human_transform,
              "retrieval": exclusive_gain or retrieval["randomExclusiveSelections"] or retrieval["overlappingSelections"],
              "exclusiveInformationGain": exclusive_gain, "autonomousTransformationAfterHuman": autonomous_after_human}
    candidates = [f"socialDetailed:{slot}:{name}" for name, eligible in strata.items() if eligible]
    return [reason for reason in candidates if reason not in selected]


SOCIAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS social_requests (
    id TEXT PRIMARY KEY, lineage TEXT NOT NULL, encounter TEXT NOT NULL,
    nonce TEXT NOT NULL, episode INTEGER NOT NULL, revision TEXT NOT NULL,
    actions TEXT NOT NULL, status TEXT NOT NULL, disposition TEXT NOT NULL, result TEXT
);
CREATE TABLE IF NOT EXISTS social_primitives (
    request_id TEXT NOT NULL, ordinal INTEGER NOT NULL, evidence TEXT NOT NULL, sha256 TEXT NOT NULL,
    PRIMARY KEY (request_id, ordinal)
);
CREATE TABLE IF NOT EXISTS social_episodes (
    nonce TEXT PRIMARY KEY, lineage TEXT NOT NULL, generation INTEGER NOT NULL,
    evidence TEXT NOT NULL, disposition TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS social_configuration (lineage TEXT PRIMARY KEY, settings TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS social_eligible ON social_episodes(lineage, disposition, generation);
CREATE INDEX IF NOT EXISTS social_request_episode ON social_requests(nonce, disposition);
"""


def has_social(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name='social_requests'").fetchone() is not None


def reconcile(db, index):
    """Keep audit rows. Only the surviving authoritative lifetime may expose them to retrieval."""
    if not has_social(db):
        return
    db.execute("UPDATE social_episodes SET disposition='orphaned' WHERE generation > ?", (index,))
    db.execute("""UPDATE social_requests SET disposition='orphaned'
                  WHERE disposition='staged' OR
                        nonce IN (SELECT nonce FROM social_episodes WHERE disposition='orphaned')""")
    db.execute("""UPDATE social_requests SET status=CASE WHEN EXISTS (
                    SELECT 1 FROM social_primitives WHERE request_id=social_requests.id)
                    THEN 'partial' ELSE 'aborted' END
                  WHERE status IN ('pending','executing') AND disposition='orphaned'""")


def publish_social(db, generation, record):
    social = record.get("social")
    if not social or not social.get("evidence"):
        return
    nonce = social["episodeNonce"]
    db.execute("INSERT INTO social_episodes VALUES (?,?,?,?,?)",
               (nonce, social["lineage"], generation, json.dumps(social["evidence"]), "committed"))
    db.execute("""UPDATE social_requests SET disposition='committed' WHERE nonce=?
                  AND disposition='staged' AND status IN ('executed','partial')""", (nonce,))


def checked_human_evidence(db, lineage, nonce, episode, logs):
    rows = db.execute("""SELECT p.evidence, p.sha256 FROM social_primitives p JOIN social_requests r
                      ON p.request_id=r.id WHERE r.lineage=? AND r.nonce=? AND r.episode=?
                      AND r.disposition='staged' AND r.status IN ('executed','partial')
                      ORDER BY r.rowid,p.ordinal""", (lineage, nonce, episode))
    recorded = []
    for raw, expected in rows:
        if sha256(raw.encode()).hexdigest() != expected:
            raise ValueError("A human primitive disagrees with its durable evidence hash.")
        recorded.append(json.loads(raw))
    human = [log for log in logs if log.get("source") == "human" and log.get("motorExecuted")]
    if len(human) != len(recorded) or any(
            (a["decision"], a["selectedAction"], a["complete"], a["forecastSha256"]) !=
            (b["physicalIndex"], b["action"], b["complete"], b["forecastSha256"])
            for a, b in zip(human, recorded, strict=True)):
        raise ValueError("Human journal does not cover the verified canonical execution.")
    return recorded


def unit(tensor):
    norm = tensor.norm().item()
    return (tensor / norm).tolist() if norm > 1e-12 else None


def action_key(action):
    return (action["action"], *(action["at"][axis] for axis in ("x", "y"))) if "at" in action else (action["action"],)


def distance(current, past):
    if current["mode"] != past["mode"]:
        return math.inf
    sensory = [(current[key], past[key]) for key in ("tactile", "visual") if current[key] and past[key]]
    if not sensory:
        return math.inf
    squared = [sum((a - b)**2 for a, b in zip(x, y, strict=True)) / 4 for x, y in sensory]
    squared.append(sum((a - b)**2 for a, b in zip(current["motor"], past["motor"], strict=True)) / 2)
    return math.sqrt(sum(squared) / len(squared))


def committed_entries(db, lineage):
    rows = db.execute("""SELECT r.id,p.ordinal,p.evidence,p.sha256 FROM social_episodes e
           JOIN social_requests r ON r.nonce=e.nonce JOIN social_primitives p ON p.request_id=r.id
           WHERE e.lineage=? AND e.disposition='committed' AND r.disposition='committed'
           ORDER BY e.generation DESC,r.rowid DESC,p.ordinal DESC LIMIT ?""", (lineage, INDEX["maxRecords"]))
    for request, ordinal, raw, expected in rows:
        if sha256(raw.encode()).hexdigest() != expected:
            raise ValueError("Committed social primitive fingerprint differs.")
        evidence = json.loads(raw)
        if evidence["complete"]:
            yield f"{request}:{ordinal}", evidence["action"], evidence["context"]


class Catalogue:
    def __init__(self, db, lineage, enabled, *, read_lineage=None):
        self.db, self.lineage, self.enabled = db, lineage, enabled
        self.read_lineage = read_lineage or lineage
        db.executescript(SOCIAL_SCHEMA)
        configuration = json.dumps({**INDEX, "enabled": enabled}, sort_keys=True)
        with db:
            db.execute("INSERT OR IGNORE INTO social_configuration VALUES (?,?)", (lineage, configuration))
            durable = db.execute("SELECT settings FROM social_configuration WHERE lineage=?", (lineage,)).fetchone()[0]
            if durable != configuration:
                raise ValueError("The lineage retrieval configuration is locked. Use a separate diagnostic copy.")
            generation = db.execute("SELECT max(idx) FROM ledger").fetchone()[0]
            reconcile(db, generation)
        self.entries = []
        self.groups = {}
        self.watermark = None
        self.reload_ms = 0.

    def reload(self):
        if not self.enabled:
            return
        started = perf_counter()
        # Only a committed encounter can change eligibility during ordinary play.
        # A recovered worker constructs a new catalogue after reconciliation.
        watermark = self.db.execute("""SELECT max(e.generation) FROM social_episodes e
               WHERE e.lineage=? AND e.disposition='committed' AND EXISTS (
                   SELECT 1 FROM social_requests r WHERE r.nonce=e.nonce AND r.disposition='committed')""",
                                    (self.read_lineage,)).fetchone()[0]
        if self.watermark == watermark:
            self.reload_ms = (perf_counter() - started) * 1000
            return
        self.entries = list(committed_entries(self.db, self.read_lineage))
        self.prepare_entries()
        self.watermark = watermark
        self.reload_ms = (perf_counter() - started) * 1000

    def prepare_entries(self):
        groups = {}
        for identity, action, context in self.entries:
            try:
                action_tensor(action)
            except (TypeError, ValueError, KeyError):
                continue
            keys = tuple(key for key in ("tactile", "visual") if context[key])
            groups.setdefault((context["mode"], keys), []).append((identity, action, action_key(action), context))
        self.groups = {key: (rows, {name: np.asarray([row[3][name] for row in rows], dtype=np.float64)
                                     for name in (*key[1], "motor")}) for key, rows in groups.items()}

    @staticmethod
    def context(agent):
        row = agent.online[-1]
        return {"mode": agent.mode, "motor": [(agent.motor[axis] + 1.) / 3 for axis in ("x", "y")],
                "tactile": unit(row["grounded"]), "visual": unit(row["visual"]) if row["available"] else None,
                "precedingAction": agent.experience[-1]["action"] if agent.experience else None}

    def propose(self, agent, native):
        if not self.entries:
            return [], {}
        context = self.context(agent)
        # Vector distances shortlist the candidates. Recheck the radius boundary
        # and all plausible winners with the original scalar distance and tie rule.
        # Unit sensory vectors and unit motor coordinates bound float64 rounding
        # error well below this tolerance.
        tolerance = 1e-12
        ranked = []
        cutoff = INDEX["maxDistance"]
        for (mode, channels), (rows, values) in self.groups.items():
            if mode != agent.mode:
                continue
            shared = [name for name in channels if context[name]]
            if not shared:
                continue
            squared = sum(np.square(values[name] - context[name]).sum(axis=1) / 4 for name in shared)
            gaps = np.sqrt((squared + np.square(values["motor"] - context["motor"]).sum(axis=1) / 2)
                           / (len(shared) + 1))
            for i in np.flatnonzero(gaps <= cutoff + tolerance):
                identity, action, key, past = rows[i]
                kind = key[0]
                if ((kind == "release" and agent.mode == "idle" and not getattr(agent, "opening_cue", False))
                        or (kind in ("move", "beginTrace") and action.get("at") == agent.motor
                            and (kind == "move" or agent.mode == "tracing"))):
                    continue
                gap = float(gaps[i])
                if abs(gap - cutoff) <= tolerance:
                    gap = distance(context, past)
                    if gap > cutoff:
                        continue
                ranked.append((gap, identity, action, key, past))
        ranked.sort(key=lambda row: (row[0], row[1]))
        distinct = {row[3] for row in ranked}
        winners = {}
        boundary = cutoff
        for approximate, identity, action, key, past in ranked:
            if approximate > boundary + 2 * tolerance:
                break
            if key not in winners:
                winners[key] = (approximate, [])
                if len(winners) == INDEX["maxOffers"]:
                    boundary = approximate
            best, tied = winners[key]
            if approximate <= best + 2 * tolerance:
                tied.append((distance(context, past), identity, action))
        finalists = sorted(min(tied, key=lambda row: (row[0], row[1])) for _, tied in winners.values())
        slots = {}
        for index, action in reversed(list(enumerate(native))):
            slots[action_key(action)] = index
        offers, extras, seen = [], [], set()
        for gap, identity, action in finalists:
            key = action_key(action)
            if key in seen:
                continue
            seen.add(key)
            overlap = key in slots
            if not overlap:
                slots[key] = len(native) + len(extras)
                extras.append(action)
            offers.append({"catalogueId": identity, "distance": gap, "nativeOverlap": overlap, "candidateIndex": slots[key]})
            if len(offers) == INDEX["maxOffers"]:
                break
        return extras, {"indexVersion": INDEX["version"], "eligibleRecords": len(ranked),
                        "deduplicatedRecords": len(ranked) - len(distinct),
                        "offers": offers, "context": context}


def autonomous_ranges(sources):
    start = 0
    for end, source in enumerate([*sources, "human"]):
        if source != "human":
            continue
        if start < end:
            yield start, end
        start = end + 1


def autonomous_segments(data, sources, fields):
    """Slice target paths at human actions, retaining the actual causal observation at each start."""
    observations = {"h", "field", "visual", "tactile", "motor", "available", "previous", "local", "scene", "grounded"}
    return [{key: (f"{data['id']}:{start}-{end}" if key == "id" else data[key][start:end + (key in observations)])
             for key in fields} for start, end in autonomous_ranges(sources)]


def retrieval_statistics(details):
    totals = dict.fromkeys(("queries", "queriesWithOffers", "overlappingOffers", "exclusiveOffers",
                            "randomExclusiveSelections", "informationGainExclusiveSelections",
                            "overlappingSelections", "milliseconds"), 0)
    distinct = set()
    for detail, random, completed in details:
        totals["queries"] += 1
        totals["milliseconds"] += detail.get("milliseconds", 0.)
        totals["queriesWithOffers"] += bool(detail["offers"])
        for offer in detail["offers"]:
            overlap = offer["nativeOverlap"]
            totals["overlappingOffers" if overlap else "exclusiveOffers"] += 1
            if not completed or not offer["selected"]:
                continue
            if overlap:
                totals["overlappingSelections"] += 1
            else:
                totals["randomExclusiveSelections" if random else "informationGainExclusiveSelections"] += 1
                distinct.add(offer["catalogueId"])
    totals["distinctExclusiveEntries"] = len(distinct)
    return totals


def material_transformations(sources, rows, verified):
    """Attribute accepted material operations to the decision that committed them."""
    outcomes = {}
    for source, row, material in zip(sources, rows, verified, strict=True):
        if row["decision"] != material["decision"]:
            raise ValueError("Material operations do not match the completed decisions.")
        for operation in material["operations"]:
            kind = operation["kind"]
            if kind in ("fold", "unfold", "flip"):
                outcomes.setdefault(source, Counter())[kind] += 1
    return outcomes


def observations(sources, rows, transformations, logs, gestures, *, accepted_by_source=None):
    outcomes, sensorimotor = {}, {}
    for source, row, transformed in zip(sources, rows, transformations, strict=True):
        action = row["action"]["action"]
        senses = [reading["sense"] for reading in row["next"]["readings"]]
        events = {event["kind"] for sense in senses for event in sense["events"]}
        flags = sensorimotor.setdefault(source, Counter())
        flags["gripAttempts"] += action == "beginDrag"
        flags["gripAcquisitions"] += "grip-acquired" in events
        flags["snapAcquisitions"] += "snap-acquired" in events
        flags["contactDecisions"] += "contact" in events or any(s["contact"] for s in senses)
        if accepted_by_source is None and transformed:
            outcomes.setdefault(source, Counter())["fold" if action == "release" else action] += 1
    if accepted_by_source is not None:
        outcomes = accepted_by_source
    return {
        "sourceCounts": dict(Counter(sources)), "physicalCompleted": len(sources), "gestures": gestures,
        "acceptedTransformations": {key: dict(value) for key, value in outcomes.items()},
        "sensorimotorBySource": {key: dict(value) for key, value in sensorimotor.items()},
        "retrieval": retrieval_statistics((row["socialRetrieval"], row["randomExploration"], row.get("complete", False))
                                          for row in logs if "socialRetrieval" in row),
    }


def verification_files(db):
    """Verify durable journal hashes and collect the pinned evidence manifest for an export."""
    if not has_social(db):
        return {}
    for request, ordinal, raw, expected in db.execute("SELECT * FROM social_primitives"):
        if sha256(raw.encode()).hexdigest() != expected:
            raise ValueError(f"Changed social primitive {request}:{ordinal}.")
    result = {}
    for (value,) in db.execute("SELECT evidence FROM social_episodes ORDER BY generation, nonce"):
        row = json.loads(value)
        for name, digest in row["sha256"].items():
            result[f"{row['directory']}/{name}"] = digest
    return result
