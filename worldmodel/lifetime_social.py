"""Private social evidence and deterministic retrieval from authoritative commits."""

from collections import Counter
from hashlib import sha256
import json
import math

from .observation import action_tensor


INDEX = {"version": 1, "maxRecords": 4096, "maxOffers": 4, "maxDistance": .40}
EVIDENCE_LIMIT = 1024 ** 3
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

    def reload(self):
        self.entries = []
        if not self.enabled:
            return
        rows = self.db.execute("""SELECT r.id,p.ordinal,p.evidence,p.sha256 FROM social_episodes e
               JOIN social_requests r ON r.nonce=e.nonce JOIN social_primitives p ON p.request_id=r.id
               WHERE e.lineage=? AND e.disposition='committed' AND r.disposition='committed'
               ORDER BY e.generation DESC,r.rowid DESC,p.ordinal DESC LIMIT ?""",
                               (self.read_lineage, INDEX["maxRecords"]))
        for request, ordinal, raw, expected in rows:
            if sha256(raw.encode()).hexdigest() != expected:
                raise ValueError("Committed social primitive fingerprint differs.")
            evidence = json.loads(raw)
            if evidence["complete"]:
                self.entries.append((f"{request}:{ordinal}", evidence["action"], evidence["context"]))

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
        ranked = []
        for identity, action, past in self.entries:
            gap = distance(context, past)
            if gap <= INDEX["maxDistance"]:
                try:
                    action_tensor(action)
                except (TypeError, ValueError, KeyError):
                    continue
                kind = action["action"]
                if ((kind == "release" and agent.mode == "idle")
                        or (kind in ("move", "beginTrace") and action.get("at") == agent.motor
                            and (kind == "move" or agent.mode == "tracing"))):
                    continue
                ranked.append((gap, identity, action))
        ranked.sort(key=lambda row: (row[0], row[1]))
        slots = {}
        for index, action in reversed(list(enumerate(native))):
            slots[action_key(action)] = index
        offers, extras, seen = [], [], set()
        for gap, identity, action in ranked:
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
                        "deduplicatedRecords": len(ranked) - len({action_key(row[2]) for row in ranked}),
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


def observations(sources, rows, transformations, logs, gestures, start):
    outcomes, sensorimotor, trials = {}, {}, []
    autonomous = start
    for i, log in enumerate(logs):
        if i < len(rows):
            source, row = sources[i], rows[i]
            action = row["action"]["action"]
            senses = [reading["sense"] for reading in row["next"]["readings"]]
            events = {event["kind"] for sense in senses for event in sense["events"]}
            flags = sensorimotor.setdefault(source, Counter())
            flags["gripAttempts"] += action == "beginDrag"
            flags["gripAcquisitions"] += "grip-acquired" in events
            flags["snapAcquisitions"] += "snap-acquired" in events
            flags["contactDecisions"] += "contact" in events or any(s["contact"] for s in senses)
            if transformations[i]:
                outcomes.setdefault(source, Counter())["fold" if action == "release" else action] += 1
            outcome = {"acceptedTransformation": transformations[i],
                       "outcome": next((s["outcome"] for s in reversed(senses) if s["outcome"]), None),
                       "events": sorted(events)}
        else:
            source, outcome = None, None
        if retrieval := log.get("socialRetrieval"):
            trials.append({**retrieval, "physicalIndex": log["decision"], "autonomousIndex": autonomous,
                           "randomExploration": log["randomExploration"], "outcome": outcome})
        autonomous += source not in (None, "human")
    return {
        "sourceCounts": dict(Counter(sources)), "physicalCompleted": len(sources), "gestures": gestures,
        "acceptedTransformations": {key: dict(value) for key, value in outcomes.items()},
        "sensorimotorBySource": {key: dict(value) for key, value in sensorimotor.items()},
        "retrieval": trials,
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
