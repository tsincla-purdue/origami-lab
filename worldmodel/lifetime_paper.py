"""Paper lifetime authorization and checkpoint continuity."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from .lifetime_store import json_bytes
from .temporal_cache import read_json

DEFAULT = 250
RESET = "fresh-at-authorization-then-autonomous-decision-limit"


def history(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_policies'").fetchone():
        return []
    return [json.loads(raw) for raw, in db.execute("SELECT record FROM paper_policies ORDER BY seq")]


class PaperLifetime:
    def __init__(self, store, requested, authorize_at=None):
        self.store = store
        self.records = history(store.db)
        baseline = next(store.journal(), None) if store.initialized else None
        self.initial = json.loads(baseline[1]).get("paperDecisions", DEFAULT) if baseline else requested
        current = self.initial
        boundary = (0, 0)
        for record in self.records:
            position = (record["generation"], record["decisions"])
            if (position < boundary or record["previousPaperDecisions"] != current
                    or record["materialResetPolicy"] != RESET):
                raise ValueError("Inconsistent paper lifetime authorization history.")
            current, boundary = record["paperDecisions"], position
        self.configured = requested
        if authorize_at is None:
            if self.configured != current:
                raise ValueError(f"Resume with the authorized paper lifetime ({current}). Authorize changes at the committed boundary.")
        else:
            self.authorize(current, authorize_at)

    def authorize(self, previous, at):
        store = self.store
        if store.active is None or store.recovery_required or store.active["decisions"] != at:
            raise ValueError("Authorize paper changes at the verified current committed decision count.")
        if previous == self.configured:
            return
        checkout = Path(__file__).resolve().parents[1]
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=checkout).returncode:
            raise ValueError("Authorize material persistence from a committed, reviewed checkout.")
        record = {"previousPaperDecisions": previous, "paperDecisions": self.configured,
                  "generation": store.index, "decisions": at, "materialResetPolicy": RESET,
                  "checkpointSha256": store.db.execute("SELECT state_hash FROM ledger WHERE idx=?", (store.index,)).fetchone()[0],
                  "sourceRevision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                           cwd=checkout).strip(),
                  "authorizedAt": datetime.now(timezone.utc).isoformat()}
        with store.db:
            store.db.execute("BEGIN IMMEDIATE")
            store.db.execute("CREATE TABLE IF NOT EXISTS paper_policies (seq INTEGER PRIMARY KEY, record TEXT NOT NULL)")
            store.db.execute("INSERT INTO paper_policies (record) VALUES (?)", (json.dumps(record, sort_keys=True),))
        self.records.append(record)

    def next(self):
        active = self.store.active or {"index": 0, "decisions": 0}
        decisions = active["decisions"]
        policy, length = 0, self.initial
        for sequence, record in enumerate(self.records, 1):
            if record["generation"] <= active["index"] and record["decisions"] <= decisions:
                policy, length = sequence, record["paperDecisions"]
        if length == DEFAULT:
            return None
        previous = active.get("paper")
        if previous and previous["policySequence"] == policy:
            age = decisions - previous["start"]
            if not 0 <= age <= length:
                raise ValueError("Invalid committed paper age.")
            remaining = length - age
            if "stage35" in active:
                # A paid switch ages the sheet without advancing the physical clock.
                remaining = -active["stage35"]["B"] % length
                if remaining > length - age:
                    raise ValueError("Paid and physical sheet ages disagree")
            if remaining:
                return {**previous, "remaining": remaining}
        return {"start": decisions, "policySequence": policy, "remaining": length, "carry": None}

    def verify(self, directory, host, first, last):
        expected = self.next()
        material = host.get("material")
        if expected is None:
            if material is not None:
                raise ValueError("This boundary requires the ordinary fresh-paper episode.")
            return None, None
        if material is None or last - first > expected["remaining"]:
            raise ValueError("Extended episode exceeds or lacks the committed paper boundary.")
        staged = read_json(directory / "paper.json")
        carry = expected["carry"]
        if carry:
            if host["initial"] != carry["experiment"] or material.get("origin") != carry["hand"]:
                raise ValueError("The episode origin differs from the committed material or hand.")
        elif (material.get("origin") or host["initial"]["attempts"]
              or host["initial"]["initial"] != host["initial"]["final"]):
            raise ValueError("The paper policy requires a fresh sheet and hand.")
        final = host["experiment"]
        recipes = [{key: value for key, value in attempt.items() if key != "state"} for attempt in final["attempts"]]
        experiment = {**final, "compactHistory": len(recipes), "attempts": recipes}
        committed = {"start": expected["start"], "policySequence": expected["policySequence"],
                     "carry": {"experiment": experiment, "hand": material["end"]}}
        if staged != committed:
            raise ValueError("The paper checkpoint differs from verified motor replay.")
        record = {"start": expected["start"], "age": last - expected["start"],
                  "policySequence": expected["policySequence"], "replaced": carry is None,
                  "constructionAttempts": len(recipes),
                  "initialMaterialSha256": sha256(json_bytes(host["initial"]["final"])).hexdigest(),
                  "finalMaterialSha256": sha256(json_bytes(final["final"])).hexdigest(),
                  "initialHandSha256": sha256(json_bytes(material.get("origin"))).hexdigest(),
                  "finalHandSha256": sha256(json_bytes(material["end"])).hexdigest()}
        return committed, record

    def status(self, current):
        active = self.store.active
        paper = active.get("paper") if active else None
        next_paper = self.next()
        if paper:
            start = paper["start"]
            length = self.initial if not paper["policySequence"] else self.records[paper["policySequence"] - 1]["paperDecisions"]
            attempts = len(paper["carry"]["experiment"]["attempts"])
        else:
            start = active["decisions"] - current.get("completed", 0) if active else 0
            length, attempts = DEFAULT, None
        return {"configuredDecisions": self.configured, "start": start,
                "age": active["decisions"] - start if active else 0, "lifetimeDecisions": length,
                "replacesBeforeNextEpisode": next_paper is None or next_paper["carry"] is None,
                "constructionAttempts": attempts}
