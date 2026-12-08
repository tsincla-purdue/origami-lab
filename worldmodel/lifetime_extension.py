"""Operational plans backed by a separate, append-only SQLite journal."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


OPERATIONAL = ("milestones", "storageBytes")


def original_fingerprint(config):
    return sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def operational(config, target):
    return {"target": target, **{key: config[key] for key in OPERATIONAL}}


def history(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='extensions'").fetchone() is None:
        return []
    return [json.loads(raw) for raw, in db.execute("SELECT record FROM extensions ORDER BY seq")]


def recovery_history(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='anchor_recoveries'").fetchone() is None:
        return []
    return [dict(json.loads(raw), sequence=seq)
            for seq, raw in db.execute("SELECT seq, record FROM anchor_recoveries ORDER BY seq")]


def record_anchor_fallback(db, index, errors):
    """Journal the loss in the same transaction as rolling back the committed ledger."""
    downstream = {idx: (digest, json.loads(raw)) for idx, digest, raw in db.execute(
        "SELECT idx, state_hash, record FROM ledger WHERE idx > ?", (index,))}
    fingerprint = db.execute("SELECT state_hash FROM ledger WHERE idx=?", (index,)).fetchone()[0]
    for authorization, record in enumerate(history(db), 1):
        generation = record["generation"]
        if generation not in downstream:
            continue
        displaced, episode = downstream[generation]
        db.execute("CREATE TABLE IF NOT EXISTS anchor_recoveries (seq INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        append_recovery(db, {
            "event": "anchorFallback", "authorizationSequence": authorization,
            "generation": generation, "decisions": record["decisions"],
            "originalCheckpointSha256": record["checkpointSha256"], "displacedCheckpointSha256": displaced,
            "fallbackGeneration": index, "fallbackCheckpointSha256": fingerprint,
            "reason": errors,
            "expectedEpisode": {key: episode[key] for key in (
                "decisions", "completed", "ending", "partialDecisions", "retinalScheduleSeed",
                "motorSha256", "tactileSha256", "retinalSha256", "forecastSha256")},
        })


def pending_anchor_recoveries(db, generation):
    events = recovery_history(db)
    finished = {event["fallbackSequence"] for event in events if event["event"] == "anchorRegenerated"}
    return [event for event in events if event["event"] == "anchorFallback"
            and event["generation"] == generation and event["sequence"] not in finished]


def append_recovery(db, record):
    record["recordedAt"] = datetime.now(timezone.utc).isoformat()
    db.execute("INSERT INTO anchor_recoveries (record) VALUES (?)", (json.dumps(record, sort_keys=True),))


def validate_increase(previous, proposed, committed):
    if any(not isinstance(plan["target"], int) or plan["target"] <= 0 for plan in (previous, proposed)):
        raise ValueError("An extension requires explicit finite decision totals.")
    if proposed["target"] == previous["target"]:
        if (proposed["storageBytes"] > previous["storageBytes"]
                and proposed["milestones"] == previous["milestones"] and committed <= proposed["target"]):
            return
        raise ValueError("A same-target authorization requires a larger storage budget and identical milestones.")
    if proposed["target"] <= previous["target"] or proposed["target"] <= committed:
        raise ValueError("The extension must increase the authorized decision total.")
    if proposed["storageBytes"] < previous["storageBytes"]:
        raise ValueError("The storage budget cannot decrease.")
    old, new = previous["milestones"], proposed["milestones"]
    future = new[len(old):]
    if (new[:len(old)] != old or new != sorted(set(new))
            or any(not committed < m <= proposed["target"] for m in future)):
        raise ValueError("Keep all existing milestones and append only future milestones within the new target.")


def check_plan(store, target, extend_from=None):
    records = history(store.db)
    if store.active is None:
        if records or extend_from is not None:
            raise ValueError("An extension requires a committed lifetime.")
        return records, None
    active = store.active
    initial_target = json.loads(next(store.journal())[1]).get("target")
    original = records[0]["originalConfiguration"] if records else active["configuration"]
    original_digest = original_fingerprint(original)
    previous_target = initial_target
    if previous_target is None and records:
        previous_target = records[0]["previous"]["target"]
    current = operational(original, active["decisions"] if previous_target is None else previous_target)
    accepted = [original]
    for record in records:
        if (record["originalConfiguration"] != original or record["originalConfigurationSha256"] != original_digest
                or record["previous"] != current or record["decisions"] < 0):
            raise ValueError("Inconsistent lifetime extension history.")
        validate_increase(current, record["next"], record["decisions"])
        current = record["next"]
        accepted.append({**original, **{key: current[key] for key in OPERATIONAL}})
    if any(state["configuration"] not in accepted for state in (active, store.previous) if state is not None):
        raise ValueError("Checkpoint configuration is absent from authorized lifetime history.")
    received = operational(store.config, target)
    if {k: v for k, v in store.config.items() if k not in OPERATIONAL} != {
            k: v for k, v in original.items() if k not in OPERATIONAL}:
        raise ValueError("Resume with the original scientific configuration.")
    if extend_from is None:
        if store.config != accepted[-1] or ((records or initial_target is not None) and received != current):
            raise ValueError("Resume with the authorized lifetime plan. Changes require explicit extension authorization.")
        if not records and isinstance(target, int) and target < active["decisions"]:
            raise ValueError("The decision total is below the committed lifetime.")
        if not records and initial_target is None and current["milestones"]:
            latest = json.loads(store.db.execute("SELECT record FROM ledger ORDER BY idx DESC LIMIT 1").fetchone()[0])
            # Stage 2.5 never recorded the CLI target. Its final scheduled milestone is the
            # observable boundary of the completed legacy plan, even if its checkpoint needs recovery.
            if latest["decisions"] == current["milestones"][-1] and target != latest["decisions"]:
                raise ValueError("The legacy lifetime reached its final milestone. Authorize an extension to continue.")
        return records, None
    if records and received == current and extend_from == records[-1]["previous"]["target"]:
        return records, None
    if store.recovery_required:
        raise ValueError("Recover the lifetime under its currently authorized plan before authorizing an extension.")
    if extend_from != current["target"]:
        raise ValueError("The previous target must match the authorized total, or the committed total for a legacy lifetime.")
    validate_increase(current, received, active["decisions"])
    return records, {"generation": store.index, "decisions": active["decisions"], "previous": current,
                     "next": received, "originalConfiguration": original,
                     "originalConfigurationSha256": original_digest,
                     "checkpointSha256": store.db.execute(
                         "SELECT state_hash FROM ledger WHERE idx=?", (store.index,)).fetchone()[0]}


def authorize(store, record):
    if record is None:
        return
    record.update(authorizedAt=datetime.now(timezone.utc).isoformat(),
                  sourceRevision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                         text=True, cwd=Path(__file__).resolve().parent.parent).strip())
    # sqlite3 starts a transaction implicitly for DML only. Include table creation in the same transaction.
    with store.db:
        store.db.execute("BEGIN IMMEDIATE")
        store.db.execute("CREATE TABLE IF NOT EXISTS extensions (seq INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        store.db.execute("INSERT INTO extensions (record) VALUES (?)", (json.dumps(record, sort_keys=True),))
        if os.getenv("CLYDIE_TEST_INTERRUPT_EXTENSION") == "before":
            os._exit(87)
    if os.getenv("CLYDIE_TEST_INTERRUPT_EXTENSION") == "after":
        os._exit(88)
