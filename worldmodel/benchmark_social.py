"""Seed and measure a disposable Stage 2.7 scalability fixture."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sqlite3
import subprocess
from time import perf_counter, sleep

from .lifetime_social import Catalogue, INDEX, RETRIEVAL_SPECIMEN_COUNT


def read(path):
    return json.loads(path.read_bytes())


def seed(root, human_fixture, records):
    lineage = read(root / "lineage.json")
    anchor = lineage["anchor"]
    if (anchor["decisions"], anchor["generation"]) != (1000, 4):
        raise ValueError("Benchmark seeding accepts only the disposable 1,000-decision fork.")
    donor = (human_fixture / "lifetime.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(donor, uri=True) as db:
        templates = [json.loads(raw) for raw, in db.execute("SELECT evidence FROM social_primitives ORDER BY request_id,ordinal")]
    templates = [item for item in templates if item["complete"] and item["context"]["tactile"]]
    if not templates:
        raise ValueError("Seed requires completed human primitives from the disposable browser fixture.")

    identity, nonce = lineage["lineageId"], "synthetic-benchmark"
    with sqlite3.connect(root / "lifetime.sqlite3") as db:
        if db.execute("SELECT max(idx) FROM ledger").fetchone()[0] != 4:
            raise ValueError("Seed a fresh disposable fork at generation four.")
        catalogue = Catalogue(db, identity, True)
        if db.execute("SELECT count(*) FROM social_requests").fetchone()[0]:
            raise ValueError("Use an empty disposable catalogue for synthetic seeding.")
        with db:
            evidence = json.dumps({"directory": "benchmark-catalogue", "sha256": {}})
            db.execute("INSERT INTO social_episodes VALUES (?,?,?,?,?)", (nonce, identity, 4, evidence, "committed"))
            for index in range(records):
                donor = templates[index % len(templates)]
                # Sample real public embedding shapes and motor modes. Jitter only
                # coordinate-bearing commands to cover action deduplication and scoring.
                action = donor["action"]
                if "at" in action:
                    x, y = action["at"]["x"], action["at"]["y"]
                    offset = (index // len(templates) + 1) * .00007
                    action = {**action, "at": {"x": max(-1., min(2., x + offset)),
                                               "y": max(-1., min(2., y - offset))}}
                request = f"synthetic-{index:05}"
                raw = json.dumps({**donor, "synthetic": True, "action": action, "gesture": request,
                                  "lineage": identity, "nonce": nonce, "encounter": nonce}, separators=(",", ":"))
                db.execute("INSERT INTO social_requests VALUES (?,?,?,?,?,?,?,?,?,?)",
                           (request, identity, nonce, nonce, 4, nonce, json.dumps([action]), "executed", "committed", None))
                db.execute("INSERT INTO social_primitives VALUES (?,?,?,?)",
                           (request, 0, raw, sha256(raw.encode()).hexdigest()))
        catalogue.reload()
        if len(catalogue.entries) != records:
            raise AssertionError("The in-process catalogue did not load the requested population.")


def size(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def resident_bytes(pid):
    proc = Path("/proc") / str(pid)
    try:
        children = (proc / "task" / str(pid) / "children").read_text().split()
        status = (proc / "status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    current = next((int(line.split()[1]) * 1024 for line in status.splitlines() if line.startswith("VmRSS:")), 0)
    return current + sum(resident_bytes(child) for child in children)


def measure(root, argv):
    database = root / "lifetime.sqlite3"
    before = {"sqliteBytes": database.stat().st_size, "socialEvidenceBytes": size(root / "social-evidence"),
              "metricsBytes": (root / "metrics.jsonl").stat().st_size, "specimenBytes": size(root / "specimens")}
    with sqlite3.connect(database) as db:
        anchor = db.execute("SELECT max(idx) FROM ledger").fetchone()[0]
    started = perf_counter()
    peak = 0
    with subprocess.Popen(argv) as process:
        while process.poll() is None:
            peak = max(peak, resident_bytes(process.pid))
            sleep(.2)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, argv)
    wall = perf_counter() - started
    with sqlite3.connect(database) as db:
        rows = [json.loads(raw) for raw, in db.execute("SELECT record FROM ledger WHERE idx > ? ORDER BY idx", (anchor,))]
        raw_bytes = db.execute("SELECT sum(length(cast(record as blob))) FROM ledger WHERE idx > ?", (anchor,)).fetchone()[0]
        social = db.execute("SELECT 1 FROM sqlite_master WHERE name='social_requests'").fetchone()
        populated = db.execute("SELECT count(*) FROM social_primitives").fetchone()[0] if social else 0
    decisions = sum(row["completed"] for row in rows)
    if not decisions:
        raise ValueError("The benchmark must complete some new autonomous decisions.")
    status = read(root / "status.json")
    scales = 1_000_000 / decisions
    retrieval = [row["social"]["retrieval"] for row in rows if row.get("social")]
    queries = sum(row["queries"] for row in retrieval)
    capture = sum(row["captureSeconds"] for row in rows)
    metrics_bytes = (root / "metrics.jsonl").stat().st_size - before["metricsBytes"]
    replay_bytes = sum(size(root / row["experience"]["directory"]) for row in rows if row["experience"])
    specimen_sizes = [size(folder) for folder in (root / "specimens").iterdir() if folder.is_dir()]
    trace_sizes = [size(folder) for folder in (root / "traces").iterdir() if folder.is_dir()]
    specimen_estimate = max(specimen_sizes + trace_sizes, default=0)
    config = status["configuration"]
    return {"autonomousDecisions": decisions, "episodes": len(rows), "catalogueRecords": populated,
            "wallSeconds": wall, "decisionsPerWallSecond": decisions / wall, "decisionsPerCaptureSecond": decisions / capture,
            "pythonPeakResidentBytes": status["workerPeakResidentBytes"], "processTreeSampledPeakResidentBytes": peak,
            "retrievalQueries": queries,
            "queriesWithOffers": sum(row["queriesWithOffers"] for row in retrieval),
            "exclusiveSelections": sum(row["randomExclusiveSelections"] + row["informationGainExclusiveSelections"] for row in retrieval),
            "retrievalMillisecondsPerQuery": sum(row["milliseconds"] for row in retrieval) / queries if queries else None,
            "catalogueReloadMilliseconds": sum(row.get("social", {}).get("catalogueReloadMilliseconds", 0.) for row in rows),
            "before": before, "sqliteFileGrowthBytes": database.stat().st_size - before["sqliteBytes"],
            "ledgerPayloadGrowthBytes": raw_bytes, "metricsMirrorGrowthBytes": metrics_bytes,
            "pinnedSocialEvidenceGrowthBytes": size(root / "social-evidence") - before["socialEvidenceBytes"],
            "specimenGrowthBytes": size(root / "specimens") - before["specimenBytes"],
            "oneMillionMoreAutonomousDecisions": {
                "ledgerPayloadAndMirrorBytes": round((raw_bytes + metrics_bytes) * scales),
                "rollingReplayBytesAtCapacity": round(replay_bytes / decisions * config["replay_decisions"]),
                "rollingTraceBytesAtCapacity": max(trace_sizes, default=0) * config["retainTraces"],
                "socialHumanFreeAndRetrievalSpecimenBytes": specimen_estimate * (
                    100 + RETRIEVAL_SPECIMEN_COUNT * bool(queries)) if retrieval else 0,
                "sampledSpecimenBytesPerEpisode": specimen_estimate,
                "scope": "Estimates from the disposable run. Ledger projection uses logical payload plus its mirror. Specimens and rolling areas may share immutable inodes. Add diagnostics, checkpoint and capture headroom, SQLite overhead, and separately budget actual human evidence."}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "measure"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "seed":
            command.add_argument("human_fixture", type=Path)
            command.add_argument("--records", type=int, choices=range(1, INDEX["maxRecords"] + 1), default=INDEX["maxRecords"], metavar="1..4096")
        else:
            command.add_argument("output", type=Path)
            command.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "seed":
        seed(args.root, args.human_fixture, args.records)
    else:
        summary = measure(args.root, args.argv)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(summary, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
