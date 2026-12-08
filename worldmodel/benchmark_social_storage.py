"""Measure a disposable sustained-play run and summarize committed scientific evidence."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from time import sleep

from .lifetime_social_storage import files, pages


def summarize(root, log, initial, peak_total, peak_working):
    latest = json.loads(log.read_text().splitlines()[-1])
    social = latest["disk"]["social"]
    counts, outcomes, actions = Counter(), Counter(), Counter()
    episodes, gestures, encounters, seconds, retrieval_ms, queries = 0, 0, 0, 0., 0., 0
    with sqlite3.connect((root / "lifetime.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        for raw, in db.execute("SELECT record FROM ledger WHERE idx>4 ORDER BY idx"):
            row = json.loads(raw)
            evidence = row["social"]
            episodes += evidence["evidence"]["version"] == 2 and evidence["sourceCounts"]["human"] > 0
            encounters += len(evidence["encounters"])
            counts["multiEncounterEpisodes"] += len(evidence["encounters"]) > 1
            counts["autonomousDecisions"] += row["completed"]
            counts["humanPrimitives"] += evidence["sourceCounts"]["human"]
            counts["acceptedHumanFolds"] += evidence["acceptedTransformations"].get("human", {}).get("fold", 0)
            counts["acceptedHumanUnfolds"] += evidence["acceptedTransformations"].get("human", {}).get("unfold", 0)
            counts["subsequentAutonomousTransformations"] += sum(
                amount for source, kinds in evidence["acceptedTransformations"].items() if source != "human"
                for amount in kinds.values())
            for key in ("queriesWithOffers", "randomExclusiveSelections", "informationGainExclusiveSelections", "overlappingSelections"):
                counts[key] += evidence["retrieval"][key]
            seconds += row["captureSeconds"]
            retrieval_ms += evidence["retrieval"]["milliseconds"]
            queries += evidence["retrieval"]["queries"]
            with gzip.open(root / evidence["evidence"]["directory"] / "episode.json.gz", "rt") as compressed:
                episode = json.load(compressed)
            human_indices = {i for i, decision in enumerate(episode["decisions"]) if decision.get("source") == "human"}
            attempts = episode["experiment"]["attempts"]
            for i in human_indices:
                if not i:
                    continue
                previous = episode["materialAttemptsAfter"][i-1]
                if previous and attempts[previous-1]["validation"]["status"] == "accepted":
                    state = attempts[previous-1]["state"]
                    if len(state["facets"]) > 1 and episode["decisions"][i]["choice"]["action"] in (
                            "beginDrag", "move", "release"):
                        counts["humanDragPrimitivesOnLayeredPaper"] += 1
        for raw, result in db.execute("SELECT actions,result FROM social_requests WHERE disposition='committed'"):
            gestures += 1
            action = json.loads(raw)[0]["action"]
            actions[action] += 1
            if action == "beginDrag":
                result = json.loads(result)
                outcomes[str(result["outcome"])] += 1
        statuses = dict(db.execute("SELECT status,count(*) FROM social_requests WHERE disposition='orphaned' GROUP BY status"))
        eligible = db.execute("""SELECT count(*) FROM social_requests r JOIN social_episodes e ON e.nonce=r.nonce
                             JOIN social_primitives p ON r.id=p.request_id
                             WHERE r.disposition='committed' AND e.disposition='committed'
                             AND json_extract(p.evidence,'$.complete')=1""").fetchone()[0]
    assert episodes >= 100 and encounters >= episodes and actions["beginTrace"] and outcomes["accepted"]
    assert sum(outcomes.values()) > outcomes["accepted"] and counts["acceptedHumanUnfolds"]
    assert counts["humanDragPrimitivesOnLayeredPaper"]
    assert counts["multiEncounterEpisodes"] and counts["queriesWithOffers"] and (
        counts["randomExclusiveSelections"] + counts["informationGainExclusiveSelections"] + counts["overlappingSelections"])
    assert statuses.get("partial"), "Run the intentional before-commit interruption first."
    per_episode = {
        "compactEvidenceBytes": round(social["pinnedEvidenceBytes"] / episodes),
        "socialDatabaseGrowthBytes": round((social["journalBytes"] + social["catalogueAndProvenanceBytes"] - initial["socialDb"]) / episodes),
    }
    return {"fixture": "Pinned 1,000-decision ancestor, 600 MiB of ordinary SQLite payload, 24 autonomous decisions per episode",
            "initial": initial, "humanContainingEpisodes": episodes, "gestures": gestures, "encounters": encounters,
            "workload": counts, "gestureFirstActions": actions, "dragOutcomes": outcomes, "orphanedRequests": statuses,
            "eligiblePrimitives": eligible, "maximumCatalogueRecords": min(4096, eligible),
            "finalSocialDisk": social, "perEpisode": per_episode,
            "compactEvidenceBytesPerEncounter": round(social["pinnedEvidenceBytes"] / encounters),
            "totalLifetimeGrowthBytes": latest["disk"]["usedBytes"] - initial["totalBytes"],
            "peakTemporaryBytesSampled": peak_working, "peakTotalLifetimeBytesSampled": peak_total,
            "meanRetrievalMillisecondsPerQuery": retrieval_ms / queries,
            "autonomousDecisionsPerCaptureSecond": counts["autonomousDecisions"] / seconds,
            "workerPeakResidentBytes": latest["workerPeakResidentBytes"], "hostPeakResidentBytes": latest["hostPeakResidentBytes"],
            "projectedIncrementalBytesExcludingSampledSpecimens": {
                n: n * sum(per_episode.values()) for n in (1000, 10000)},
            "projectedIncrementalBytesIncludingMeasuredSpecimens": {
                n: n * sum(per_episode.values()) + social["detailedSpecimenBytes"] for n in (1000, 10000)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=lambda value: Path(value).resolve())
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = args.root
    if not args.command or str(root) not in args.command:
        parser.error("Supply the disposable benchmark command including its absolute --output directory.")
    anchor = json.loads((root / "lineage.json").read_bytes())["anchor"]
    with sqlite3.connect((root / "lifetime.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        assert anchor["decisions"] == 1000 and db.execute("SELECT max(idx) FROM ledger").fetchone()[0] == 4
        has_journal = db.execute("SELECT 1 FROM sqlite_master WHERE name='social_requests'").fetchone()
        if has_journal:
            assert not db.execute("SELECT 1 FROM social_requests LIMIT 1").fetchone()
        initial = {"totalBytes": files(root, True)[0], "databaseBytes": (root / "lifetime.sqlite3").stat().st_size,
                   "socialDb": sum(pages(db).values())}
    args.output.mkdir()
    log = args.output / "commits.jsonl"
    interruption = subprocess.run(args.command, env={**os.environ, "CLYDIE_TEST_SOCIAL_EXIT": "after-primitive"}, check=False)
    if interruption.returncode != 94:
        raise RuntimeError(f"Expected the acknowledged primitive fault, exit {interruption.returncode}.")
    peak_total = initial["totalBytes"]
    peak_working = 0
    with log.open("w", encoding="utf-8") as stream, subprocess.Popen(args.command, stdout=stream) as process:
        while process.poll() is None:
            try:
                total, _, _, working, _ = files(root, True)
            except FileNotFoundError:
                # Atomic publication or normal rolling retention raced the scan.
                continue
            peak_total = max(peak_total, total)
            peak_working = max(peak_working, working)
            sleep(.10)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args.command)
    output = summarize(root, log, initial, peak_total, peak_working)
    (args.output / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
