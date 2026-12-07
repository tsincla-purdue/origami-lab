"""Verify Stage 2.6 using disposable lifetimes and the original Stage 1.5/2 artifacts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from time import perf_counter, sleep

from . import checkpoint
from .bayes_init import fingerprint
from .lifetime_extension import history, recovery_history
from .lifetime_store import KIND
from .verify_lifetime_resume import committed, compare


def journal_state(root):
    with sqlite3.connect(root / "lifetime.sqlite3") as db:
        return list(db.execute("SELECT * FROM ledger ORDER BY idx")), history(db)


def scientific(value):
    """The full numerical reports remain comparable across paths, times and operational manifests."""
    if isinstance(value, dict):
        return {k: scientific(v) for k, v in value.items() if k not in (
            "configuration", "checkpointBeforeEpisode", "checkpoint", "snapshot", "seconds", "directory", "provenance")}
    if isinstance(value, list):
        return [scientific(v) for v in value]
    return value


def assert_equivalence(output):
    reference = output / "reference"
    numeric_keys = ("episode", "decisions", "completed", "motorSha256", "tactileSha256", "retinalSha256",
                    "forecastSha256", "experience", "prospective", "retrospective", "diagnostic", "behavior", "training")
    for candidate in (output / "extended", output / "fallback"):
        for first, other in zip(committed(reference), committed(candidate), strict=True):
            compare(scientific({k: first.get(k) for k in numeric_keys}),
                    scientific({k: other.get(k) for k in numeric_keys}))
        a, b = (checkpoint.load(root / "generations/00000005.pt", KIND) for root in (reference, candidate))
        compare(scientific({k: v for k, v in a.items() if k != "evaluations"}),
                scientific({k: v for k, v in b.items() if k != "evaluations"}))
        for idx in (0, 2, 3, 5):
            for name in ("oneStep", "horizons", "gaps", "revision", "retention", "transfer",
                         *(("frozenCorpusComparison",) if idx else ())):
                one, two = (json.loads((root / f"diagnostics/{idx:08}/{name}.json").read_bytes())
                            for root in (reference, candidate))
                compare(scientific(one), scientific(two))
            for battery in ("retention", "transfer"):
                for seal in ("forecasts", *(("reference-forecasts",) if idx else ())):
                    predicted = [json.loads((root / f"diagnostics/{idx:08}/{battery}/{seal}.json").read_bytes())["predictions"]
                                 for root in (reference, candidate)]
                    compare(*predicted)
        assert b["optimizerSteps"] == 8 and [row["index"] for row in b["replay"]] == [3, 4, 5]
        assert (candidate / "specimens/00000001/manifest.json").exists()
        for idx in (1, 2, 3, 5):
            specimen = candidate / f"specimens/{idx:08}"
            manifest = json.loads((specimen / "manifest.json").read_bytes())
            for name, expected in manifest["sha256"].items():
                assert fingerprint(specimen / name) == expected
        assert not (candidate / "traces/00000001").exists()


def verify_analysis(lifetime, output, expected_decisions):
    def tree():
        return {p.relative_to(lifetime): fingerprint(p) for p in lifetime.rglob("*") if p.is_file()}

    before = tree()
    subprocess.run([sys.executable, "-m", "worldmodel.lifetime_longitudinal", "--lifetime", str(lifetime),
                    "--output", str(output), "--window", "24"], check=True, timeout=120)
    assert tree() == before, "Analysis modified a source artifact."
    data = json.loads((output / "longitudinal.json").read_bytes())
    assert data["committedDecisions"] == expected_decisions
    assert sum(window["pairedDecisions"] for window in data["windows"]) == expected_decisions
    assert (output / "longitudinal.html").is_file()
    return data


def verify_authorization_anchor(output, run):
    intact, damaged = (output / label for label in ("anchor-intact", "anchor-damaged"))
    # The fourth episode is seven decisions long and triggers an optimizer update.
    original = ["--decisions", "43", "--milestones", "43", "--storage-mib", "4096", "--skip-diagnostics"]
    plan = ["--decisions", "67", "--milestones", "43,55,67", "--storage-mib", "8192", "--skip-diagnostics"]
    run(intact, "anchor-create", original)
    run(intact, "anchor-authorize", [*plan, "--authorize-extension", "--from-decisions", "43"],
        environment={"CLYDIE_TEST_INTERRUPT_EXTENSION": "after"}, failure=88)

    def provenance(root):
        with sqlite3.connect(root / "lifetime.sqlite3") as db:
            return list(db.execute("SELECT seq, record FROM extensions")), recovery_history(db)

    authorizations, events = provenance(intact)
    assert not events and len(authorizations) == 1
    authorization = json.loads(authorizations[0][1])
    assert authorization["generation"] == 4 and authorization["decisions"] == 43
    shutil.copytree(intact, damaged)
    anchor = damaged / "generations/00000004.pt"
    original_hash = fingerprint(anchor)
    assert original_hash == authorization["checkpointSha256"]
    anchor.write_bytes(b"corrupt authorization anchor")
    run(damaged, "anchor-validate-without-repair", [*plan, "--validate-plan"])
    assert provenance(damaged) == (authorizations, [])
    assert committed(damaged)[-1]["decisions"] == 43
    run(damaged, "anchor-interrupt-regeneration-publication", plan,
        environment={"CLYDIE_TEST_INTERRUPT_GENERATION": "4"}, failure="code 86")
    records, events = provenance(damaged)
    assert records == authorizations and len(events) == 1 and events[0]["event"] == "anchorFallback"
    assert events[0]["originalCheckpointSha256"] == original_hash
    assert events[0]["fallbackGeneration"] == 3 and committed(damaged)[-1]["decisions"] == 36
    run(damaged, "anchor-regenerate", plan, environment={"CLYDIE_TEST_INTERRUPT_CAPTURE": "5"}, failure=89)
    sleep(1)
    records, events = provenance(damaged)
    assert records == authorizations and len(events) == 2 and events[1]["event"] == "anchorRegenerated"
    assert events[1]["originalCheckpointSha256"] == original_hash and events[1]["fallbackSequence"] == events[0]["sequence"]
    assert events[1]["decisions"] == 43 and events[1]["regeneratedCheckpointSha256"] == fingerprint(anchor)
    a = checkpoint.load(intact / "generations/00000004.pt", KIND)
    b = checkpoint.load(anchor, KIND)
    compare(scientific(a), scientific(b))
    run(intact, "anchor-intact-complete", plan)
    run(damaged, "anchor-recovered-complete", plan)
    keys = ("decisions", "completed", "motorSha256", "tactileSha256", "retinalSha256", "forecastSha256", "experience")
    for expected, regenerated in zip(committed(intact)[1:], committed(damaged)[1:], strict=True):
        compare({key: expected[key] for key in keys}, {key: regenerated[key] for key in keys})
    a, b = (checkpoint.load(root / "generations/00000006.pt", KIND) for root in (intact, damaged))
    compare(a, b)
    assert provenance(damaged) == (authorizations, events)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "foundation", "bayes", "temporal", "cache", "stage15-cases", "legacy-repo"):
        parser.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--anchor-only", action="store_true", help="Run only the authorization-anchor recovery case.")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    project = Path(__file__).resolve().parent.parent
    command = ["--python", sys.executable, "--episode-decisions", "12", "--replay-decisions", "36",
               "--threads", "2", "--trace-every", "2", "--retain-traces", "1"]
    for name in ("foundation", "bayes", "temporal", "cache", "stage15-cases"):
        command.extend(("--" + name, str(getattr(args, name.replace("-", "_")))))
    original = ["--decisions", "24", "--milestones", "24", "--storage-mib", "4096"]
    plan = ["--decisions", "60", "--milestones", "24,36,60", "--storage-mib", "8192"]
    auth = ["--authorize-extension", "--from-decisions", "24"]
    timings = {}

    def run(root, label, options, *, legacy=False, environment=None, failure=None):
        home = args.legacy_repo if legacy else project
        started = perf_counter()
        log = args.output / (label + ".log")
        with log.open("xb") as output:
            result = subprocess.run(["node", "scripts/continual-lifetime.mjs", *command,
                                     "--output", str(root), *options], cwd=home,
                                    env={**os.environ, **(environment or {})}, stdout=output,
                                    stderr=subprocess.STDOUT, timeout=720)
        timings[label] = perf_counter() - started
        if failure is None:
            if result.returncode:
                raise RuntimeError(f"Failed {label}. {log.read_text()[-2500:]}")
        elif not result.returncode or (isinstance(failure, int) and result.returncode != failure) or (
                isinstance(failure, str) and failure not in log.read_text()):
            raise AssertionError(f"Unexpected result for {label}: {result.returncode}. {log.read_text()[-2500:]}")

    if args.anchor_only:
        print(json.dumps({"anchorRecovery": verify_authorization_anchor(args.output, run), "wallSeconds": timings}),
              flush=True)
        return

    reference, extended = (args.output / name for name in ("reference", "extended"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, reference, "uninterrupted-stage25", plan, legacy=True),
                pool.submit(run, extended, "legacy-initial", original, legacy=True)]
        for job in jobs:
            job.result()
    legacy_report = verify_analysis(extended, args.output / "legacy-analysis", 24)
    assert not legacy_report["extensions"]
    run(extended, "legacy-original-resume", original)
    before, old_history = journal_state(extended)
    assert not old_history and len(before) == 3
    snapshot = {p.name: fingerprint(p) for p in (extended / "generations").glob("*.pt")}
    orphan = extended / "traces" / "00000099"
    orphan.mkdir()
    def unchanged():
        assert journal_state(extended) == (before, [])
        assert orphan.is_dir()
        assert snapshot == {p.name: fingerprint(p) for p in (extended / "generations").glob("*.pt")}

    run(extended, "ordinary-mismatch", plan, failure="authorized lifetime plan")
    run(extended, "legacy-target-only-mismatch", [*original, "--decisions", "25"], failure="final milestone")
    run(extended, "reject-science", [*plan, *auth, "--seed", "19"], failure="scientific configuration")
    run(extended, "reject-milestone", [*plan, *auth, "--milestones", "12,24,36,60"], failure="append only future")
    run(extended, "reject-storage", [*plan, *auth, "--storage-mib", "2048"], failure="cannot decrease")
    wrong_bayes = args.output / "changed-bayes.pt"
    shutil.copyfile(args.bayes, wrong_bayes)
    with wrong_bayes.open("ab") as output:
        output.write(b"changed")
    run(extended, "reject-input", [*plan, *auth, "--bayes", str(wrong_bayes)], failure="input fingerprints differ")
    unchanged()
    run(extended, "check-proposal", [*plan, "--check-extension", "--from-decisions", "24"])
    unchanged()
    run(extended, "interrupt-authorization-before", [*plan, *auth],
        environment={"CLYDIE_TEST_INTERRUPT_EXTENSION": "before"}, failure=87)
    unchanged()
    run(extended, "interrupt-authorization-after", [*plan, *auth],
        environment={"CLYDIE_TEST_INTERRUPT_EXTENSION": "after"}, failure=88)
    old_rows, records = journal_state(extended)
    assert old_rows == before and len(records) == 1 and records[0]["generation"] == 2
    assert snapshot == {p.name: fingerprint(p) for p in (extended / "generations").glob("*.pt")}
    assert orphan.is_dir()
    run(extended, "repeat-authorization", [*plan, *auth])
    run(extended, "validate-authorized", [*plan, "--validate-plan"])
    run(extended, "reject-post-authorization-target", [*plan, "--decisions", "61"], failure="authorized lifetime plan")
    assert journal_state(extended) == (before, records)

    run(extended, "interrupt-capture", plan, environment={"CLYDIE_TEST_INTERRUPT_CAPTURE": "3"}, failure=89)
    assert journal_state(extended) == (before, records)
    # The terminated controller closes its worker pipe. Give the worker a chance to relinquish the lock.
    sleep(1)
    assert list((extended / "_capture").glob("curiosity-*"))
    run(extended, "interrupt-appended-diagnostic", plan,
        environment={"CLYDIE_TEST_INTERRUPT_DIAGNOSTIC": "36"}, failure="code 90")
    assert (extended / "diagnostics/00000003/retention/forecasts.json").is_file()
    assert journal_state(extended) == (before, records)
    run(extended, "interrupt-checkpoint-publication", plan,
        environment={"CLYDIE_TEST_INTERRUPT_GENERATION": "3"}, failure="code 86")
    assert (extended / "generations/00000003.pt").is_file()
    assert journal_state(extended) == (before, records)

    fallback = args.output / "fallback"
    shutil.copytree(extended, fallback)
    # First commit under the new plan, then damage it. Its retained predecessor still has the original plan.
    run(fallback, "fallback-create-boundary", plan, environment={"CLYDIE_TEST_INTERRUPT_CAPTURE": "4"}, failure=89)
    sleep(1)
    assert committed(fallback)[-1]["episode"] == 3
    (fallback / "generations/00000003.pt").write_bytes(b"corrupt")
    corrupted, _ = journal_state(fallback)
    run(fallback, "fallback-reject-wrong-settings", [*plan, "--seed", "19"], failure="scientific configuration")
    run(fallback, "fallback-validate-without-repair", [*plan, "--validate-plan"])
    assert journal_state(fallback) == (corrupted, records) and committed(fallback)[-1]["episode"] == 3
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, extended, "complete-extended", plan),
                pool.submit(run, fallback, "complete-fallback", plan)]
        for job in jobs:
            job.result()
    assert "Recovered previous complete generation" in (args.output / "complete-fallback.log").read_text()
    assert_equivalence(args.output)
    extended_report = verify_analysis(extended, args.output / "extended-analysis", 60)
    assert len(extended_report["extensions"]) == 1
    anchor_summary = verify_authorization_anchor(args.output, run)
    summary = {"authorizationAnchorRecovery": anchor_summary, "decisions": 60, "episodes": 5, "optimizerSteps": 8, "diagnosticDecisions": [0, 24, 36, 60],
               "bitwiseScientificEquivalenceWithUninterruptedStage25": True, "allInterruptionPointsRecovered": True,
               "checkpointFallbackAcrossExtension": True, "rejectionsPreservedJournalAndCheckpoints": True,
               "legacyResumeAndSpecimenArchivalVerified": True, "analysisLeftSourceArtifactsUntouched": True,
               "wallSeconds": timings}
    (args.output / "extension-verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
