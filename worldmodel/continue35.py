"""One opt-in continuation of the stopped Clydie-35-Grow endpoint (Linux)."""

import argparse
from contextlib import closing, contextmanager
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .bayes_init import fingerprint
from .develop35 import BINDING, LENGTH, START, check, digest as frame_hash, path35
from .fork_lifetime import copy_verified, files, publish
from .lifetime_extension import check_plan
from .lifetime_paper import PaperLifetime
from .lifetime_social import INDEX
from .lifetime_social_storage import deployment
from .lifetime_store import Store, atomic_bytes, json_bytes
from .pursuit_store import configuration
from .thought import digest

MERGE = "6f6b1c35ff010946acda4b8c1ffe5d1da73a9b13"
ANCHOR = "1ca82d06d375c24d61a9826ec80d2b8d0777ab91ab92b03fcaa8ce194b0d0c1b"
CALIBRATION = "e3192758979377434f099c1f93cab588122bfbebd457d4965ae9921863eda28b"
GEN = 12000
EPISODE = 250
PARENT = 400 * LENGTH
TARGET = PARENT + 500 * LENGTH
ARCHIVE_MIB = 4096
PROFILE = "stage35-joint-v1"
INPUTS = ("foundation", "cache", "bayes", "temporal", "diagnosticCases")
BASE = Path.home() / "clydie-runs"
REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def verify_history(store, receipt, branch):
    """Recompute the driver's proof through the receipt, then audit every new paid event."""
    history = sha256()
    b = m = i = 0
    last = GEN
    check(receipt["generation"] > GEN, "receipt predates inspection")
    for idx, raw in store.journal(GEN + 1):
        record = json.loads(raw)
        row = record["stage35"]
        path = path35(store.root, idx)
        check(
            idx == last + 1 and path.resolve() == path and fingerprint(path) == row["evidence"],
            f"inspection evidence gap or damage at {idx}",
        )
        initial, first = b, m
        for event in json.loads(gzip.decompress(path.read_bytes())):
            check(event["before"] == b and event["physical"] == START + m, "choice discontinuity")
            if "switch" in event:
                check(
                    event["switch"] == event["legal"] and "action" not in event and "losses" not in event,
                    "invalid inspection switch",
                )
                i += 1
            elif not event.get("partial"):
                m += 1
            b = m + i
            check(event["after"] == b, "invalid event clock")
        check(
            0 < b - initial <= EPISODE
            and initial // LENGTH == (b - 1) // LENGTH
            and (b, m, i, b // LENGTH) == (row["B"], row["M"], row["I"], row["sheets"])
            and record["completed"] == m - first
            and record["decisions"] == START + m,
            "invalid episode clocks",
        )
        if idx <= receipt["generation"]:
            check(
                not any(k in record for k in ("stage31", "stage33", "stage34", "continuation35")),
                "unexpected earlier faculty activation",
            )
            hashes = [record[k] for k in ("motorSha256", "tactileSha256", "retinalSha256", "forecastSha256")]
            history.update(json.dumps([idx, row["evidence"], *hashes], sort_keys=True).encode())
            if idx == receipt["generation"]:
                check(
                    history.hexdigest() == receipt["history"]
                    and b == PARENT
                    and (m, i, row["total"]) == (receipt["M"], receipt["I"], receipt["totals"])
                    and not row["active"],
                    "receipt history disagrees with ledger",
                )
        else:
            check(
                branch and record["continuation35"] == branch and b <= branch["until"],
                "continuation binding or limit changed",
            )
        last = idx
    check(last == store.index >= receipt["generation"], "wrong ledger endpoint")


def verify(store, plan, receipt, inputs, branch=None):
    db = store.db
    check(
        not store.recovery_errors
        and store.previous
        and store.previous["index"] == store.index - 1
        and db.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
        "need two intact generations",
    )
    check(
        plan["merge"] == MERGE
        and plan["parent"] == receipt["parent"] == ANCHOR
        and plan["generation"] == GEN
        and plan["start"] == START
        and plan["arm"] == "3.5-develop-v1"
        and plan["budget"] == receipt["B"] == PARENT == receipt["M"] + receipt["I"]
        and plan["paperChoices"] == LENGTH
        and receipt["sheets"] == PARENT // LENGTH
        and plan["maxPhysical"] == START + PARENT
        and receipt["physical"] == START + receipt["M"]
        and digest(plan) == receipt["experiment"]
        and plan["inputs"] == inputs
        and plan["config"] == store.config
        and store.config["episode_decisions"] == EPISODE
        and store.config["seed"] == 17,
        "parent plan, receipt or frozen inputs changed",
    )
    check(
        store.lineage["lineageId"] == plan["lineage"]
        and not store.lineage.get("diagnosticCopy")
        and db.execute("SELECT settings FROM social_configuration WHERE lineage=?", (plan["lineage"],)).fetchone()
        == (json.dumps(dict(INDEX, enabled=True), sort_keys=True),),
        "wrong social lineage or retrieval",
    )
    for idx, expected in ((GEN, ANCHOR), (receipt["generation"], receipt["checkpoint"])):
        check(
            db.execute("SELECT state_hash FROM ledger WHERE idx=?", (idx,)).fetchone() == (expected,),
            "wrong ancestry or checkpoint",
        )
    for state in (store.active, store.previous):
        idx = state["index"]
        record = json.loads(db.execute("SELECT record FROM ledger WHERE idx=?", (idx,)).fetchone()[0])
        eye, row = state["stage35"], record["stage35"]
        check(
            state["configuration"] == plan["config"]
            and state["inputs"] == inputs
            and state["stage281"]["head"]["version"] == "next-view-v1"
            and state["stage282"]["mechanics"] == "both"
            and state["stage282"]["version"] == "opening-refold-v2"
            and state["decisions"] == state["policy"]["executed"] == START + row["M"]
            and eye["binding"] == dict(BINDING, experiment=receipt["experiment"])
            and eye["B"] == row["B"]
            and eye["I"] == row["I"]
            and eye["total"] == row["total"]
            and row["active"] == bool(eye["local"])
            and row["hash"] == frame_hash(eye["local"])
            and eye["evidence"] == row["evidence"]
            and len(eye["model"]["heads"]) == 2
            and all(h["count"] == row["M"] for h in eye["model"]["heads"])
            and eye["model"]["value"]["count"] == eye["total"].get("scored", 0),
            "checkpoint, learned eye or ledger mismatch",
        )
        new = idx > receipt["generation"]
        check(
            all((k in state) == new for k in ("stage31", "stage33", "stage34", "continuation35")),
            "partial or unexpected activation",
        )
        if new:
            memory = state["stage31"]["memory"]
            check(
                branch
                and state["continuation35"] == branch
                and (memory["generation"], memory["start"], memory["parent"])
                == (receipt["generation"], receipt["physical"], receipt["checkpoint"])
                and state["stage33"]["binding"]["parent"]["digest"] == receipt["checkpoint"]
                and state["stage34"]["binding"]["parent"] == receipt["checkpoint"],
                "changed faculty parent",
            )
        elif idx == receipt["generation"]:
            check(
                eye["B"] == PARENT
                and not eye["local"]
                and eye["entry"] is None
                and state["paper"]
                and state["stage282"]["sheet"] is None
                and state["optimizer"]["state"]
                and state["optimizerSteps"] == receipt["optimizerSteps"] > plan["steps"],
                "not the trained, completed sheet boundary",
            )
    if store.index == receipt["generation"]:
        check(
            not store.paper_policy.next()["carry"]
            and not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name IN ('thought_activation','pursuit_activation')"
            ).fetchone(),
            "mid-sheet activation or pre-existing faculty bindings",
        )
    verify_history(store, receipt, branch)


def source_revision():
    """Bind the continuation checkout independently of the original Grow revision."""
    git = ["git", "--no-optional-locks"]
    revision = subprocess.check_output([*git, "rev-parse", "--verify", "HEAD"], cwd=REPO, text=True).strip()
    changes = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=all", "--",
         "worldmodel", "scripts", "src", "package.json", "package-lock.json"],
        cwd=REPO,
    )
    check(not changes, "local runtime changes detected, use a clean continuation checkout")
    return revision


def identity(plan, receipt, calibration, exclusions, smoke):
    cal = configuration("guided", calibration, None, plan["inputs"]["foundation"])["calibration"]
    check(digest(cal) == CALIBRATION, "expected the frozen Guided calibration digest")
    sheets = exclusions["sheets"]
    check(
        exclusions["parent"] == receipt["checkpoint"]
        and isinstance(sheets, list)
        and all(type(n) is int and 0 <= n < receipt["physical"] for n in sheets)
        and sheets == sorted(set(sheets))
        and digest(sheets) == exclusions["digest"],
        "invalid or foreign thought exclusions",
    )
    return dict(
        profile=PROFILE,
        **{k: receipt[k] for k in ("generation", "physical", "checkpoint", "experiment", "optimizerSteps")},
        receipt=digest(receipt),
        lineage=plan["lineage"],
        calibration=CALIBRATION,
        exclusions=digest(sheets),
        archiveMiB=ARCHIVE_MIB,
        smoke=smoke,
        until=PARENT + EPISODE if smoke else TARGET,
        length=LENGTH,
        modes=dict(mechanics="both", tactile=True, nextView=True, exploration=True, continual=True,
                   retrieval=True, invitations=False, inspection="learned", stage31="full", stage33="full",
                   viewTouchFeatureScale=0.352, stage34="guided"),
        sourceRevision=source_revision(),
        engine=fingerprint(REPO / ".worldmodel-build/index.js"),
    )


def verify_branch(store, args, inputs):
    work = store.root.parent
    plan, receipt, binding = (read(work / name) for name in ("plan.json", "summary.json", "continuation.json"))
    expected = identity(plan, receipt, args.pursuit_calibration, read(args.thought_exclusions), binding["smoke"])
    check(
        type(binding["smoke"]) is bool
        and args.stage31 == args.stage33 == "full"
        and args.stage282 and not args.stage28
        and args.stage34 == "guided"
        and args.mechanics == "both"
        and args.social
        and args.invitations_disabled
        and not args.retrieval_off
        and not args.observational_probe
        and args.thought_33b_experiment == PROFILE
        and args.thought_archive_mib == ARCHIVE_MIB
        and args.thought_cutoffs is None
        and args.pursuit_sheet is None
        and args.paper_decisions == LENGTH
        and args.run_target == START + TARGET
        and not args.no_construction_gallery
        and binding == expected,
        "wrong continuation options or binding",
    )
    verify(store, plan, receipt, inputs, binding)
    return binding


@contextmanager
def stopped(work, plan):
    import fcntl

    root = work / "lineage"
    check(root.resolve() == root, "unexpected lineage link")
    with (root / ".writer.lock").open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        check(not any(root.glob("lifetime.sqlite3-*")), "need a clean stopped lineage")
        store = Store(root, plan["config"], existing=True, social_limit=plan["social"] << 20, readonly=True)
        with closing(store.db):
            check_plan(store, START + PARENT)
            store.paper_policy = PaperLifetime(store, LENGTH)
            deployment(store, store.social_limit)
            yield store


def command(work, plan):
    c = plan["config"]
    result = ["node", "scripts/continual-lifetime.mjs", "--python", sys.executable,
              "--output", str(work / "lineage"), "--decisions", str(START + TARGET),
              "--paper-decisions", str(LENGTH), "--stage282", "--mechanics", "both",
              "--social-storage-mib", str(plan["social"]), "--milestones", ",".join(map(str, c["milestones"]))]
    for key in ("threads", "seed", "episode_decisions", "max_commands", "train_every", "optimizer_steps",
                "replay_decisions", "trace_every", "learning_rate", "self_weight"):
        result.extend(["--" + key.replace("_", "-"), str(c[key])])
    for flag, key in [
        ("retain-traces", "retainTraces"),
        ("retain-diagnostics", "retainDiagnostics"),
        ("storage-mib", "storageBytes"),
        ("min-free-mib", "minFreeBytes"),
    ]:
        result.extend(["--" + flag, str(c[key] >> 20 if flag.endswith("-mib") else c[key])])
    if c["skip_diagnostics"]:
        result.append("--skip-diagnostics")
    for name in INPUTS:
        result.extend(["--stage15-cases" if name == "diagnosticCases" else "--" + name, str(work / "inputs" / name)])
    return result


def prepare(parent, output, calibration, exclusions=None, *, smoke=False, preflight=False):
    check(
        parent.resolve() == parent
        and output.resolve() == output
        and not output.is_relative_to(parent)
        and output.parent.is_dir()
        and not os.path.lexists(output),
        "use a new, independent output directory",
    )
    plan, receipt = read(parent / "plan.json"), read(parent / "summary.json")
    excluded = read(exclusions) if exclusions else dict(parent=receipt["checkpoint"], sheets=[], digest=digest([]))
    binding = identity(plan, receipt, calibration, excluded, smoke)
    inputs = {k: fingerprint(parent / "inputs" / k) for k in INPUTS}
    with stopped(parent, plan) as store:
        verify(store, plan, receipt, inputs)
        manifest = files(store.root)
        size = sum(v["bytes"] for v in manifest.values())
        disk = store.usage()
        headroom = disk["limitBytes"] - size
        free = shutil.disk_usage(output.parent).free
        reserve = (
            sum((parent / "inputs" / k).stat().st_size for k in inputs) + disk["limitBytes"] + disk["minFreeBytes"]
        )
        report = dict(binding, parentB=receipt["B"], parentM=receipt["M"], parentI=receipt["I"],
                      additionalChoices=binding["until"] - PARENT, sheets=binding["until"] // LENGTH,
                      copyBytes=size, lifetimeHeadroom=headroom, filesystemFree=free,
                      requiredFree=reserve, output=str(output))
        print(json.dumps(report, indent=2), flush=True)
        check(headroom >= 256 << 20 and free >= reserve, "insufficient storage headroom")
        if preflight:
            return
        with TemporaryDirectory(dir=output.parent, prefix=".joint35-") as temp:
            work = Path(temp) / "fork"
            root = work / "lineage"
            root.mkdir(parents=True)
            copy_verified(store.root, root, manifest)
            (root / ".writer.lock").touch()
            copy_verified(parent, work, {"inputs/" + k: dict(sha256=v) for k, v in inputs.items()})
            for name, data in (
                ("plan", plan),
                ("summary", receipt),
                ("exclusions", excluded),
                ("continuation", binding),
            ):
                atomic_bytes(work / (name + ".json"), json_bytes(data))
            shutil.copyfile(calibration, work / "calibration.json")
            check(
                binding == identity(plan, receipt, work / "calibration.json", excluded, smoke), "calibration changed"
            )
            subprocess.run(
                command(work, plan) + ["--authorize-extension", "--from-decisions", str(START + PARENT)],
                cwd=REPO,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            publish(work, output)


def launch(work):
    plan, binding = read(work / "plan.json"), read(work / "continuation.json")
    check(binding.get("sourceRevision") == source_revision(), "restore the original continuation revision before resume")
    print(json.dumps(binding, indent=2), flush=True)
    flags = ["--continuation35", "--social", "--invitations-disabled", "--stage31", "full", "--stage33", "full",
             "--thought-33b-experiment", PROFILE, "--thought-archive-mib", str(ARCHIVE_MIB),
             "--thought-exclusions", str(work / "exclusions.json"), "--stage34", "guided",
             "--pursuit-calibration", str(work / "calibration.json")]
    subprocess.run(command(work, plan) + flags, cwd=REPO, check=True)
    status = read(work / "lineage/status.json")
    row = status["stage35"]
    check(
        status["continuation35"] == binding
        and row["B"] == row["I"] + row["M"] == binding["until"]
        and status["decisions"] == START + row["M"]
        and row["sheets"] == row["B"] // LENGTH
        and status["paper"]["replacesBeforeNextEpisode"] == (row["B"] % LENGTH == 0),
        "incomplete endpoint, check status before resuming",
    )
    endpoint = {key: row[key] for key in ("B", "M", "I", "sheets")}
    endpoint.update(physical=status["decisions"], generation=status["episodes"], optimizerSteps=status["optimizerSteps"])
    if not binding["smoke"]:
        # summary.json is the immutable Grow receipt required by verify_branch.
        checkpoint = work / "lineage" / "generations" / f"{status['episodes']:08d}.pt"
        summary = dict(endpoint, parent=binding["checkpoint"], checkpoint=fingerprint(checkpoint),
                       sourceRevision=binding["sourceRevision"], continuation=digest(binding),
                       evidence=row["evidence"], totals=row["total"])
        atomic_bytes(work / "joint-summary.json", json_bytes(summary))
    print(json.dumps(endpoint))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for op in ("preflight", "start", "smoke", "resume", "status"):
        p = sub.add_parser(op)
        p.add_argument("--output", type=Path, default=BASE / "stage35-joint")
        if op in ("preflight", "start", "smoke"):
            p.add_argument("--parent", type=Path, default=BASE / "stage35-grow")
            p.add_argument("--calibration", type=Path, required=True)
            p.add_argument("--exclusions", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    work = args.output.absolute()
    if args.operation == "status":
        status = read(work / "lineage/status.json")
        keys = ("phase", "episodes", "decisions", "optimizerSteps", "stage35", "continuation35", "paper", "disk")
        print(json.dumps({k: status[k] for k in keys}, indent=2))
    elif args.operation == "smoke":
        with TemporaryDirectory(dir=work.parent, prefix=".smoke35-") as temp:
            fork = Path(temp) / "smoke"
            prepare(args.parent.absolute(), fork, args.calibration, args.exclusions, smoke=True)
            launch(fork)
    else:
        if args.operation != "resume":
            prepare(
                args.parent.absolute(),
                work,
                args.calibration,
                args.exclusions,
                preflight=args.operation == "preflight",
            )
        if args.operation != "preflight":
            launch(work)


if __name__ == "__main__":
    main()
