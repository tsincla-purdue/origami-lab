"""Compare an uninterrupted smoke lifetime with recovery after an unpublished update."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter

import torch

from . import checkpoint
from .lifetime_store import KIND
from .temporal_cache import write_json


def committed(root):
    with sqlite3.connect(root / "lifetime.sqlite3") as db:
        return [json.loads(row[0]) for row in db.execute("SELECT record FROM ledger ORDER BY idx")]


def compare(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0., atol=0.)
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError("Durable state keys differ.")
        for name in a:
            compare(a[name], b[name])
    elif a != b:
        raise AssertionError(f"Different committed values: {a!r}, {b!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "foundation", "bayes", "temporal", "cache"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    project = Path(__file__).resolve().parent.parent
    command = ["node", str(project / "scripts" / "continual-lifetime.mjs"), "--python", sys.executable,
               "--episode-decisions", "24", "--decisions", "120", "--replay-decisions", "72", "--skip-diagnostics",
               "--threads", str(args.threads)]
    for name in ("foundation", "bayes", "temporal", "cache"):
        command.extend(("--" + name, str(getattr(args, name))))

    def execute(name, log, interrupted=False):
        root = args.output / name
        env = dict(os.environ)
        env.pop("CLYDIE_TEST_INTERRUPT_GENERATION", None)
        if interrupted:
            env["CLYDIE_TEST_INTERRUPT_GENERATION"] = "4"
        with (args.output / log).open("xb") as output:
            result = subprocess.run([*command, "--output", str(root)], cwd=project, env=env,
                                    stdout=output, stderr=subprocess.STDOUT, timeout=180)
        if interrupted:
            if result.returncode == 0 or "code 86" not in (args.output / log).read_text(encoding="utf-8"):
                raise AssertionError("The worker did not interrupt at the intended pre-publication boundary.")
        else:
            result.check_returncode()
        return root

    started = perf_counter()
    first = execute("uninterrupted", "uninterrupted.log")
    second = execute("interrupted", "interrupt.log", interrupted=True)
    cut = committed(second)
    if cut[-1]["episode"] != 3 or cut[-1]["decisions"] != 72 or not (
            second / "generations" / "00000004.pt").exists():
        raise AssertionError("Generation four must have been written and remain uncommitted.")
    second = execute("interrupted", "resume.log")
    a, b = committed(first), committed(second)
    keys = ("episode", "decisions", "motorSha256", "tactileSha256", "retinalSha256", "forecastSha256", "experience", "prospective")
    numeric = lambda records: [{key: row[key] for key in keys} for row in records[1:]]
    compare(numeric(a), numeric(b))
    state_a, state_b = (checkpoint.load(root / "generations" / "00000005.pt", KIND) for root in (first, second))
    compare(state_a, state_b)
    if state_a["optimizerSteps"] != 8 or [e["index"] for e in state_a["replay"]] != [3, 4, 5]:
        raise AssertionError("Short comparison must exercise learning and whole-episode eviction.")
    after = a[-1]["prospective"]["all"]
    if after["tactileMSE"][1] == after["tactileMSE"][2]:
        raise AssertionError("The fifth episode must test prospective adaptive predictions after an update.")
    summary = {"committedDecisions": state_a["decisions"], "episodes": 5, "optimizerSteps": state_a["optimizerSteps"],
               "interruptedBeforePublishing": 4, "replayEpisodeIndices": [3, 4, 5],
               "motorTactileRetinalAndForecastHashesIdentical": True, "replayManifestIdentical": True,
               "optimizerBayesianAndModelTensorsBitwiseEqual": True, "laterProspective": after,
               "elapsedSeconds": perf_counter() - started}
    write_json(args.output / "resume-verification.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
