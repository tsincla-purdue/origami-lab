"""Compare two Clydie research exports from a common authorized anchor."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .lifetime_extension import OPERATIONAL


def read(root):
    return json.loads((root / "analysis/longitudinal.json").read_bytes())


def boundary(root, generation):
    database = (root / "lifetime/lifetime.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database, uri=True)) as db:
        row = db.execute("SELECT state_hash FROM ledger WHERE idx=?", (generation,)).fetchone()
        return row[0] if row else None


def windows(report, anchor):
    updates = 0
    result = {}
    for row in report["windows"]:
        start, end = row["range"]
        if start <= anchor:
            continue
        updates += row["costs"].get("optimizerSteps", 0)
        if (end - start + 1 == report["windowSize"] == row["pairedDecisions"]
                and not row["omittedBoundaryEpisodes"]):
            result[(start, end)] = (row, updates)
    return result


def compare(solitary, social):
    a, d = read(solitary), read(social)
    lineage = d["lineage"]
    if not lineage:
        raise ValueError("The social export has no fork manifest.")
    anchor = lineage["anchor"]
    identity = anchor["checkpointSha256"]
    if (a["inputFingerprints"] != d["inputFingerprints"] or a["windowSize"] != d["windowSize"]
            or any(boundary(root, anchor["generation"]) != identity for root in (solitary, social))):
        raise ValueError("The exports must share the exact anchor, input fingerprints and window size.")
    scientific = lambda report: {k: v for k, v in report["configurationView"].items() if k not in OPERATIONAL}
    if scientific(a) != scientific(d):
        raise ValueError("The exports use different scientific configurations.")
    if anchor["decisions"] % a["windowSize"]:
        raise ValueError("Choose a window size that starts exactly at the fork boundary.")
    left, right = (windows(r, anchor["decisions"]) for r in (a, d))
    compared = []
    for span in sorted(left.keys() & right.keys()):
        x, m = left[span]
        y, n = right[span]
        if m != n:
            continue
        compared.append({"range": span, "completedOptimizerUpdatesSinceFork": m,
            "solitary": {k: x[k] for k in ("prediction", "behaviorRates", "material", "costs", "sourceStrata")},
            "social": {k: y[k] for k in ("prediction", "behaviorRates", "material", "costs", "sourceStrata")}})
    diagnostics = {"solitary": a["diagnostics"], "social": d["diagnostics"]}
    return {"kind": "clydie-social-single-ancestor", "anchor": anchor, "lineage": lineage["lineageId"],
            "windows": compared, "diagnostics": diagnostics, "exclusiveTrials": d["exclusiveTrials"],
            "unmatchedSolitaryWindows": len(left) - len(compared), "unmatchedSocialWindows": len(right) - len(compared),
            "interpretation": "Windows match autonomous decisions and optimizer updates. Total physical exposure can differ. Shared play and recall form one intervention. This report describes a single ancestor and preserves null results."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solitary", "social", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(compare(args.solitary, args.social), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
