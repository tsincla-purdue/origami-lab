"""Read verified, stopped Stage 3.4 copies. No policy imports this module."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .export_autobiography import stopped
from .pursuit import RULES
from .report33 import read_episode
from .thought import CONFIG as THOUGHT
from .thought import digest
from .thought_ledger import sustained


def read(root):
    rows, episodes, gaps = [], [], []
    with stopped(root.resolve(), with_db=True) as (state, db):
        binding = state["stage34"]["binding"]
        encoder = state["stage33"]["binding"]["encoder"]
        expected = binding["first"]
        for index, raw in db.execute(
            "SELECT idx, record FROM ledger WHERE idx>? ORDER BY idx", (binding["generation"],)
        ):
            record = json.loads(raw)
            stage = record["stage33"]
            if (
                record["stage34"]["binding"] != binding
                or stage["first"] != expected
                or stage["stop"] != record["decisions"]
                or digest(stage["binding"]) != binding["thought"]
            ):
                raise ValueError("Inconsistent Stage 3.4 ledger")
            expected = stage["stop"]
            batch, ref = read_episode(root, index, stage)
            if "gap" in ref:
                gaps.append(dict(first=stage["first"], stop=expected, **ref))
            episodes.append(record)
            rows.extend(batch)
        if expected != state["decisions"] or binding["fingerprint"] != digest(
            [RULES, binding["calibration"]]
        ):
            raise ValueError("Stage 3.4 rules or decision range changed")
    return dict(binding=binding, encoder=encoder, rows=rows, episodes=episodes, gaps=gaps)


def performance(samples):
    if not samples:
        return dict(n=0)
    errors = np.array([s["error"] for s in samples])
    baseline = np.array([s["persistence"] for s in samples])
    return dict(
        n=len(samples),
        meanError=float(errors.mean()),
        meanPersistence=float(baseline.mean()),
        wins=int((errors < baseline).sum()),
        ties=int((errors == baseline).sum()),
        maximum=float(errors.max()),
        clipped=int((errors >= 1).sum()),
    )


def calibrate(run):
    if run["binding"]["mode"] != "observe" or run["gaps"]:
        raise ValueError("Calibration requires an uninterrupted observation archive")
    thresholds, delta, diagnostics = {}, {}, {}
    deviations = defaultdict(list)
    sequences = defaultdict(list)
    for horizon in ("touch", "direct", "return"):
        k = "touch" if horizon == "touch" else "vision"
        samples = []
        for r in run["rows"]:
            sample = r["pursuit"].get("samples", {}).get(horizon)
            if sample:
                samples.append(sample)
                sequences[k, r["sheet"]].append((sample["at"], horizon, sample["error"]))
                if "actual" in sample:
                    deviations[k].append(abs(sample["predicted"] - sample["actual"]))
        diagnostics[horizon] = info = performance(samples)
        if samples:
            threshold = thresholds[horizon] = float(
                np.quantile([s["error"] for s in samples], RULES["quantile"])
            )
            info.update(
                atThreshold=sum(s["error"] == threshold for s in samples),
                large=sum(s["error"] > threshold for s in samples),
                moving=performance([s for s in samples if s["persistence"] >= RULES["floor"]]),
                still=performance([s for s in samples if s["persistence"] < RULES["floor"]]),
                clippedTarget=sum(max(s["predicted"], s["actual"]) >= 1 for s in samples if "actual" in s),
            )
    for k, required in (("touch", ["touch"]), ("vision", ["direct", "return"])):
        values = deviations[k]
        if values and all(h in thresholds for h in required):
            delta[k] = max(RULES["floor"], float(np.median(values)))
        sequence = Counter()
        for (key, _), entries in sequences.items():
            if key != k:
                continue
            large = [v > thresholds[h] for _, h, v in sorted(entries)]
            for i in range(1, len(large)):
                sequence["windows"] += 1
                sequence["wouldRelease"] += int(sum(large[max(0, i - 2) : i + 1]) >= 2)
        diagnostics[k + "Resolution"] = dict(
            n=len(values),
            maximum=max(values, default=None),
            unsupported=k not in delta,
            sequence=sequence,
            review=any(
                diagnostics[h].get("meanError", 0) >= diagnostics[h].get("meanPersistence", 0)
                for h in required
            ),
        )
    cal = dict(
        delta=delta,
        thresholds=thresholds,
        rules=digest(RULES),
        encoder=run["encoder"],
        source=digest([e["stage33"]["archive"]["digest"] for e in run["episodes"]]),
    )
    return dict(calibration=cal, digest=digest(cal), diagnostics=diagnostics, summary=summary(run))


def historical16(run, legacy):
    """Refine completed Stage 3.3 registrations without counting post-foreground switches."""
    result = dict(
        registered=legacy["registered"],
        sustained=legacy["registered/sustained"],
        strict=legacy["registered/strict"],
        strictPriorEight=None,
    )
    if run["gaps"]:
        return result
    promotions = {
        end["root"]: end["decision"]
        for row in run["rows"]
        for end in row.get("resolution", [])
        if end["strict"]
    }
    changes = defaultdict(list)
    for row in run["rows"]:
        recent = row.get("recentCue") or {}
        if not (
            row["physical"].get("changed")
            and row.get("compatible") is False
            and recent.get("matched") is False
            and recent.get("expected") == recent.get("checked") == 8
            and not recent.get("missing")
            and not recent.get("matches")
        ):
            continue
        for follow in row.get("follow", []):
            root = follow["root"]
            if (
                root in promotions
                and follow["same"]
                and not follow["direct"]
                and 1 <= row["decision"] - promotions[root] <= THOUGHT["follow"]
            ):
                changes[root].append(dict(decision=row["decision"], action=row["physical"]["actual"]))
    result["strictPriorEight"] = sum(sustained(v) for v in changes.values())
    return result


def summary(run):
    totals, legacy, mix, events, outcomes = Counter(), Counter(), Counter(), Counter(), Counter()
    measurements = []
    distinct = set()
    cues = Counter(applications=0, matched=0, negative=0, unknown=0)
    for e in run["episodes"]:
        totals.update(e["stage34"]["counts"])
        legacy.update(e["stage33"]["counts"])
        mix.update(e["behavior"]["actions"])
        events.update(e["behavior"]["events"])
        measurements.append(
            dict(
                sheet=e["stage33"]["sheet"],
                episode=e["episode"],
                archive=e["stage33"]["archive"].get("bytes"),
                checkpoint=e["stage33"]["policyBytes"],
                seconds=e["captureSeconds"],
                cpuMs=e["stage281"]["workerCpuMsPerDecision"],
                failed=e["behavior"]["failedDecisions"],
                tracing=sum(e["behavior"]["traceBoutLengths"]),
                optimizerSteps=len((e["training"] or {}).get("steps", [])),
                boundaries=e["stage34"]["boundaries"],
            )
        )
    changes, opportunities = defaultdict(list), defaultdict(list)
    for r in run["rows"]:
        p = r["pursuit"]
        distinct.add(digest(r["physical"]["actual"]))
        if p.get("phase") == "active" or p.get("start"):
            outcomes["afterLoss"] += int(not p["foreground"])
            outcomes["yielded"] += int("yield" in p)
        if p.get("applied"):
            cues["applications"] += 1
            match = (p.get("recentCue") or {}).get("matched")
            cues[{True: "matched", False: "negative", None: "unknown"}[match]] += 1
            if p.get("start"):
                outcomes["agreementAtStart"] += int(not p["switch"])
            opportunities[p["at"]].append(r["decision"])
            if p["switch"]:
                changes[p["at"]].append(dict(decision=r["decision"], action=r["physical"]["actual"]))
            for key in ("flat", "setback"):
                outcomes[key] += int(p[key])
        if p.get("check"):
            c = p["check"]
            outcomes["check/" + c["horizon"]] += 1
            outcomes["large"] += int(c["large"])
            outcomes["confirmations"] += int(not c["large"])
        if r["physical"]["reason"] == "recall":
            outcomes["recall"] += 1
    outcomes["distinctActions"] = len(distinct)
    outcomes["spacedOpportunities"] = sum(v[-1] - v[0] > 1 for v in opportunities.values())
    outcomes["sustained"] = sum(sustained(v) for v in changes.values())
    return dict(
        counts=totals,
        continuity=outcomes,
        applicationCues=cues,
        historical16=historical16(run, legacy),
        legacy=legacy,
        actions=mix,
        events=events,
        episodes=measurements,
        gaps=run["gaps"],
        mode=run["binding"]["mode"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("calibrate", "report", "viewer", "compare"))
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and any(args.out.resolve().is_relative_to(r.resolve()) for r in args.roots):
        parser.error("Export outside the lifetime or comparison roots")
    if args.operation == "compare":
        from .compare34 import compare

        result = compare(args.roots)
    else:
        if len(args.roots) != 1:
            parser.error("Supply one stopped copy")
        run = read(args.roots[0])
        if args.operation == "viewer":
            from .viewer34 import export

            if not args.out:
                parser.error("Supply a new --out HTML path")
            export(run, args.out)
            return
        result = calibrate(run) if args.operation == "calibrate" else summary(run)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as stream:
            print(text, file=stream)
    else:
        print(text)


if __name__ == "__main__":
    main()
