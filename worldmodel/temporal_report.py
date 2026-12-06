"""Assemble a compact Stage 2 result from the completed run."""

import argparse
from pathlib import Path
from statistics import median

from .bayes_init import fingerprint
from .temporal_cache import read_json, write_json


def summarize(root):
    paths = {
        "census": "census.json", "benchmark": "pilot/benchmark.json", "training": "model/training.json",
        "horizons": "evaluation/horizons.json", "gaps": "evaluation/gaps.json", "revision": "evaluation/revision.json",
        "oneStep": "evaluation/one-step.json", "counterfactual": "evaluation/counterfactual.json",
    }
    report = {key: read_json(root / path) for key, path in paths.items()}
    train = report["training"]
    test = report["horizons"]
    last = train["epochs"][-1]
    pairs = report["counterfactual"]["pairs"]
    horizons = {}
    for h, measures in test["horizons"].items():
        horizons[h] = {}
        for group in ("all", "unchanged", "changing", "materialTransformation"):
            scores = measures[group]
            horizons[h][group] = {
                "predictions": scores["temporal/sharedDecoderMSE"]["count"],
                "visualTargets": scores["temporal/visualEmbeddingMSE"]["count"],
                "meanErrors": {key: value["mean"] for key, value in scores.items() if not key.startswith("stage15/")
                    and key.endswith(("sharedDecoderMSE", "visualEmbeddingMSE", "visualFieldMSE", "handModeError"))},
            }
    gap_data = {}
    for name in ("natural", "artificialBlackout"):
        groups = report["gaps"][name]["groups"]
        gap_data[name] = {group: groups[group] for group in ("all", "changed", "unchanged") if group in groups}
    return {
        "version": 1, "stage": 2, "provenance": {**{key: value for key, value in train["provenance"].items()
            if key != "splits"}, "temporal": train["checkpoint"]},
        "census": {name: {key: value for key, value in data.items() if isinstance(value, int)}
                   for name, data in report["census"]["splits"].items()},
        "benchmark": {key: report["benchmark"]["pilot"][key] for key in (
            "actualDecisions", "examplesPerSecond", "batchingSeconds", "peakResidentBytes")} | {
            "cacheBytes": report["census"]["bytes"], "cacheSeconds": report["census"]["elapsedSeconds"],
            "cachePeakResidentBytes": report["census"]["peakResidentBytes"],
            "medianTrainingDecisionsPerSecond": median(r["train"]["examplesPerSecond"] for r in train["epochs"])},
        "training": {**train["options"], "variance": train["variance"],
                     "validationActualGrounding": train["validationActualGrounding"],
                     "finalTrainingTerms": last["train"]["terms"], "finalValidationTerms": last["validation"]["terms"],
                     "finalWeightedGradients": last["train"]["firstBatchWeightedGradients"]},
        "horizons": horizons, "gaps": gap_data,
        "revision": {name: {k: v for k, v in scores.items() if k.endswith("sharedDecoderMSE")}
                     for name, scores in report["revision"].items() if name not in ("provenance", "surpriseCriteria")},
        "revisionSurpriseCriteria": report["revision"]["surpriseCriteria"],
        "counterfactual": {
            "pairs": len(pairs),
            "pairsWithDifferentMaterialOutcomes": sum(row["acceptedTransformationPerAlternative"][0] !=
                row["acceptedTransformationPerAlternative"][1] for row in pairs),
            "contrastsByHorizon": {h: row["contrast"]
                                  for h, row in report["counterfactual"]["byFamilyAndHorizon"]["all"].items()},
        },
        "oneStep": {"untouchedNatural": test["horizons"]["1"]["untouchedWithVision"],
                    **{group: report["oneStep"]["groups"][group] for group in ("earlyUntouched", "mappedUntouched")}},
        "reports": {name: {"path": path, "sha256": fingerprint(root / path)} for name, path in paths.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.run / "summary.json", summarize(args.run))


if __name__ == "__main__":
    main()
