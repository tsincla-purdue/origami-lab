"""Assemble a compact Stage 1.5 result from the recorded experiments."""

import argparse
from pathlib import Path
from statistics import median

from .bayes_init import fingerprint
from .evaluate_visuotactile import read_json
from .train_visuotactile import write_json


def compact_scores(scores):
    return {name: {key: round(value, 8) for key, value in row.items() if key in ("calibratedMSE", "sharedMSE")}
            if isinstance(row, dict) else row for name, row in scores.items()}


def summarize(root, source_status, representation_name):
    artifacts = {
        "retinalManifest": root / "retina/manifest.json", "optical": root / "optical-audit.json",
        "benchmark": root / "pilot-training/benchmark.json", "training": root / "model/training.json",
        "diagnostics": root / "diagnostics/evaluation.json", "representation": root / representation_name,
    }
    m, optics, benchmark, train, diagnostic, representation = (read_json(path) for path in artifacts.values())
    counts = {key: sum(row["available"][key] for row in m["records"].values())
              for key in ("observations", "activeDrags", "unavailableActiveDrags")}
    comparison = diagnostic["stationary"]
    natural = representation["naturalStationaryWithoutLocalTouch"]
    paired = {}
    for family, row in diagnostic["paired"].items():
        paired[family] = {"pairs": row["pairs"], "correctAssignments": {
            name: {channel: result["correctAssignment"] * row["pairs"] for channel, result in contrasts.items()}
            for name, contrasts in row["contrasts"].items()
            if name in ("genuineJEPA", "genuineBayes", "referenceJEPA", "referenceBayes")}}
    transforms = {}
    for key, row in diagnostic["transformations"].items():
        actual = row["actualContactChanges"]
        transforms[key] = {"count": row["count"], "mapsCleared": row["oldMapsCleared"],
                           "meanObservedContactChange": sum(actual) / len(actual),
                           "meanAbsoluteErrorOfContactChange": {
                               name: {decoder: round(scores["maeOfContactChange"], 8) for decoder, scores in readout.items()}
                               for name, readout in row["contactChanges"].items()
                               if name in ("genuineJEPA", "genuineBayes", "referenceJEPA", "referenceBayes")}}
    replay_comparison = root / "retina-repeat/manifest.json"
    test = train["test"]
    return {
        "version": 1, "stage": "1.5", "sourceStatus": source_status,
        "fingerprints": {**train["fingerprints"], "reference": representation["fingerprints"]["reference"],
                         "referenceBayes": representation["fingerprints"]["referenceBayes"]},
        "corpus": {"episodes": len(m["records"]), "splits": {key: len(ids) for key, ids in m["splits"].items()},
                   "decisions": m["count"] - len(m["records"]), "retinalObservations": m["count"], "retinalBytes": m["bytes"],
                   "availableObservations": counts["observations"], "activeDragObservations": counts["activeDrags"],
                   "activeDragUnavailable": counts["unavailableActiveDrags"],
                   "repeatRetinalHashMatched": (read_json(replay_comparison)["retinalSha256"] == m["retinalSha256"]
                                                if replay_comparison.exists() else None)},
        "benchmark": {"replayObservationsPerSecond": benchmark["retinalReplay"]["observationsPerSecond"],
                      "pilotBytes": benchmark["retinalBytes"], "trainingDecisionsPerSecond": benchmark["training"]["decisionsPerSecond"],
                      "pilotBatchingSeconds": benchmark["training"]["batchingSeconds"],
                      "medianFullTrainingDecisionsPerSecond": median(row["train"]["decisionsPerSecond"] for row in train["history"])},
        "acuity": {"optical": optics["metrics"], "trained": representation["trainedAcuity"]},
        "training": {"seed": train["options"]["seed"], "epochs": len(train["history"]), "testDecisions": test["transitions"],
                     "testVisualDecisions": test["visualTransitions"],
                     "heldOutLosses": {key: test[key] for key in train["options"]["lossWeights"]},
                     "visualPredictionByScene": test["visualPredictionByScene"], "bayesianInitialization": train["bayes"]},
        "stationaryUntouched": {phase: compact_scores(row["visionAtUntouchedLocation"]) for phase, row in comparison.items()},
        "naturalUntouched": compact_scores({"examples": natural["untouched"]["examples"], **natural["untouched"]["scores"]}),
        "paired": paired, "materialTransformation": transforms,
        "independentTransferUntouched": compact_scores(diagnostic["transferUntouched"]),
        "artifacts": {name: {"path": path.relative_to(root).as_posix(), "sha256": fingerprint(path)}
                      for name, path in artifacts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-status", choices=("original", "regenerated"), default="original")
    parser.add_argument("--representation", default="representation.json")
    args = parser.parse_args()
    report = summarize(args.run, args.source_status, args.representation)
    write_json(args.output or args.run / "summary.json", report)


if __name__ == "__main__":
    main()
