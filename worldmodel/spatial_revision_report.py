"""Summarize the paired Stage 1 diagnostic audits and developmental test scores."""

import argparse
import json
from pathlib import Path

from .spatial_report import read
from .train_spatial import REVISION, STAGE

READOUTS = ("actualLatentProbe", "genuine", "genuineCalibrated", "queryEmptyCalibrated",
            "queryMisregisteredCalibrated", "bayesGenuine", "bayesGenuineCalibrated",
            "kernel", "sharedActual", "genuineShared", "queryEmptyShared", "bayesGenuineShared")
EVENT_TARGETS = ("snapped", "snapAcquired", "snapLost", "gripAcquired", "gripFailed", "resistance")


def stationary_summary(report):
    groups = {}
    for name in ("all", "visited", "nearUnvisited", "farUnvisited", "boundaryLandmark"):
        groups[name] = {}
        for phase, row in report["stationaryScores"][name].items():
            scores = {key: value for key, value in row["scores"].items() if key in READOUTS}
            groups[name][phase] = {
                "known": row["known"], "examples": scores["kernel"]["examples"],
                "mse": {key: value["mse"] for key, value in scores.items()},
                "contactMse": {key: value["targets"]["contact"]["mse"] for key, value in scores.items()},
            }
    return groups


def diagnostic_summary(report):
    return {
        "provenance": report["provenance"],
        "stationary": stationary_summary(report),
        "foldRevision": {
            key: report["revisionScores"][key] for key in
            ("cases", "validMapsCleared", "meanActualContactChange", "meanPredictedContactChange")
        },
        "counterfactual": {
            family: {"pairs": row["pairs"],
                     "latent": {key: row["latentContrasts"][key] for key in ("genuine", "bayesGenuine")},
                     "sensoryAssignment": {key: value["correctAssignment"]
                                           for key, value in row["sensoryContrasts"].items() if key in READOUTS}}
            for family, row in report["pairedScores"].items()
        },
    }


def manipulation_summary(report):
    return {
        predictor: {
            method: {name: {key: scores[name][key] for key in ("mse", "precision", "recall")}
                     for name in EVENT_TARGETS}
            for method, scores in predictor_scores.items() if method in ("matchedProbe", "sharedDecoder")
        }
        for predictor, predictor_scores in report["scores"].items()
    }


def summarize(stage, revision):
    original, revised = read(revision / "baseline-audit.json"), read(revision / "revised-evaluation.json")
    original_test, revised_test = read(revision / "baseline-corpus.json"), read(revision / "revised-corpus.json")
    original_train, revised_train = read(stage / "training.json"), read(revision / "training.json")
    fingerprints = revised_train["fingerprints"]
    for field in ("diagnosticSha256", "forecastInputSha256"):
        if original["provenance"][field] != revised["provenance"][field]:
            raise ValueError("The two audits must share recorded diagnostic encounters and prefixes.")
    for diagnostic, corpus in ((original, original_test), (revised, revised_test)):
        if any(diagnostic["provenance"][key] != corpus[key] for key in ("modelSha256", "bayesSha256")):
            raise ValueError("The diagnostic and corpus reports must use the same predictors.")
    if (fingerprints["dataset"] != original_test["datasetSha256"]
            or fingerprints["dataset"] != revised_test["datasetSha256"]
            or fingerprints["model"] != revised_test["modelSha256"]
            or fingerprints["bayes"] != revised_test["bayesSha256"]):
        raise ValueError("Checkpoint or corpus fingerprints differ from the revised training run.")
    return {
        "artifacts": {
            key: str(revision / filename) for key, filename in {
                "baselineAudit": "baseline-audit.json", "baselineCorpus": "baseline-corpus.json",
                "revisedDiagnostic": "revised-evaluation.json", "revisedCorpus": "revised-corpus.json",
                "training": "training.json", "modelWithEnsemble": "spatial-model.pt", "bayes": "spatial-bayes.pt",
            }.items()
        },
        "fingerprints": fingerprints,
        "training": {
            "epochs": revised_train["options"]["epochs"], "seed": revised_train["options"]["seed"],
            "trainDecisions": revised_train["history"][-1]["train"]["transitions"],
            "reusedPrefixCache": revised_train["prefixCache"]["reused"],
            "finalValidationRank": {
                "original": original_train["history"][-1]["validation"]["effectiveRank"],
                "revised": revised_train["history"][-1]["validation"]["effectiveRank"],
            },
        },
        "diagnostic": {"original": diagnostic_summary(original), "revised": diagnostic_summary(revised)},
        "heldoutManipulation": {
            "examples": original_test["testTransitions"],
            "positiveExamples": {name: original_test["scores"]["actual"]["matchedProbe"][name]["positives"]
                                 for name in EVENT_TARGETS},
            "original": manipulation_summary(original_test), "revised": manipulation_summary(revised_test),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--revision", type=Path, default=REVISION)
    args = parser.parse_args()
    report = summarize(args.stage, args.revision)
    path = args.revision / "summary.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Saved {path}.")


if __name__ == "__main__":
    main()
