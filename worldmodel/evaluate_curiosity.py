"""Evaluate archived comparison checkpoints and host logs on fixed distributions."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import checkpoint
from .bayes import Features, Posterior, context_signature
from .bayes_init import KIND, fingerprint
from .curiosity import concatenate, disagreement, ensemble_predictions, representations
from .dataset import load
from .evaluate import fit_probe, probe_metrics, sensory_labels
from .model import Predictor


def mean(values):
    return sum(values) / len(values) if values else None


def sensory_classes(labels):
    # Match the presence of projected contacts, outcomes and events within a decision.
    return [tuple(row) for row in (labels[:, 3:] > 0).tolist()]


def relationship(error, uncertainty):
    delta_error, delta_uncertainty = error - error.mean(), uncertainty - uncertainty.mean()
    denominator = delta_error.norm() * delta_uncertainty.norm()
    bins = []
    for group in uncertainty.argsort().tensor_split(min(len(error), 5)):
        bins.append({
            "examples": len(group), "meanUncertainty": uncertainty[group].mean().item(),
            "observedLatentMse": error[group].mean().item(),
        })
    return {"pearson": (delta_error @ delta_uncertainty / denominator).item() if denominator > 0 else None,
            "rankedUncertaintyBins": bins}


class FixedEvaluation:
    def __init__(self, model, trained, splits, initialized, include_test):
        _, _, calibration = concatenate(representations(model, splits["validation"]))
        calibration_labels = sensory_labels(splits["validation"])
        self.probe = fit_probe(calibration, calibration_labels)
        self.mean_sensory = calibration_labels.mean(0)
        self.features = Features(initialized["features"])
        self.heads = nn.ModuleList(Predictor(model.config) for _ in range(trained["run"]["heads"]))
        self.training_frequency = Counter(sensory_classes(sensory_labels(splits["train"])))
        self.rare_cutoff = sum(self.training_frequency.values()) // 100
        self.data = {}
        for name in ("validation", "test") if include_test else ("validation",):
            states, actions, targets = concatenate(representations(model, splits[name]))
            labels = sensory_labels(splits[name])
            rare = torch.tensor([self.training_frequency[key] <= self.rare_cutoff for key in sensory_classes(labels)])
            self.data[name] = (states, actions, targets, labels, rare, self.features(states, actions))

    @torch.no_grad()
    def run(self, split, *, posterior=None, ensemble=None):
        states, actions, targets, labels, rare, features = self.data[split]
        leverage = None
        if posterior:
            prediction = posterior.predict(features)
            leverage = posterior.leverage(features)
            epistemic = posterior.noise * leverage
            uncertainty = posterior.noise + epistemic
        else:
            self.heads.load_state_dict(ensemble)
            heads = ensemble_predictions(self.heads, states, actions)
            prediction = heads.mean(0)
            epistemic = uncertainty = disagreement(heads).double() / targets.shape[-1]
        error = (prediction - targets).double().square().mean(-1)

        def stratum(mask):
            if not mask.any():
                return {"examples": 0, "latentMse": None, "fixedSensoryProbeMse": None,
                        "meanPredictiveLeverage": None}
            return {
                "examples": int(mask.sum()), "latentMse": error[mask].mean().item(),
                "fixedSensoryProbeMse": probe_metrics(self.probe, prediction[mask], labels[mask])["mse"],
                "meanPredictiveLeverage": leverage[mask].mean().item() if leverage is not None else None,
            }

        return {
            "examples": len(error), "latentMse": error.mean().item(),
            "fixedSensoryProbe": probe_metrics(self.probe, prediction, labels),
            "sensoryMeanMse": (labels - self.mean_sensory).square().mean().item(),
            "meanEpistemicVariance": epistemic.mean().item(),
            "meanPredictiveLeverage": leverage.mean().item() if leverage is not None else None,
            "referenceVariance": torch.sum(posterior.G * posterior.M).item() if posterior else None,
            "uncertaintyDefinition": "Gaussian predictive variance per coordinate" if posterior else "ensemble spread per coordinate",
            "uncertaintyVsLatentError": relationship(error, uncertainty),
            "common": stratum(~rare), "rare": stratum(rare),
        }


def destination_cell(action):
    at = action.get("at")
    return None if at is None else ",".join(str(math.floor(at[axis] * 4)) for axis in ("x", "y"))


def behavior(directory, config):
    episode = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
    log_path = directory / "worldmodel.json"
    logs = {}
    if log_path.is_file():
        logs = {row["decision"]: row for row in json.loads(log_path.read_text(encoding="utf-8"))["decisions"]}
    totals = episode["worldmodelBehavior"]
    seen, seen_failed = set(), set()
    repeated = 0
    visits = defaultdict(list)
    groups = defaultdict(lambda: {"decisions": 0, "contactDecisions": 0, "successfulGrips": 0,
                                  "repeatedUnsuccessfulActions": 0, "actions": Counter(),
                                  "candidateDestinations": Counter(), "selectedDestinations": Counter()})
    for row in episode["worldmodelDecisionMetrics"]:
        log = logs.get(row["decision"], {})
        channel = ("randomExploration" if log["randomExploration"] else "intrinsic") if log else "baseline"
        channel = log.get("proposalSource", channel)
        counts = groups[channel]
        counts["decisions"] += 1
        counts["contactDecisions"] += row["contact"]
        counts["successfulGrips"] += row["acquired"]
        counts["actions"][row["action"]["action"]] += 1
        before = row["before"]
        signature = context_signature(before["motor"], before["handMode"], before["sense"], row["action"],
                                      config["motorBin"], config["intensityBin"])
        seen.add(signature)
        if row["failed"]:
            if signature in seen_failed:
                repeated += 1
                counts["repeatedUnsuccessfulActions"] += 1
            seen_failed.add(signature)
        if (cell := destination_cell(row["action"])) is not None:
            counts["selectedDestinations"][cell] += 1
        if "candidateDestinationCells" in log:
            counts["candidateDestinations"].update(log["candidateDestinationCells"])
        elif "candidates" in log:
            counts["candidateDestinations"].update(cell for candidate in log["candidates"]
                                                   if (cell := destination_cell(candidate["action"])) is not None)
        if "informationGainAfterUpdate" in log:
            visits[signature].append(log)
    for counts in groups.values():
        counts["contactDecisionFraction"] = counts["contactDecisions"] / counts["decisions"]
    returns = [visit for group in visits.values() for visit in group[1:]]
    updates = [visit for group in visits.values() for visit in group]
    return {
        **totals, "distinctSensoryContexts": len({signature[:3] for signature in seen}),
        "distinctSensorimotorContexts": len(seen), "repeatedUnsuccessfulActions": repeated,
        "bySelection": dict(groups),
        "habituation": {
            "completedBayesianUpdates": len(updates), "repeatedContexts": sum(len(group) > 1 for group in visits.values()),
            "repeatedDecisions": len(returns),
            "meanInformationGainBeforeUpdate": mean([row["informationGainBeforeUpdate"] for row in updates]),
            "meanInformationGainAfterUpdate": mean([row["informationGainAfterUpdate"] for row in updates]),
            "meanFirstToLastInformationGainChange": mean([
                group[-1]["informationGainBeforeUpdate"] - group[0]["informationGainBeforeUpdate"]
                for group in visits.values() if len(group) > 1]),
            "meanRepeatedPreUpdateLatentMse": mean([row["predictionErrorBeforeUpdate"] for row in returns]),
            "meanRepeatedFeatureDistance": mean([row["featureDistanceFromPrevious"] for row in returns
                                                 if row["featureDistanceFromPrevious"] is not None]),
            "meanRepeatedStateDistance": mean([row["recurrentStateDistanceFromPrevious"] for row in returns
                                               if row["recurrentStateDistanceFromPrevious"] is not None]),
            "meanRepeatedFamiliarityCount": mean([row["selectedCandidate"]["familiarityCount"] for row in returns]),
            "meanRepeatedAdjustedScore": mean([row["selectedCandidate"]["adjustedCuriosityScore"] for row in returns]),
        },
    }


def measure_delta(after, before):
    return {key: next_value - baseline for key, next_value, baseline in (
        ("latentMse", after["latentMse"], before["latentMse"]),
        ("fixedSensoryProbeMse", after["fixedSensoryProbe"]["mse"], before["fixedSensoryProbe"]["mse"]),
    )}


def summarize(lifetimes):
    policies = defaultdict(list)
    for life in lifetimes:
        if life["episodes"]:
            policies[life["policy"]].append(life)
    result = {}
    for policy, lives in policies.items():
        episodes = [ep for life in lives for ep in life["episodes"]]
        rows = [ep["behavior"] for ep in episodes]
        decisions = sum(row["decisions"] for row in rows)
        timed = [ep for ep in episodes if ep.get("elapsedMs", 0) > 0]
        final = [life["finalTest"] for life in lives if life["finalTest"]]
        sums = ("contactDecisions", "gripAttempts", "successfulGrips", "foldAttempts", "unfoldAttempts",
                "snapAcquisitions", "marksMade", "repeatedUnsuccessfulActions")
        result[policy] = {
            "lifetimes": len(lives), "episodes": len(rows), "decisions": decisions,
            **{key: sum(row[key] for row in rows) for key in sums},
            "contactDecisionFraction": sum(row["contactDecisions"] for row in rows) / decisions,
            "hostDecisionsPerSecond": (1000 * sum(ep["completedDecisions"] for ep in timed) /
                                       sum(ep["elapsedMs"] for ep in timed)) if timed else None,
            "meanEpisodeWorkspaceCells": mean([row["workspaceCellsOf576"] for row in rows]),
            "meanEpisodeContactDiversity": mean([row["contactDiversity"] for row in rows]),
            "meanEpisodeDistinctContexts": mean([row["distinctSensorimotorContexts"] for row in rows]),
            "acceptedMaterialTransformations": dict(sum((Counter(row["acceptedMaterialTransformations"]) for row in rows), Counter())),
            "meanFinalTestLatentMse": mean([test["after"]["latentMse"] for test in final]),
            "meanFinalTestProbeMse": mean([test["after"]["fixedSensoryProbe"]["mse"] for test in final]),
            "meanFinalTestProbeMseChange": mean([test["change"]["fixedSensoryProbeMse"] for test in final]),
        }
    return result


def evaluate(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    config = manifest["config"]
    for key, expected in manifest["fingerprints"].items():
        if fingerprint(config[key]) != expected:
            raise ValueError(f"Changed comparison input: {key}.")
    trained = checkpoint.load(config["model"], "clydie-wm-trained")
    initialized = checkpoint.load(config["bayes"], KIND)
    provenance, splits = load(config["dataset"])
    if not (provenance["sha256"] == trained["provenance"]["sha256"] == initialized["provenance"]["dataset"]
            and initialized["provenance"]["base"] == manifest["fingerprints"]["model"]):
        raise ValueError("Comparison needs the original dataset, model and corresponding Bayesian initialization.")
    done = all(len(life["episodes"]) == config["episodes"] for life in manifest["lifetimes"])
    fixed = FixedEvaluation(checkpoint.restore_model(trained), trained, splits, initialized, done)
    priors = {"bayes": {"posterior": Posterior(initialized["posterior"])},
              "ensemble": {"ensemble": trained["ensemble"]}}
    before = {split: {k: fixed.run(split, **v) for k, v in priors.items()} for split in fixed.data}
    lifetimes = []
    for life in manifest["lifetimes"]:
        mode = ("none" if life["policy"] in ("random", "babbling") else
                "ensemble" if life["policy"].endswith("-disagreement") else "bayes")
        baseline = before["validation"].get(mode)
        rows, current = [], None
        for entry in life["episodes"]:
            current = priors.get(mode)
            if entry["checkpoint"]:
                path = root / entry["checkpoint"]
                if fingerprint(path) != entry["checkpointFingerprint"]:
                    raise ValueError(f"Changed episode checkpoint: {path}.")
                kind = {"bayes": "clydie-wm-bayes-play", "continual-disagreement": "clydie-wm-continual"}.get(
                    mode if mode == "bayes" else life["policy"], "clydie-wm-frozen-play")
                saved = checkpoint.load(path, kind)
                if saved["base"] != manifest["fingerprints"]["model"] or saved["executed"] != entry["cumulativeExperienceCount"]:
                    raise ValueError(f"Checkpoint does not match the manifest: {path}.")
                if mode == "bayes":
                    posterior = Posterior(saved["posterior"])
                    if (saved["initialized"] != manifest["fingerprints"]["bayes"]
                            or posterior.count != posterior.initial_count + saved["executed"]
                            or posterior.count != entry["posteriorObservationCount"]):
                        raise ValueError(f"Inconsistent Bayesian evidence in {path}.")
                    current = {"posterior": posterior}
                elif life["policy"] == "continual-disagreement":
                    current = {"ensemble": saved["ensemble"]}
            validation = fixed.run("validation", **current) if current else None
            rows.append({**entry, "behavior": behavior(root / entry["directory"], config),
                         "validation": validation, "validationChange": measure_delta(validation, baseline) if validation else None})
        final_test = None
        if done and current:
            test_before = before["test"][mode]
            test_after = fixed.run("test", **current)
            final_test = {"before": test_before, "after": test_after, "change": measure_delta(test_after, test_before)}
        lifetimes.append({"id": life["id"], "seed": life["seed"], "policy": life["policy"],
                          "validationBefore": baseline, "episodes": rows, "finalTest": final_test})
    return {
        "version": 1, "inputs": manifest["fingerprints"], "config": config, "finalTestIncluded": done,
        "validationEpisodes": provenance["splits"]["validation"],
        "testEpisodes": provenance["splits"]["test"] if done else [],
        "rareDefinition": "Projected contact, outcome and event presence signature seen on at most 1% of training decisions.",
        "rareTrainingCountCutoff": fixed.rare_cutoff,
        "lifetimes": lifetimes, "policySummary": summarize(lifetimes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = evaluate(args.manifest)
    output = args.output or args.manifest.with_name("evaluation.json")
    temporary = output.with_name(output.name + ".next")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    print(f"Saved {output} ({sum(len(life['episodes']) for life in report['lifetimes'])} episodes).")


if __name__ == "__main__":
    main()
