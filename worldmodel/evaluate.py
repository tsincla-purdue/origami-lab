"""Evaluate held-out predictions, fixed sensory probes and recorded exploration."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

from . import checkpoint
from .curiosity import concatenate, disagreement, ensemble_predictions, representations
from .dataset import collate, load
from .model import Predictor, WorldModel
from .observation import ACTION_DIM, ACTIONS, PROBE_LABELS
from .train import DATASET, MODEL, ROOT, latent_diagnostics


def prediction_metrics(predicted, target):
    error = (predicted - target).square()
    return {"mse": error.mean().item(), "examples": len(target)}


def sensory_labels(episodes):
    return torch.stack([item.targets for ep in episodes for item in ep.observations[1:]])


def fit_probe(latent, labels):
    # Fit one linear ridge probe on validation observations, then freeze it for every test prediction.
    design = torch.nn.functional.pad(latent.double(), (0, 1), value=1)
    regularizer = torch.eye(design.shape[1], dtype=design.dtype) * .001
    regularizer[-1, -1] = 0
    return torch.linalg.solve(design.T @ design + regularizer, design.T @ labels.double())


def probe_metrics(probe, latent, target):
    design = torch.nn.functional.pad(latent.double(), (0, 1), value=1)
    error = (design @ probe - target).square().mean(0)
    return {"mse": error.mean().item(), "perFeatureMse": dict(zip(PROBE_LABELS, error.tolist()))}


def history_ablation(model, episodes):
    predictions = []
    for episode in episodes:
        batch = collate([(episode.observations, episode.actions, torch.zeros(ACTION_DIM), 0)])
        states, _ = model.context(batch, history=False)
        predictions.append(model.predict(states[0], episode.actions))
    return torch.cat(predictions)


def action_pairs(episodes, actions, seed):
    """Find disjoint, different-destination pairs in the same motor context."""
    buckets = defaultdict(list)
    contexts = torch.stack([o.motor for ep in episodes for o in ep.observations[:-1]])
    for i, (kind, motor) in enumerate(zip(actions.argmax(-1), contexts)):
        if kind < 3:  # Parameterless commands cannot be shuffled within their type.
            key = (kind.item(), motor[2:].argmax().item(), *(motor[:2] * 3).floor().tolist())
            buckets[key].append(i)
    original, shuffled = [], []
    generator = torch.Generator().manual_seed(seed)
    for members in buckets.values():
        candidates = [members[i] for i in torch.randperm(len(members), generator=generator).tolist()]
        while len(candidates) > 1:
            first = candidates.pop()
            valid = [i for i in candidates if not torch.equal(actions[i], actions[first])]
            if valid:
                second = min(valid, key=lambda i: (contexts[first, :2] - contexts[i, :2]).square().sum().item())
                candidates.remove(second)
                original.extend((first, second))
                shuffled.extend((second, first))
    return torch.tensor(original, dtype=torch.long), torch.tensor(shuffled, dtype=torch.long)


@torch.no_grad()
def predictive_report(trained, splits, continual, seed):
    validation, test = splits["validation"], splits["test"]
    model = checkpoint.restore_model(trained)
    _, _, calibration = concatenate(representations(model, validation))
    state, actions, target = concatenate(representations(model, test))
    calibration_labels, labels = sensory_labels(validation), sensory_labels(test)
    probe = fit_probe(calibration, calibration_labels)

    def measure(predicted):
        return {**prediction_metrics(predicted, target), "fixedSensoryProbe": probe_metrics(probe, predicted, labels)}

    prediction = model.predict(state, actions)
    report = {
        "probeFit": "linear ridge on validation target embeddings, fixed for test predictions",
        "trained": measure(prediction),
        "latentMean": measure(calibration.mean(0).expand_as(target)),
        "sensoryMeanMse": (calibration_labels.mean(0) - labels).square().mean().item(),
        "targetProbeCeiling": probe_metrics(probe, target, labels),
        "historyAblated": measure(history_ablation(model, test)),
        "testLatents": latent_diagnostics(target),
    }
    torch.manual_seed(trained["run"]["seed"])
    untrained = WorldModel(model.config).eval()
    untrained_state, _, untrained_target = concatenate(representations(untrained, test))
    _, _, untrained_calibration = concatenate(representations(untrained, validation))
    random_probe = fit_probe(untrained_calibration, calibration_labels)
    random_prediction = untrained.predict(untrained_state, actions)
    report["untrained"] = {
        **prediction_metrics(random_prediction, untrained_target),
        "fixedSensoryProbe": probe_metrics(random_probe, random_prediction, labels),
        "targetProbeCeiling": probe_metrics(random_probe, untrained_target, labels),
    }

    original, shuffled = action_pairs(test, actions, seed)
    report["actionShuffled"] = {"matchedExamples": len(original), "eligibleExamples": int((actions.argmax(-1) < 3).sum())}
    if len(original):
        incorrect = model.predict(state[original], actions[shuffled])
        report["actionShuffled"].update(
            matched=prediction_metrics(prediction[original], target[original]),
            shuffled=prediction_metrics(incorrect, target[original]),
            matchedProbe=probe_metrics(probe, prediction[original], labels[original]),
            shuffledProbe=probe_metrics(probe, incorrect, labels[original]),
            meanDestinationDisplacement=((actions[original, -2:] - actions[shuffled, -2:]) * 1.5).norm(dim=-1).mean().item(),
        )

    heads = torch.nn.ModuleList(Predictor(model.config) for _ in range(trained["run"]["heads"]))
    for name, weights in (("ensembleFrozen", trained["ensemble"]), ("ensembleContinual", continual)):
        if weights is None:
            continue
        heads.load_state_dict(weights)
        predictions = ensemble_predictions(heads, state, actions)
        report[name] = {**measure(predictions.mean(0)), "meanDisagreement": disagreement(predictions).mean().item()}
    return report


def repeated_interactions(rows):
    def location(point):
        return None if point is None else tuple(round(point[axis] * 4) for axis in ("x", "y"))

    groups = defaultdict(list)
    updates = []
    for row in rows:
        if not row.get("complete"):
            continue
        action = row["selectedAction"] if "selectedAction" in row else row["candidates"][row["selectedIndex"]]["action"]
        key = (action["action"], row["handModeBefore"], row["contactBefore"],
               location(row["motorBefore"]), location(action.get("at")))
        groups[key].append(row)
        if "scoreAfterUpdate" in row:
            updates.append(row)
    pairs = [(visits[0], visits[-1]) for visits in groups.values() if len(visits) >= 2]

    def comparison(first, last):
        return {
            "examples": len(first),
            "meanFirstDisagreement": sum(first) / len(first) if first else None,
            "meanLastDisagreement": sum(last) / len(last) if last else None,
            "meanChange": sum(b - a for a, b in zip(first, last)) / len(first) if first else None,
        }

    result = comparison([a["selectedScore"] for a, _ in pairs], [b["selectedScore"] for _, b in pairs])
    result["onlineUpdatesOnSelectedContext"] = comparison(
        [row["scoreBeforeUpdate"] for row in updates], [row["scoreAfterUpdate"] for row in updates])
    if pairs:
        result["meanPredictionLossChange"] = sum(b["predictionLoss"] - a["predictionLoss"] for a, b in pairs) / len(pairs)
    return result


def behavior(directory):
    episode = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
    metrics = {
        "directory": str(directory), "controller": episode["controller"], "ending": episode["ending"],
        **episode["worldmodelBehavior"],
    }
    log = directory / "worldmodel.json"
    if log.is_file():
        rows = json.loads(log.read_text(encoding="utf-8"))["decisions"]
        metrics["repeatedInteractions"] = repeated_interactions(rows)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--continual", type=Path)
    parser.add_argument("--behavior-root", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    trained = checkpoint.load(args.model, "clydie-wm-trained")
    provenance, splits = load(args.dataset)
    if trained["provenance"]["sha256"] != provenance["sha256"]:
        raise ValueError("Evaluate on the recorded dataset and its held-out split.")
    continual = None
    if args.continual:
        saved = checkpoint.load(args.continual, "clydie-wm-continual")
        with args.model.open("rb") as model:
            if saved["base"] != hashlib.file_digest(model, "sha256").hexdigest():
                raise ValueError("Continual predictors were fit in a different latent coordinate system.")
        continual = saved["ensemble"]
    behavior_rows = [behavior(path.parent) for root in args.behavior_root for path in sorted(root.rglob("episode.json"))]
    report = {
        "seed": args.seed, "datasetSha256": provenance["sha256"], "testEpisodes": provenance["splits"]["test"],
        "prediction": predictive_report(trained, splits, continual, args.seed), "behavior": behavior_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    prediction = report["prediction"]
    print(f"Held-out JEPA MSE {prediction['trained']['mse']:.6f}; "
          f"history ablated {prediction['historyAblated']['mse']:.6f}. "
          f"Report includes {prediction['actionShuffled']['matchedExamples']} action-matched examples and "
          f"{len(behavior_rows)} behavioral episodes. Saved {args.output}.")


if __name__ == "__main__":
    main()
