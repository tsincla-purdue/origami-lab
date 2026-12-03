"""Compare representations on shared sensory targets from evaluator-only encounters."""

import json
import math
from pathlib import Path

import torch

from .bayes import Features
from .curiosity import ensemble_predictions
from .dataset import collate, load
from .evaluate import action_pairs, fit_probe
from .model import Predictor
from .observation import ACTION_DIM, CONTACTS, LANDMARKS

LABELS = (
    "contact", "proximity", "landmarkIntensity", "tracing", "dragging", "idle", "gripAcquired", "gripFailed",
    "snapped", "snapAcquired", "snapMaintained", "snapLost", "materialChange",
    "proximityChange", "proximityIncrease", "proximityDecrease", "movementTimesProximityChange",
    *(f"contact/{label}" for label in CONTACTS[1:]), *(f"landmark/{label}" for label in LANDMARKS[1:]),
)
BINARY = set(LABELS) - {"proximity", "landmarkIntensity", "proximityChange", "movementTimesProximityChange"}


def targets(rows, init):
    zero = [0.] * len(LABELS)
    zero[LABELS.index("idle")] = 1.
    previous, before = zero, init
    current, future = [], []
    for row in rows:
        current.append(previous)
        after = row["next"]
        frames = [item["sense"] for item in after["readings"]]
        final = frames[-1]
        kinds = {event["kind"] for frame in frames for event in frame["events"]}
        mode = after["handMode"]
        moving = row["action"]["action"] == "move"
        same = moving and bool(before["readings"]) and before["handMode"] == mode and mode != "idle"
        start = before["readings"][-1]["sense"] if before["readings"] else {"proximity": 0., "snapped": False}
        steps = [start["proximity"]] + [frame["proximity"] for frame in frames]
        change = steps[-1] - steps[0] if same else 0.
        length = math.hypot(*(after["motor"][axis] - before["motor"][axis] for axis in ("x", "y"))) if moving else 0.
        previous = [
            any(frame["contact"] is not None for frame in frames) or "contact" in kinds, final["proximity"],
            final.get("landmark", {}).get("intensity", 0.), mode == "tracing", mode == "dragging", mode == "idle",
            "grip-acquired" in kinds, "grip-failed" in kinds, final["snapped"], "snap-acquired" in kinds,
            start["snapped"] and final["snapped"] and "snap-lost" not in kinds, "snap-lost" in kinds,
            row["action"]["action"] in ("release", "unfold", "flip") and final["outcome"] == "accepted",
            change, same and any(b-a > 1e-7 for a, b in zip(steps, steps[1:])),
            same and any(a-b > 1e-7 for a, b in zip(steps, steps[1:])), length * change,
            *(any(frame["contact"] == label for frame in frames) for label in CONTACTS[1:]),
            *(any(frame.get("landmark", {}).get("kind") == label for frame in frames) for label in LANDMARKS[1:]),
        ]
        future.append(previous)
        before = after
    return torch.tensor(current, dtype=torch.float64), torch.tensor(future, dtype=torch.float64)


def measure(predicted, expected):
    scores = {}
    error = (predicted - expected).square()
    for i, label in enumerate(LABELS):
        record = {"mse": error[:, i].mean().item()}
        if label in BINARY:
            positive, chosen = expected[:, i] >= .5, predicted[:, i] >= .5
            true = int((positive & chosen).sum())
            record.update(positives=int(positive.sum()), prevalence=positive.double().mean().item(),
                          precision=true / int(chosen.sum()) if chosen.any() else None,
                          recall=true / int(positive.sum()) if positive.any() else None,
                          positiveMse=error[positive, i].mean().item() if positive.any() else None)
        scores[label] = record
    return {"examples": len(expected), "meanSharedTargetMse": error.mean().item(), "targets": scores}


def predict(probe, value):
    return torch.nn.functional.pad(value.double(), (0, 1), value=1) @ probe


class Diagnostic:
    def __init__(self, path):
        path = Path(path)
        provenance, split = load(path)
        if provenance["policy"] != "instrumented-sensory-encounters-v1":
            raise ValueError("Diagnostic evaluations require the separate instrumented corpus.")
        raw = {episode["id"]: episode for episode in json.loads(path.read_text(encoding="utf-8"))["episodes"]}
        self.calibration, self.test = split["train"], split["validation"] + split["test"]
        self.labels = {}
        for group, episodes in (("calibration", self.calibration), ("test", self.test)):
            observations = [targets(raw[ep.id]["transitions"], raw[ep.id]["initial"]) for ep in episodes]
            self.labels[group] = tuple(torch.cat(phase) for phase in zip(*observations))
        self.provenance = {"sha256": provenance["sha256"], "calibrationEpisodes": [ep.id for ep in self.calibration],
                           "testEpisodes": [ep.id for ep in self.test]}

    @staticmethod
    def states(model, episodes, history=True):
        rows = []
        for episode in episodes:
            batch = collate([(episode.observations, episode.actions, torch.zeros(ACTION_DIM), 0)])
            rows.append(model.context(batch, history=history)[0][0])
        return torch.cat(rows), torch.cat([ep.actions for ep in episodes])

    @torch.no_grad()
    def report(self, model, trained, seed, include_test):
        h_cal, a_cal = self.states(model, self.calibration)
        label_current, label_next = self.labels["calibration"]
        probe_state = fit_probe(h_cal, label_current)
        base_next = model.predict(h_cal, a_cal)
        probe_predict = fit_probe(base_next, label_next)
        if not include_test:
            return {"calibrationExamples": len(a_cal), "test": None}
        heads = torch.nn.ModuleList(
            Predictor(model.config) for _ in range(trained["run"]["heads"]))
        heads.load_state_dict(trained["ensemble"])
        probe_ensemble = fit_probe(ensemble_predictions(heads, h_cal, a_cal).mean(0), label_next)
        h_test, a_test = self.states(model, self.test)
        without_history, _ = self.states(model, self.test, history=False)
        current, future = self.labels["test"]
        next_pred = model.predict(h_test, a_test)
        matched, shuffled = action_pairs(self.test, a_test, seed)
        action_test = None
        if len(matched):
            incorrect = model.predict(h_test[matched], a_test[shuffled])
            action_test = {"matched": measure(predict(probe_predict, next_pred[matched]), future[matched]),
                           "shuffled": measure(predict(probe_predict, incorrect), future[matched])}
        return {
            "calibrationExamples": len(a_cal), "test": {
                "currentStateProbe": measure(predict(probe_state, h_test), current),
                "constantMeanBaseline": measure(label_next.mean(0).expand_as(future), future),
                "actionConditioned": measure(predict(probe_predict, next_pred), future),
                "noRecurrentHistory": measure(predict(probe_predict, model.predict(without_history, a_test)), future),
                "ensemble": measure(predict(probe_ensemble, ensemble_predictions(heads, h_test, a_test).mean(0)), future),
                "actionShuffle": action_test,
            },
        }

    @torch.no_grad()
    def online_probe(self, model, trained, initialized, baseline):
        """Fit once on initialization and score final learners in the same sensory coordinates."""
        state_cal, actions_cal = self.states(model, self.calibration)
        state_test, actions_test = self.states(model, self.test)
        _, calibration = self.labels["calibration"]
        _, test = self.labels["test"]
        if "posterior" in baseline:
            mapper = Features(initialized["features"])
            features_cal = mapper(state_cal, actions_cal)
            features_test = mapper(state_test, actions_test)
            initial_output = baseline["posterior"].predict(features_cal)

            def output(predictor):
                return predictor["posterior"].predict(features_test)
        else:
            heads = torch.nn.ModuleList(Predictor(model.config) for _ in range(trained["run"]["heads"]))
            heads.load_state_dict(baseline["ensemble"])
            initial_output = ensemble_predictions(heads, state_cal, actions_cal).mean(0)

            def output(predictor):
                heads.load_state_dict(predictor["ensemble"])
                return ensemble_predictions(heads, state_test, actions_test).mean(0)
        probe = fit_probe(initial_output, calibration)

        @torch.no_grad()
        def score(predictor):
            return measure(predict(probe, output(predictor)), test)

        return score
