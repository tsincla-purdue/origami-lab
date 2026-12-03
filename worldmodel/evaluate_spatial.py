"""Replay controlled tactile encounters with real and perturbed spatial memories."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import torch

from . import checkpoint
from .bayes_init import fingerprint
from .evaluate import fit_probe
from .observation import ACTION_DIM, CONTACTS, action_tensor, encode_grounded, fields
from .spatial_memory import INTENSITY, MASK, MEAN, PROXIMITY, READ_DIM, SNAPPED, SpatialMemory, xy
from .spatial_model import KIND, restore
from .train_spatial import STAGE

LABELS = ("contact", "proximity", "landmarkIntensity", *(f"contact/{c}" for c in CONTACTS[1:]),
          "snapped", "snapAcquired", "snapLost")
CONDITIONS = ("genuine", "queryEmpty", "queryMisregistered", "historyEmpty", "historyMisregistered")


def label(row):
    samples = row["next"]["readings"]
    final = samples[-1]["sense"]
    events = {event["kind"] for sample in samples for event in sample["sense"]["events"]}
    return [final["contact"] is not None, final["proximity"], final.get("landmark", {}).get("intensity", 0.),
            *(final["contact"] == kind for kind in CONTACTS[1:]), final["snapped"],
            "snap-acquired" in events, "snap-lost" in events]


class Replay:
    def __init__(self, model, initial, intervention="genuine"):
        self.model = model
        self.memory = SpatialMemory(model.config, intervention=intervention)
        self.state, _ = model.advance(encode_grounded(initial, initial["motor"]), torch.zeros(ACTION_DIM),
                                      torch.from_numpy(self.memory.local()))
        self.trace_positions = []
        self.revisions = []

    def observe(self, row):
        fields(row, ("decision", "action", "next"))
        action, observation = row["action"], row["next"]
        last_epoch, trace_cells = self.memory.epoch, self.memory.trace.size
        grounded = encode_grounded(observation, self.memory.position, action)
        self.memory.observe(action, observation)
        if self.memory.epoch != last_epoch:
            self.trace_positions.clear()
            self.revisions.append({"action": action["action"], "clearedCells": trace_cells,
                                   "currentCells": self.memory.trace.size, "epoch": self.memory.epoch})
        elif action["action"] in ("move", "beginTrace"):
            self.trace_positions.extend(xy(item["sense"]["motor"]) for item in observation["readings"]
                                        if item["handMode"] == "tracing")
        self.state, _ = self.model.advance(grounded, action_tensor(action), torch.from_numpy(self.memory.local()), self.state)

    def forecast(self, actions, state=None):
        state = self.state if state is None else state
        queries = self.memory.query(actions)
        inputs = torch.cat((torch.stack([action_tensor(action) for action in actions]), torch.from_numpy(queries)), dim=-1)
        return self.model.predict(state[0].expand(len(actions), -1), inputs), queries


def forecast(model, initial, history, moves, variations=True):
    worlds = {"genuine": Replay(model, initial)}
    if variations:
        worlds.update({key: Replay(model, initial, key) for key in ("empty", "misregistered")})
    for row in history:
        for world in worlds.values():
            world.observe(row)
    real = worlds["genuine"]
    predicted, queries = real.forecast(moves)
    prediction = {"genuine": predicted}
    if variations:
        for name, cap in (("empty", "Empty"), ("misregistered", "Misregistered")):
            world = worlds[name]
            prediction["query" + cap] = world.forecast(moves, real.state)[0]
            prediction["history" + cap] = world.forecast(moves)[0]
    return real, prediction, queries


def case(model, initial, history, outcomes, variations=True):
    real, prediction, queries = forecast(model, initial, history, [row["action"] for row in outcomes], variations)
    actual_inputs = [encode_grounded(row["next"], real.memory.position, row["action"]) for row in outcomes]
    encoded = model.encode([row.tactile.tokens for row in actual_inputs], [row.spatial for row in actual_inputs])[0]
    actual = torch.tensor([label(row) for row in outcomes], dtype=torch.float64)
    return {
        "present": queries[:, READ_DIM:2 * READ_DIM],
        "latent": encoded, "target": actual, "estimate": prediction, "trace": real.trace_positions,
        "epoch": real.memory.epoch, "revisions": real.revisions,
    }


def decode(probe, inputs):
    return torch.nn.functional.pad(inputs.double(), (0, 1), value=1) @ probe


def kernel(readout, calibration):
    if not readout[MASK]:
        return calibration.clone()
    mean = readout[MEAN:]
    response = [1 - mean[0], mean[PROXIMITY], mean[INTENSITY], *mean[1:len(CONTACTS)], mean[SNAPPED], 0., 0.]
    return torch.tensor(response, dtype=torch.float64)


def sensory_metrics(target, predicted):
    errors = (target - predicted).square()
    per_target = {}
    for n, name in enumerate(LABELS):
        stats = {"mse": errors[:, n].mean().item()}
        if name not in ("proximity", "landmarkIntensity"):
            positive, chosen = target[:, n] >= .5, predicted[:, n] >= .5
            hits = (positive & chosen).sum().item()
            stats.update(prevalence=positive.double().mean().item(),
                         precision=hits / chosen.sum().item() if chosen.any() else None,
                         recall=hits / positive.sum().item() if positive.any() else None,
                         positiveMse=errors[positive, n].mean().item() if positive.any() else None)
        per_target[name] = stats
    return {"examples": len(target), "mse": errors.mean().item(), "targets": per_target}


def contrast(true, predicted):
    a, b = true[0] - true[1], predicted[0] - predicted[1]
    actual_norm, predicted_norm = a.norm().item(), b.norm().item()
    direct = (predicted - true).square().sum().item()
    swapped = (predicted - true.flip(0)).square().sum().item()
    return {
        "actualContrastNorm": actual_norm, "predictedContrastNorm": predicted_norm,
        "directionalAgreement": (a @ b).item() / (actual_norm * predicted_norm) if actual_norm * predicted_norm > 1e-12 else None,
        "relativeContrastError": (a - b).norm().item() / actual_norm if actual_norm > 1e-9 else None,
        "correctAssignment": .5 if abs(direct - swapped) <= 1e-10 else float(direct < swapped),
    }


def mean_contrast(scores):
    return {key: (sum(values) / len(values) if values else None)
            for key in scores[0] for values in [[row[key] for row in scores if row[key] is not None]]}


def record(row, calibrated, calibration):
    return {
        "actual": row["target"].tolist(),
        "latent": row["latent"].tolist(),
        "predictedLatents": {key: value.tolist() for key, value in row["estimate"].items()},
        "sensory": {**{key: decode(calibrated, value).tolist() for key, value in row["estimate"].items()},
                    "actualLatentProbe": decode(calibrated, row["latent"]).tolist(),
                    "kernel": [kernel(read, calibration).tolist() for read in row["present"]]},
        "known": row["present"][:, MASK].astype(bool).tolist(),
        "coverageLog1p": row["present"][:, 1].tolist(),
        "epoch": row["epoch"], "revisions": row["revisions"],
    }


def spatial_table(stationary):
    groups = {"all": stationary}
    for row in stationary:
        for key in (row["category"], row["configuration"], f"{row['configuration']}/{row['category']}"):
            groups.setdefault(key, []).append(row)
    table = {}
    for group, rows in groups.items():
        table[group] = {}
        for phase in ("early", "mapped"):
            items = [row[phase] for row in rows]
            actual = torch.tensor([item["actual"][0] for item in items], dtype=torch.float64)
            known = torch.tensor([item["known"][0] for item in items])
            measures = {}
            for predictor in (*CONDITIONS, "actualLatentProbe", "kernel"):
                predicted = torch.tensor([item["sensory"][predictor][0] for item in items], dtype=torch.float64)
                measures[predictor] = sensory_metrics(actual, predicted)
                if known.any() and predictor in ("genuine", "kernel"):
                    measures[predictor]["knownOnly"] = sensory_metrics(actual[known], predicted[known])
            table[group][phase] = {"known": int(known.sum()), "scores": measures}
    return table


@torch.no_grad()
def seal_forecasts(model_path, inputs_path, output):
    model = restore(checkpoint.load(model_path, KIND))
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    fields(inputs, ("version", "step", "initial", "requests"))
    if inputs["version"] != 1 or inputs["step"] != model.config.step:
        raise ValueError("Forecasts require the checkpoint's movement interval.")
    predictions = {}
    for identifier, request in inputs["requests"].items():
        fields(request, ("history", "actions"))
        _, latent, _ = forecast(model, inputs["initial"], request["history"], request["actions"])
        predictions[identifier] = {key: value.tolist() for key, value in latent.items()}
    output.write_text(json.dumps({"version": 1, "inputSha256": fingerprint(inputs_path),
                                  "modelSha256": fingerprint(model_path), "predictions": predictions},
                                 allow_nan=False), encoding="utf-8")
    print(f"Saved {len(predictions)} outcome-blind forecasts before held-out execution.")


@torch.no_grad()
def evaluate(model_path, cases_path):
    saved = checkpoint.load(model_path, KIND)
    model = restore(saved)
    fixtures = json.loads(cases_path.read_text(encoding="utf-8"))
    if fixtures["version"] != 1 or fixtures["step"] != model.config.step:
        raise ValueError("Use replayed diagnostic cases at the training interval.")
    initial, calibration = fixtures["initial"], fixtures["calibration"]
    if calibration["seed"] == fixtures["test"]["seed"]:
        raise ValueError("Test contexts must be separate from probe calibration.")
    sealed_path = cases_path.with_name("forecasts.json")
    inputs_path = cases_path.with_name("forecast-input.json")
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    requests = json.loads(inputs_path.read_text(encoding="utf-8"))["requests"]
    if sealed["modelSha256"] != fingerprint(model_path) or sealed["inputSha256"] != fingerprint(inputs_path):
        raise ValueError("The installed checkpoint or pre-execution input changed after forecasting.")

    def checked(trial, outcomes):
        identifier = trial["forecastId"]
        if requests[identifier] != {"history": trial["history"], "actions": [row["action"] for row in outcomes]}:
            raise ValueError("The held-out motor execution differs from its forecast request.")
        row = case(model, initial, trial["history"], outcomes)
        for key, values in sealed["predictions"][identifier].items():
            saved = torch.tensor(values, dtype=row["estimate"][key].dtype)
            torch.testing.assert_close(row["estimate"][key], saved, atol=1e-6, rtol=1e-5)
            row["estimate"][key] = saved
        return row

    samples = [(item["trial"]["history"], item["trial"]["results"]) for item in calibration["paired"]]
    samples.extend((item[phase]["history"], [item[phase]["result"]]) for item in calibration["stationary"]
                   for phase in ("early", "mapped"))
    training = [case(model, initial, history, outcome, variations=False) for history, outcome in samples]
    train_target = torch.cat([row["target"] for row in training])
    probe = fit_probe(torch.cat([row["latent"] for row in training]), train_target)
    average = train_target.mean(0)

    stationary, revision, paired = [], [], []
    for item in fixtures["test"]["stationary"]:
        result = {key: item[key] for key in ("id", "configuration", "category")}
        for phase in ("early", "mapped"):
            trial = item[phase]
            row = checked(trial, [trial["result"]])
            distance = min((math.dist(xy(trial["result"]["action"]["at"]), point) for point in row["trace"]), default=None)
            result[phase] = {**record(row, probe, average), "distanceToObservedTrace": distance, "host": trial["host"]}
        stationary.append(result)

    for item in fixtures["test"]["revision"]:
        result = {"id": item["id"]}
        for phase in ("before", "after"):
            trial = item[phase]
            row = checked(trial, [trial["result"]])
            result[phase] = {**record(row, probe, average), "host": trial["host"]}
        revision.append(result)

    groups = defaultdict(list)
    for item in fixtures["test"]["paired"]:
        trial = item["trial"]
        row = checked(trial, trial["results"])
        report = record(row, probe, average)
        sensory = {name: contrast(row["target"], torch.tensor(values, dtype=torch.float64))
                   for name, values in report["sensory"].items()}
        latent = {name: contrast(row["latent"], value) for name, value in row["estimate"].items()}
        detailed = {**report, "id": item["id"], "family": item["family"], "host": trial["host"],
                    "latentContrasts": latent, "sensoryContrasts": sensory}
        groups[item["family"]].append(detailed)
        paired.append(detailed)
    pairs = {family: {
        "pairs": len(rows),
        **{kind: {model: mean_contrast([row[kind][model] for row in rows]) for model in rows[0][kind]}
           for kind in ("latentContrasts", "sensoryContrasts")},
    } for family, rows in groups.items()}
    scores = spatial_table(stationary)
    revision_stats = {
        "cases": len(revision),
        "validMapsCleared": sum(any(change["clearedCells"] and not change["currentCells"]
                                    for change in row["after"]["revisions"]) for row in revision),
        "meanActualContactChange": sum(row["after"]["actual"][0][0] - row["before"]["actual"][0][0]
                                      for row in revision) / len(revision),
        "meanPredictedContactChange": {
            key: sum(row["after"]["sensory"][key][0][0] - row["before"]["sensory"][key][0][0]
                     for row in revision) / len(revision) for key in CONDITIONS
        },
    }
    return {
        "provenance": {"modelSha256": fingerprint(model_path), "diagnosticSha256": fingerprint(cases_path),
                       "forecastSha256": fingerprint(sealed_path),
                       "calibrationSeed": calibration["seed"], "testSeed": fixtures["test"]["seed"],
                       "step": model.config.step},
        "stationaryScores": scores, "revisionScores": revision_stats, "pairedScores": pairs,
        "stationary": stationary, "revision": revision, "paired": paired,
        "labelOrder": LABELS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=STAGE / "spatial-model.pt")
    parser.add_argument("--cases", type=Path, default=STAGE / "diagnostic" / "cases.json")
    parser.add_argument("--output", type=Path, default=STAGE / "diagnostic" / "evaluation.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--forecast-input", type=Path)
    parser.add_argument("--forecast-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.forecast_input:
        if not args.forecast_output:
            parser.error("Specify an output path for pre-execution forecasts.")
        seal_forecasts(args.model, args.forecast_input, args.forecast_output)
        return
    report = evaluate(args.model, args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Evaluated {len(report['stationary'])} stationary queries and {len(report['paired'])} paired contexts. Saved {args.output}.")


if __name__ == "__main__":
    main()
