"""Replay controlled tactile encounters with real and perturbed spatial memories."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import torch

from . import checkpoint
from .bayes import Features, Posterior
from .bayes_init import KIND as BAYES_KIND, fingerprint
from .evaluate import fit_probe
from .observation import ACTION_DIM, CONTACTS, action_tensor, encode_grounded, fields
from .spatial_memory import INTENSITY, MASK, MEAN, PROXIMITY, READ_DIM, SNAPPED, SpatialMemory, xy
from .spatial_model import KIND, restore
from .spatial_sensory import LABELS, TARGETS, extract_targets, sensory_statistics
from .train_spatial import STAGE
CONDITIONS = ("genuine", "queryEmpty", "queryMisregistered", "historyEmpty", "historyMisregistered")


def load_bayesian_predictor(path, model_path):
    if path is None:
        return None
    saved = checkpoint.load(path, BAYES_KIND)
    if saved["provenance"]["base"] != fingerprint(model_path):
        raise ValueError("The frozen Bayesian predictor belongs to a different JEPA checkpoint.")
    features, posterior = Features(saved["features"]), Posterior(saved["posterior"])
    return lambda state, inputs: posterior.predict(features(state, inputs))


def bayes_key(condition):
    return "bayes" + condition[0].upper() + condition[1:]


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

    def candidate_inputs(self, actions, state=None):
        state = self.state if state is None else state
        queries = self.memory.query(actions)
        inputs = torch.cat((torch.stack([action_tensor(action) for action in actions]), torch.from_numpy(queries)), dim=-1)
        return state[0].expand(len(actions), -1), inputs, queries

    def forecast(self, actions, state=None):
        hidden, inputs, queries = self.candidate_inputs(actions, state)
        return self.model.predict(hidden, inputs), queries


def forecast(model, initial, history, moves, variations=True, bayesian=None):
    worlds = {"genuine": Replay(model, initial)}
    if variations:
        worlds.update({key: Replay(model, initial, key) for key in ("empty", "misregistered")})
    for row in history:
        for world in worlds.values():
            world.observe(row)
    real = worlds["genuine"]
    contexts = {"genuine": (real, real.state)}
    if variations:
        for name, cap in (("empty", "Empty"), ("misregistered", "Misregistered")):
            world = worlds[name]
            contexts["query" + cap] = (world, real.state)
            contexts["history" + cap] = (world, world.state)
    prediction = {}
    for condition, (world, state) in contexts.items():
        hidden, inputs, readouts = world.candidate_inputs(moves, state)
        if condition == "genuine":
            genuine_queries = readouts
        prediction[condition] = model.predict(hidden, inputs)
        if bayesian is not None:
            prediction[bayes_key(condition)] = bayesian(hidden, inputs)
    return real, prediction, genuine_queries


def case(model, initial, history, outcomes, variations=True, bayesian=None):
    real, prediction, queries = forecast(model, initial, history, [row["action"] for row in outcomes], variations,
                                         bayesian)
    actual_inputs = [encode_grounded(row["next"], real.memory.position, row["action"]) for row in outcomes]
    encoded = model.encode([row.tactile.tokens for row in actual_inputs], [row.spatial for row in actual_inputs])[0]
    actual = torch.tensor([label(row) for row in outcomes], dtype=torch.float64)
    result = {
        "present": queries[:, READ_DIM:2 * READ_DIM],
        "latent": encoded, "target": actual, "estimate": prediction, "trace": real.trace_positions,
        "epoch": real.memory.epoch, "revisions": real.revisions,
    }
    if model.sensory_decoder is not None:
        values, masks = zip(*(extract_targets(outcome) for outcome in outcomes))
        result["grounding"] = {"actual": torch.stack(values).tolist(), "applicable": torch.stack(masks).tolist()}
    return result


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
    if true.dtype != predicted.dtype:
        true, predicted = true.double(), predicted.double()
    a, b = true[0] - true[1], predicted[0] - predicted[1]
    actual_norm, predicted_norm = a.norm().item(), b.norm().item()
    direct = (predicted - true).square().sum().item()
    swapped = (predicted - true.flip(0)).square().sum().item()
    return {
        "actualContrastNorm": actual_norm, "predictedContrastNorm": predicted_norm,
        "contrastNormRatio": predicted_norm / actual_norm if actual_norm > 0 else None,
        "directionalAgreement": (a @ b).item() / (actual_norm * predicted_norm) if actual_norm * predicted_norm > 1e-12 else None,
        "relativeContrastError": (a - b).norm().item() / actual_norm if actual_norm > 1e-9 else None,
        "correctAssignment": .5 if abs(direct - swapped) <= 1e-10 else float(direct < swapped),
    }


def mean_contrast(scores):
    return {key: (sum(values) / len(values) if values else None)
            for key in scores[0] for values in [[row[key] for row in scores if row[key] is not None]]}


def record(row, probes, calibration, decoder):
    estimates = row["estimate"]
    sensory = {key: decode(probes["actual"], value).tolist() for key, value in estimates.items()}
    sensory["actualLatentProbe"] = decode(probes["actual"], row["latent"]).tolist()
    for key, value in estimates.items():
        name = "bayesian" if key.startswith("bayes") else "prediction"
        sensory[key + "Calibrated"] = decode(probes[name], value).tolist()
    sensory["kernel"] = [kernel(read, calibration).tolist() for read in row["present"]]
    grounding = row.get("grounding")
    if grounding is not None:
        grounding["readouts"] = {"sharedActual": decoder.readout(row["latent"]).tolist(),
                                 **{key + "Shared": decoder.readout(value).tolist()
                                    for key, value in estimates.items()}}
        sensory.update({key: [values[:len(LABELS)] for values in predictions]
                        for key, predictions in grounding["readouts"].items()})
    return {
        "actual": row["target"].tolist(),
        "latent": row["latent"].tolist(),
        "predictedLatents": {key: value.tolist() for key, value in row["estimate"].items()},
        "sensory": sensory,
        "known": row["present"][:, MASK].astype(bool).tolist(),
        "coverageLog1p": row["present"][:, 1].tolist(),
        "epoch": row["epoch"], "revisions": row["revisions"],
        **({"grounding": grounding} if grounding is not None else {}),
    }


def score_records(items, coverage=False):
    actual = torch.tensor([label for item in items for label in item["actual"]], dtype=torch.float64)
    known = torch.tensor([flag for item in items for flag in item["known"]])
    measures = {}
    for name in items[0]["sensory"]:
        predicted = torch.tensor([value for item in items for value in item["sensory"][name]], dtype=torch.float64)
        measures[name] = sensory_metrics(actual, predicted)
        if coverage:
            for key, selection in (("knownOnly", known), ("unknownOnly", ~known)):
                if selection.any():
                    measures[name][key] = sensory_metrics(actual[selection], predicted[selection])
    return measures


def score_grounding(items):
    grounding = [item["grounding"] for item in items]
    target = torch.tensor([values for item in grounding for values in item["actual"]])
    mask = torch.tensor([values for item in grounding for values in item["applicable"]])
    return {
        key: sensory_statistics(target, torch.tensor([value for item in grounding for value in item["readouts"][key]]),
                                mask)
        for key in grounding[0]["readouts"]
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
            table[group][phase] = {"known": sum(item["known"][0] for item in items),
                                   "scores": score_records(items, coverage=True)}
    return table


@torch.no_grad()
def seal_forecasts(model_path, inputs_path, output, bayes_path=None):
    model = restore(checkpoint.load(model_path, KIND))
    bayesian = load_bayesian_predictor(bayes_path, model_path)
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    fields(inputs, ("version", "step", "initial", "requests"))
    if inputs["version"] != 1 or inputs["step"] != model.config.step:
        raise ValueError("Forecasts require the checkpoint's movement interval.")
    predictions = {}
    for identifier, request in inputs["requests"].items():
        fields(request, ("history", "actions"))
        _, latent, _ = forecast(model, inputs["initial"], request["history"], request["actions"], bayesian=bayesian)
        predictions[identifier] = {key: value.tolist() for key, value in latent.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump({"version": 1, "inputSha256": fingerprint(inputs_path), "modelSha256": fingerprint(model_path),
                   "bayesSha256": fingerprint(bayes_path) if bayes_path else None,
                   "predictions": predictions}, file, allow_nan=False)
    print(f"Saved {len(predictions)} forecasts from prefixes and candidate actions.")


@torch.no_grad()
def evaluate(model_path, cases_path, bayes_path=None, sealed_path=None, inputs_path=None):
    saved = checkpoint.load(model_path, KIND)
    model = restore(saved)
    bayesian = load_bayesian_predictor(bayes_path, model_path)
    bayes_sha = fingerprint(bayes_path) if bayes_path else None
    fixtures = json.loads(cases_path.read_text(encoding="utf-8"))
    if fixtures["version"] != 1 or fixtures["step"] != model.config.step:
        raise ValueError("Use replayed diagnostic cases at the training interval.")
    initial, calibration = fixtures["initial"], fixtures["calibration"]
    if calibration["seed"] == fixtures["test"]["seed"]:
        raise ValueError("Test contexts must be separate from probe calibration.")
    sealed_path = sealed_path or cases_path.with_name("forecasts.json")
    inputs_path = inputs_path or cases_path.with_name("forecast-input.json")
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    forecast_inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    requests = forecast_inputs["requests"]
    if (sealed["version"] != 1 or sealed["modelSha256"] != fingerprint(model_path)
            or sealed["inputSha256"] != fingerprint(inputs_path) or sealed.get("bayesSha256") != bayes_sha):
        raise ValueError("The installed checkpoint or pre-execution input changed after forecasting.")
    if (forecast_inputs["initial"] != initial or forecast_inputs["step"] != fixtures["step"]
            or requests.keys() != sealed["predictions"].keys()):
        raise ValueError("The diagnostic starting state, sampling, or requests differ from the forecast ledger.")

    def checked(trial, outcomes):
        identifier = trial["forecastId"]
        if requests[identifier] != {"history": trial["history"], "actions": [row["action"] for row in outcomes]}:
            raise ValueError("The held-out motor execution differs from its forecast request.")
        row = case(model, initial, trial["history"], outcomes, bayesian=bayesian)
        if row["estimate"].keys() != sealed["predictions"][identifier].keys():
            raise ValueError("The forecast ledger must include every predictor and intervention.")
        for key, values in sealed["predictions"][identifier].items():
            saved = torch.tensor(values, dtype=row["estimate"][key].dtype)
            torch.testing.assert_close(row["estimate"][key], saved, atol=1e-6, rtol=1e-5)
            row["estimate"][key] = saved
        return row

    samples = [(item["trial"]["history"], item["trial"]["results"]) for item in calibration["paired"]]
    samples.extend((item[phase]["history"], [item[phase]["result"]]) for item in calibration["stationary"]
                   for phase in ("early", "mapped"))
    training = [case(model, initial, history, outcome, variations=False, bayesian=bayesian)
                for history, outcome in samples]
    train_target = torch.cat([row["target"] for row in training])
    probes = {"actual": fit_probe(torch.cat([row["latent"] for row in training]), train_target)}
    for name, condition in (("prediction", "genuine"), ("bayesian", "bayesGenuine")):
        if condition in training[0]["estimate"]:
            probes[name] = fit_probe(torch.cat([row["estimate"][condition] for row in training]), train_target)
    average = train_target.mean(0)

    stationary, revision, paired = [], [], []
    for item in fixtures["test"]["stationary"]:
        result = {key: item[key] for key in ("id", "configuration", "category")}
        for phase in ("early", "mapped"):
            trial = item[phase]
            row = checked(trial, [trial["result"]])
            distance = min((math.dist(xy(trial["result"]["action"]["at"]), point) for point in row["trace"]), default=None)
            result[phase] = {**record(row, probes, average, model.sensory_decoder),
                             "distanceToObservedTrace": distance, "host": trial["host"]}
        stationary.append(result)

    for item in fixtures["test"]["revision"]:
        result = {"id": item["id"]}
        for phase in ("before", "after"):
            trial = item[phase]
            row = checked(trial, [trial["result"]])
            result[phase] = {**record(row, probes, average, model.sensory_decoder), "host": trial["host"]}
        revision.append(result)

    groups = defaultdict(list)
    for item in fixtures["test"]["paired"]:
        trial = item["trial"]
        row = checked(trial, trial["results"])
        report = record(row, probes, average, model.sensory_decoder)
        sensory = {name: contrast(row["target"], torch.tensor(values, dtype=torch.float64))
                   for name, values in report["sensory"].items()}
        latent = {name: contrast(row["latent"], value) for name, value in row["estimate"].items()}
        detailed = {**report, "id": item["id"], "family": item["family"], "host": trial["host"],
                    "latentContrasts": latent, "sensoryContrasts": sensory}
        groups[item["family"]].append(detailed)
        paired.append(detailed)
    pairs = {family: {
        "pairs": len(rows),
        "sensoryErrors": score_records(rows),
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
                     for row in revision) / len(revision) for key in revision[0]["before"]["sensory"]
        },
        "sensoryErrors": {phase: score_records([row[phase] for row in revision]) for phase in ("before", "after")},
    }
    grounding_scores = {}
    if model.sensory_decoder is not None:
        grounding_scores = {
            "targetOrder": TARGETS,
            "stationary": {phase: score_grounding([row[phase] for row in stationary]) for phase in ("early", "mapped")},
            "paired": {family: score_grounding(rows) for family, rows in groups.items()},
            "revision": {phase: score_grounding([row[phase] for row in revision]) for phase in ("before", "after")},
        }
    return {
        "provenance": {"modelSha256": fingerprint(model_path), "diagnosticSha256": fingerprint(cases_path),
                       "forecastSha256": fingerprint(sealed_path), "bayesSha256": bayes_sha,
                       "forecastInputSha256": sealed["inputSha256"],
                       "calibrationSeed": calibration["seed"], "testSeed": fixtures["test"]["seed"],
                       "step": model.config.step},
        "probes": {"calibrationEncounters": len(train_target), "coefficients": {
            name: weights.tolist() for name, weights in probes.items()},
            "fit": "Independent linear ridge probes fit on calibration actual, genuine JEPA, and genuine Bayesian "
                   "latents. Each fit is frozen across all test encounters and memory interventions."},
        "stationaryScores": scores, "revisionScores": revision_stats, "pairedScores": pairs,
        "stationary": stationary, "revision": revision, "paired": paired,
        "labelOrder": LABELS,
        **({"groundingScores": grounding_scores} if grounding_scores else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=STAGE / "spatial-model.pt")
    parser.add_argument("--cases", type=Path, default=STAGE / "diagnostic" / "cases.json")
    parser.add_argument("--output", type=Path, default=STAGE / "diagnostic" / "evaluation.json")
    parser.add_argument("--bayes", type=Path)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--forecast-input", type=Path)
    parser.add_argument("--forecast-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.forecast_input:
        if args.forecast_output:
            seal_forecasts(args.model, args.forecast_input, args.forecast_output, args.bayes)
            return
        if not args.sealed:
            parser.error("Specify --forecast-output to seal forecasts or --sealed to evaluate them.")
    report = evaluate(args.model, args.cases, args.bayes, args.sealed, args.forecast_input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Evaluated {len(report['stationary'])} stationary queries and {len(report['paired'])} paired contexts. Saved {args.output}.")


if __name__ == "__main__":
    main()
