"""Seal and score Stage 1.5 controlled diagnostics using replayed retinal prefixes."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, visuotactile
from .bayes_init import fingerprint
from .evaluate import fit_probe
from .evaluate_spatial import (Replay, contrast, decode, kernel, label, load_bayesian_predictor, mean_contrast,
                               sensory_metrics)
from .observation import ACTION_DIM, action_tensor, encode_grounded
from .retinal_data import RECORD, Retina, tensors, validate
from .spatial_memory import MASK, READ_DIM, SpatialMemory, xy
from .spatial_model import KIND as SPATIAL_KIND, restore as restore_spatial
from .spatial_sensory import LABELS, extract_targets, sensory_statistics
from .train_visuotactile import write_json

CONDITIONS = ("genuine", "visionWithheld", "touchMemoryWithheld", "visionMisregistered", "repeatedExposure")
REFERENCE = ("referenceJEPA", "referenceBayes")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_retina(root, metadata, length):
    path = root / metadata["file"]
    if metadata["count"] != length or fingerprint(path) != metadata["sha256"]:
        raise ValueError("Retinal diagnostic prefix fingerprint or observation count disagrees.")
    raw = np.fromfile(path, dtype=RECORD)
    if len(raw) != length or path.stat().st_size != raw.nbytes:
        raise ValueError("Retinal diagnostic observations are misaligned.")
    validate(raw)
    return raw


def infer(model, initial, history, moves, frames, condition):
    withheld = condition == "visionWithheld"
    touch_withheld = condition == "touchMemoryWithheld"
    if withheld:
        frames = Retina(frames.pixels, frames.offsets, torch.zeros_like(frames.available))
    elif condition == "repeatedExposure":
        frames = frames.repeated()
    memory = SpatialMemory(model.config)
    initial = encode_grounded(initial, initial["motor"])
    experience, action, state = initial, torch.zeros(ACTION_DIM), None
    for i in range(len(history) + 1):
        if i:
            row = history[i - 1]
            experience = encode_grounded(row["next"], memory.position, row["action"])
            memory.observe(row["action"], row["next"])
            action = action_tensor(row["action"])
        local = torch.from_numpy(memory.local())
        if touch_withheld:
            local = torch.zeros_like(local)
        state, _, field = model.advance(experience, action, local, state, retina=frames[i])
    touch = torch.from_numpy(memory.query(moves))
    if touch_withheld:
        touch = torch.zeros_like(touch)
    motors = torch.stack([action_tensor(move) for move in moves])
    inputs = model.candidate_inputs(motors, touch, frames[-1], field, experience.tactile.motor,
                                    misregister=condition == "visionMisregistered")
    return state[0].expand(len(moves), -1), inputs


class Evaluation:
    def __init__(self, paths, inputs):
        self.paths = paths
        self.fingerprints = {name: fingerprint(path) for name, path in paths.items()}
        multimodal = checkpoint.load(paths["model"], visuotactile.KIND)
        reference = checkpoint.load(paths["reference"], SPATIAL_KIND)
        if reference["provenance"]["sha256"] != multimodal["provenance"]["sha256"]:
            raise ValueError("Use a tactile reference trained on the same developmental corpus.")
        self.model = visuotactile.restore(multimodal)
        self.reference = restore_spatial(reference)
        if self.reference.sensory_decoder is None:
            raise ValueError("Use the grounded Stage 1 reference checkpoint.")
        self.bayes = load_bayesian_predictor(paths["bayes"], paths["model"])
        self.reference_bayes = load_bayesian_predictor(paths["referenceBayes"], paths["reference"])
        if inputs["version"] != 1 or inputs["step"] != self.model.config.step:
            raise ValueError("Forecast fixtures must use the checkpoints' movement interval.")
        if inputs["step"] != self.reference.config.step:
            raise ValueError("Reference checkpoint uses a different movement interval.")
        self.initial = inputs["initial"]

    def forecast(self, history, actions, raw, interventions=True):
        reference = Replay(self.reference, self.initial)
        for row in history:
            reference.observe(row)
        state, inputs, query = reference.candidate_inputs(actions)
        prediction = {"referenceJEPA": self.reference.predict(state, inputs),
                      "referenceBayes": self.reference_bayes(state, inputs)}
        visual_predictions = {}
        retina = tensors(raw)
        for condition in CONDITIONS if interventions else CONDITIONS[:1]:
            state, features = infer(self.model, self.initial, history, actions, retina, condition)
            prediction[f"{condition}JEPA"], visual_predictions[condition] = self.model.predict_both(state, features)
            prediction[f"{condition}Bayes"] = self.bayes(state, features)
        return reference, query, prediction, visual_predictions

    def outcome(self, history, outcomes, raw, result=None):
        if result is None:
            result = self.forecast(history, [row["action"] for row in outcomes], raw, interventions=False)
        reference, queries, predict, vision = result
        actual = [encode_grounded(row["next"], reference.memory.position, row["action"]) for row in outcomes]
        latent = self.model.encode([row.tactile.tokens for row in actual], [row.spatial for row in actual])[0]
        reference_latent = self.reference.encode([row.tactile.tokens for row in actual], [row.spatial for row in actual])[0]
        senses, mask = (torch.stack(values) for values in zip(*(extract_targets(outcome) for outcome in outcomes)))
        return {"target": torch.tensor([label(row) for row in outcomes], dtype=torch.float64), "latent": latent,
                "referenceLatent": reference_latent, "senses": senses, "mask": mask, "predict": predict,
                "visualPredict": vision, "query": queries[:, READ_DIM:2 * READ_DIM], "world": reference,
                "visionAvailable": bool(raw[-1]["available"])}

    def seal(self, inputs, input_path, output):
        predictions = {}
        for key, request in inputs["requests"].items():
            history, actions = request["history"], request["actions"]
            raw = read_retina(input_path.parent, request["retinal"], len(history) + 1)
            _, _, tactile, vision = self.forecast(history, actions, raw)
            predictions[key] = {"tactile": {name: latent.tolist() for name, latent in tactile.items()},
                                "visual": {name: latent.tolist() for name, latent in vision.items()}}
        with output.open("x", encoding="utf-8") as file:
            json.dump({"version": 1, "inputSha256": fingerprint(input_path), "checkpoints": self.fingerprints,
                       "predictions": predictions}, file, allow_nan=False)
        print(f"Sealed {len(predictions)} visuotactile and reference prefixes.", flush=True)

    def checked(self, root, trial, outcomes, request, sealed):
        history, actions = trial["history"], [row["action"] for row in outcomes]
        if request["history"] != history or request["actions"] != actions:
            raise ValueError("Held-out actions and tactile history must match their sealed prefix.")
        n = len(history) + 1
        raw = read_retina(root, request["retinal"], n)
        records = trial["retinal"] if isinstance(trial["retinal"], list) else [trial["retinal"]]
        runs = [read_retina(root, metadata, n + 1) for metadata in records]
        if (len(outcomes) != len(runs) or any(row[:-1].tobytes() != raw.tobytes() for row in runs)
                or any(not np.array_equal(row[-1]["offsets"], runs[0][-1]["offsets"]) for row in runs)):
            raise ValueError("Held-out retinal prefixes or paired outcome offsets disagree.")
        result = self.forecast(history, actions, raw)
        for key, values in zip(("tactile", "visual"), result[2:], strict=True):
            if values.keys() != sealed[key].keys():
                raise ValueError("The forecast ledger must include every predictor and intervention.")
            for name, values_in_ledger in sealed[key].items():
                tensor = torch.tensor(values_in_ledger, dtype=values[name].dtype)
                torch.testing.assert_close(values[name], tensor, atol=1e-6, rtol=1e-5)
                values[name] = tensor
        row = self.outcome(history, outcomes, raw, result)
        target = tensors(np.stack([run[-1] for run in runs]))
        source = tensors(raw[-1:])
        compatible = target.available & source.available
        outcome_visual, _ = self.model.vision(target)
        current, _ = self.model.vision(source)
        row["visualOutcome"] = {
            "available": compatible.tolist(),
            "jepaMSE": (row["visualPredict"]["genuine"] - outcome_visual).square().mean(-1).tolist(),
            "persistenceMSE": (current - outcome_visual).square().mean(-1).tolist(),
        }
        return row

    def probes(self, samples):
        target = torch.cat([row["target"] for row in samples])
        fit = {key: fit_probe(torch.cat([row["predict"][key] for row in samples]), target)
               for key in (*REFERENCE, "genuineJEPA", "genuineBayes")}
        return fit, target.mean(0), len(target)

    def detail(self, row, probes, average):
        estimates = {}
        for name, values in row["predict"].items():
            model = self.reference if name in REFERENCE else self.model
            predictor = name if name in REFERENCE else ("genuineBayes" if name.endswith("Bayes") else "genuineJEPA")
            shared = model.sensory_decoder.readout(values)
            estimates[name] = {"calibrated": decode(probes[predictor], values).tolist(),
                               "shared": shared.tolist(), "latent": values.tolist()}
        estimates["kernel"] = {"calibrated": [kernel(readout, average).tolist() for readout in row["query"]]}
        return {"estimates": estimates, "actual": row["target"].tolist(), "known": row["query"][:, MASK].astype(bool).tolist(),
                "visionAvailable": row["visionAvailable"], "senses": row["senses"].tolist(), "mask": row["mask"].tolist(),
                "memoryRevisions": row["world"].revisions, "visualOutcome": row["visualOutcome"]}


def score(rows, selection=None, detailed=False):
    if not rows:
        return {"examples": 0}
    target = torch.tensor([value for row in rows for value in row["actual"]], dtype=torch.float64)
    if selection is None:
        selection = torch.ones(len(target), dtype=torch.bool)
    if not selection.any():
        return {"examples": 0}
    measures = {"examples": int(selection.sum())}
    senses = torch.tensor([value for row in rows for value in row["senses"]])[selection]
    mask = torch.tensor([value for row in rows for value in row["mask"]])[selection]
    for name in rows[0]["estimates"]:
        matched = torch.tensor([value for row in rows for value in row["estimates"][name]["calibrated"]],
                               dtype=torch.float64)[selection]
        measures[name] = {"calibratedMSE": (matched - target[selection]).square().mean().item()}
        if "shared" in rows[0]["estimates"][name]:
            decoder = torch.tensor([value for row in rows for value in row["estimates"][name]["shared"]])[selection]
            measures[name]["sharedMSE"] = (decoder[:, :len(LABELS)] - target[selection]).square().mean().item()
            if detailed:
                measures[name]["grounding"] = sensory_statistics(senses, decoder, mask)
        if detailed:
            measures[name]["calibrated"] = sensory_metrics(target[selection], matched)
    return measures


def encounter_distance(history, outcome):
    target = xy(outcome["action"]["at"])
    positions = [xy(sample["sense"]["motor"]) for row in history for sample in row["next"]["readings"]
                 if sample["handMode"] != "idle"]
    return min((math.dist(target, location) for location in positions), default=None)


def stationary_scores(rows, radius):
    result = {}
    for phase in ("early", "mapped"):
        items = [row[phase] for row in rows]
        known = torch.tensor([row["known"][0] for row in items])
        available = torch.tensor([row["visionAvailable"] for row in items])
        never_sensed = torch.tensor([row["distanceToAnyPriorActiveReading"] is None
                                    or row["distanceToAnyPriorActiveReading"] > radius for row in items])
        result[phase] = {"all": score(items, detailed=True), "known": score(items, known),
                         "visionWithNoLocalTouch": score(items, available & ~known),
                         "visionAtUntouchedLocation": score(items, available & ~known & never_sensed)}
    return result


def pair_scores(rows):
    result = {}
    for family, items in rows.items():
        results = {"pairs": len(items), "sensory": score(items), "contrasts": {}}
        for name in items[0]["estimates"]:
            measures = defaultdict(list)
            for row in items:
                estimate = row["estimates"][name]
                target = torch.tensor(row["actual"], dtype=torch.float64)
                for kind, values in estimate.items():
                    actual = (torch.tensor(row["referenceLatent" if name in REFERENCE else "actualLatent"])
                              if kind == "latent" else target)
                    latent = torch.tensor(values, dtype=actual.dtype)
                    measures[kind].append(contrast(actual, latent[:, :len(LABELS)] if kind == "shared" else latent))
            results["contrasts"][name] = {kind: mean_contrast(values) for kind, values in measures.items()}
        result[family] = results
    return result


def transformation_scores(rows):
    result = {}
    for name in sorted({row["operation"] for row in rows}):
        items = [row for row in rows if row["operation"] == name]
        actual = [row["after"]["actual"][0][0] - row["before"]["actual"][0][0] for row in items]
        contact = {}
        for key in items[0]["after"]["estimates"]:
            contact[key] = {}
            for encoding in ("calibrated", "shared"):
                if encoding in items[0]["after"]["estimates"][key]:
                    delta = [row["after"]["estimates"][key][encoding][0][0] -
                             row["before"]["estimates"][key][encoding][0][0] for row in items]
                    contact[key][encoding] = {"meanContactChange": sum(delta) / len(delta),
                                              "maeOfContactChange": sum(abs(a - b) for a, b in zip(actual, delta)) / len(delta)}
        operation = "release" if name in ("stage1Fold", "fold") else name
        revisions = [row["after"]["memoryRevisions"] for row in items]
        last = [changes[-1] if changes else {} for changes in revisions]
        result[name] = {"count": len(items), "actualContactChanges": actual,
                        "oldMapsCleared": sum(bool(change.get("action") == operation and change.get("clearedCells")
                                                   and not change.get("currentCells")) for change in last),
                        "contactChanges": contact, "after": score([row["after"] for row in items])}
    return result


def evaluate(evaluator, inputs, input_path, cases_path, sealed_path):
    sealed, fixtures = read_json(sealed_path), read_json(cases_path)
    root = input_path.parent
    if (sealed["version"] != 1 or sealed["inputSha256"] != fingerprint(input_path)
            or sealed["checkpoints"] != evaluator.fingerprints or sealed["predictions"].keys() != inputs["requests"].keys()
            or fixtures["initial"] != inputs["initial"] or fixtures["step"] != inputs["step"]
            or fixtures["test"]["seed"] == fixtures["calibration"]["seed"]):
        raise ValueError("The diagnostic inputs, checkpoints, or sealed forecasts disagree.")
    calibration = [(row["trial"], row["trial"]["results"]) for row in fixtures["calibration"]["paired"]]
    calibration.extend((row[phase], [row[phase]["result"]]) for row in fixtures["calibration"]["stationary"]
                       for phase in ("early", "mapped"))
    samples = []
    for trial, outcomes in calibration:
        meta = trial["retinal"]
        if isinstance(meta, list):
            meta = meta[0]
        raw = read_retina(root, meta, len(trial["history"]) + 2)[:-1]
        samples.append(evaluator.outcome(trial["history"], outcomes, raw))
    probes, average, calibration_count = evaluator.probes(samples)

    def checked(trial, outcomes):
        key = trial["forecastId"]
        row = evaluator.checked(root, trial, outcomes, inputs["requests"][key], sealed["predictions"][key])
        return row, evaluator.detail(row, probes, average)

    def single(trial):
        _, detail = checked(trial, [trial["result"]])
        detail["distanceToAnyPriorActiveReading"] = encounter_distance(trial["history"], trial["result"])
        return detail

    test = fixtures["test"]
    stationary = [{**{k: item[k] for k in ("id", "configuration", "category")},
                   **{phase: single(item[phase]) for phase in ("early", "mapped")}} for item in test["stationary"]]
    pairs = defaultdict(list)
    for item in test["paired"]:
        row, result = checked(item["trial"], item["trial"]["results"])
        pairs[item["family"]].append({**result, "id": item["id"], "actualLatent": row["latent"].tolist(),
                                     "referenceLatent": row["referenceLatent"].tolist()})
    revision = [{"id": item["id"], "operation": "stage1Fold", "before": single(item["before"]),
                 "after": single(item["after"])} for item in test["revision"]]
    transformed = [{"id": item["id"], "operation": item["operation"], "before": single(item["before"]),
                    "after": single(item["after"])} for item in fixtures["transformations"]]
    transfer = [single(item["trial"]) for item in fixtures["transfer"]]
    return {"provenance": {"checkpoints": evaluator.fingerprints, "forecastInput": sealed["inputSha256"],
                           "forecasts": fingerprint(sealed_path), "cases": fingerprint(cases_path),
                           "calibrationEncounters": calibration_count, "calibrationSeed": fixtures["calibration"]["seed"],
                           "stationaryAndPairedSeed": test["seed"], "independentTransferSeed": 4319},
            "stationary": stationary_scores(stationary, 2 * evaluator.model.config.bandwidth),
            "paired": pair_scores(pairs), "transformations": transformation_scores(revision + transformed),
            "transfer": score(transfer, detailed=True),
            "transferUntouched": score(transfer, torch.tensor([not row["known"][0] and row["visionAvailable"] and
                (row["distanceToAnyPriorActiveReading"] is None or
                 row["distanceToAnyPriorActiveReading"] > 2 * evaluator.model.config.bandwidth) for row in transfer])),
            "trials": {"stationary": stationary, "paired": pairs, "transfer": transfer,
                       "transformations": revision + transformed}}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bayes", "reference", "reference-bayes", "forecast-input"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("seal", "cases", "forecasts", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    inputs = read_json(args.forecast_input)
    evaluator = Evaluation({"model": args.model, "bayes": args.bayes,
                            "reference": args.reference, "referenceBayes": args.reference_bayes}, inputs)
    if args.seal:
        evaluator.seal(inputs, args.forecast_input, args.seal)
    else:
        if not (args.cases and args.forecasts and args.output):
            parser.error("Supply the cases, sealed forecasts and evaluation output.")
        report = evaluate(evaluator, inputs, args.forecast_input, args.cases, args.forecasts)
        write_json(args.output, report)
        print(f"Saved controlled visuotactile diagnostics to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
