"""Seal prospective alternatives, then score their replay-verified outcomes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .bayes_init import fingerprint
from .evaluate import fit_probe
from .evaluate_spatial import contrast, decode, label, mean_contrast
from .evaluate_visuotactile import encounter_distance, read_retina
from .observation import action_tensor, encode_grounded, MODES
from .retinal_data import tensors
from .spatial_memory import MASK, READ_DIM
from .spatial_sensory import extract_targets
from .temporal import Belief, Experience, restore
from .temporal_cache import read_json, write_json
from .evaluate_temporal import mode_metrics, tactile_metrics, visual_metrics


def serialize(output):
    result = output.belief
    return {"h": result.h[0].tolist(), "field": result.field[0].tolist(), "motor": result.motor[0].tolist(),
            "fieldObserved": bool(result.observed[0]), "tactile": output.tactile[0].tolist(),
            "visual": output.visual[0].tolist(), "modeLogits": output.mode_logits[0].tolist()}


def verify_host(root, record):
    if fingerprint(root / record["host"]) != record["hostSha256"]:
        raise ValueError("The canonical host motor history changed after capture.")


def seal(model, path, output, identity):
    inputs = read_json(path)
    if inputs["version"] != 1 or inputs["step"] != model.base.config.step:
        raise ValueError("Sealed forecasts require the foundation's motor interval.")
    requests = {}
    for name, row in inputs["requests"].items():
        verify_host(path.parent, row)
        raw = read_retina(path.parent, row["retinal"], len(row["history"]) + 1)
        world = Experience.observe(model, inputs["initial"], row["history"], tensors(raw))
        requests[name] = [[serialize(result) for result in world.imagine(actions)] for actions in row["plans"]]
    write_json(output, {"version": 1, "input": fingerprint(path), **identity, "predictions": requests})
    print(f"Sealed {len(requests)} complete counterfactual trajectory pairs before execution.", flush=True)


def vector(rows, name):
    return torch.tensor([row[name] for row in rows], dtype=torch.float32)


def evaluate_pairs(model, inputs_path, sealed_path, trials_path, identity, *, ledger_key="sealedSha256"):
    inputs, sealed, result = (read_json(path) for path in (inputs_path, sealed_path, trials_path))
    if (sealed["input"] != fingerprint(inputs_path) or result[ledger_key] != fingerprint(sealed_path)
            or any(sealed[key] != value for key, value in identity.items())
            or inputs["requests"].keys() != sealed["predictions"].keys()
            or result["trials"].keys() != sealed["predictions"].keys()):
        raise ValueError("The checkpoint, sealed forecast or outcome ledger disagrees.")
    root = inputs_path.parent
    pairs = []
    for name, trial in result["trials"].items():
        request = inputs["requests"][name]
        verify_host(root, request)
        history = request["history"]
        first = len(history)
        raw = read_retina(root, request["retinal"], first + 1)
        world = Experience.observe(model, inputs["initial"], history, tensors(raw))
        outputs, retinal, actual = [], [], []
        for branch, plan, forecasts in zip(trial, request["plans"], sealed["predictions"][name], strict=True):
            verify_host(root, branch)
            current = read_retina(root, branch["retinal"], first + len(plan) + 1)
            if (branch["rows"][:first] != history or [row["action"] for row in branch["rows"][first:]] != plan
                    or current[:first + 1].tobytes() != raw.tobytes()):
                raise ValueError("The actual counterfactual prefix or commanded plan differs.")
            replay = Experience.observe(model, inputs["initial"], history, tensors(raw))
            retina = tensors(current)
            realized = []
            for i, row in enumerate(branch["rows"][first:]):
                experience = encode_grounded(row["next"], replay.memory.position, row["action"])
                z = model.base.encode([experience.tactile.tokens], [experience.spatial])[0][0]
                senses, mask = extract_targets(row)
                sight = retina[first + i + 1]
                v, field = model.base.vision(sight)
                realized.append({"z": z, "v": v, "field": field, "available": bool(sight.available), "senses": senses,
                                 "mask": mask, "mode": MODES.index(row["next"]["handMode"]),
                                 "endingEvents": [event["kind"] for sample in row["next"]["readings"]
                                                  for event in sample["sense"]["events"]]})
                replay.assimilate(row["action"], row["next"], sight)
            regenerated = [serialize(row) for row in world.imagine(plan)]
            if regenerated != forecasts:
                raise ValueError("Forecasts no longer reproduce from the sealed initial prefix.")
            outputs.append(forecasts)
            retinal.append(current[first + 1:])
            actual.append(realized)
        if not np.array_equal(retinal[0]["offsets"], retinal[1]["offsets"]):
            raise ValueError("Alternative outcomes must use matched phase schedules.")
        horizons = []
        for i, (a, b) in enumerate(zip(*actual, strict=True)):
            pairing = (a, b)
            plans = [rows[i] for rows in outputs]
            latent = torch.stack([row["z"] for row in pairing])
            predicted = vector(plans, "tactile")
            decoder = model.base.sensory_decoder.readout(predicted)
            senses = torch.stack([row["senses"] for row in pairing])
            mask = torch.stack([row["mask"] for row in pairing])
            common = mask.all(0)
            stats = {**tactile_metrics(predicted, latent, decoder, senses, mask),
                     **mode_metrics(vector(plans, "modeLogits"), torch.tensor([row["mode"] for row in pairing]))}
            compared = {"tactileLatent": contrast(latent, predicted)}
            if common.any():
                compared["sharedDecoder"] = contrast(senses[:, common], decoder[:, common])
            visible = torch.tensor([row["available"] for row in pairing])
            if visible.any():
                vision = torch.stack([row["v"] for row in pairing])
                field = torch.stack([row["field"] for row in pairing])
                estimated_v, estimated_field = vector(plans, "visual"), vector(plans, "field")
                stats.update({key: [value.item() if seen else None for value, seen in zip(row, visible, strict=True)]
                              for key, row in visual_metrics(estimated_v, estimated_field, vision, field).items()})
                if visible.all():
                    compared["visualEmbedding"] = contrast(vision, estimated_v)
                    compared["visualField"] = contrast(field.flatten(1), estimated_field.flatten(1))
            horizons.append({"horizon": i + 1, "contrast": compared,
                             "errors": {key: value.tolist() if torch.is_tensor(value) else value for key, value in stats.items()},
                             "actualSenses": senses.tolist(), "predictedSenses": decoder.tolist(),
                             "outcomeEvents": [row["endingEvents"] for row in pairing],
                             "realModes": [MODES[row["mode"]] for row in pairing]})
        pairs.append({"id": name, "family": request["family"], "hostRecords": [row["host"] for row in trial],
                      "acceptedTransformationPerAlternative": [any(row["transformations"][first:]) for row in trial],
                      "plans": request["plans"], "horizons": horizons})
    groups = defaultdict(list)
    for pair in pairs:
        for row in pair["horizons"]:
            groups["all", row["horizon"]].append(row)
            groups[pair["family"], row["horizon"]].append(row)
    tables = defaultdict(dict)
    for (family, horizon), rows in groups.items():
        contrasts, errors = defaultdict(list), defaultdict(list)
        for row in rows:
            for key, data in row["contrast"].items():
                contrasts[key].append(data)
            for key, data in row["errors"].items():
                errors[key].extend(value for value in data if value is not None)
        tables[family][horizon] = {"pairs": len(rows),
            "contrast": {key: {"pairs": len(data), **mean_contrast(data)} for key, data in contrasts.items()},
            "errors": {key: {"count": len(data), "mean": sum(data) / len(data) if data else None}
                       for key, data in errors.items()}}
    return {"provenance": {**identity, "forecasts": fingerprint(sealed_path), "plan": fingerprint(inputs_path),
                           "trials": fingerprint(trials_path), "seed": inputs["seed"]},
            "byFamilyAndHorizon": dict(tables), "pairs": pairs}


def legacy_result(model, cases, group, raw, trial, outcomes):
    history = trial["history"]
    world = Experience.observe(model, cases["initial"], history, tensors(raw[:len(history) + 1]))
    ret = tensors(raw)[len(history)]
    actions = [row["action"] for row in outcomes]
    action = torch.stack([action_tensor(row) for row in actions])
    query = torch.from_numpy(world.memory.query(actions))
    state = world.belief
    repeated = Belief(*(value.expand(len(actions), *value.shape[1:])
                        for value in (state.h, state.field, state.motor, state.observed)))
    temporal = model.transition(repeated, action, query)
    _, field = model.base.vision(ret)
    reference_inputs = model.base.candidate_inputs(action, query, ret, field, state.motor[0])
    ref_touch, _ = model.base.predict_both(repeated.h, reference_inputs)
    actual = [encode_grounded(row["next"], world.memory.position, row["action"]) for row in outcomes]
    z = model.base.encode([item.tactile.tokens for item in actual], [item.spatial for item in actual])[0]
    senses, mask = [torch.stack(items) for items in zip(*(extract_targets(row) for row in outcomes))]
    return {"group": group, "actualZ": z, "senses": senses, "mask": mask,
            "calibrationTargets": torch.tensor([label(row) for row in outcomes], dtype=torch.float64),
            "tactile": {"temporal": temporal.tactile, "stage15": ref_touch},
            "observedAtStart": bool(ret.available), "known": query[:, READ_DIM + MASK].bool()}


def legacy_trials(model, path):
    cases = read_json(path)
    if cases["version"] != 1 or cases["step"] != model.base.config.step:
        raise ValueError("Use intact Stage 1.5 calibration and held-out diagnostics.")
    result = {}
    for split in ("calibration", "test"):
        lists = cases[split]
        rows = [(item["family"], item["trial"], item["trial"]["results"]) for item in lists["paired"]]
        rows.extend((phase, item[phase], [item[phase]["result"]])
                    for item in lists["stationary"] for phase in ("early", "mapped"))
        packed = []
        for group, trial, outcomes in rows:
            metadata = trial["retinal"]
            sequence = metadata if isinstance(metadata, list) else [metadata]
            raws = [read_retina(path.parent, value, len(trial["history"]) + 2) for value in sequence]
            if any(raw[:-1].tobytes() != raws[0][:-1].tobytes() for raw in raws):
                raise ValueError("Archived alternatives have different retinal prefixes.")
            data = legacy_result(model, cases, group, raws[0], trial, outcomes)
            if split == "test" and group in ("early", "mapped"):
                distance = encounter_distance(trial["history"], outcomes[0])
                data["untouched"] = (data["observedAtStart"] and not bool(data["known"][0])
                                      and (distance is None or distance > 2 * model.base.config.bandwidth))
            packed.append(data)
        result[split] = packed
    fits = {name: fit_probe(torch.cat([row["tactile"][name] for row in result["calibration"]]),
                            torch.cat([row["calibrationTargets"] for row in result["calibration"]]))
            for name in ("temporal", "stage15")}
    groupings = defaultdict(list)
    for row in result["test"]:
        groupings[row["group"]].append(row)
        if row.get("untouched"):
            groupings[row["group"] + "Untouched"].append(row)
    report = {}
    for group, rows in groupings.items():
        senses = torch.cat([row["senses"] for row in rows])
        mask = torch.cat([row["mask"] for row in rows])
        actual_z = torch.cat([row["actualZ"] for row in rows])
        calib = torch.cat([row["calibrationTargets"] for row in rows])
        scores = {}
        for name in fits:
            predicted = torch.cat([row["tactile"][name] for row in rows])
            readings = model.base.sensory_decoder.readout(predicted)
            projected = decode(fits[name], predicted)
            scores[name] = {key: values.mean().item() for key, values in
                            tactile_metrics(predicted, actual_z, readings, senses, mask).items()}
            scores[name]["calibratedMSE"] = (calib - projected).square().mean().item()
            if group in ("edge", "contact", "landmark", "snap"):
                compared = defaultdict(list)
                for row in rows:
                    pred = row["tactile"][name]
                    common = row["mask"].all(0)
                    compared["latent"].append(contrast(row["actualZ"], pred))
                    compared["shared"].append(contrast(row["senses"][:, common],
                        model.base.sensory_decoder.readout(pred)[:, common]))
                    compared["calibrated"].append(contrast(row["calibrationTargets"], decode(fits[name], pred)))
                scores[name]["contrasts"] = {key: mean_contrast(items) for key, items in compared.items()}
        report[group] = {"examples": len(senses), "predictors": scores}
    return {"casesSha256": fingerprint(path), "calibrationExamples": sum(len(x["senses"]) for x in result["calibration"]),
            "groups": report}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("foundation", "model", "input", "seal", "forecasts", "trials", "stage15-cases", "output"):
        parser.add_argument("--" + name, type=Path, required=name in ("foundation", "model"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = restore(args.model, args.foundation)
    identity = {"foundation": fingerprint(args.foundation), "temporal": fingerprint(args.model)}
    if args.seal and args.input:
        seal(model, args.input, args.seal, identity)
    elif args.stage15_cases and args.output:
        write_json(args.output, {"provenance": identity, **legacy_trials(model, args.stage15_cases)})
        print("Scored the frozen Stage 1.5 one-step controls.", flush=True)
    elif args.input and args.forecasts and args.trials and args.output:
        write_json(args.output, evaluate_pairs(model, args.input, args.forecasts, args.trials, identity))
        print("Scored the sealed temporal alternatives.", flush=True)
    else:
        parser.error("Pass inputs for sealing, scoring temporal alternatives, or scoring archived Stage 1.5 controls.")


if __name__ == "__main__":
    main()
