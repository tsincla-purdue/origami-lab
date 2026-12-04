"""Measure learned acuity, retinal phase consistency and natural held-out touch anticipation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoint, visuotactile
from .bayes_init import fingerprint
from .evaluate import fit_probe
from .evaluate_spatial import decode, label, load_bayesian_predictor
from .observation import ACTIONS
from .retinal_data import CAMERA, RECORD, Retina, Sidecar, tensors, validate
from .spatial_dataset import load, spatial_collate
from .spatial_memory import MASK, READ_DIM, SpatialConfig, xy
from .spatial_model import KIND as SPATIAL_KIND, restore as restore_spatial
from .spatial_sensory import LABELS
from .train_visuotactile import write_json


def features(model, retina, rows, repeated=False):
    if repeated:
        retina = retina.repeated()
    latent, patches = [], []
    for i in range(0, len(rows), 64):
        embedding, field = model.vision(retina[i:i + 64])
        meta = rows[i:i + 64]
        anchors = torch.tensor([row["anchor"] for row in meta])
        normals = torch.tensor([row["normal"] for row in meta])
        # The calibration probe sees the approximate feature location and normal.
        # Sample the frozen, motor-calibrated field on both sides of that location.
        sample = torch.linspace(-3, 3, 7) * CAMERA["extent"] / CAMERA["resolution"]
        xy = anchors[:, None] + sample[None, :, None] * normals[:, None]
        grid = torch.stack((xy[..., 0] - CAMERA["minX"], CAMERA["maxY"] - xy[..., 1]), dim=-1)
        grid = grid * (2 / CAMERA["extent"]) - 1 + 1 / 32
        samples = F.grid_sample(field, grid[:, None], align_corners=False, padding_mode="border")
        latent.append(embedding)
        patches.append(samples.flatten(1))
    return {"embedding": torch.cat(latent), "featureField": torch.cat(patches)}


def read_features(directory, meta, split, alternate=False):
    path = directory / (split + ("-alternate" if alternate else "") + ".bin")
    if fingerprint(path) != meta["alternateSha256" if alternate else "sha256"]:
        raise ValueError("The evaluator-only retina data failed fingerprint verification.")
    data = np.fromfile(path, dtype=RECORD)
    if len(data) != len(meta["rows"]):
        raise ValueError("The acuity recordings and labels do not align.")
    validate(data)
    return tensors(data)


def acuity(model, directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    calibration, test = manifest["calibration"], manifest["test"]
    test_retina = read_features(directory, test, "test")
    calibration_features = features(model, read_features(directory, calibration, "calibration"), calibration["rows"])
    test_features = features(model, test_retina, test["rows"])
    repeated = features(model, test_retina, test["rows"], repeated=True)
    alternate = features(model, read_features(directory, test, "test", alternate=True), test["rows"])
    target = torch.tensor([row["phase"] for row in test["rows"]], dtype=torch.float64)

    def select(meta, kind, degrees):
        return torch.tensor([row["kind"] == kind and row["degrees"] == degrees for row in meta["rows"]])

    results = {}
    for name, calibration_latent in calibration_features.items():
        areas = {}
        for kind in ("edge", "strip"):
            errors = {"displaced": [], "repeated": []}
            for degrees in sorted({row["degrees"] for row in test["rows"]}):
                training = select(calibration, kind, degrees)
                heldout = select(test, kind, degrees)
                train_targets = torch.tensor([row["phase"] for row in calibration["rows"]], dtype=torch.float64)
                probe = fit_probe(calibration_latent[training], train_targets[training, None])
                for mode, matrix in (("displaced", test_features[name]), ("repeated", repeated[name])):
                    errors[mode].append(decode(probe, matrix[heldout])[:, 0] - target[heldout])
            areas[kind] = {mode: {"count": sum(len(row) for row in rows),
                                  "localizationMAEPixels": torch.cat(rows).abs().mean().item()}
                           for mode, rows in errors.items()}
        results[name] = areas
    embeddings = test_features["embedding"]
    phase = {"examples": len(embeddings),
             "sameSceneIndependentJitterMSE": (embeddings - alternate["embedding"]).square().mean().item(),
             "differentSceneMSE": (embeddings - embeddings.roll(37, 0)).square().mean().item()}
    return {"probes": results, "phaseConsistency": phase}


def developmental(model, reference, bayes, reference_bayes, dataset, sidecar, splits):
    # Separate ridge calibration on whole validation episodes. The test rows are
    # selected using only current receptor availability, action and past touch.
    outputs = ("genuineJEPA", "genuineBayes", "referenceJEPA", "referenceBayes")
    interventions = ("visionWithheld", "touchMemoryWithheld", "visionMisregistered")
    rows = {split: [] for split in ("validation", "test")}
    for split in rows:
        for ep, public in zip(splits[split], dataset[split], strict=True):
            batch = spatial_collate([(ep, 0, 0, len(ep.actions))])
            data = sidecar.episode(ep.id).unsqueeze(0)
            h, inputs, _, _ = model.context(batch, data)
            state, _ = reference.context(batch)
            reference_inputs = torch.cat((batch.actions, batch.query), dim=-1)
            jepa, _ = model.predict_both(h[0], inputs[0])
            predictions = dict(zip(outputs, (jepa, bayes(h[0], inputs[0]),
                reference.predict(state[0], reference_inputs[0]), reference_bayes(state[0], reference_inputs[0]))))
            if split == "test":
                withheld = Retina(data.pixels, data.offsets, torch.zeros_like(data.available))
                settings = ((withheld, {}), (data, {"touch_memory": False}), (data, {"misregister": True}))
                for name, (frames, variation) in zip(interventions, settings, strict=True):
                    state, inputs, _, _ = model.context(batch, frames, **variation)
                    predictions[name + "JEPA"] = model.predict_both(state[0], inputs[0])[0]
                    predictions[name + "Bayes"] = bayes(state[0], inputs[0])
            begin_trace = batch.actions[0, :, ACTIONS.index("beginTrace")] > 0
            coverage = batch.query[0, :, READ_DIM + MASK] > 0
            target = torch.tensor([label(row) for row in public["transitions"]], dtype=torch.float64)
            eligible = (data.available[0, :-1] & begin_trace & ~coverage).nonzero().flatten()
            untouched = []
            if split == "test":
                selected = set(eligible.tolist())
                prior = []
                for i, row in enumerate(public["transitions"]):
                    if i in selected:
                        destination = np.asarray(xy(row["action"]["at"]))
                        if not prior or np.all(np.linalg.norm(np.asarray(prior) - destination, axis=1) > 2 * model.config.bandwidth):
                            untouched.append(i)
                    prior.extend(xy(read["sense"]["motor"]) for read in row["next"]["readings"]
                                 if read["handMode"] != "idle")
            rows[split].append((predictions, target, eligible, torch.tensor(untouched, dtype=torch.long)))
    calibration = rows["validation"]
    target = torch.cat([truth for _, truth, _, _ in calibration])
    probes = {name: fit_probe(torch.cat([models[name] for models, _, _, _ in calibration]), target) for name in outputs}
    average = target.mean(0)
    def score(index):
        truth = torch.cat([row[1][row[index]] for row in rows["test"]])
        if not len(truth):
            return {"examples": 0}
        scores = {}
        for name in rows["test"][0][0]:
            trained = reference if name.startswith("reference") else model
            probe = name if name in probes else ("genuineBayes" if name.endswith("Bayes") else "genuineJEPA")
            actual = torch.cat([row[0][name][row[index]] for row in rows["test"]])
            scores[name] = {"calibratedMSE": (decode(probes[probe], actual) - truth).square().mean().item(),
                            "sharedMSE": (trained.sensory_decoder.readout(actual)[:, :len(LABELS)] -
                                          truth).square().mean().item()}
        scores["kernel"] = {"calibratedMSE": (average - truth).square().mean().item()}
        return {"examples": len(truth), "scores": scores}
    return {"probeCalibrationExamples": len(target), "withoutLocalTouch": score(2), "untouched": score(3)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset", "retina", "prefix-cache", "model", "bayes", "reference", "reference-bayes", "acuity", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    saved = checkpoint.load(args.model, visuotactile.KIND)
    model = visuotactile.restore(saved)
    reference_saved = checkpoint.load(args.reference, SPATIAL_KIND)
    reference = restore_spatial(reference_saved)
    config = SpatialConfig(**saved["spatialConfig"])
    provenance, splits, _ = load(args.dataset, config, args.prefix_cache)
    sidecar = Sidecar(args.retina, provenance, splits)
    if (sidecar.manifest["retinalSha256"] != saved["retinalSha256"] or
            provenance["sha256"] != saved["provenance"]["sha256"]
            or provenance["sha256"] != reference_saved["provenance"]["sha256"]):
        raise ValueError("Developmental diagnostic needs the same registered corpus for both checkpoints.")
    raw = json.loads(args.dataset.read_bytes())
    table = {row["id"]: row for row in raw["episodes"]}
    episodes = {split: [table[ep.id] for ep in splits[split]] for split in ("validation", "test")}
    report = {"fingerprints": {"model": fingerprint(args.model), "bayes": fingerprint(args.bayes),
                               "reference": fingerprint(args.reference), "referenceBayes": fingerprint(args.reference_bayes),
                               "acuity": fingerprint(args.acuity / "manifest.json"), "dataset": provenance["sha256"],
                               "retina": sidecar.manifest["retinalSha256"]},
              "trainedAcuity": acuity(model, args.acuity),
              "naturalStationaryWithoutLocalTouch": developmental(
                  model, reference, load_bayesian_predictor(args.bayes, args.model),
                  load_bayesian_predictor(args.reference_bayes, args.reference), episodes, sidecar, splits)}
    write_json(args.output, report)
    print(f"Saved learned acuity and held-out developmental diagnostics to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
