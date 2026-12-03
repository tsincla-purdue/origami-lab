"""Evaluate rare tactile events on the existing developmental validation and test split."""

import argparse
import json
from pathlib import Path

import torch

from . import checkpoint
from .bayes_init import fingerprint
from .evaluate import fit_probe
from .evaluate_spatial import decode, load_bayesian_predictor
from .spatial_dataset import load, representations
from .spatial_model import KIND, restore
from .spatial_sensory import TARGETS, sensory_statistics
from .train_spatial import STAGE


def latents(model, bayesian, episodes):
    state, actions, actual = [torch.cat(values) for values in zip(*representations(model, episodes))]
    target, applicable = [torch.cat(values) for values in zip(*(ep.grounding for ep in episodes))]
    return {"actual": actual, "jepa": model.predict(state, actions), "bayesian": bayesian(state, actions)}, target, applicable


def masked_probe(latent, target, mask):
    probes = []
    for index, applicable in enumerate(mask.T):
        if applicable.any():
            probes.append(fit_probe(latent[applicable], target[applicable, index:index + 1]))
        else:
            probes.append(latent.new_zeros((latent.shape[-1] + 1, 1), dtype=torch.float64))
    return torch.cat(probes, dim=1)


@torch.no_grad()
def evaluate_corpus(dataset, cache, model_path, bayes_path):
    saved = checkpoint.load(model_path, KIND)
    model = restore(saved)
    bayesian = load_bayesian_predictor(bayes_path, model_path)
    provenance, split, _ = load(dataset, model.config, cache, grounding=True)
    if provenance["sha256"] != saved["provenance"]["sha256"]:
        raise ValueError("Use the trained checkpoint's recorded developmental corpus.")
    calibration, labels, mask = latents(model, bayesian, split["validation"])
    probes = {name: masked_probe(latent, labels, mask) for name, latent in calibration.items()}
    heldout, targets, applicable = latents(model, bayesian, split["test"])
    scores = {}
    for name, embedding in heldout.items():
        scores[name] = {
            "actualProbe": sensory_statistics(targets, decode(probes["actual"], embedding), applicable),
            "matchedProbe": sensory_statistics(targets, decode(probes[name], embedding), applicable),
        }
        if model.sensory_decoder is not None:
            scores[name]["sharedDecoder"] = sensory_statistics(targets, model.sensory_decoder.readout(embedding),
                                                              applicable)
    return {
        "datasetSha256": provenance["sha256"], "modelSha256": fingerprint(model_path),
        "bayesSha256": fingerprint(bayes_path), "validationTransitions": len(labels), "testTransitions": len(targets),
        "targets": TARGETS, "scores": scores,
        "probeFit": "Independent masked ridge probes fit on the existing developmental validation episodes.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=STAGE / "collection" / "dataset.json")
    parser.add_argument("--prefix-cache", type=Path, default=STAGE / "spatial-prefix-cache.pt")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--bayes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.prefix_cache.is_file():
        parser.error("Provide the existing causal prefix cache.")
    torch.set_num_threads(args.threads)
    report = evaluate_corpus(args.dataset, args.prefix_cache, args.model, args.bayes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f"Evaluated {report['testTransitions']} developmental test decisions. Saved {args.output}.")


if __name__ == "__main__":
    main()
