"""Initialize the Bayesian head from the original training episodes and frozen JEPA."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

import torch

from . import checkpoint
from .bayes import Features, Posterior
from .curiosity import concatenate, representations
from .dataset import load
from .train import DATASET, MODEL, ROOT

BAYES = ROOT / "bayes.pt"
KIND = "clydie-wm-bayes-init"


def fingerprint(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def initialize(model_path, dataset_path, dimension=128, regularization=1., seed=17):
    trained = checkpoint.load(model_path, "clydie-wm-trained")
    provenance, splits = load(dataset_path)
    if provenance.get("policy") == "instrumented-sensory-encounters-v1":
        raise ValueError("The evaluator diagnostic corpus cannot initialize a Bayesian head.")
    if provenance["sha256"] != trained["provenance"]["sha256"]:
        raise ValueError("Use the original dataset and its recorded splits to initialize the Bayesian head.")
    model = checkpoint.restore_model(trained)
    return initialize_rows(model_path, provenance, representations(model, splits["train"]),
                           representations(model, splits["validation"]), dimension, regularization, seed)


def initialize_rows(model_path, provenance, training, validation, dimension=128, regularization=1., seed=17):
    states, actions, targets = concatenate(training)
    features = Features.fit(states, actions, dimension, seed)
    posterior = Posterior.fit(features(states, actions), targets, regularization)
    states, actions, targets = concatenate(validation)
    variance = (posterior.predict(features(states, actions)) - targets).square().mean().item()
    if not math.isfinite(variance):
        raise FloatingPointError("Nonfinite validation residual variance.")
    posterior.noise = max(1e-12, variance)
    report = {
        "base": fingerprint(model_path), "dataset": provenance["sha256"], "featureSeed": seed,
        "featureDimension": dimension, "ridge": regularization, "trainingEpisodes": provenance["splits"]["train"],
        "trainingObservations": posterior.count, "noiseVariance": posterior.noise,
        "noiseCalibration": "validation residual mean square", "calibrationObservations": len(targets),
        **posterior.diagnostics(),
    }
    return {
        "kind": KIND, "version": 1, "features": features.state,
        "posterior": posterior.state_dict(), "provenance": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=BAYES)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    outputs = {args.output.resolve(), args.output.with_suffix(".json").resolve()}
    if len(outputs) != 2 or outputs & {args.model.resolve(), args.dataset.resolve()}:
        parser.error("Use separate paths for the Bayesian checkpoint, its report, and the original inputs.")
    torch.set_num_threads(args.threads)
    initialized = initialize(args.model, args.dataset, args.dimension, args.ridge, args.seed)
    checkpoint.save(initialized, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(initialized["provenance"], indent=2, allow_nan=False),
                                                encoding="utf-8")
    print(f"Saved {args.output} with {initialized['provenance']['trainingObservations']} training observations.")


if __name__ == "__main__":
    main()
