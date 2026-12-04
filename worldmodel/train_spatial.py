"""Train the single Stage 1 spatial JEPA, ensemble heads and Bayesian posterior."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from . import checkpoint
from .bayes_init import fingerprint, initialize_rows
from .curiosity import fit_heads
from .sigreg import SIGReg
from .spatial_dataset import Windows, load, representations, spatial_collate
from .spatial_memory import SpatialConfig
from .spatial_model import KIND, SpatialPredictor, SpatialWorldModel
from .spatial_sensory import GROUPS, SCHEMA, class_balance
from .spatial_training import LOSS_WEIGHTS, grounded_epoch
from .train import ROOT, epoch

STAGE = ROOT / "spatial-stage1"
REVISION = ROOT / "spatial-stage1-revision"


def train(dataset, directory, config, epochs=20, threads=2, seed=17, *, grounding=False, prefix_cache=None):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    directory.mkdir(parents=True, exist_ok=True)
    model_file = directory / "spatial-model.pt"
    bayes_file = directory / "spatial-bayes.pt"
    if model_file.exists() or bayes_file.exists():
        raise FileExistsError("Use a new training output directory to preserve the existing checkpoints.")
    start = perf_counter()
    cache = prefix_cache or directory / "spatial-prefix-cache.pt"
    reused_cache = cache.exists()
    provenance, splits, corpus = load(dataset, config, cache, grounding=grounding)
    cache_seconds = perf_counter() - start
    model = SpatialWorldModel(config, grounding=grounding)
    if grounding:
        positive_weights, prevalence = class_balance([episode.grounding for episode in splits["train"]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    regularizer = SIGReg()
    train_rng, batch_rng = (torch.Generator().manual_seed(seed + delta) for delta in (1, 2))
    loaders = {
        phase: DataLoader(Windows(splits[phase], 16, 8), batch_size=32, shuffle=phase == "train",
                          num_workers=0, collate_fn=spatial_collate, generator=batch_rng)
        for phase in ("train", "validation")
    }
    history = []
    for index in range(1, epochs + 1):
        validation_rng = torch.Generator().manual_seed(seed + 3)
        if grounding:
            train_metrics = grounded_epoch(model, regularizer, loaders["train"], positive_weights, optimizer,
                                           train_rng, instrument=index == 1 or index % 5 == 0)
            validation = grounded_epoch(model, regularizer, loaders["validation"], positive_weights,
                                        generator=validation_rng)
        else:
            train_metrics = epoch(model, regularizer, loaders["train"], .1, optimizer, train_rng)
            validation = epoch(model, regularizer, loaders["validation"], .1, generator=validation_rng)
        history.append({"epoch": index, "train": train_metrics, "validation": validation})
        grounding_log = (f", sensory {validation['actualGroundingLoss']:.4f}/{validation['predictionGroundingLoss']:.4f}"
                         if grounding else "")
        print(f"Epoch {index}: train {train_metrics['predictionLoss']:.6f}, "
              f"validation {validation['predictionLoss']:.6f}, "
              f"{train_metrics['transitionsPerSecond']:.0f} decisions/s{grounding_log}", flush=True)
    model.eval().requires_grad_(False)
    train_rows = representations(model, splits["train"])
    validation_rows = representations(model, splits["validation"])
    heads, head_metrics = fit_heads(model, train_rows, seed + 4, 5, 20, .001, factory=SpatialPredictor)
    options = {"seed": seed, "epochs": epochs, "threads": threads, "heads": 5, "head_epochs": 20,
               "lr": .001, "batchSize": 32, "window": 16, "burnIn": 8, "sigregWeight": .1,
               "latentDimension": 64, "recurrentDimension": 128}
    saved = {"kind": KIND, "version": 1, "model": model.state_dict(), "spatialConfig": config.describe(),
             "run": options, "provenance": provenance, "ensemble": heads.state_dict()}
    if grounding:
        saved["sensorySchema"] = SCHEMA
        options["groundingLossWeights"] = LOSS_WEIGHTS
    checkpoint.save(saved, model_file)
    bayes = initialize_rows(model_file, provenance, train_rows, validation_rows, seed=seed)
    bayes["provenance"]["spatialConfig"] = config.describe()
    checkpoint.save(bayes, bayes_file)
    report = {
        "dataset": provenance, "spatial": config.describe(), "options": options, "corpus": corpus,
        "cacheSeconds": cache_seconds, "history": history, "heads": head_metrics, "bayes": bayes["provenance"],
        "parameters": sum(p.numel() for p in model.parameters()), "modelBytes": model_file.stat().st_size,
        "elapsedSeconds": perf_counter() - start,
        "fingerprints": {"dataset": provenance["sha256"], "model": fingerprint(model_file),
                         "bayes": fingerprint(bayes_file)},
    }
    if grounding:
        report["grounding"] = {"schema": SCHEMA, "groups": GROUPS, "trainingPrevalence": prevalence}
        report["prefixCache"] = {"path": str(cache), "reused": reused_cache}
    (directory / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {model_file} and {bayes_file}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=STAGE / "collection" / "dataset.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grounding", action="store_true")
    parser.add_argument("--prefix-cache", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--bandwidth", type=float, default=.02)
    parser.add_argument("--step", type=float, default=.01)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Use positive epochs and CPU threads.")
    if args.prefix_cache and not args.prefix_cache.is_file():
        parser.error("The requested reusable prefix cache does not exist.")
    train(args.dataset, args.output or (REVISION if args.grounding else STAGE),
          SpatialConfig(bandwidth=args.bandwidth, step=args.step), args.epochs, args.threads, args.seed,
          grounding=args.grounding, prefix_cache=args.prefix_cache)


if __name__ == "__main__":
    main()
