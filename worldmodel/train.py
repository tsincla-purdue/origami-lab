"""Train a recurrent tactile JEPA and a bootstrap ensemble on CPU."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from . import checkpoint
from .curiosity import concatenate, fit_heads, representations
from .dataset import Windows, collate, load
from .model import Config, WorldModel
from .sigreg import SIGReg

ROOT = Path("runs/worldmodel")
DATASET = ROOT / "dataset" / "dataset.json"
MODEL = ROOT / "model.pt"


def latent_diagnostics(values):
    if not len(values):
        raise ValueError("Need sensory embeddings for diagnostics.")
    values = values.double()
    std = values.std(0, unbiased=False)
    centered = values - values.mean(0)
    eigenvalues = torch.linalg.eigvalsh(centered.T @ centered / len(centered)).flip(0).clamp_min(0)
    total = eigenvalues.sum()
    mass = eigenvalues / total if total else eigenvalues
    positive = mass[mass > 0]
    rank = (-positive * positive.log()).sum().exp().item() if total else 0.
    return {
        "latentStd": std.tolist(), "covarianceSpectrum": eigenvalues.tolist(),
        "effectiveRank": rank, "potentialCollapse": std.mean().item() < .05 or rank < min(4, values.shape[1]),
    }


def epoch(model, regularizer, loader, weight, optimizer=None, generator=None):
    model.train(optimizer is not None)
    start = perf_counter()
    count = 0
    losses = torch.zeros(2, dtype=torch.float64)
    latent_values, gradients = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            prediction, latent = model(batch)
            score = batch.score & batch.valid
            pred_loss = (prediction[score] - latent[:, 1:][score]).square().mean()
            latent_mask = torch.zeros_like(batch.present)
            latent_mask[:, :-1] |= score
            latent_mask[:, 1:] |= score
            latent_mask &= batch.present
            reg_loss = regularizer(latent, latent_mask, generator)
            loss = pred_loss + weight * reg_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite JEPA or SIGReg loss.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradients.append(torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5, error_if_nonfinite=True).item())
                optimizer.step()
            n = int(score.sum())
            losses += torch.tensor([pred_loss.item(), reg_loss.item()], dtype=torch.float64) * n
            count += n
            latent_values.append(latent[:, 1:][score].detach())
    stats = {
        "predictionLoss": (losses[0] / count).item(), "sigregLoss": (losses[1] / count).item(),
        "transitions": count, "transitionsPerSecond": count / (perf_counter() - start),
        **latent_diagnostics(torch.cat(latent_values)),
    }
    if gradients:
        stats.update(gradientNorm=sum(gradients) / len(gradients), maxGradientNorm=max(gradients))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=MODEL)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--head-epochs", type=int, default=20)
    parser.add_argument("--heads", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--burn-in", type=int, default=8)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--sigreg-weight", type=float, default=.1)
    parser.add_argument("--sigreg-projections", type=int, default=128)
    for name, dimension in asdict(Config()).items():
        parser.add_argument(f"--{name}-dim", type=int, default=dimension)
    args = parser.parse_args()
    if (min(args.epochs, args.head_epochs, args.threads, args.batch_size) < 1 or args.heads < 2
            or args.lr <= 0 or args.sigreg_weight <= 0):
        parser.error("Use positive training counts, learning rate and SIGReg weight, and at least two heads.")
    config = Config(**{name: getattr(args, f"{name}_dim") for name in asdict(Config())})
    if min(asdict(config).values()) < 1:
        parser.error("Model dimensions must be positive.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    provenance, splits = load(args.dataset)
    if provenance["policy"] == "instrumented-sensory-encounters-v1":
        parser.error("The evaluator diagnostic corpus cannot train JEPA.")
    model = WorldModel(config)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    regularizer = SIGReg(projections=args.sigreg_projections)
    train_rng = torch.Generator().manual_seed(args.seed + 1)
    shuffle_rng = torch.Generator().manual_seed(args.seed + 2)
    loaders = {
        key: DataLoader(Windows(splits[key], args.sequence_length, args.burn_in),
                        batch_size=args.batch_size, shuffle=key == "train", num_workers=0,
                        collate_fn=collate, generator=shuffle_rng)
        for key in ("train", "validation")
    }
    metrics = []
    for i in range(1, args.epochs + 1):
        train = epoch(model, regularizer, loaders["train"], args.sigreg_weight, optimizer, train_rng)
        validation = epoch(model, regularizer, loaders["validation"], args.sigreg_weight,
                           generator=torch.Generator().manual_seed(args.seed + 3))
        metrics.append({"epoch": i, "train": train, "validation": validation})
        print(f"Epoch {i}: train {train['predictionLoss']:.6f}, validation {validation['predictionLoss']:.6f}, "
              f"SIGReg {validation['sigregLoss']:.4f}, rank {validation['effectiveRank']:.2f}, "
              f"{train['transitionsPerSecond']:.0f} transitions/s", flush=True)
        if train["potentialCollapse"] or validation["potentialCollapse"]:
            print("Potential embedding collapse or low latent variation. Check covariance and per-axis deviations.")
    model.eval().requires_grad_(False)
    rows = representations(model, splits["train"])
    heads, head_metrics = fit_heads(model, rows, args.seed + 4, args.heads, args.head_epochs, args.lr)
    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "system": platform.system(), "machine": platform.machine()}
    checkpoint.save({
        "kind": "clydie-wm-trained", "version": 1, "modelConfig": asdict(config), "run": run,
        "provenance": provenance, "environment": environment, "model": model.state_dict(), "ensemble": heads.state_dict(),
        "historical": concatenate(rows), "optimizer": optimizer.state_dict(), "torchRng": torch.get_rng_state(),
        "sigregRng": train_rng.get_state(), "shuffleRng": shuffle_rng.get_state(),
    }, args.output)
    report = {
        "run": run, "modelConfig": asdict(config), "environment": environment, "dataset": provenance, "epochs": metrics,
        "heads": head_metrics, "parameterCount": parameter_count,
        "ensembleParameterCount": sum(p.numel() for p in heads.parameters()),
        "checkpointBytes": args.output.stat().st_size,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{parameter_count:,} model parameters. Saved {args.output} ({report['checkpointBytes']:,} bytes).")


if __name__ == "__main__":
    main()
