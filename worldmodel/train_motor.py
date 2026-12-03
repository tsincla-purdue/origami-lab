"""Behaviorally clone the guided actions with causal, full-episode inputs."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from . import checkpoint
from .bayes_init import fingerprint
from .dataset import collate, load
from .motor import KIND, MotorPolicy
from .observation import ACTIONS
from .train import ROOT

GUIDED = ROOT / "developmental-dataset" / "dataset.json"
MOTOR = ROOT / "motor.pt"


def guide_ranges(path, provenance, splits):
    if path is None:
        return {episode.id: [0, len(episode.actions)] for episodes in splits.values() for episode in episodes}
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    if sidecar["version"] != 1 or sidecar["datasetSha256"] != provenance["sha256"]:
        raise ValueError("The guided mask must belong to the training corpus.")
    ranges = sidecar["ranges"]
    for episodes in splits.values():
        for episode in episodes:
            begin, end = ranges[episode.id]
            if not 0 <= begin < end <= len(episode.actions):
                raise ValueError("Invalid guide range.")
    return ranges


def batches(episodes, ranges, order, size):
    for start in range(0, len(order), size):
        selected = [episodes[i] for i in order[start:start + size]]
        batch = collate([(ep.observations, ep.actions, torch.zeros_like(ep.actions[0]), 0) for ep in selected])
        mask = torch.zeros_like(batch.valid)
        for index, ep in enumerate(selected):
            begin, end = ranges[ep.id]
            mask[index, begin:end] = True
        yield batch, mask


def epoch(model, episodes, ranges, order, size, optimizer=None):
    training = optimizer is not None
    model.train(training)
    kind_loss = coord_loss = right = total = positions = 0
    types = len(ACTIONS)
    confusion = torch.zeros((types, types), dtype=torch.long)
    with torch.set_grad_enabled(training):
        for batch, mask in batches(episodes, ranges, order, size):
            state = model.context(batch)
            actions = batch.actions[mask]
            ce, nll, prediction = model.losses(state[mask], batch.motor[:, :-1][mask], actions)
            actual = actions[:, :types].argmax(-1)
            confusion += torch.bincount(actual * types + prediction, minlength=types * types).reshape(types, types)
            loss = (ce.sum() + nll.sum()) / len(ce)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite imitation loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
            kind_loss += ce.sum().item()
            coord_loss += nll.sum().item()
            right += (actual == prediction).sum().item()
            total += len(ce)
            positions += len(nll)
    class_count = confusion.sum(1)
    return {"loss": (kind_loss + coord_loss) / total, "actionCrossEntropy": kind_loss / total,
            "destinationNll": coord_loss / positions if positions else None, "actionAccuracy": right / total,
            "majorityLabelPrevalence": class_count.max().item() / total,
            "perAction": {kind: {"examples": int(class_count[i]),
                                 "recall": (confusion[i, i] / class_count[i]).item() if class_count[i] else None}
                          for i, kind in enumerate(ACTIONS)},
            "decisions": total, "positionedDecisions": positions}


def train(dataset, output, mask_path, seed=17, epochs=12, threads=2, batch_size=8):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    provenance, splits = load(dataset)
    if provenance["policy"] == "instrumented-sensory-encounters-v1":
        raise ValueError("The evaluator's diagnostic corpus cannot train the motor model.")
    ranges = guide_ranges(mask_path, provenance, splits)
    model = MotorPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    metrics = []
    best_metric = float("inf")
    for number in range(1, epochs + 1):
        training = epoch(model, splits["train"], ranges, torch.randperm(len(splits["train"]), generator=generator).tolist(),
                         batch_size, optimizer)
        validation = epoch(model, splits["validation"], ranges, list(range(len(splits["validation"]))), batch_size)
        metrics.append({"epoch": number, "train": training, "validation": validation})
        if validation["loss"] < best_metric:
            best_epoch, best_metric, weights = number, validation["loss"], deepcopy(model.state_dict())
        print(f"Motor epoch {number}: validation accuracy {validation['actionAccuracy']:.3f}, "
              f"joint NLL {validation['loss']:.3f}", flush=True)
    model.load_state_dict(weights)
    test = epoch(model, splits["test"], ranges, list(range(len(splits["test"]))), batch_size)
    info = {"seed": seed, "epochs": epochs, "bestEpoch": best_epoch, "trainingCorpus": provenance["sha256"],
            "guidedMask": fingerprint(mask_path) if mask_path else None, "splits": provenance["splits"],
            "parameters": sum(p.numel() for p in model.parameters()), "teacherForcedTest": test}
    checkpoint.save({"kind": KIND, "version": 1, "config": model.config, "provenance": info, "motor": weights}, output)
    output.with_suffix(".json").write_text(json.dumps({**info, "history": metrics}, indent=2, allow_nan=False),
                                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=GUIDED)
    parser.add_argument("--output", type=Path, default=MOTOR)
    parser.add_argument("--guided-mask", type=Path)
    parser.add_argument("--all-decisions", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1 or args.all_decisions and args.guided_mask:
        parser.error("Use positive training counts and select one supervision mode.")
    mask_path = None if args.all_decisions else args.guided_mask or args.dataset.with_name("guided-ranges.json")
    train(args.dataset, args.output, mask_path, args.seed, args.epochs, args.threads, args.batch_size)


if __name__ == "__main__":
    main()
