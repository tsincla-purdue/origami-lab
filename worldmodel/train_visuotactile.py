"""Benchmark or train one Stage 1.5 checkpoint and its frozen tactile Bayesian head."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from . import checkpoint
from .bayes_init import fingerprint, initialize_rows
from .retinal_data import CAMERA, Sidecar
from .sigreg import SIGReg
from .spatial_dataset import Windows, load, spatial_collate
from .spatial_memory import SpatialConfig
from .spatial_sensory import SCHEMA, class_balance, grounding_loss
from .spatial_training import LOSS_WEIGHTS
from .visuotactile import KIND, VISUAL_DIM, Visuotactile

WEIGHTS = {**LOSS_WEIGHTS, "visualPredictionLoss": .25, "visualSIGRegLoss": .025}


def squared_error(predict, actual, applicable):
    error = (predict - actual).square().mean(dim=-1)
    return error[applicable].sum() / applicable.sum().clamp_min(1)


def losses(model, batch, retina, regularizer, positive_weights, tactile_rng, visual_rng):
    predicted, tactile, visual_prediction, vision = model(batch, retina)
    score = batch.valid & batch.score
    visual_score = score & retina.available[:, :-1] & retina.available[:, 1:]
    touched = torch.zeros_like(batch.present)
    touched[:, :-1] |= score
    touched[:, 1:] |= score
    target, mask = (value[score] for value in batch.grounding)
    decode = model.sensory_decoder
    return {
        "predictionLoss": squared_error(predicted, tactile[:, 1:], score),
        "sigregLoss": regularizer(tactile, touched & batch.present, tactile_rng),
        "actualGroundingLoss": grounding_loss(decode(tactile[:, 1:][score]), target, mask, positive_weights),
        "predictionGroundingLoss": grounding_loss(decode(predicted[score]), target, mask, positive_weights),
        "visualPredictionLoss": squared_error(visual_prediction, vision[:, 1:], visual_score),
        "visualSIGRegLoss": regularizer(vision, touched & retina.available, visual_rng),
    }, vision, visual_prediction, score, visual_score


def run_epoch(model, loader, positive_weights, regularizer, seeds, optimizer=None, max_batches=None):
    model.train(optimizer is not None)
    rng = [torch.Generator().manual_seed(seed) for seed in seeds]
    totals = dict.fromkeys(WEIGHTS, 0.)
    groups = {name: [0, 0., 0.] for name in ("unchanged", "opticallyChanged", "materialTransformation")}
    count = 0
    visual_count = 0
    batching = 0.
    start = last = perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for i, (batch, retina, scene, material) in enumerate(loader):
            batching += perf_counter() - last
            values, vision, predict, score, visual_score = losses(model, batch, retina, regularizer, positive_weights, *rng)
            objective = sum(value * WEIGHTS[name] for name, value in values.items())
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite visuotactile training objective.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
            else:
                error = (predict - vision[:, 1:]).square().mean(-1)
                persistence = (vision[:, :-1] - vision[:, 1:]).square().mean(-1)
                for name, mask in (("unchanged", scene == 0), ("opticallyChanged", scene == 1),
                                   ("materialTransformation", material)):
                    mask = visual_score & mask
                    groups[name][0] += int(mask.sum())
                    groups[name][1] += float(error[mask].sum())
                    groups[name][2] += float(persistence[mask].sum())
            n, visual_n = int(score.sum()), int(visual_score.sum())
            for name, value in values.items():
                totals[name] += value.item() * (visual_n if name == "visualPredictionLoss" else n)
            count += n
            visual_count += visual_n
            last = perf_counter()
            if max_batches is not None and i + 1 >= max_batches:
                break
    result = {name: value / (max(1, visual_count) if name == "visualPredictionLoss" else count)
              for name, value in totals.items()}
    result.update(totalLoss=sum(WEIGHTS[name] * value for name, value in result.items()), transitions=count,
                  visualTransitions=visual_count, decisionsPerSecond=count / (perf_counter() - start),
                  batchingSeconds=batching)
    if optimizer is None:
        result["visualPredictionByScene"] = {
            name: {"count": n, "jepaMSE": error / n if n else None, "persistenceMSE": baseline / n if n else None}
            for name, (n, error, baseline) in groups.items()
        }
    return result


@torch.no_grad()
def representations(model, sidecar, episodes):
    rows = []
    for ep in episodes:
        batch = spatial_collate([(ep, 0, 0, len(ep.actions))])
        retina = sidecar.episode(ep.id).unsqueeze(0)
        state, action, target, _ = model.context(batch, retina)
        rows.append((state[0], action[0], target[0, 1:]))
    return rows


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset", "retina", "output", "prefix-cache"):
        parser.add_argument("--" + option, type=Path, required=option != "prefix-cache")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Use positive epochs and threads.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    config = SpatialConfig()
    dataset, splits, corpus = load(args.dataset, config, args.prefix_cache or args.output / "prefix-cache.pt",
                                   grounding=True)
    sidecar = Sidecar(args.retina, dataset, splits)
    if dataset["seed"] != args.seed or sidecar.manifest["subset"] != args.benchmark:
        raise ValueError("Match the corpus seed. Use a split-preserving subset for the benchmark and the full sidecar for training.")
    if args.benchmark:
        splits = {name: [ep for ep in eps if ep.id in sidecar.records] for name, eps in splits.items()}
    model = Visuotactile(config)
    weights, prevalence = class_balance([ep.grounding for ep in splits["train"]])
    loaders = {name: DataLoader(Windows(episodes, 16, 8), batch_size=32, shuffle=name == "train",
                                num_workers=0, collate_fn=sidecar.collate,
                                generator=torch.Generator().manual_seed(args.seed + 2))
               for name, episodes in splits.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    regularizer = SIGReg()
    if args.benchmark:
        metrics = run_epoch(model, loaders["train"], weights, regularizer, (18, 28), optimizer, max_batches=3)
        write_json(args.output / "benchmark.json", {"retinalReplay": sidecar.manifest["benchmark"],
                   "retinalBytes": sidecar.manifest["bytes"], "training": metrics})
        print(json.dumps(metrics), flush=True)
        return
    history = []
    report = {"dataset": dataset, "retinalSha256": sidecar.manifest["retinalSha256"],
              "visualManifestSha256": fingerprint(args.retina / "manifest.json"),
              "corpus": corpus, "spatial": config.describe(), "camera": CAMERA,
              "options": {"seed": args.seed, "epochs": args.epochs, "threads": args.threads, "lr": .001,
                          "batchSize": 32, "window": 16, "burnIn": 8, "tactileDimension": 64, "visualDimension": VISUAL_DIM,
                          "recurrentDimension": 128, "lossWeights": WEIGHTS},
              "trainingPrevalence": prevalence, "history": history}
    seeds = [torch.Generator().manual_seed(args.seed + d) for d in (1, 11)]
    for step in range(1, args.epochs + 1):
        # Each modality's sketches remain independent of the other modality and batch ordering.
        train_seeds = [int(torch.randint(0, 2**31, (), generator=rng)) for rng in seeds]
        train = run_epoch(model, loaders["train"], weights, regularizer, train_seeds, optimizer)
        validation = run_epoch(model, loaders["validation"], weights, regularizer, (args.seed + 3, args.seed + 13))
        history.append({"epoch": step, "train": train, "validation": validation})
        write_json(args.output / "training.json", report)
        print(f"Epoch {step:02d} | {train['decisionsPerSecond']:.0f} decisions/s | "
              f"validation tactile {validation['predictionLoss']:.5f}, visual {validation['visualPredictionLoss']:.5f}",
              flush=True)
    model.eval().requires_grad_(False)
    report["test"] = run_epoch(model, loaders["test"], weights, regularizer, (args.seed + 5, args.seed + 15))
    model_file = args.output / "visuotactile-model.pt"
    checkpoint.save({"kind": KIND, "version": 1, "model": model.state_dict(), "spatialConfig": config.describe(),
                     "run": report["options"], "sensorySchema": SCHEMA, "camera": CAMERA,
                     "provenance": dataset, "retinalSha256": sidecar.manifest["retinalSha256"]}, model_file)
    bayes_file = args.output / "visuotactile-bayes.pt"
    bayes = initialize_rows(model_file, dataset, representations(model, sidecar, splits["train"]),
                            representations(model, sidecar, splits["validation"]), seed=args.seed)
    bayes["provenance"]["retinalSha256"] = sidecar.manifest["retinalSha256"]
    bayes["provenance"]["spatialConfig"] = config.describe()
    checkpoint.save(bayes, bayes_file)
    report["fingerprints"] = {"dataset": dataset["sha256"], "retinal": sidecar.manifest["retinalSha256"],
                              "model": fingerprint(model_file), "bayes": fingerprint(bayes_file)}
    report["bayes"] = {key: bayes["provenance"][key] for key in ("trainingObservations", "calibrationObservations", "noiseVariance")}
    write_json(args.output / "training.json", report)


if __name__ == "__main__":
    main()
