"""Build matched, immutable perceptual and motor inputs for factorial runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from .bayes_init import fingerprint
from .train import DATASET, ROOT
from .train_motor import GUIDED

ASSETS = ROOT / "development-models"


def write_json(path, value):
    temporary = path.with_suffix(".next")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare(original, guided, output, seeds, epochs, head_epochs, motor_epochs, threads, jobs):
    output.mkdir(parents=True, exist_ok=True)
    if original.resolve() == guided.resolve():
        raise ValueError("Use distinct original and guided corpora.")
    guide = guided.with_name("guided-ranges.json")
    raw = [json.loads(path.read_text(encoding="utf-8")) for path in (original, guided)]
    if raw[1]["policy"] != "developmental-bouts-v1" or raw[0]["policy"] != "sensorimotor-bouts-v1":
        raise ValueError("The factorial input requires the original and developmental babbling corpora.")
    if raw[0]["splits"] != raw[1]["splits"] or [len(ep["transitions"]) for ep in raw[0]["episodes"]] != [
            len(ep["transitions"]) for ep in raw[1]["episodes"]]:
        raise ValueError("Match complete-episode partitions and decision budgets across corpora.")
    corpus = {key: {"path": str(path.resolve()), "sha256": fingerprint(path)} for key, path in
              (("original", original), ("guided", guided), ("guidedRanges", guide))}
    del raw
    plan = {"seeds": seeds, "epochs": epochs, "headEpochs": head_epochs, "motorEpochs": motor_epochs,
            "threads": threads, "corpora": corpus}
    plan_path = output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Training input or budget changed. Choose a fresh assets directory.")
    else:
        write_json(plan_path, plan)

    def run(module, *options):
        subprocess.run([sys.executable, "-m", module, *(str(arg) for arg in options), "--threads", str(threads)],
                       check=True)

    def record(path):
        return {"path": str(path.resolve()), "sha256": fingerprint(path)}

    def block(seed):
        directory = output / str(seed)
        directory.mkdir(exist_ok=True)
        marker = directory / "block.json"
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            for asset in (saved["motor"], *(item[key] for item in saved["perception"].values() for key in ("model", "bayes"))):
                if fingerprint(asset["path"]) != asset["sha256"]:
                    raise ValueError(f"Changed prepared input: {asset['path']}.")
            return saved
        models = {}
        for condition, source in (("P0", original), ("P1", guided)):
            model = directory / f"{condition}.pt"
            bayes = directory / f"{condition}-bayes.pt"
            if not model.exists() or not model.with_suffix(".json").exists():
                run("worldmodel.train", "--dataset", source, "--output", model, "--seed", seed,
                    "--epochs", epochs, "--head-epochs", head_epochs)
            if not bayes.exists() or not bayes.with_suffix(".json").exists():
                run("worldmodel.bayes_init", "--dataset", source, "--model", model, "--output", bayes, "--seed", seed)
            models[condition] = {"model": record(model), "bayes": record(bayes)}
        motor = directory / "motor.pt"
        if not motor.exists() or not motor.with_suffix(".json").exists():
            run("worldmodel.train_motor", "--dataset", guided, "--output", motor, "--seed", seed, "--epochs", motor_epochs)
        result = {"seed": seed, "perception": models, "motor": record(motor)}
        write_json(marker, result)
        return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        blocks = list(pool.map(block, seeds))
    assets = {"version": 1, "plan": plan, "blocks": blocks}
    write_json(output / "assets.json", assets)
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=DATASET)
    parser.add_argument("--guided", type=Path, default=GUIDED)
    parser.add_argument("--output", type=Path, default=ASSETS)
    parser.add_argument("--seeds", default="17,18,19")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--head-epochs", type=int, default=20)
    parser.add_argument("--motor-epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    seeds = list(map(int, args.seeds.split(",")))
    if min(args.epochs, args.head_epochs, args.motor_epochs, args.threads, args.jobs) < 1 or len(set(seeds)) != len(seeds):
        parser.error("Use distinct seeds and positive training budgets.")
    prepare(args.original, args.guided, args.output, seeds, args.epochs, args.head_epochs, args.motor_epochs,
            args.threads, args.jobs)


if __name__ == "__main__":
    main()
