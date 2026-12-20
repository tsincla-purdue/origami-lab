"""Sealed-sheet diagnostics, with whole sheets fixed before fitting either learner."""

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import chain
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .inspect35 import ROOT, digest, host, inputs, physical, run_sheet
from .inspection import EXPLORE, InspectionModel, shifted_field
from .retinal_data import CAMERA, decode_frame

TRAIN = (351, 352, 353)
TEST = (361, 362, 363, 364)
ARMS = ("off", "random", "learned", "continuous")


def summary(trace):
    rows = trace["rows"]
    measurements = defaultdict(list)
    counts = Counter()
    active = 0
    for r in rows:
        if r.get("partial"):
            counts["partial"] += 1
            continue
        active += int(r["active"])
        if r.get("censored"):
            counts["censored"] += 1
        sel = r["selector"]
        if trace["mode"] == "learned" and sel["legal"] and sel["examples"] >= 8:
            counts["eligible"] += 1
            # A zero-benefit selector with the same draw would switch only during exploration.
            counts["nonzeroPreference"] += int(sel["probability"] > EXPLORE / 2)
            counts["differentFromZero"] += int(
                (sel["draw"] < EXPLORE / 2) != r["choice"]["action"].endswith("Inspect")
            )
        if r["choice"]["action"] == "beginInspect":
            counts["entries"] += 1
        if "forecast" not in r:
            continue
        f = r["forecast"]
        counts["blind"] += int(not r["visible"])
        counts[r["outcome"] or "no verdict"] += 1
        counts["available" if f["available"] else "absent"] += 1
        label = trace["evidence"]["labels"][r["M"] - 1]
        for group in (
            "all" if f["gain"] is not None else "noLocal",
            "action/" + r["choice"]["action"],
            "hand/" + r["mode"],
            "depth/" + str(label["depth"]),
            "change/" + str(label["change"]),
            "return" if r["returned"] else "direct" if r["visible"] else "blind",
        ):
            if f["gain"] is not None or group == "noLocal":
                measurements[group].append(f)
        ranking = r.get("ranking")
        if ranking:
            counts["ranked"] += 1
            for k in ("ordinary", "shifted", "blank"):
                counts["different/" + k] += int(ranking["local"] != ranking[k])

    groups = {}
    for name, forecasts in measurements.items():
        result = {
            "n": len(forecasts),
            "wide": mean(f["losses"][0] for f in forecasts),
            "local": mean(f["losses"][1] for f in forecasts),
            "gain": None if name == "noLocal" else mean(f["gain"] for f in forecasts),
        }
        for key in ("shifted", "shuffled"):
            delta = [f["controls"][key] - f["losses"][1] for f in forecasts if key in f["controls"]]
            result[key] = {"n": len(delta), "advantage": mean(delta) if delta else None}
        groups[name] = result
    n = trace["B"]
    return {
        "sheet": trace["seed"],
        "B": n,
        "M": trace["M"],
        "I": trace["I"],
        "active": active,
        "activeFraction": active / n if n else None,
        "counts": counts,
        "groups": groups,
        "gainPerChoice": sum(f["gain"] for f in measurements["all"]) / n if n else None,
    }


def strata(s):
    # Prespecified bins, never use the losses to pair observations.
    return (s["I"] // 4, s["active"] // 8)


def contrasts(sheets):
    matches = []
    for sheet in sheets:
        a, b = sheet["learned"], sheet["random"]
        if strata(a) == strata(b):
            matches.append({"sheet": a["sheet"], "difference": a["gainPerChoice"] - b["gainPerChoice"]})
    values = [m["difference"] for m in matches]
    return {
        "matched": matches,
        "unmatched": len(sheets) - len(matches),
        "mean": mean(values) if values else None,
        "range": [min(values), max(values)] if values else None,
    }


def probe_script(seed):
    # Evaluator cases only. Vary fold and sampling positions by sheet.
    x = (seed % 7) * 0.015
    script = [
        {"action": "beginDrag", "at": {"x": 1, "y": 0}},
        {"action": "move", "at": {"x": x, "y": 0}},
        {"action": "release"},
    ]
    for base in (-0.28, -0.04, -0.01, 0.0, 0.01, 0.04, 0.22, 0.49, 0.51, 0.8, 1.3):
        at = {"x": base + x / 2, "y": 0.2 + (seed % 5) * 0.11}
        script.extend(
            [
                {"action": "move", "at": at},
                {"action": "beginInspect"},
                {"action": "beginTrace", "at": at},
                {"action": "release"},
            ]
        )
    return script


def register(vision, frame):
    grid = vision.grid - frame.offsets.reshape(-1, 1, 1, 2) / 32
    return F.grid_sample(
        frame.pixels[:, None].float() / 255, grid, align_corners=False, padding_mode="border"
    ).mean(0)


def features(vision, raw, wide, motor):
    frame = decode_frame(raw)
    _, field = vision(frame)
    registered = register(vision, frame)
    global_pixels = register(vision, decode_frame(wide))
    center = vision.grid.new_tensor([motor["x"] - CAMERA["minX"], CAMERA["maxY"] - motor["y"]])
    grid = vision.grid / 8 + center * (2 / CAMERA["extent"]) - 1
    crop = F.grid_sample(global_pixels[None], grid[None], align_corners=False)
    return {
        "wide": global_pixels.flatten(),
        "enlarged": crop.flatten(),
        "pixels": registered.flatten(),
        "field": field.flatten(),
        "pooled": F.avg_pool2d(field, 4).flatten(),
        "shifted": shifted_field(field).flatten(),
        "blank": torch.zeros(1),
    }


def geometry_key(facets):
    """Canonical for these convex single-fold probes. Snap coordinates to a 1e-9 grid."""
    layers = []
    for facet in facets:
        vertices = sorted((round(p["x"] * 1e9), round(p["y"] * 1e9)) for p in facet["poly"])
        transform = tuple(round(facet["transform"][k] * 1e9) for k in "abcdef")
        layers.append((facet["z"], vertices, transform))
    return digest(sorted(layers))


def probe_sheet(vision, seed):
    script = probe_script(seed)
    with host(seed, len(script), 32768) as send:
        send("reset")
        examples = []
        for choice in script:
            r = send("choose", choice=choice)
            if choice["action"] == "move":
                wide, motor = r["wide"], r["observation"]["motor"]
            elif choice["action"] == "beginInspect":
                patch = r["local"]
            elif choice["action"] == "beginTrace":
                contact = r["observation"]["readings"][-1]["sense"]["contact"]
                examples.append((patch, wide, motor, contact))
        evidence = send("seal", probe=True)
        if evidence["replay"] != "verified":
            raise ValueError("Unverified diagnostic sheet")
    return geometry_key(evidence["geometry"]), [
        (features(vision, patch, wide, motor), [float(c is not None), float(c == "edge")])
        for patch, wide, motor, c in examples
    ]


def representation(data):
    vision = physical(data, 0).model.vision
    # Group the realized folds before any probe fit. Give the whole group to training
    # if it contains a training sheet. Never move sheets in the acquisition experiment.
    groups = defaultdict(list)
    examples, shapes = {}, {}
    for seed in (*TRAIN, *TEST):
        shapes[seed], examples[seed] = probe_sheet(vision, seed)
        groups[shapes[seed]].append(seed)
    seen = {shapes[s] for s in TRAIN}
    overlap = tuple(s for s in TEST if shapes[s] in seen)
    unseen = tuple(seed for seed in TEST if seed not in overlap)
    if not unseen:
        raise ValueError("No geometry-disjoint test sheets")

    def partition(seeds):
        points = list(chain.from_iterable(examples[s] for s in seeds))
        labels = torch.tensor([v for _, v in points], dtype=torch.double)
        contact, edge = labels.sum(0).int().tolist()
        counts = {
            "seeds": seeds,
            "sheets": len(seeds),
            "points": len(points),
            "shapes": len({shapes[s] for s in seeds}),
            "positive": {"contact": contact, "edge": edge},
        }
        return counts, points, labels

    def evaluate(training, testing):
        train_counts, train, y = partition(training)
        test_counts, test, truth = partition(testing)
        return {"train": train_counts, "test": test_counts, "probes": fit_probes(train, test, y, truth)}

    return {
        "geometryGroups": list(groups.values()),
        "geometryDisjoint": evaluate(TRAIN + overlap, unseen),
        "originalSeedSplit": evaluate(TRAIN, TEST),
        "exploratoryTrainingFixed": evaluate(TRAIN, unseen),
    }


def fit_probes(train, test, y, truth):
    probes = {}
    # Dual ridge. Centering, normalization and intercept are fitted on training sheets only.
    for key in train[0][0]:
        # Perturb the test input only. Fitting on a fixed permutation would undo the control.
        train_key = "field" if key == "shifted" else key
        x = torch.stack([f[train_key] for f, _ in train] + [f[key] for f, _ in test]).double()
        x -= x[: len(train)].mean(0)
        x /= x[: len(train)].norm(dim=1).mean().clamp_min(1e-8)
        a, b = x[: len(train)], x[len(train) :]
        fit = torch.linalg.solve(a @ a.T + torch.eye(len(a)), y - y.mean(0))
        pred = (b @ a.T @ fit + y.mean(0)).clamp(0, 1)
        probes[key] = dict(zip(("contactMSE", "edgeMSE"), (pred - truth).square().mean(0).tolist()))
    return probes


def branch_check(data, trace, model):
    """First free disagreement per sheet. No selection on the realized losses."""
    prefix = []
    for row in trace["rows"]:
        r = row.get("ranking")
        if r and r["local"] != r["ordinary"]:
            record = {"at": row["B"], "scores": {}}
            for arm in ("ordinary", "local", "shifted", "blank"):
                action = r["candidates"][r[arm]]
                script = prefix + [action]
                branch, _ = run_sheet(
                    data, trace["seed"], len(script), "script", deepcopy(model), learn=False, script=script
                )
                end = branch["rows"][-1]
                if any(end[k] != row[k] for k in ("wideBefore", "localBefore", "motor", "mode")):
                    raise ValueError("Diagnostic branches disagree before action")
                if arm == "ordinary" and (end["touch"] != row["touch"] or end["forecast"] != row["forecast"]):
                    raise ValueError("Scripted branch did not reproduce ordinary evidence")
                record["scores"][arm] = {
                    "index": r[arm],
                    "action": action,
                    "localMSE": end["forecast"]["losses"][1],
                    "wideMSE": end["forecast"]["losses"][0],
                }
            return record
        prefix.append(row["choice"])
    return None


def compare(data, budget, example=None):
    if set(TRAIN) & set(TEST):
        raise ValueError("Repeated sheet across partitions")
    model = InspectionModel()
    training = []
    for seed in TRAIN:
        t, _ = run_sheet(data, seed, budget, "random", model)
        training.append(summary(t))
    test = []
    for seed in TEST:
        group = {}
        prefix = []
        for mode in ARMS:
            t, _ = run_sheet(data, seed, budget, mode, deepcopy(model), learn=False)
            if t["B"] != budget:
                raise ValueError("Unmatched choice budgets")
            physical_rows = [(r["choice"], r["touch"], r["wide"]) for r in t["rows"] if "touch" in r]
            if mode == "off":
                prefix = physical_rows
            elif prefix[: len(physical_rows)] != physical_rows:
                raise ValueError("Acquisition changed ordinary physical play")
            group[mode] = summary(t)
            if mode == "learned":
                group[mode]["branch"] = branch_check(data, t, model)
                if example is not None and seed == TEST[0]:
                    t["lineage"] = digest([t["parent"], TRAIN, seed, budget, mode])
                    with example.open("x") as out:
                        json.dump(t, out, allow_nan=False)
        test.append(group)
    pooled = {}
    for mode in ARMS:
        values = [s[mode] for s in test]
        windows = [s["groups"]["all"] for s in values if "all" in s["groups"]]
        n = sum(w["n"] for w in windows)
        means = {k: sum(w["n"] * w[k] for w in windows) / n if n else None for k in ("wide", "local", "gain")}
        for k in ("shifted", "shuffled"):
            count = sum(w[k]["n"] for w in windows)
            means[k] = sum(w[k]["n"] * (w[k]["advantage"] or 0) for w in windows) / count if count else None
        per_sheet = [x["gainPerChoice"] for x in values]
        pooled[mode] = {
            "errors": means,
            "rangePerChoice": [min(per_sheet), max(per_sheet)],
            "available": sum(x["counts"]["available"] for x in values),
            "choices": sum(x["B"] for x in values),
            "gainPerChoice": mean(x["gainPerChoice"] for x in values),
        }
    return {
        "parent": digest(inputs(data)),
        "inputs": inputs(data),
        "train": TRAIN,
        "test": TEST,
        "training": training,
        "updates": model.heads[0].count,
        "valueUpdates": model.value.count,
        "sheets": test,
        "pooled": pooled,
        "learnedMinusRandom": contrasts(test),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--example", type=Path)
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare(args.data, args.budget, args.example)
    report["representation"] = representation(args.data)
    report["optics"] = json.loads(
        subprocess.check_output(["node", "scripts/inspection-optics.mjs"], cwd=ROOT)
    )
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(report["pooled"], report["learnedMinusRandom"])


if __name__ == "__main__":
    main()
