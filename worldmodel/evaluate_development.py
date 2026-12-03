"""Causal motor measurements, fixed predictive evaluation and paired factorial contrasts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from . import checkpoint
from .bayes import Posterior
from .bayes_init import KIND, fingerprint
from .dataset import load
from .development_metrics import episode_metrics, totals_with_rates
from .diagnostic_development import Diagnostic
from .evaluate_curiosity import FixedEvaluation, behavior, measure_delta
from .motor import KIND as MOTOR_KIND, restore as restore_motor
from .prepare_development import write_json
from .train_motor import epoch as motor_epoch, guide_ranges

CELLS = ("P0M0", "P1M0", "P0M1", "P1M1")


def contrasts(cells):
    a, b, c, d = (cells[key] for key in CELLS)
    subtract = lambda right, left: right - left if right is not None and left is not None else None
    p0, p1, m0, m1 = subtract(b, a), subtract(d, c), subtract(c, a), subtract(d, b)
    return {"perceptionAtM0": p0, "perceptionAtM1": p1, "motorAtP0": m0, "motorAtP1": m1,
            "meanPerceptionEffect": (p0 + p1) / 2 if p0 is not None and p1 is not None else None,
            "meanMotorEffect": (m0 + m1) / 2 if m0 is not None and m1 is not None else None,
            "interaction": subtract(p1, p0)}


def factorial(lifetimes, selection, expected_episodes):
    blocks = {}
    for life in lifetimes:
        if life["selection"] == selection and len(life["episodes"]) == expected_episodes:
            blocks.setdefault(life["seed"], {})[life["perception"] + life["motor"]] = life["total"]
    matched = {seed: cells for seed, cells in blocks.items() if set(cells) == set(CELLS)}
    if not matched:
        return {"matchedBlocks": [], "outcomes": {}}
    keys = next(iter(matched.values()))["P0M0"].keys()
    outcomes = {}
    for key in keys:
        rows = []
        for seed, block in matched.items():
            cells = {cell: block[cell][key] for cell in CELLS}
            rows.append({"seed": seed, "cells": cells, **contrasts(cells)})
        means = {}
        for cell in CELLS:
            values = [row["cells"][cell] for row in rows]
            means[cell] = sum(values) / len(values) if all(value is not None for value in values) else None
        outcomes[key] = {"cellMeans": means, "blocks": rows, **contrasts(means)}
    return {"matchedBlocks": list(matched), "outcomes": outcomes}


def episode_report(root, entry, config):
    directory = root / entry["directory"]
    observed = json.loads((directory / "projected.json").read_text(encoding="utf-8"))
    log = json.loads((directory / "worldmodel.json").read_text(encoding="utf-8"))
    stats = episode_metrics(observed)
    legacy = behavior(directory, {"motorBin": .25, "intensityBin": .1})
    stats.update(foldAttempts=legacy["foldAttempts"], marks=legacy["marksMade"], motorCommands=entry["motorCommands"],
                 acceptedFolds=legacy["acceptedMaterialTransformations"].get("fold", 0),
                 openings=legacy["acceptedMaterialTransformations"].get("unfold", 0))
    stats.update({mode + "ProximityIncreases": changes["increase"]["count"]
                  for mode, changes in stats["proximityChanges"].items()})
    bouts = []
    sources = Counter()
    selected, continuations, offered, free = 0, 0, 0, 0
    for item in log["decisions"]:
        source = item.get("proposalSource", "random-primitive" if item["randomExploration"] else "intrinsic-primitive")
        free += item.get("freeDecision", True)
        offered += item.get("learnedProposalsOffered", 0)
        if not item.get("complete"):
            continue
        sources[source] += 1
        if item.get("learnedBoutInitiator"):
            selected += 1
            bouts.append(1)
        if item.get("learnedContinuation"):
            if not bouts:
                raise ValueError("A continuation requires a preceding learned selection.")
            continuations += 1
            bouts[-1] += 1
    if bouts and max(bouts) > config["maxBout"]:
        raise ValueError("Learned bout exceeded its primitive budget.")
    if len(observed) > config["decisions"] or stats["motorCommands"] > config["maxCommands"]:
        raise ValueError("An episode exceeded its motor budget.")
    if sum(sources.values()) != entry["completedDecisions"]:
        raise ValueError("Play decisions and checkpoint experience disagree.")
    stats.update(freeDecisions=free, learnedProposalsOffered=offered, learnedProposalsSelected=selected,
                 learnedContinuations=continuations, learnedBouts=len(bouts),
                 intrinsicDecisions=sum(count for label, count in sources.items() if label.startswith("intrinsic-")),
                 randomDecisions=sum(count for label, count in sources.items() if label.startswith("random-")),
                 learnedBoutLengthHistogram=dict(Counter(bouts)), sources=dict(sources))
    return {**entry, "sensorimotor": stats, "behavior": legacy}


def evaluate(path):
    root = path.parent
    manifest = json.loads(path.read_text(encoding="utf-8"))
    config, assets = manifest["config"], manifest["assets"]
    if fingerprint(config["diagnostic"]) != manifest["diagnosticFingerprint"]:
        raise ValueError("Diagnostic corpus changed.")
    done = all(len(life["episodes"]) == config["episodes"] for life in manifest["lifetimes"]
               if life["selection"] != "motor-only")
    diagnostic = Diagnostic(config["diagnostic"])
    corpora = {key: load(assets["plan"]["corpora"][source]["path"]) for key, source in
               (("P0", "original"), ("P1", "guided"))}
    for key, source in (("P0", "original"), ("P1", "guided")):
        if corpora[key][0]["sha256"] != assets["plan"]["corpora"][source]["sha256"]:
            raise ValueError("Changed training/reference corpus.")
    mask = Path(assets["plan"]["corpora"]["guidedRanges"]["path"])
    if fingerprint(mask) != assets["plan"]["corpora"]["guidedRanges"]["sha256"]:
        raise ValueError("Changed motor supervision mask.")
    ranges = guide_ranges(mask, *corpora["P1"])
    lifetimes, diagnostics, motor_reports = [], [], []
    for block in assets["blocks"]:
        seed = block["seed"]
        matching = [life for life in manifest["lifetimes"] if life["seed"] == seed]
        if not matching:
            continue
        saved_motor = checkpoint.load(block["motor"]["path"], MOTOR_KIND)
        if fingerprint(block["motor"]["path"]) != block["motor"]["sha256"]:
            raise ValueError("Changed motor model.")
        if saved_motor["provenance"]["trainingCorpus"] != corpora["P1"][0]["sha256"]:
            raise ValueError("Motor repertoire must come from the guided training corpus.")
        motor_scores = None
        if done:
            test_episodes = corpora["P1"][1]["test"]
            motor_scores = motor_epoch(restore_motor(saved_motor), test_episodes, ranges, list(range(len(test_episodes))), 8)
        motor_reports.append({**saved_motor["provenance"], "seed": seed, "teacherForcedTest": motor_scores})
        for condition in ("P0", "P1"):
            trained_input, prior_input = (block["perception"][condition][key] for key in ("model", "bayes"))
            if any(fingerprint(record["path"]) != record["sha256"] for record in (trained_input, prior_input)):
                raise ValueError("Changed perceptual model or Bayesian initialization.")
            trained = checkpoint.load(trained_input["path"], "clydie-wm-trained")
            initialized = checkpoint.load(prior_input["path"], KIND)
            data, split = corpora[condition]
            if (initialized["provenance"]["base"] != trained_input["sha256"]
                    or initialized["provenance"]["dataset"] != data["sha256"]
                    or trained["provenance"]["sha256"] != data["sha256"]):
                raise ValueError("Perceptual model, training corpus and posterior must match.")
            recipe = (trained["modelConfig"], {key: value for key, value in trained["run"].items()
                                               if key not in ("dataset", "output")})
            if condition == "P0":
                original_recipe = recipe
            elif recipe != original_recipe:
                raise ValueError("The two perceptual models require matching architecture and training settings.")
            model = checkpoint.restore_model(trained)
            fixed = FixedEvaluation(model, trained, split, initialized, done)
            diag = diagnostic.report(model, trained, seed, done)
            diagnostics.append({"seed": seed, "perception": condition, **diag})
            standard = ({"posterior": Posterior(initialized["posterior"])} if config["mechanism"] != "disagreement"
                        else {"ensemble": trained["ensemble"]})
            shared_probe = diagnostic.online_probe(model, trained, initialized, standard) if done else None
            shared_before = shared_probe(standard) if shared_probe else None
            for life in (life for life in matching if life["perception"] == condition):
                isolated = life["selection"] == "motor-only"
                use_bayes = config["mechanism"] != "disagreement" and not isolated
                predictor = {"posterior": Posterior(initialized["posterior"])} if use_bayes else {"ensemble": trained["ensemble"]}
                baseline = fixed.run("validation", **predictor) if not isolated else None
                rows = []
                for entry in life["episodes"]:
                    row = episode_report(root, entry, config)
                    saved_path = root / entry["checkpoint"]
                    if fingerprint(saved_path) != entry["checkpointFingerprint"]:
                        raise ValueError("Changed lifetime checkpoint.")
                    kind = ("clydie-wm-bayes-play" if use_bayes else
                            "clydie-wm-continual" if config["continual"] and not isolated else "clydie-wm-frozen-play")
                    saved = checkpoint.load(saved_path, kind)
                    motor_hash = block["motor"]["sha256"] if life["motor"] == "M1" else None
                    if (saved["base"] != trained_input["sha256"] or saved["executed"] != entry["cumulativeExperienceCount"]
                            or saved["settings"].get("motorFingerprint") != motor_hash):
                        raise ValueError("Lifetime checkpoint does not match its assigned sensors, motor model or exposure.")
                    if use_bayes:
                        posterior = Posterior(saved["posterior"])
                        if (saved["initialized"] != prior_input["sha256"] or posterior.count != entry["posteriorObservationCount"]
                                or posterior.count != posterior.initial_count + saved["executed"]):
                            raise ValueError("Posterior and primitive experience are inconsistent.")
                        predictor = {"posterior": posterior}
                    elif kind == "clydie-wm-continual":
                        predictor = {"ensemble": saved["ensemble"]}
                    if baseline:
                        validation = fixed.run("validation", **predictor)
                        row.update(validation=validation, validationChange=measure_delta(validation, baseline))
                    rows.append(row)
                test = None
                if done and rows and not isolated:
                    baseline_predictor = ({"posterior": Posterior(initialized["posterior"])} if use_bayes
                                          else {"ensemble": trained["ensemble"]})
                    before, after = fixed.run("test", **baseline_predictor), fixed.run("test", **predictor)
                    test = {"before": before, "after": after, "change": measure_delta(after, before)}
                total = totals_with_rates([row["sensorimotor"] for row in rows])
                for key in ("contactDiversity", "workspaceCellsOf576", "distinctTactileEventSequences"):
                    total["meanEpisode" + key[0].upper() + key[1:]] = (
                        sum(row["behavior"][key] for row in rows) / len(rows) if rows else None)
                total["repeatedUnsuccessfulActions"] = sum(row["behavior"]["repeatedUnsuccessfulActions"] for row in rows)
                shared_test = None
                if shared_probe and rows and not isolated:
                    after = shared_probe(predictor)
                    change = after["meanSharedTargetMse"] - shared_before["meanSharedTargetMse"]
                    shared_test = {"before": shared_before, "after": after, "meanSharedTargetMseChange": change}
                    total.update(sharedDiagnosticMse=after["meanSharedTargetMse"], sharedDiagnosticMseChange=change)
                lifetimes.append({**life, "episodes": rows, "total": total, "validationBefore": baseline,
                                  "finalWithinRepresentationTest": test, "finalSharedDiagnostic": shared_test, "motorFingerprint": (
                                      block["motor"]["sha256"] if life["motor"] == "M1" else None)})
    return {
        "version": 1, "finalIncluded": done, "config": config, "diagnostic": {
            **diagnostic.provenance, "perception": diagnostics,
        },
        "motorTeacherForced": motor_reports, "lifetimes": lifetimes,
        "factorial": {selection: factorial(lifetimes, selection, config["episodes"]) for selection in ("curiosity", "random")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = evaluate(args.manifest)
    output = args.output or args.manifest.with_name("evaluation.json")
    write_json(output, result)
    print(f"Saved {output} ({sum(len(row['episodes']) for row in result['lifetimes'])} episodes).")


if __name__ == "__main__":
    main()
