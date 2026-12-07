"""Evaluate offline horizons, natural and artificial visual gaps, and belief revision."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from . import checkpoint
from .bayes_init import fingerprint
from .observation import ACTIONS, MODES
from .spatial_sensory import TARGETS, sensory_statistics
from .temporal import KIND, restore
from .temporal_cache import EVENT_NAMES, load_cache, observe_cached, gap_records, write_json
from .train_temporal import actual_beliefs, pack_batch, roll_examples

HORIZON = 4
MODE_DIM = len(MODES)
FIELD_DIM = 8 * 16 * 16


class Metrics:
    def __init__(self):
        self.values = defaultdict(lambda: [0., 0])

    def add(self, name, values, mask):
        self.values[name][0] += values[mask].sum().item()
        self.values[name][1] += int(mask.sum())

    def report(self):
        return {key: {"count": n, "mean": total / n if n else None} for key, (total, n) in self.values.items()}


def source_indices(episode):
    rows = torch.arange(len(episode["available"]))
    return torch.cummax(torch.where(episode["available"], rows, -1), 0).values


def categories(ep, start, end, anchor):
    changed = torch.tensor([ep["scene"][i] != ep["scene"][j] for i, j in zip(anchor.tolist(), end.tolist(), strict=True)])
    known = (anchor >= 0) & ep["available"][end]
    transforms = F.pad(ep["transform"].long().cumsum(0), (1, 0))
    return {"all": torch.ones_like(known), "unchanged": known & ~changed, "changing": known & changed,
            "materialTransformation": (transforms[end] - transforms[start]) > 0, "unknownAppearance": ~known}


def tactile_metrics(prediction, target, decoded, senses, mask):
    mse = (prediction - target).square().mean(-1)
    errors = (decoded - senses).square().masked_fill(~mask, 0.)
    return {"tactileMSE": mse, "sharedDecoderMSE": errors.sum(-1) / mask.sum(-1).clamp_min(1)}


def visual_metrics(pred_visual, pred_field, visual, field):
    return {"visualEmbeddingMSE": (pred_visual - visual).square().mean(-1),
            "visualFieldMSE": (pred_field - field).square().flatten(1).mean(-1)}


def mode_metrics(logits, mode):
    return {"handModeError": (logits.argmax(-1) != mode).float(),
            "handModeCrossEntropy": F.cross_entropy(logits, mode, reduction="none")}


def summary_input(ep, source, horizon, anchor):
    actions = ep["actions"][source[:, None] + torch.arange(horizon)]
    counts = actions[..., :len(ACTIONS)].sum(1)
    positioned = actions[..., :3].any(-1)
    idx = torch.where(positioned, torch.arange(1, horizon + 1), 0).max(-1).values
    xy = torch.cat((ep["motor"][source, None, :2], actions[..., -2:]), 1)
    end = xy[torch.arange(len(idx)), idx]
    spatial = F.adaptive_avg_pool2d(ep["field"][anchor.clamp_min(0)], 4).flatten(1)
    duration = counts.new_full((len(idx), 1), horizon / HORIZON)
    return torch.cat((ep["h"][source], ep["visual"][anchor.clamp_min(0)], spatial, ep["motor"][source],
                      counts, duration, end, (anchor >= 0)[:, None], torch.ones_like(duration)), -1).double()


def train_summary(episodes):
    """Fit a single training-only ridge baseline from initial state and action summaries."""
    systems = {}
    count = defaultdict(int)
    for episode in episodes:
        last = source_indices(episode)
        for horizon in range(1, HORIZON + 1):
            if len(episode["actions"]) < horizon:
                continue
            start = torch.arange(len(episode["actions"]) - horizon + 1)
            end = start + horizon
            matrix = summary_input(episode, start, horizon, last[start])
            visible = episode["available"][end]
            mode = episode["motor"][end, 2:]
            target = {
                "tactileMode": torch.cat((episode["tactile"][end], mode), -1),
                "visual": torch.cat((episode["visual"][end[visible]], episode["field"][end[visible]].flatten(1)), -1),
            }
            for name, actual in target.items():
                design = matrix[visible] if name == "visual" else matrix
                gram, rhs = design.T @ design, design.T @ actual.double()
                if name in systems:
                    systems[name][0].add_(gram)
                    systems[name][1].add_(rhs)
                else:
                    systems[name] = [gram, rhs]
                count[name] += len(design)
    fitted = {}
    for key, (gram, rhs) in systems.items():
        ridge = torch.eye(len(gram), dtype=gram.dtype) * .1
        ridge[-1, -1] = 0
        fitted[key] = torch.linalg.solve(gram + ridge, rhs)
    return fitted, dict(count)


def horizon_report(model, training, test, *, fitted=None):
    summary, fit_count = train_summary(training) if fitted is None else fitted
    tables = defaultdict(lambda: defaultdict(Metrics))
    perceptual = defaultdict(list)
    for episode in test:
        batch = pack_batch([episode])
        states = actual_beliefs(model, batch)
        n = len(episode["actions"])
        latest = source_indices(episode)
        starts = torch.arange(n)
        for h, (at, pred, _) in enumerate(roll_examples(model, states, batch, starts, (n - starts).clamp(max=HORIZON)), 1):
            start, end = at - h + 1, at + 1
            visible = episode["available"][end]
            target = episode["tactile"][end]
            senses, mask = episode["senses"][at], episode["applicable"][at]
            actual_mode = episode["motor"][end, 2:].argmax(-1)
            current = latest[start]
            vf, v = episode["field"][end], episode["visual"][end]
            decoded = model.base.sensory_decoder.readout(pred.tactile)
            scores = {"temporal": {**tactile_metrics(pred.tactile, target, decoded, senses, mask),
                                    **mode_metrics(pred.mode_logits, actual_mode),
                                    **visual_metrics(pred.visual, pred.belief.field, v, vf)},
                      "persistence": visual_metrics(episode["visual"][current.clamp_min(0)],
                                                    episode["field"][current.clamp_min(0)], v, vf)}
            design = summary_input(episode, start, h, current)
            summary_touch, summary_mode = (design @ summary["tactileMode"]).float().split((64, MODE_DIM), -1)
            summary_v, summary_f = (design @ summary["visual"]).float().split((32, FIELD_DIM), -1)
            scores["actionSummary"] = {
                **tactile_metrics(summary_touch, target, model.base.sensory_decoder.readout(summary_touch), senses, mask),
                **mode_metrics(summary_mode, actual_mode), **visual_metrics(summary_v, summary_f.reshape_as(vf), v, vf)}
            if h == 1:
                visual_query = model.base.query_vision(episode["field"][at], episode["available"][at],
                                                      episode["motor"][at], episode["actions"][at])
                action = torch.cat((episode["actions"][at], episode["touch"][at], visual_query), -1)
                ref_touch, ref_visual = model.base.predict_both(episode["h"][at], action)
                ref_decoded = model.base.sensory_decoder.readout(ref_touch)
                scores["stage15"] = {**tactile_metrics(ref_touch, target, ref_decoded, senses, mask),
                                     "visualEmbeddingMSE": (ref_visual - v).square().mean(-1)}
                for key, values in {"targets": senses, "mask": mask, "temporal": decoded, "stage15": ref_decoded}.items():
                    perceptual[key].append(values)
            groups = categories(episode, start, end, current)
            if h == 1:
                groups["untouchedWithVision"] = episode["untouched"][at] & episode["available"][at]
                groups["restoredVision"] = ~episode["available"][at] & visible
                groups["bothEndpointsVisible"] = episode["available"][at] & visible
            for variant, measures in scores.items():
                for group, selection in groups.items():
                    for name, values in measures.items():
                        applicable = selection
                        if name.startswith("visual"):
                            applicable = applicable & visible
                            if variant == "persistence":
                                applicable = applicable & (current >= 0)
                            if variant == "stage15":
                                applicable = applicable & episode["available"][at]
                        tables[h][group].add(variant + "/" + name, values, applicable)
    readout = {name: sensory_statistics(torch.cat(perceptual["targets"]), torch.cat(perceptual[name]),
                                        torch.cat(perceptual["mask"])) for name in ("temporal", "stage15")}
    return {"summaryTrainingExamples": fit_count, "horizons": {
        h: {key: row.report() for key, row in rows.items()} for h, rows in tables.items()},
        "oneStepDecoder": readout}


def blackout(episode):
    """Keep visual frames outside any public dragging bout containing a move."""
    gripping = episode["motor"][:, 2 + MODES.index("dragging")].bool().tolist()
    actions = episode["actions"][:, ACTIONS.index("move")].bool()
    visible = episode["available"].clone()
    start = None
    for index, in_grip in enumerate([*gripping, False]):
        if in_grip and start is None:
            start = index
        elif not in_grip and start is not None:
            if actions[max(0, start - 1):index - 1].any():
                visible[start:index] = False
            start = None
    return visible


def gap_chunk(model, episode, blocked):
    visible = blackout(episode) if blocked else episode["available"]
    active = episode
    if blocked:
        # Computed from scratch with withheld visual evidence removed from the observer.
        active = {**episode, "available": visible, "h": observe_cached(model.base, episode, visible)}
    batch = pack_batch([active])
    actual = actual_beliefs(model, batch)
    uncorrected = actual_beliefs(model, batch, correct=False)
    gaps = [gap for gap in gap_records(episode, visible) if gap["complete"]]
    if not gaps:
        return []
    start = torch.tensor([gap["start"] for gap in gaps])
    end = torch.tensor([gap["end"] for gap in gaps])
    duration = end - start
    pred = model.transition(actual[end - 1], batch["actions"][end - 1], batch["touch"][end - 1])
    no_fix = model.transition(uncorrected[end - 1], batch["actions"][end - 1], batch["touch"][end - 1])
    visual, field = episode["visual"][end], episode["field"][end]
    estimates = {
        "persistence": visual_metrics(episode["visual"][start], episode["field"][start], visual, field),
        "evidenceConditioned": visual_metrics(pred.visual, pred.belief.field, visual, field),
        "observerWithoutFieldCorrection": visual_metrics(no_fix.visual, no_fix.belief.field, visual, field),
    }
    open_rows = {}
    for at, forecast, final in roll_examples(model, actual, batch, start, duration):
        terminal = at[final] + 1
        scores = visual_metrics(forecast.visual[final], forecast.belief.field[final],
                                episode["visual"][terminal], episode["field"][terminal])
        open_rows.update({t: {k: values[i].item() for k, values in scores.items()}
                          for i, t in enumerate(terminal.tolist())})
    result = []
    for i, gap in enumerate(gaps):
        result.append({"episode": episode["id"], **gap, "withheldAvailable": int(
            episode["available"][gap["start"] + 1:gap["end"]].sum()),
            "scores": {**{name: {key: value[i].item() for key, value in group.items()} for name, group in estimates.items()},
                       "openLoop": open_rows[gap["end"]]}})
    return result


def gap_report(model, episodes):
    report = {}
    for name in ("natural", "artificialBlackout"):
        rows = [row for ep in episodes for row in gap_chunk(model, ep, blocked=name == "artificialBlackout")]
        if name == "artificialBlackout":
            rows = [row for row in rows if row["withheldAvailable"] > 0]
        groups = defaultdict(list)
        for row in rows:
            length = row["decisions"]
            groups["all"].append(row)
            change = "changed" if row["changed"] else "unchanged"
            groups[change].append(row)
            groups[f"length/{length}"].append(row)
            group = "2-4" if length <= 4 else "5-8" if length <= 8 else "9+"
            groups[f"range/{group}/{change}"].append(row)
            if row["anyTransformation"]:
                groups["acceptedMaterialTransformation"].append(row)
        report[name] = {"count": len(rows), "groups": {key: {
            "count": len(items), "scores": {method: {metric: sum(row["scores"][method][metric] for row in items) / len(items)
                for metric in items[0]["scores"][method]} for method in items[0]["scores"]}}
            for key, items in groups.items()}, "trials": rows}
    return report


def prior_prediction(model, ep):
    states = actual_beliefs(model, pack_batch([ep]))
    start = torch.arange(len(ep["actions"]) - 1)
    forecast = model.transition(states[start], ep["actions"][start], ep["touch"][start])
    return states, start, forecast


def revision_report(model, validation, episodes):
    errors = []
    for ep in validation:
        _, start, forecast = prior_prediction(model, ep)
        errors.append((forecast.tactile - ep["tactile"][start + 1]).square().mean(-1))
    threshold = torch.quantile(torch.cat(errors), .75)
    groups = defaultdict(Metrics)
    for ep in episodes:
        states, start, forecast = prior_prediction(model, ep)
        current = start + 1
        target = current + 1
        # The same subsequent commanded action is forecast under both beliefs.
        # Both next queries are unavailable, isolating belief revision from a fresh memory lookup.
        without = model.transition(forecast.belief, ep["actions"][current])
        with_evidence = model.transition(states[current], ep["actions"][current])
        bins = {name: ep["events"][start, i] for i, name in enumerate(EVENT_NAMES)}
        bins["materialTransformation"] = ep["transform"][start]
        bins["restoredVision"] = ~ep["available"][start] & ep["available"][current]
        bins["withoutVision"] = ~ep["available"][current]
        latent_error = (forecast.tactile - ep["tactile"][current]).square().mean(-1)
        bins["aboveValidationTactileErrorQuartile"] = latent_error > threshold
        resistance = model.base.sensory_decoder.readout(forecast.tactile)[:, TARGETS.index("resistance")]
        bins["unexpectedResistance"] = bins["resistance"] & (resistance < .5)
        for name, condition in bins.items():
            for variant, output in (("prior", without), ("revised", with_evidence)):
                measures = tactile_metrics(output.tactile, ep["tactile"][target],
                    model.base.sensory_decoder.readout(output.tactile), ep["senses"][current], ep["applicable"][current])
                for key, error in measures.items():
                    groups[name].add(variant + "/" + key, error, condition)
                for key, error in visual_metrics(output.visual, output.belief.field, ep["visual"][target],
                                                 ep["field"][target]).items():
                    groups[name].add(variant + "/" + key, error, condition & ep["available"][target])
    return {"surpriseCriteria": {"validationTactileMSE75thPercentile": threshold.item(),
                                 "unexpectedResistanceProbabilityBelow": .5},
            **{name: value.report() for name, value in groups.items()}}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "foundation", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    model = restore(args.model, args.foundation)
    cached = load_cache(args.cache, args.foundation)
    saved = checkpoint.load(args.model, KIND)
    if saved["provenance"]["cache"] != fingerprint(args.cache):
        raise ValueError("Diagnostics require the cache used for the temporal run.")
    train, validation, test = (cached["splits"][name] for name in ("train", "validation", "test"))
    provenance = {**saved["provenance"], "temporal": fingerprint(args.model)}
    for name, build in (("horizons.json", lambda: horizon_report(model, train, test)),
                        ("gaps.json", lambda: gap_report(model, test)),
                        ("revision.json", lambda: revision_report(model, validation, test))):
        data = build()
        write_json(args.output / name, {"provenance": provenance, **data})
        print(f"Wrote {name}.", flush=True)


if __name__ == "__main__":
    main()
