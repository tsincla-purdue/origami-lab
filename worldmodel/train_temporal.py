"""Train Stage 2 once on complete chronological histories and imagined action sequences."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from . import checkpoint
from .bayes_init import fingerprint
from .spatial_sensory import class_balance, grounding_loss
from .temporal import Belief, Forecast, KIND, Temporal, load_foundation
from .temporal_cache import gaps, load_cache, peak_rss, write_json

OBJECTIVES = {"A": .5, "B": .25, "C": .25}
TERMS = {"tactile": 1., "grounding": .25, "observer": .25, "visual": .25, "mode": .1}


def append_zero(value):
    return torch.cat((value, value.new_zeros((1, *value.shape[1:]))))


def pack_batch(episodes):
    observations = ("h", "field", "visual", "tactile", "motor", "available")
    transitions = ("actions", "touch", "senses", "applicable")
    data = {name: torch.cat([e[name] for e in episodes]) for name in observations}
    data.update({name: torch.cat([append_zero(e[name]) for e in episodes]) for name in transitions})
    offset = 0
    starts, lengths, spans = [], [], []
    for ep in episodes:
        n = len(ep["actions"])
        starts.append(offset)
        lengths.append(n)
        spans.extend((offset + max(start, 0), offset + end, complete) for start, end, complete in gaps(ep["available"]))
        offset += n + 1
    data.update(starts=starts, lengths=lengths, spans=spans,
                decisions=torch.cat([torch.arange(start, start + n) for start, n in zip(starts, lengths, strict=True)]))
    return data


def actual_beliefs(model, batch, *, correct=True):
    """Only missing runs require sequential inference. Visible observations reset the field exactly."""
    available = batch["available"]
    field = torch.where(available[:, None, None, None], batch["field"], 0.)
    actual = Belief(batch["h"], field, batch["motor"], available)
    missing = [(start, end - start - 1) for start, end, _ in batch["spans"] if end > start + 1]
    if not missing:
        return actual
    source, length = torch.tensor(missing).T
    field = actual.field[source]
    indices, values = [], []
    for step in range(int(length.max())):
        keep = length > step
        source, length, field = source[keep], length[keep], field[keep]
        at = source + step
        belief = Belief(actual.h[at], field, actual.motor[at], actual.observed[at])
        miss = model.transition(belief, batch["actions"][at], batch["touch"][at]).belief.field
        after = at + 1
        field = model.correct(miss, actual.h[after], batch["tactile"][after], actual.motor[after]) if correct else miss
        indices.append(after)
        values.append(field)
    return Belief(actual.h, actual.field.index_copy(0, torch.cat(indices), torch.cat(values)), actual.motor, actual.observed)


def roll_examples(model, actual, batch, starts, lengths):
    """Yield forecast batches for paths of known action length, with no outcomes as arguments."""
    if not len(starts):
        return
    state = actual[starts]
    for step in range(int(lengths.max())):
        if step:
            active = lengths > step
            starts, lengths, state = starts[active], lengths[active], state[active]
        at = starts + step
        output = model.transition(state, batch["actions"][at], batch["touch"][at] if not step else None)
        yield at, output, lengths == step + 1
        state = output.belief


def collect_predictions(steps):
    at, outputs, ends = zip(*steps, strict=True)
    belief = Belief(*(torch.cat([getattr(row.belief, name) for row in outputs])
                      for name in ("h", "field", "motor", "observed")))
    result = Forecast(belief, *(torch.cat([getattr(row, name) for row in outputs])
                               for name in ("tactile", "visual", "mode_logits")))
    return torch.cat(at), result, torch.cat(ends)


def short_paths(batch, generator):
    selected, lengths = [], []
    for start, n in zip(batch["starts"], batch["lengths"], strict=True):
        if n < 2:
            continue
        positions = torch.randperm(n - 1, generator=generator)[:16]
        limit = (n - positions).clamp(max=4)
        duration = 2 + (torch.rand(len(positions), generator=generator) * (limit - 1)).long()
        selected.append(start + positions)
        lengths.append(duration)
    if not selected:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty
    return torch.cat(selected), torch.cat(lengths)


def loss_terms(model, batch, predictions, scale, weights, endpoint_only=False):
    at, output, endpoints = predictions
    target = at + 1
    visible = batch["available"][target]
    if endpoint_only:
        visible = visible & endpoints
    visual_at = target[visible]
    n_visible = int(visible.sum())
    field = (output.belief.field[visible] - batch["field"][visual_at]).square()
    visual = (output.visual[visible] - batch["visual"][visual_at]).square()
    field_nmse = field.sum() / (max(n_visible, 1) * 2048 * scale["field"])
    visual_nmse = visual.sum() / (max(n_visible, 1) * 32 * scale["visual"])
    terms = {
        "tactile": (output.tactile - batch["tactile"][target]).square().mean(),
        "grounding": grounding_loss(model.base.sensory_decoder(output.tactile), batch["senses"][at],
                                    batch["applicable"][at], weights),
        "observer": (output.belief.h - batch["h"][target]).square().mean() / scale["h"],
        "visual": .5 * (field_nmse + visual_nmse),
        "mode": F.cross_entropy(output.mode_logits, batch["motor"][target, 2:].argmax(-1)),
    }
    return terms, {"decisions": len(at), "visualTargets": n_visible,
                   "fieldNMSE": field_nmse.detach().item(), "embeddingNMSE": visual_nmse.detach().item()}


def forward(model, batch, scale, weights, generator):
    actual = actual_beliefs(model, batch)
    at = batch["decisions"]
    genuine = (at, model.transition(actual[at], batch["actions"][at], batch["touch"][at]),
               torch.ones_like(at, dtype=torch.bool))
    yield "A", *loss_terms(model, batch, genuine, scale, weights), len(at)
    starts, lengths = short_paths(batch, generator)
    if len(starts):
        samples = collect_predictions(roll_examples(model, actual, batch, starts, lengths))
        yield "B", *loss_terms(model, batch, samples, scale, weights), len(starts)
    anchored = [(start, end - start) for start, end, complete in batch["spans"] if complete]
    if anchored:
        starts, lengths = torch.tensor(anchored).T
        samples = collect_predictions(roll_examples(model, actual, batch, starts, lengths))
        yield "C", *loss_terms(model, batch, samples, scale, weights, endpoint_only=True), len(starts)


def grad_report(model, contributions):
    dynamics = tuple(model.dynamics.parameters())
    correction = (*model.dynamics.correction.parameters(), *model.dynamics.correction_delta.parameters())
    key = {id(parameter) for parameter in correction}
    result = {}
    for name, loss in contributions.items():
        grads = torch.autograd.grad(loss, dynamics, retain_graph=True, allow_unused=True)
        squares = [(id(p) in key, float(g.detach().square().sum())) for p, g in zip(dynamics, grads, strict=True)
                   if g is not None]
        result[name] = {"dynamicsNorm": sum(value for _, value in squares) ** .5,
                        "correctionNorm": sum(value for relevant, value in squares if relevant) ** .5}
    return result


def epoch(model, episodes, scale, weights, generator, optimizer=None, instrument=False, batch_size=6):
    model.train(optimizer is not None)
    order = torch.randperm(len(episodes), generator=generator).tolist() if optimizer else list(range(len(episodes)))
    result = {}
    started = perf_counter()
    measurements, actual_decisions, collate_seconds = None, 0, 0.
    with torch.set_grad_enabled(optimizer is not None):
        for first in range(0, len(order), batch_size):
            packed_at = perf_counter()
            batch = pack_batch([episodes[i] for i in order[first:first + batch_size]])
            collate_seconds += perf_counter() - packed_at
            actual_decisions += len(batch["decisions"])
            components = {}
            for name, values, counts, examples in forward(model, batch, scale, weights, generator):
                count, visible = counts["decisions"], counts["visualTargets"]
                row = result.setdefault(name, {"examples": 0, "decisions": 0, "visualTargets": 0,
                                               "fieldNMSE": 0., "embeddingNMSE": 0., **dict.fromkeys(TERMS, 0.)})
                row["examples"] += examples
                row["decisions"] += count
                row["visualTargets"] += visible
                for key in ("fieldNMSE", "embeddingNMSE"):
                    row[key] += counts[key] * visible
                for key, loss in values.items():
                    row[key] += loss.detach().item() * (visible if key == "visual" else count)
                components[name] = OBJECTIVES[name] * sum(TERMS[key] * loss for key, loss in values.items())
            total = sum(components.values())
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite temporal objective.")
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                if instrument and not measurements:
                    measurements = grad_report(model, components)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.dynamics.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
    for row in result.values():
        for name in (*TERMS, "fieldNMSE", "embeddingNMSE"):
            count = row["visualTargets"] if name in ("visual", "fieldNMSE", "embeddingNMSE") else row["decisions"]
            row[name] = row[name] / count if count else None
    return {"terms": result, "actualDecisions": actual_decisions,
            "examplesPerSecond": actual_decisions / (perf_counter() - started),
            "batchingSeconds": collate_seconds, "peakResidentBytes": peak_rss(),
            "firstBatchWeightedGradients": measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "foundation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Use positive epoch and thread counts.")
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    base = load_foundation(args.foundation)
    torch.manual_seed(args.seed)
    model = Temporal(base)
    data = load_cache(args.cache, args.foundation)
    sources = {**data["provenance"], "cache": fingerprint(args.cache)}
    training, validation = (data["splits"][name] for name in ("train", "validation"))
    scale = data["variance"]
    weights, prevalence = class_balance([(ep["senses"], ep["applicable"]) for ep in training])
    with torch.no_grad():
        tactile = torch.cat([ep["tactile"][1:] for ep in validation])
        fixed_grounding = grounding_loss(base.sensory_decoder(tactile), torch.cat([ep["senses"] for ep in validation]),
                                        torch.cat([ep["applicable"] for ep in validation]), weights).item()
    optimizer = torch.optim.AdamW(model.dynamics.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(args.seed + 1)
    report = {"provenance": sources, "variance": scale, "cacheBytes": args.cache.stat().st_size,
              "options": {"seed": args.seed, "epochs": args.epochs, "threads": args.threads, "batchEpisodes": 6,
                          "shortRolloutsPerEpisode": 16, "lr": .001, "terms": TERMS, "objectives": OBJECTIVES},
              "validationActualGrounding": fixed_grounding, "trainingPrevalence": prevalence}
    if args.benchmark:
        report["pilot"] = epoch(model, training[:12], scale, weights, rng, optimizer, instrument=True)
        write_json(args.output / "benchmark.json", report)
        print(report["pilot"], flush=True)
        return
    history = []
    for step in range(1, args.epochs + 1):
        train = epoch(model, training, scale, weights, rng, optimizer, instrument=step == 1 or step % 5 == 0)
        valid = epoch(model, validation, scale, weights, torch.Generator().manual_seed(args.seed + 2))
        row = {"epoch": step, "train": train, "validation": valid}
        history.append(row)
        write_json(args.output / f"epoch-{step:02d}.json", row)
        print(f"Epoch {step:02d} | {train['examplesPerSecond']:.0f} decisions/s | "
              f"validation A tactile {valid['terms']['A']['tactile']:.5f} | "
              f"C visual {valid['terms']['C']['visual']:.5f}", flush=True)
    target = args.output / "temporal-model.pt"
    checkpoint.save({"kind": KIND, "version": 1, "provenance": sources, "variance": scale,
                     "options": report["options"], "dynamics": model.dynamics.state_dict()}, target)
    write_json(args.output / "training.json", {**report, "epochs": history, "checkpoint": fingerprint(target)})


if __name__ == "__main__":
    main()
