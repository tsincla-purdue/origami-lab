"""Read only verified stopped copies. All optional exports go outside the lifetime."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from .autobiography import CONFIG as MEMORY, unpack
from .export_autobiography import stopped
from .lifetime_store import atomic_bytes, json_bytes
from .thought import CONFIG, QUESTIONS, Question, channels, digest, endpoint, inputs
from .thought_store import load
from .thought_ledger import cue_history


def freeze(state, db, out, seed):
    if state.get("stage33"):
        raise ValueError("Preselect sheets on the parent before activation")
    pool = unpack(state["stage31"])["pool"]
    sheets = sorted({m["sheet"] for m in pool.values()})
    order = sorted(sheets, key=lambda s: digest([seed, s]))
    chosen = sorted(order[: max(1, round(len(order) * CONFIG["heldFraction"]))])
    parent = db.execute("SELECT state_hash FROM ledger WHERE idx=?", (state["index"],)).fetchone()[0]
    plan = dict(
        schema=1, parent=parent, seed=seed, sheets=chosen, represented=len(sheets), digest=digest(chosen)
    )
    examples = []
    for m in pool.values():
        if m["sheet"] not in chosen:
            continue
        for q in QUESTIONS:
            pair = inputs(m, q, CONFIG)
            if pair:
                examples.append(
                    dict(
                        sheet=m["sheet"],
                        end=endpoint(m),
                        question=q,
                        input=pair[1].tolist(),
                        answer=m["target"][channels(q)[1]].tolist(),
                    )
                )
    plan["examples"] = digest(examples)
    atomic_bytes(out / "held.json", json_bytes(examples))
    atomic_bytes(out / "exclusions.json", json_bytes(plan))
    return plan


def evaluate(stage, directory):
    plan = json.loads((directory / "exclusions.json").read_bytes())
    examples = json.loads((directory / "held.json").read_bytes())
    if (
        plan["parent"] != stage["binding"]["parent"]["digest"]
        or stage["excluded"] != plan["sheets"]
        or digest(examples) != plan["examples"]
        or any(e["sheet"] not in stage["excluded"] for e in examples)
    ):
        raise ValueError("Held-out examples or exclusions disagree")
    results = {}
    for q in QUESTIONS:
        cases = [r for r in examples if r["question"] == q]
        model = Question(q, stage["config"], stage["models"][q])
        rms = None
        if cases:
            x = model.encode(torch.tensor([r["input"] for r in cases], dtype=torch.float32))
            y = torch.tensor([r["answer"] for r in cases], dtype=torch.double)
            rms = float((model.posterior.predict(x) - y).square().mean().sqrt())
        results[q] = dict(cases=len(cases), rms=rms)
    return dict(plan=plan, errors=results)


def baselines(rows):
    """Same first visits for all three estimators after the first observation."""
    results = {}
    for q in QUESTIONS:
        cases = [r for r in rows if r["learned"] and r["choice"]["question"] == q]
        if len(cases) < 2:
            results[q] = dict(cases=0, unscorable=len(cases))
            continue
        x = np.array([r["input"] for r in cases])
        k = channels(q)[0]
        x[:, : CONFIG["dimensions"][k]] /= CONFIG["scales"][k]
        y = np.array([r["answer"] for r in cases])
        mean = np.cumsum(y, axis=0)[:-1] / np.arange(1, len(y))[:, None]
        nearest = [y[np.argmin(np.sum((x[:i] - x[i]) ** 2, axis=1))] for i in range(1, len(x))]
        results[q] = dict(
            cases=len(cases) - 1,
            unscorable=1,
            posterior=float(np.sqrt(np.mean([r["rms"] ** 2 for r in cases[1:]]))),
            mean=float(np.sqrt(np.mean((mean - y[1:]) ** 2))),
            nearest=float(np.sqrt(np.mean((nearest - y[1:]) ** 2))),
        )
    return results


def read_episode(root, index, stage, out=None):
    ref = stage["archive"]
    if ref.get("gap"):
        return [], ref
    name = f"{index:08}.gz"
    try:
        data = (root / "thought-archive" / name).read_bytes()
        if len(data) != ref["bytes"] or sha256(data).hexdigest() != ref["digest"]:
            return [], dict(gap="hash mismatch")
        rows = [json.loads(raw) for raw in gzip.decompress(data).splitlines()]
        if [r["decision"] for r in rows] != list(range(stage["first"], stage["stop"])):
            return [], dict(gap="decision mismatch")
    except (OSError, EOFError, ValueError):
        return [], dict(gap="missing or corrupt")
    if out:
        atomic_bytes(out / name, data)
    return rows, dict(file=name, **ref)


def inspect_choices(values, recent, links, sample):
    """Prefer the committed eight-decision window. Preserve gaps in older archives."""
    for row in values:
        t = row["decision"]
        f = row["before"].get("F")
        if row["seed"]:
            links.clear()
        if row["choice"]:
            destination = row["choice"]["end"]
            if row["cycle"] and destination in links and t - links[destination] <= MEMORY["duration"]:
                sample["shortCycles"] += 1
            links[destination] = t
        p = row["physical"]
        if p["changed"]:
            # Older rows only recorded foreground checks. Unexamined
            # decisions remain explicit gaps, including across episode edges.
            coverage = row.get("recentCue")
            if coverage is None:
                checks = {
                    r["decision"]: r["compatible"]
                    for r in recent
                    if r["sheet"] == row["sheet"] and r["before"].get("F", {}).get("id") == f["id"]
                }
                coverage = cue_history(t, row["sheet"], checks)
            sample["changes"].append(
                dict(
                    decision=t,
                    source=f["end"],
                    depth=f["depth"],
                    matched=row["compatible"],
                    recentMatch=coverage["matched"],
                    recentCoverage=coverage,
                    direct=row.get("direct", row["reminder"]),
                    live=p["live"],
                    random=p["random"],
                    ordinary=p["ordinary"],
                    personal=p["personal"],
                    alternative=p["alternative"],
                    actual=p["actual"],
                    margin=p["margin"],
                    newMargin=p["alternativeMargin"],
                    resampled=any(r["physical"]["actual"] == p["alternative"] for r in recent),
                )
            )
        recent.append(row)


def archive(root, state, db, out=None):
    model = state["stage33"]
    binding = model["binding"]
    manifest = dict(schema=1, binding=binding, episodes=[], gaps=[])
    expected = binding["parent"]["decision"]
    totals, sheets, rows, threads = Counter(), defaultdict(Counter), [], []
    recent, links = deque(maxlen=MEMORY["duration"]), {}
    sample = dict(changes=[], shortCycles=0)
    for index, raw in db.execute(
        "SELECT idx,record FROM ledger WHERE idx>? ORDER BY idx", (binding["parent"]["generation"],)
    ):
        record = json.loads(raw)
        stage = record["stage33"]
        if (
            stage["binding"] != binding
            or stage["first"] != expected
            or stage["stop"] != record["decisions"]
            or stage["schema"] != CONFIG["schema"]
            or stage["counts"].get("ticks", 0) != stage["stop"] - expected
        ):
            raise ValueError("Noncontiguous or mismatched Stage 3.3 ledger")
        values, ref = read_episode(root, index, stage, out)
        if "gap" in ref:
            manifest["gaps"].append(index)
        manifest["episodes"].append(dict(generation=index, first=expected, stop=stage["stop"], **ref))
        expected = stage["stop"]
        if not manifest["gaps"]:
            if values and recent and values[0]["sheet"] != recent[-1]["sheet"]:
                recent.clear()
            inspect_choices(values, recent, links, sample)
            rows.extend(r for r in values if r["learned"])
        totals.update(stage["counts"])
        threads.extend(stage["threads"])
        sheet = sheets[stage["sheet"]]
        sheet.update(stage["counts"])
        behavior = record["behavior"]
        sheet.update({"action/" + k: v for k, v in behavior["actions"].items()})
        sheet.update(
            {
                "material/" + k: v
                for k, v in record["stage282"]["episodeCounts"].items()
                if isinstance(v, (float, int))
            }
        )
        sheet.update(
            captureSeconds=record["captureSeconds"],
            gripMoves=sum(behavior["gripContinuationMoves"]),
            traceDecisions=sum(behavior["traceBoutLengths"]),
        )
    for c in sheets.values():
        c["actionsUsed"] = sum(k.startswith("action/") and n > 0 for k, n in c.items())
        c["explorationRate"] = c["random"] / max(1, c["ticks"])
        c["captureThroughput"] = c["ticks"] / c["captureSeconds"] if c["captureSeconds"] else None
    checkpoint = model["observer"]["totals"]
    if (
        expected != state["decisions"]
        or totals.keys() != checkpoint.keys()
        or any(
            totals[k] != v if isinstance(v, int) else not np.isclose(totals[k], v, rtol=1e-10, atol=1e-12)
            for k, v in checkpoint.items()
        )
    ):
        raise ValueError("Ledger totals disagree with checkpoint")
    if out:
        atomic_bytes(out / "manifest.json", json_bytes(manifest))
    details = load(root, model.get("detail"))
    lengths = [h["duration"] for h in threads]
    changes = totals["registered/sustained"]
    return dict(
        binding=binding,
        counts=totals,
        questionSummary={
            q: dict(
                learned=totals[q + "/learned"],
                repeats=totals[q + "/repeat"],
                proposals=totals[q + "/proposed"],
                meanPreUpdateRMS=totals[q + "/rmsSum"] / n if n else None,
            )
            for q in QUESTIONS
            for n in [totals[q + "/repeat"] + totals[q + "/learned"]]
        },
        archivedChoices=None if manifest["gaps"] else sample,
        threadSheets=dict(Counter(h["sheets"] for h in threads)),
        threadDepth=dict(Counter(h["depth"] for h in threads)),
        bySheet=dict(sheets),
        archive=manifest,
        examples=len(details["rows"]),
        dropped=totals["ticks"] - len(details["rows"]),
        duration=dict(
            median=median(lengths) if lengths else None,
            longest=max(lengths, default=0),
            histogram=dict(Counter(lengths)),
        ),
        sustained=dict(
            kind="hypothetical" if binding["mode"] == "shadow" else "actual",
            count=changes,
            strict=totals["registered/strict"],
            direct=totals["registered/direct"],
            perSeed=changes / totals["seed"] if totals["seed"] else None,
            perRegistration=changes / totals["registered"] if totals["registered"] else None,
            seeded=totals["seed"],
            registered=totals["registered"],
        ),
        perThousand={
            k: 1000 * v / max(1, totals["ticks"])
            for k, v in totals.items()
            if k.startswith(("seed/", "promoted/"))
        },
        baselines=None if manifest["gaps"] else baselines(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["report", "freeze", "export"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--held", type=Path)
    parser.add_argument("--seed", type=int, default=CONFIG["sampleSeed"])
    args = parser.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(1)
    if args.operation != "report":
        if not args.out or args.out.resolve().is_relative_to(root):
            parser.error("Use a fresh --out directory outside the stopped copy")
        args.out.mkdir()
    elif args.out:
        parser.error("Use export to save a report")
    with stopped(root, with_db=True) as (state, db):
        if args.operation == "freeze":
            result = freeze(state, db, args.out, args.seed)
        else:
            result = archive(root, state, db, args.out)
            if args.held:
                result["held"] = evaluate(state["stage33"], args.held)
            if args.out:
                atomic_bytes(args.out / "report.json", json_bytes(result))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
