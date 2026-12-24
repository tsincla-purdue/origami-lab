"""Bindings and optional, content-verified evidence on the lifetime publication path."""

from hashlib import sha256
import gzip
import json
from io import BytesIO

import numpy as np
import torch

from .autobiography import CONFIG as MEMORY
from .autobiography_evidence import frame
from .lifetime_store import atomic_bytes, json_bytes
from .retinal_data import RECORD
from .thought import CONFIG, QUESTIONS, Thought, digest


def profile33b(config, name, policy, rng, saved):
    """Pin the activation stream once. Each restart must restore the current checkpoint stream."""
    if config["cutoff"] != dict.fromkeys(QUESTIONS, 0.20):
        raise ValueError("The 3.3b profile requires three 0.20 cutoffs")
    current = digest(policy["rng"])
    if digest(rng.getstate()) != current:
        raise ValueError("Physical random stream was not restored from the checkpoint")
    if saved:
        experiment = saved["binding"].get("experiment33b")
        if not experiment or experiment["name"] != name or saved.get("physicalRng") != current:
            raise ValueError("Stage 3.3b experiment or physical stream changed")
    else:
        experiment = dict(name=name, initialPhysicalRng=current)
    return dict(config, experiment33b=experiment, viewTouchFeatureScale=0.352)


def activate(store, memory, args, encoder, paper, physical_rng=None, *, joint_parent=None):
    active = store.active or {}
    saved = active.get("stage33")
    latest_row = store.db.execute("SELECT record FROM ledger ORDER BY idx DESC LIMIT 1").fetchone()
    latest = json.loads(latest_row[0]) if latest_row else {}
    expected = latest.get("stage33", {}).get("binding")
    if store.db.execute("SELECT 1 FROM sqlite_master WHERE name='thought_activation'").fetchone():
        binding = json.loads(store.db.execute("SELECT binding FROM thought_activation").fetchone()[0])
        if expected and binding != expected:
            raise ValueError("Stage 3.3 activation and journal disagree")
        expected = binding
    if not args.stage33:
        if saved or expected:
            raise ValueError("Cannot disable Stage 3.3, including on generation fallback")
        return
    # The verified joint fork creates Full memory at this exact checkpoint.
    # Never insert a synthetic Stage 3.1 state into the inherited generation.
    joint = (
        joint_parent and active.get("stage35") and not saved and not expected
        and memory and not memory.s["pool"] and memory.s["parent"] == joint_parent["checkpoint"]
        and memory.s["generation"] == store.index == joint_parent["generation"]
        and memory.s["start"] == active["decisions"] == joint_parent["physical"]
    )
    if (
        (not active.get("stage31") and not joint)
        or memory.arm != "full"
        or MEMORY["calibration"] != CONFIG["calibration"]
        or MEMORY["scales"] != CONFIG["scales"]
        or active["stage281"]["head"]["version"] != "next-view-v1"
        or active["stage282"]["version"] != "opening-refold-v2"
    ):
        raise ValueError("Stage 3.3 requires a compatible Stage 3.1 Full parent")
    now = active["decisions"]
    if not saved and (
        (paper and paper["carry"])
        or memory.s["sheet"] != now
        or memory.s["active"]
        or (store.previous is None and not expected)
    ):
        raise ValueError("Activate Stage 3.3 at a verified fresh sheet with both generations")
    generation = saved["binding"]["parent"]["generation"] if saved else store.index
    parent = store.db.execute("SELECT state_hash,record FROM ledger WHERE idx=?", (generation,)).fetchone()
    if not parent or generation >= store.index + int(not saved):
        raise ValueError("Missing Stage 3.3 parent")
    identity = dict(
        generation=generation,
        decision=json.loads(parent[1])["decisions"],
        digest=parent[0],
        lineage=store.lineage["lineageId"],
    )
    excluded = []
    if args.thought_exclusions:
        plan = json.loads(args.thought_exclusions.read_bytes())
        excluded = plan["sheets"]
        if (
            plan["parent"] != identity["digest"]
            or not isinstance(excluded, list)
            or any(type(x) != int or not 0 <= x < identity["decision"] for x in excluded)
            or sorted(set(excluded)) != excluded
            or digest(excluded) != plan["digest"]
        ):
            raise ValueError("Invalid Stage 3.3 exclusions or parent digest")
    config = CONFIG
    if args.thought_cutoffs:
        config = dict(
            CONFIG, cutoff=dict(zip(QUESTIONS, map(float, args.thought_cutoffs.split(",")), strict=True))
        )
    if getattr(args, "thought_33b_experiment", None):
        config = profile33b(config, args.thought_33b_experiment, active["policy"], physical_rng, saved)
    thought = Thought(args.stage33, args.seed, identity, encoder, excluded, config, saved)
    if (
        thought.s["now"] != now
        or memory.s["now"] != now
        or (expected and thought.binding != expected)
        or saved
        and not expected
    ):
        raise ValueError("Stage 3.3 clock, parent or recorded activation disagrees")
    from .thought_ledger import Observer

    memory.thought = thought
    memory.observer = Observer(saved and saved["observer"])
    memory.observer.detail = load(store.root, saved and saved.get("detail"))
    from . import pursuit_store
    pursuit_store.activate(store, memory, args, paper, latest)


def load(root, ref):
    if ref:
        path = root / "thought" / (ref["digest"] + ".gz")
        try:
            if path.stat().st_size == ref["bytes"] <= CONFIG["detailBytes"]:
                data = path.read_bytes()
                if sha256(data).hexdigest() == ref["digest"]:
                    with gzip.GzipFile(fileobj=BytesIO(data)) as f:
                        return json.loads(f.read(128 << 20))
        except (ValueError, OSError, EOFError):
            pass
    return dict(rows=[], frames={}, missing=True)


def compact(row):
    # The selected input and answer support independent prequential baselines.
    return {k: v for k, v in row.items() if k not in ("proposals", "candidates", "prediction", "now", "post")}


def archive(store, rows, index, budget):
    if not budget:
        return dict(gap="disabled")
    directory = store.root / "thought-archive"
    try:
        data = gzip.compress(b"".join(json_bytes(compact(r)) for r in rows), compresslevel=1, mtime=0)
        used = sum(p.stat().st_size for p in directory.glob("*.gz"))
        if used + len(data) > budget << 20:
            return dict(gap="archive budget")
        store.check_budget(len(data) + (128 << 20))
        directory.mkdir(exist_ok=True)
        atomic_bytes(directory / f"{index:08}.gz", data)
        return dict(bytes=len(data), digest=sha256(data).hexdigest())
    except (OSError, RuntimeError):
        return dict(gap="archive unavailable")


def sample(rows):
    """Pair early examples and stable hash samples with their immediate successor."""
    by_time = {r["decision"]: r for r in rows}
    priority = {}
    for r in rows:
        t = r["decision"]
        question = (r["choice"] or {}).get("question")
        groups = [question or "quiet", "changed" if r["physical"]["changed"] else "unchanged"]
        groups += [
            k for k in ("registration", "reminder", "branch", "cycle", "resolution", "seed") if r.get(k)
        ]
        if question:
            groups.append(r["choice"]["role"])
        if r["physical"]["reason"]:
            groups.append(r["physical"]["reason"])
        if any(x and x["social"] for x in r["after"].values()):
            groups.append("social")
        key = digest([CONFIG["sampleSeed"], t])
        for g in groups:
            priority.setdefault(g, []).append((t, key))
    keep = set()
    for entries in priority.values():
        for t, _ in entries[:2] + sorted(entries, key=lambda x: x[1])[:4]:
            keep.update((t, t + 1))
    for r in reversed(rows):
        if len(keep) >= CONFIG["examples"] - 1:
            break
        keep.add(r["decision"])
    return [by_time[t] for t in sorted(keep) if t in by_time][: CONFIG["examples"]]


def detail(store, observer, index, raw, public):
    rows = sample(observer.detail["rows"] + observer.rows)
    frames = observer.detail["frames"]
    pixels = np.frombuffer(raw, dtype=RECORD)
    observations = [public["initial"]] + [r["next"] for r in public["transitions"]]
    for r in rows:
        if r["episode"] == index:
            for j in (r["step"], r["step"] + 1):
                frames[f"{index}/{j}"] = frame(pixels[j], observations[j])
    while rows:
        keys = {f"{r['episode']}/{r['step']+j}" for r in rows for j in (0, 1)}
        data = dict(rows=rows, frames={k: v for k, v in frames.items() if k in keys})
        packed = gzip.compress(json_bytes(data), compresslevel=1, mtime=0)
        if len(packed) <= CONFIG["detailBytes"]:
            try:
                store.check_budget(len(packed) + (128 << 20))
                folder = store.root / "thought"
                folder.mkdir(exist_ok=True)
                key = sha256(packed).hexdigest()
                atomic_bytes(folder / (key + ".gz"), packed)
                observer.detail = data
                return dict(digest=key, bytes=len(packed), examples=len(rows))
            except (OSError, RuntimeError):
                break
        rows = rows[: len(rows) // 2]
    observer.detail = dict(rows=[], frames={})


def publish(store, memory, state, record, raw, public, budget):
    model, observer = memory.thought, memory.observer
    index = state["index"]
    saved = dict(**model.state(), observer=observer.state())
    if "experiment33b" in model.binding:
        saved["physicalRng"] = digest(state["policy"]["rng"])
    blob = BytesIO()
    if memory.pursuit:
        evidence = memory.evidence34
        binding = memory.pursuit.binding
        state["stage34"] = dict(binding=binding, policy=memory.pursuit.state(), observer=evidence.s)
        record["stage34"] = dict(binding=binding, counts=dict(evidence.totals), boundaries=evidence.boundaries,
                                 starts=[r["decision"] for r in observer.rows if r["pursuit"].get("start")])
        evidence.totals.clear()
        evidence.boundaries = []
        torch.save(state["stage34"], blob)
    torch.save(saved, blob)
    size = blob.tell()
    if size > CONFIG["policyBytes"]:
        raise ValueError("Stage 3.3 checkpoint budget exceeded")
    store.check_budget(size + (8 << 20))
    saved["detail"] = detail(store, observer, index, raw, public)
    state["stage33"] = saved
    rows = observer.rows
    record["stage33"] = dict(
        schema=CONFIG["schema"],
        binding=model.binding,
        sheet=record["stage31"]["sheet"],
        first=model.s["now"] - len(rows),
        stop=model.s["now"],
        policyBytes=size,
        counts=dict(observer.delta),
        threads=observer.finished,
        detail=saved["detail"],
        archive=archive(store, rows, index, budget),
    )
    observer.close()
