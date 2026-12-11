"""Optional display evidence joined only after replay verification."""

import base64
import gzip
import json
from hashlib import sha256

import numpy as np

from .autobiography import CONFIG
from .lifetime_store import atomic_bytes, json_bytes
from .retinal_data import RECORD


def load(root, ref):
    if ref:
        try:
            path = root / "autobiography" / (ref["digest"] + ".gz")
            if path.stat().st_size <= CONFIG["budget"]:
                data = path.read_bytes()
                if sha256(data).hexdigest() == ref["digest"]:
                    with gzip.open(path, "rb") as f:
                        return json.loads(f.read(256 * 1024**2))
        except (OSError, ValueError, EOFError):
            pass
    return dict(events={}, frames={}, missing=True)


def frame(raw, observation):
    sense = observation["readings"][-1]["sense"] if observation["readings"] else {}
    image = None
    if raw["available"]:
        pixels = raw["pixels"].reshape(4, 32, 2, 32, 2).mean((0, 2, 4)).round().astype("u1")
        image = base64.b64encode(pixels.tobytes()).decode()
    return dict(
        image=image,
        mode=observation["handMode"],
        pose=observation["motor"],
        contact=sense.get("contact"),
        proximity=sense.get("proximity"),
        snap=sense.get("snapped"),
        events=[e["kind"] for r in observation["readings"] for e in r["sense"]["events"]][:16],
    )


def refs(step):
    key = str(step["episode"]) + "/"
    return [key + str(step["physical"] + i) for i in (0, 1)]


def publish(store, memory, index, raw, public, construction=None):
    s = memory.s
    pool = s["pool"]
    events = memory.display
    for key, event in list(events.items()):
        if event["id"] not in pool:
            del events[key]
    groups = {}
    for key, event in events.items():
        groups.setdefault(event["id"], []).append(key)
    for keys in groups.values():
        for key in keys[1:-1]:
            if events[key].pop("rows", None):
                memory.count("summarized")
        for key in keys[1:-33]:
            del events[key]
            memory.count("expiredSummary")
    paths = [m["path"] for m in pool.values()] + [s["window"]] + [m["path"] for m in s["block"] if m]
    sources = {key for path in paths for p in path for key in refs(p)}
    needed = sources | {key for e in events.values() for p in e.get("rows", []) for key in refs(p)}
    frames = {k: v for k, v in memory.frames.items() if k in needed}
    pixels = np.frombuffer(raw, dtype=RECORD)
    for i, obs in enumerate([public["initial"]] + [r["next"] for r in public["transitions"]]):
        key = f"{index}/{i}"
        if key in needed:
            frames[key] = frame(pixels[i], obs)
            if construction and construction.get("layers"):
                operations = construction["rows"][i - 1]["operations"] if i else []
                frames[key]["material"] = dict(
                    layers=construction["layers"][i], operations=[o["kind"] for o in operations]
                )
    memory.frames = frames
    folder = store.root / "autobiography"
    for detail in ("all", "sensory", "source", "none"):
        if detail == "sensory":
            frames = {k: {a: b for a, b in v.items() if a != "material"} for k, v in frames.items()}
        elif detail == "source":
            frames = {k: v for k, v in frames.items() if k in sources}
        elif detail == "none":
            frames = {}
        raw_view = json_bytes(dict(frames=frames, events=events))
        if len(raw_view) > 240 * 1024**2:
            continue
        packed = gzip.compress(raw_view, compresslevel=1, mtime=0)
        if len(packed) > CONFIG["budget"]:
            continue
        digest = sha256(packed).hexdigest()
        try:
            store.check_budget(len(packed) + 64 * 1024**2)
            folder.mkdir(exist_ok=True)
            atomic_bytes(folder / (digest + ".gz"), packed)
            if detail != "all":
                memory.count("evidenceReduced")
            return dict(digest=digest, bytes=len(packed), detail=detail)
        except (RuntimeError, OSError):
            continue
    memory.count("evidenceSkipped")
    return None
