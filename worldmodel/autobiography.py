"""Cross-sheet sensory memory. No host state or evaluator inputs."""

import json
import random
from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from .recall_ledger import Ledger

CONFIG = dict(
    schema=2,
    scoring="simultaneous-v2",
    calibration="stage282-touch-v2",
    window=16,
    block=32,
    every=8,
    interesting=896,
    ordinary=128,
    history=512,
    trailing=4,
    interest=[0.30, 0.30, 0.15, 0.25],
    cue=[0.45, 0.45, 0.10],
    cutoff=0.035,
    nearest=5,
    duplicate=0.05,
    halfLife=50000,
    spontaneous=256,
    quiet=64,
    associative=32,
    duration=8,
    cooldown=16,
    reuse=128,
    strength=0.5,
    stall=3,
    interrupt=0.995,
    near=0.08,
    progress=0.06,
    seedOffset=3101,
    evaluationSeed=3107,
    comparisonTolerance=0.10,
    offerLimit=2,
    distinctWeight=0.2,
    returnBonus=0.02,
    maxReturns=3,
    recentPenalty=512,
    quietQuartile=0.25,
    samplingFloor=0.5,
    pendingLimit=128,
    interveningLimit=128,
    scales=dict(touch=1.5, vision=0.011),
    floor=1e-8,
    budget=64 * 1024**2,
)
CHANNELS = tuple(CONFIG["scales"])


def project(field):
    return torch.nn.functional.avg_pool2d(field, 4).flatten(-3)


def distance(x, y, channel):
    rms = np.sqrt(np.mean(np.square(np.asarray(x) - np.asarray(y)), axis=-1))
    return np.minimum(1.0, rms / max(CONFIG["floor"], CONFIG["scales"][channel]))


def unit(x):
    if x is not None:
        norm = float(x.norm())
        if norm > CONFIG["floor"]:
            return x / norm


def sensory(row, mode, pose, touched):
    vision = project(row["field"]) if bool(row["available"]) else None
    return dict(
        mode=mode,
        pose=[pose["x"], pose["y"]],
        touch=row["tactile"] if touched else None,
        vision=vision,
        context=unit(row["grounded"]) if touched else None,
        sight=unit(vision),
    )


def cue_index(cues):
    result = dict(mode=np.array([c["mode"] for c in cues]), pose=np.array([c["pose"] for c in cues]))
    for name, size in (("context", 48), ("sight", 128)):
        result[name] = np.stack([np.zeros(size, np.float32) if c[name] is None else c[name].numpy() for c in cues])
    return result


def gaps(cue, index):
    weights = CONFIG["cue"]
    total = np.zeros(len(index["mode"]))
    weight = total.copy()
    for key, w in zip(("context", "sight"), weights):
        if cue[key] is None:
            continue
        vectors = index[key]
        valid = np.any(vectors, axis=1)
        delta = np.linalg.norm(vectors - cue[key].numpy(), axis=1) / 2
        # A constant unrelated reference provides no evidence for association.
        if len(delta[valid]) > 1 and np.ptp(delta[valid]) < CONFIG["floor"]:
            continue
        total += w * valid * delta
        weight += w * valid
    pose = np.linalg.norm(index["pose"] - cue["pose"], axis=1) / np.sqrt(18)
    return np.where(
        (weight > 0) & (index["mode"] == cue["mode"]), (total + weights[2] * pose) / (weight + weights[2]), np.inf
    )


def distances(current, target):
    return {
        k: float(distance(current[k], target[k], k))
        for k in CHANNELS
        if current[k] is not None and target[k] is not None
    }


def rank(history, value):
    if value is None:
        return None
    n = len(history)
    result = 0.5 if not n else (sum(x < value for x in history) + 0.5 * history.count(value)) / n
    history.append(value)
    del history[: -CONFIG["history"]]
    return result


def priority(item, now):
    return (item["score"] + CONFIG["distinctWeight"] * item["distinct"]) * 2 ** (
        (item["birth"] - now) / CONFIG["halfLife"]
    ) + CONFIG["returnBonus"] * min(CONFIG["maxReturns"], item["returns"])


def vectors(value, transform):
    """Copy the checkpoint tree without mutable aliases into the running agent."""
    if isinstance(value, dict):
        return {k: vectors(v, transform) for k, v in value.items()}
    if isinstance(value, list):
        return [vectors(v, transform) for v in value]
    if isinstance(value, tuple) and value[0] != "vector":
        return tuple(vectors(v, transform) for v in value)
    return transform(value)


def pack(memory):
    # Tens of thousands of independent torch ZIP members dominate save/restore.
    values = []
    offset = 0

    def encode(x):
        nonlocal offset
        if not isinstance(x, torch.Tensor):
            return x
        if x.dtype != torch.float32 or x.ndim != 1:
            raise ValueError("Expected compact frozen sensory coordinates")
        start = offset
        offset += len(x)
        values.append(x)
        return ("vector", start, offset)

    tree = vectors(memory, encode)
    return tree, torch.cat(values) if values else torch.empty(0)


def unpack(state):
    if "coordinates" not in state:
        return state["memory"]
    values = state["coordinates"]
    return vectors(state["memory"], lambda x: values[x[1] : x[2]] if isinstance(x, tuple) else x)


class Memory:
    def __init__(self, arm, seed, encoder, generation, decision, parent, saved=None):
        self.rng = random.Random(seed + CONFIG["seedOffset"])
        self.stats = Counter()
        self.index = self.targets = None
        self.display = {}
        self.binding = dict(
            arm=arm,
            encoder=encoder,
            config=CONFIG,
            fingerprint=sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest(),
        )
        if saved:
            if saved["config"]["schema"] != CONFIG["schema"]:
                raise ValueError(
                    "Legacy 3.1 scoring requires its original checkout. Start v2 from a pre-3.1 parent."
                )
            if any(saved.get(k) != v for k, v in self.binding.items()):
                raise ValueError("Stage 3.1 arm, encoder or configuration changed")
            self.s = unpack(saved)
            self.rng.setstate(saved["rng"])
        else:
            self.s = dict(
                generation=generation,
                start=decision,
                parent=parent,
                now=decision,
                sheet=decision,
                pool={},
                serial=0,
                seen=0,
                histories={},
                recent=[],
                block=[],
                blocks=0,
                window=[],
                active=None,
                ready=0,
                shared=False,
                anchor=None,
                pending=[],
                totals={},
            )
        self.arm = arm
        self.ledger = Ledger(arm, saved and saved["accounting"])

    def state(self):
        tree, values = pack(self.s)
        return dict(
            **self.binding,
            memory=tree,
            accounting=self.ledger.state(),
            coordinates=values,
            rng=self.rng.getstate(),
        )

    def count(self, name, n=1):
        self.stats[name] += n
        totals = self.s["totals"]
        totals[name] = totals.get(name, 0) + n

    def nearest(self, post):
        pool = self.s["pool"]
        if not pool:
            return 1.0
        if self.targets is None:
            self.targets = {}
            for k in CHANNELS:
                values = [m["target"][k] for m in pool.values()]
                valid = [v is not None for v in values]
                if any(valid):
                    self.targets[k] = (valid, np.stack([v.numpy() for v in values if v is not None]))
        sums = np.zeros(len(pool))
        weights = sums.copy()
        for k, (mask, values) in self.targets.items():
            if post[k] is not None:
                sums[mask] += distance(post[k], values, k)
                weights[mask] += 1
        return float(np.min(sums[weights > 0] / weights[weights > 0], initial=1.0))

    def finish(self, step, post, observation):
        s = self.s
        s["now"] += 1
        scores = [
            rank(s["histories"].setdefault(key, []), value)
            for key, value in (
                ("touch", observation["tactileSurprise"] if post["touch"] is not None else None),
                (observation["status"], observation["visualSurprise"] if post["vision"] is not None else None),
            )
        ]
        valid = [x for x in scores if x is not None]
        recent = s["recent"]
        if valid:
            recent.append(sum(valid) / len(valid))
            del recent[: -CONFIG["trailing"]]
        mean = sum(recent) / len(recent) if recent else None
        s["quietRank"] = rank(s["histories"].setdefault("mean", []), mean)
        if s["active"]:
            self.progress(post, max(valid, default=0))
        if post["vision"] is not None:
            s["anchor"] = post["vision"]
        path = s["window"] = (s["window"] + [step])[-CONFIG["window"] :]
        candidate = None
        if not s["shared"] and any(post[k] is not None for k in CHANNELS):
            distinct = self.nearest(post)
            parts = scores + [mean, distinct]
            weights = [(v, w) for v, w in zip(parts, CONFIG["interest"]) if v is not None]
            candidate = dict(
                path=path,
                target={k: post[k] for k in CHANNELS},
                anchor=s["anchor"],
                parts=parts,
                distinct=distinct,
                score=sum(v * w for v, w in weights) / sum(w for _, w in weights),
            )
        s["block"].append(candidate)
        if len(s["block"]) == CONFIG["block"]:
            self.flush()

    def flush(self):
        s = self.s
        block, s["block"] = s["block"], []
        s["blocks"] += 1
        items = list(filter(None, block))
        if not items:
            return
        ordinary = len(block) == CONFIG["block"] and not s["blocks"] % CONFIG["every"]
        m = self.rng.choice(items) if ordinary else max(items, key=lambda x: x["score"])
        kind = "ordinary" if ordinary else "interesting"
        m.update(kind=kind, birth=s["now"], sheet=s["sheet"], recalls=0, last=None, returns=0, failures=0)
        peers = [x for x in s["pool"].values() if x["kind"] == kind]
        victim = None
        reason = "capacity"
        if ordinary:
            s["seen"] += 1
            if len(peers) >= CONFIG[kind]:
                slot = self.rng.randrange(s["seen"])
                if slot >= len(peers):
                    return self.count("reservoirRejected")
                victim = peers[slot]
        else:
            for other in peers:
                shared = distances(m["target"], other["target"])
                if not shared or max(shared.values()) > CONFIG["duplicate"]:
                    continue
                if [x["action"]["action"] for x in other["path"]] != [x["action"]["action"] for x in m["path"]]:
                    continue
                if gaps(m["path"][0]["cue"], cue_index([other["path"][0]["cue"]]))[0] <= CONFIG["cutoff"]:
                    if m["score"] <= other["score"]:
                        return self.count("duplicateRejected")
                    victim, reason = other, "duplicate"
                    break
            if victim is None and len(peers) >= CONFIG[kind]:
                victim = min(peers, key=lambda x: priority(x, s["now"]))
                if priority(victim, s["now"]) >= priority(m, s["now"]):
                    return self.count("inferior")
        if victim:
            if s["active"] and victim["id"] == s["active"]["id"]:
                return self.count("protected")
            del s["pool"][victim["id"]]
            self.count(reason + "Evicted")
        s["serial"] += 1
        m["id"] = f"M{s['serial']:05}"
        s["pool"][m["id"]] = m
        self.index = self.targets = None
        self.count(kind)
        if not ordinary and (m["distinct"] < CONFIG["duplicate"] or (m["parts"][2] or 0) < 0.25):
            self.count("quietOrRepetitive")

    def begin(self, cue):
        s = self.s
        now = s["now"]
        if s["active"] or now < s["ready"]:
            return
        pool = [m for m in s["pool"].values() if m["sheet"] < s["sheet"]]
        if not pool:
            return
        self.count("eligible")
        quiet = s.get("quietRank") is not None and s["quietRank"] <= CONFIG["quietQuartile"]
        self.ledger.delta["spontaneous"]["eligible"] += 1
        spontaneous = self.rng.randrange(CONFIG["quiet" if quiet else "spontaneous"]) == 0
        if not spontaneous:
            self.ledger.delta["associative"]["eligible"] += 1
        if not spontaneous and self.rng.randrange(CONFIG["associative"]):
            return
        kind = "spontaneous" if spontaneous else "associative"
        self.ledger.delta[kind]["attempts"] += 1
        self.count(kind + "Attempts")
        if not spontaneous:
            if self.index is None:
                self.index = cue_index([p["cue"] for m in pool for p in m["path"]])
            matches = gaps(cue, self.index)
        choices = []
        offset = 0
        for m in pool:
            end = offset + len(m["path"])
            step = None if spontaneous else int(matches[offset:end].argmin())
            gap = 0.0 if spontaneous else float(matches[offset + step])
            offset = end
            if m["last"] is not None and now - m["last"] < CONFIG["reuse"]:
                self.count("ineligible")
                continue
            if gap <= CONFIG["cutoff"]:
                choices.append((gap, m, step))
        if not choices:
            self.ledger.delta[kind]["failedDraws"] += 1
            self.count(kind + "Miss")
            return self.count("miss")
        if not spontaneous:
            choices = sorted(choices, key=lambda x: x[0])[: CONFIG["nearest"]]
        weights = [
            (CONFIG["samplingFloor"] + priority(m, now))
            * (1 if m["last"] is None else min(1, (now - m["last"]) / CONFIG["recentPenalty"]))
            for _, m, _ in choices
        ]
        gap, m, step = self.rng.choices(choices, weights)[0]
        m.update(last=now, recalls=m["recalls"] + 1)
        initial = distances(cue, m["target"])
        channels = [k for k in CHANNELS if m["target"][k] is not None]
        s["active"] = dict(
            channels=channels,
            modality="joint" if len(channels) == 2 else channels[0],
            missingBaseline=[k for k in channels if k not in initial],
            reference=initial.copy(),
            comparable=0,
            maintained=True,
            hadPartial=False,
            recovered=[],
            id=m["id"],
            start=now,
            kind=kind,
            step=step,
            gap=None if spontaneous else gap,
            initial=initial,
            best=initial.copy(),
            final={},
            samples={},
            stall=0,
            present=[k for k, v in initial.items() if v <= CONFIG["near"]],
            matches=[],
        )
        self.ledger.activate(s["active"], m)
        self.count(kind)
        self.display[str(now)] = dict(**s["active"], sheet=s["sheet"], rows=[])

    def progress(self, post, surprise):
        s = self.s
        a = s["active"]
        target = s["pool"][a["id"]]["target"]
        actual = distances(post, target)
        other = self.ledger.other
        if other:
            for k, v in distances(post, other["target"]).items():
                if k in other["best"]:
                    other["best"][k] = min(other["best"][k], v)
        self.observe_distances(actual, surprise)

    def observe_distances(self, actual, surprise):
        """The clock is the next choice index. Evidence just followed action now - 1."""
        s = self.s
        a = s["active"]
        near, minimum = CONFIG["near"], CONFIG["progress"]
        comparable = all(k in actual for k in a["channels"])
        together = comparable and all(actual[k] <= near for k in a["channels"])
        newly = []
        for k, v in actual.items():
            a["samples"][k] = a["samples"].get(k, 0) + 1
            a["final"][k] = v
            a["best"][k] = min(v, a["best"].get(k, v))
            start = a["initial"].get(k)
            if start is not None and start > near and v <= near and start - v >= minimum - 1e-12:
                newly.append(k)
                if k not in a["recovered"]:
                    a["recovered"].append(k)
        if newly:
            a["matches"].append(dict(afterAction=s["now"] - 1, channels=newly, together=together))
            a["hadPartial"] |= not together
        if comparable:
            a["comparable"] += 1
            a["maintained"] &= together
            advanced = False
            for k, ref in a["reference"].items():
                # Only a new cumulative best can earn a reset. Keep blind gains
                # pending until the next comparable observation.
                if ref > near and ref - a["best"][k] >= minimum - 1e-12:
                    a["reference"][k] = a["best"][k]
                    advanced = True
            a["stall"] = 0 if advanced else a["stall"] + 1
        event = self.display.get(str(a["start"]))
        if event is not None:
            event.update(a, comparison=self.ledger.comparison())
        if together and newly:
            self.end("return")
        elif surprise >= CONFIG["interrupt"]:
            self.end("surprise")
        elif a["stall"] >= CONFIG["stall"]:
            self.end("stalled")
        elif s["now"] - a["start"] >= CONFIG["duration"]:
            self.end("expired")

    def end(self, reason):
        s = self.s
        a = s["active"]
        if a:
            self.count(reason)
            self.count(a["kind"] + "/" + reason)
            self.count("duration", s["now"] - a["start"])
            m = s["pool"][a["id"]]
            if reason == "return":
                a["outcome"] = "complete"
                m["returns"] += 1
            elif a["recovered"]:
                a["outcome"] = "partial"
            elif not a["comparable"] or a["missingBaseline"]:
                a["outcome"] = "insufficient"
            elif len(a["present"]) == len(a["channels"]) and a["maintained"]:
                a["outcome"] = "maintenance"
            else:
                a["outcome"] = "miss"
                if reason in ("expired", "stalled"):
                    m["failures"] += 1
            a["insufficientObservations"] = not a["comparable"]
            self.count("outcome/" + a["outcome"])
            comparison = self.ledger.comparison()
            self.ledger.end(a, reason, s["now"] - a["start"])
            event = self.display.get(str(a["start"]))
            if event:
                event.update(a, comparison=comparison, reason=reason, end=s["now"])
            s.update(active=None, ready=s["now"] + CONFIG["cooldown"])

    def boundary(self, reason):
        self.end(reason)
        s = self.s
        for decision in list(self.ledger.pending):
            self.ledger.resolve(decision)
        s.update(window=[], anchor=None, pending=[])
        if reason == "sheet":
            if s["block"]:
                self.flush()
            s.update(sheet=s["now"], blocks=0, shared=False, socialSetup=False, personalSetup=False)
            self.index = None
        else:
            s["shared"] = True
