"""Stage 3.3. Only frozen sensory records and a new activation enter this module."""

from copy import deepcopy
from hashlib import sha256
import json
import math
import random

import numpy as np
import torch

from .bayes import Features, Posterior
from .observation import ACTIONS, ACTION_DIM, action_tensor

MODES = ("shadow", "comparison", "full")
QUESTIONS = ("touch-view", "view-touch", "movement-touch")
CONFIG = dict(
    schema=1,
    calibration="stage282-touch-v2",
    dimensions=dict(touch=64, vision=128),
    scales=dict(touch=1.5, vision=0.011),
    actions=list(ACTIONS),
    actionDim=ACTION_DIM,
    order=["touch", "vision", "preTouch,a[-3],a[-2],a[-1]"],
    suffix=3,
    features=64,
    projections=[3301, 3302, 3303],
    seedOffset=3311,
    sampleSeed=3313,
    cutoff=dict.fromkeys(QUESTIONS, 0.20),
    neighbors=3,
    explore=0.05,
    F=16,
    A=8,
    strength=0.125,
    follow=16,
    heldFraction=0.1,
    controlSeed=3319,
    examples=512,
    policyBytes=8 << 20,
    detailBytes=16 << 20,
)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def endpoint(item):
    return item["path"][-1]["decision"]


def channels(q):
    return ("vision", "touch") if q == "view-touch" else ("touch", "vision" if q == "touch-view" else "touch")


def inputs(item, q, config):
    """Check masks but never use an answer value to construct a question."""
    key, answer = channels(q)
    if item["target"][answer] is None:
        return
    if q != "movement-touch":
        x = item["target"][key]
        if x is not None:
            return x, x
        return
    n = config["suffix"]
    path = item["path"][-n:]
    if [p["decision"] for p in path] != list(range(endpoint(item) + 1 - n, endpoint(item) + 1)):
        return
    start = path[0]["cue"]["touch"]
    if start is not None and not any(p["flags"].get("shared") for p in path):
        return start, torch.cat([start, *(action_tensor(p["action"]) for p in path)])


class Question:
    def __init__(self, q, config, saved=None):
        key, output = channels(q)
        n, width = config["dimensions"][key], config["features"]
        size = n + (config["suffix"] * config["actionDim"] if q == "movement-touch" else 0)
        seed = config["projections"][QUESTIONS.index(q)]
        generator = torch.Generator().manual_seed(seed)
        scale = torch.ones(size, dtype=torch.double)
        scale[:n] = config["scales"][key]
        if q == "view-touch" and "viewTouchFeatureScale" in config:
            scale[:n] = config["viewTouchFeatureScale"]
        params = dict(
            mean=torch.zeros_like(scale),
            scale=scale,
            seed=seed,
            projection=torch.randn(size, width - 1, dtype=torch.double, generator=generator)
            / math.sqrt(size),
            bias=torch.randn(width - 1, dtype=torch.double, generator=generator),
        )
        self.features = Features(params)
        self.posterior = Posterior.prior(width, config["dimensions"][output])
        if saved is not None:
            if any(
                (
                    not torch.equal(x, saved["features"][k])
                    if isinstance(x, torch.Tensor)
                    else x != saved["features"][k]
                )
                for k, x in params.items()
            ):
                raise ValueError("Stage 3.3 feature map changed")
            p = Posterior(saved["posterior"])
            if (
                p.B.shape != self.posterior.B.shape
                or not torch.isfinite(p.B).all()
                or p.count < 0
                or p.initial_count
                or p.A.shape != (width, width)
                or abs(float(p.A.trace()) - width - p.count) > 1e-5
            ):
                raise ValueError("Invalid Stage 3.3 sufficient statistics")
            p.diagnostics()
            self.posterior = p

    def encode(self, batch):
        values = self.features(batch, batch[:, :0])
        return torch.nn.functional.normalize(values, dim=-1)

    def state(self):
        return dict(features=self.features.state, posterior=self.posterior.state_dict())


def eligible(pool, sheet, excluded):
    return {
        i: m
        for i, m in pool.items()
        if m["sheet"] < sheet
        and m["sheet"] not in excluded
        and not any(p["flags"].get("shared") for p in m["path"])
    }


class Index:
    """Endpoint order is the secondary sort key. Arrays are disposable, never checkpointed."""

    def __init__(self, pool, sheet, excluded, config):
        self.config = config
        self.items = eligible(pool, sheet, excluded)
        self.tables = {}
        ordered = sorted(self.items.values(), key=lambda m: (endpoint(m), m["id"]))
        for m in ordered:
            for k, size in config["dimensions"].items():
                x = m["target"][k]
                if x is not None and (x.shape != (size,) or not torch.isfinite(x).all()):
                    raise ValueError(f"Invalid {k} target in Stage 3.3")
        for q in QUESTIONS:
            rows, keys, vectors = [], [], []
            for m in ordered:
                pair = inputs(m, q, config)
                if pair is not None:
                    rows.append(m)
                    keys.append(pair[0].numpy())
                    vectors.append(pair[1])
            if rows:
                self.tables[q] = rows, np.stack(keys).astype(float), torch.stack(vectors)

    def neighbors(self, cue, q, occupied):
        key = channels(q)[0]
        x = cue["target"][key]
        if x is None or q not in self.tables:
            return
        rows, keys, vectors = self.tables[q]
        distances = np.sqrt(np.mean((keys - x.numpy()) ** 2, axis=1)) / self.config["scales"][key]
        valid = np.flatnonzero(distances <= self.config["cutoff"][q])
        seen = set(occupied)
        first = cue["path"][0]["decision"]
        for j in valid[np.argsort(distances[valid], kind="stable")]:
            m = rows[j]
            end = endpoint(m)
            if end in seen or (first <= end and m["path"][0]["decision"] <= endpoint(cue)):
                continue
            yield m, float(distances[j]), vectors[j]
            seen.add(end)
            if len(seen) - len(occupied) == self.config["neighbors"]:
                return


def slot(item, now, origin, parent=None):
    step = item["path"][-1]
    return dict(
        id=item["id"],
        end=endpoint(item),
        sheet=item["sheet"],
        last=now,
        age=0,
        mask=[k for k, x in item["target"].items() if x is not None],
        origin=origin,
        parent=parent and parent["id"],
        depth=parent["depth"] + 1 if parent else 0,
        episode=step["episode"],
        physical=step["physical"],
        social=any(p["flags"].get("social") or p["flags"].get("priorSocial") for p in item["path"]),
        personal=any(p["parent"] or p["flags"].get("priorPersonal") for p in item["path"]),
    )


class Thought:
    def __init__(self, mode, seed, parent, encoder, excluded=(), config=CONFIG, saved=None):
        self.mode, self.config = mode, config
        if mode not in MODES or any(not math.isfinite(d) or d <= 0 for d in config["cutoff"].values()):
            raise ValueError("Invalid Stage 3.3 mode or cutoff")
        self.excluded = frozenset(excluded)
        self.binding = dict(
            mode=mode,
            seed=seed,
            parent=parent,
            encoder=encoder,
            fingerprint=digest(config),
            excluded=digest(sorted(self.excluded)),
        )
        if "experiment33b" in config:
            self.binding["experiment33b"] = config["experiment33b"]
        self.rng = random.Random(seed + config["seedOffset"])
        self.pending = self.index = self.revision = None
        self.s = dict(now=parent["decision"], F=None, A=None, root=None, visited={}, visits={})
        if saved is not None:
            if saved["binding"] != self.binding or saved["config"] != config:
                raise ValueError("Stage 3.3 mode, exclusions, encoder, parent or configuration changed")
            self.rng.setstate(saved["rng"])
            self.s = deepcopy(saved["workspace"])
            if (
                bool(self.s["F"]) != (self.s["root"] is not None)
                or self.s["A"]
                and not self.s["F"]
                or any(
                    v and (v["age"] != self.s["now"] - v["last"] - 1 or not 0 <= v["age"] <= config[k])
                    for k in ("F", "A")
                    for v in [self.s[k]]
                )
                or any(q not in QUESTIONS or n < 1 for v in self.s["visits"].values() for q, n in v.items())
            ):
                raise ValueError("Corrupt Stage 3.3 workspace")
        self.models = {q: Question(q, config, saved and saved["models"][q]) for q in QUESTIONS}

    def state(self):
        if self.pending is not None:
            raise ValueError("Cannot publish pending Stage 3.3 choice")
        return dict(
            config=self.config,
            binding=self.binding,
            excluded=sorted(self.excluded),
            workspace=deepcopy(self.s),
            rng=self.rng.getstate(),
            models={q: deepcopy(m.state()) for q, m in self.models.items()},
        )

    def boundary(self):
        self.pending = self.index = self.revision = None
        self.s.update(F=None, A=None, root=None, visited={})

    def refresh(self, pool, sheet):
        revision = sheet, tuple(pool)
        if self.revision != revision:
            self.index = Index(pool, sheet, self.excluded, self.config)
            self.revision = revision
        return self.index

    def proposals(self, cues, occupied):
        for q, model in self.models.items():
            batch = [
                (role, cue, *match)
                for role, cue in cues.items()
                for match in self.index.neighbors(self.index.items[cue["id"]], q, occupied)
            ]
            if not batch:
                continue
            features = model.encode(torch.stack([b[-1] for b in batch]))
            gains = 0.5 * torch.log1p(model.posterior.leverage(features))
            predictions = model.posterior.predict(features)
            for (role, cue, m, d, raw), x, gain, prediction in zip(
                batch, features, gains, predictions, strict=True
            ):
                end = endpoint(m)
                n = self.s["visits"].get(end, {}).get(q, 0)
                ratio = 1 if self.mode == "comparison" else float(gain) / (0.5 * math.log(2))
                score = 0.0 if n else math.exp(-d / self.config["cutoff"][q]) * ratio / math.sqrt(1 + n)
                info = dict(
                    role=role,
                    cue=cue["id"],
                    id=m["id"],
                    end=end,
                    sheet=m["sheet"],
                    question=q,
                    distance=d,
                    gain=float(gain),
                    visits=n,
                    score=score,
                )
                if q == "movement-touch":
                    info["suffix"] = [end + 1 - self.config["suffix"], end]
                yield info, x, prediction, raw

    def prepare(self, pool, sheet, now, incoming=None):
        if self.pending is not None or now != self.s["now"]:
            raise ValueError("Stage 3.3 decision clock mismatch")
        index = self.refresh(pool, sheet)
        before, dropped, cues = {}, {}, {}
        for role in ("F", "A"):
            prior = self.s[role]
            if prior:
                age = now - prior["last"]
                if prior["id"] not in index.items:
                    dropped[role] = "evicted"
                elif age > self.config[role]:
                    dropped[role] = "expired"
                elif role == "A" and "F" not in before:
                    dropped[role] = "orphan"
                else:
                    before[role] = cues[role] = dict(prior, age=age)
        f, a = before.get("F"), before.get("A")
        root = self.s["root"] if f else None
        reminder = incoming and incoming["id"] in {v["id"] for v in before.values()}
        if incoming and not reminder and incoming["id"] in index.items:
            cues["incoming"] = slot(index.items[incoming["id"]], now, incoming["kind"])
        occupied = {v["end"] for v in before.values()}
        if not f and cues:
            f, root = cues["incoming"], now
            occupied.add(f["end"])
        choices = list(self.proposals(cues, occupied))
        rng = random.Random(0)
        rng.setstate(self.rng.getstate())
        explore = bool(choices) and rng.random() < self.config["explore"]
        top = max((v[0]["score"] for v in choices), default=0)
        winning = (
            rng.choice(choices)
            if explore
            else rng.choice([v for v in choices if v[0]["score"] == top]) if top > 0 else None
        )
        row = dict(
            decision=now,
            sheet=sheet,
            before=before,
            dropped=dropped,
            incoming=incoming,
            reminder=bool(reminder),
            proposals=[v[0] for v in choices],
            explore=explore,
            choice=None,
            learned=False,
            cycle=False,
            branch=False,
            previousRoot=self.s["root"],
        )
        update = None
        if winning:
            info, x, prediction, raw = winning
            q, role = info["question"], info["role"]
            if role == "incoming":
                root = now
            f = dict(cues[role], age=0, last=now)
            item = index.items[info["id"]]
            a = slot(item, now, q, f)
            # First reveal. Only the selected record supplies its own target.
            y = item["target"][channels(q)[1]]
            row.update(
                choice=info,
                prediction=prediction.tolist(),
                answer=y.tolist(),
                input=raw.tolist(),
                rms=float((prediction - y).square().mean().sqrt()),
                learned=not info["visits"],
                cycle=root != now and a["end"] in self.s["visited"],
                branch=role == "F" and bool(self.s["visited"].get(f["end"])),
            )
            update = x, y
        # Provenance only, after selection. A new destination may also have arrived
        # via ordinary recall, even though it was absent from both starting slots.
        direct_id = incoming and incoming["id"]
        row["overlap"] = bool(winning and a["id"] == direct_id)
        row["reminder"] |= row["overlap"]
        if a and a["id"] == direct_id:
            a = dict(a, directAt=now)
        if f and reminder and f["id"] == direct_id:
            f = dict(f, directAt=now)
        row.update(after=dict(F=f, A=a), root=root, seed=root == now)
        self.pending = row, update, rng.getstate()
        return row

    def commit(self, pool):
        row, update, rng = self.pending
        self.pending = None
        self.rng.setstate(rng)
        s = self.s
        if s["root"] != row["root"]:
            s["visited"] = {}
        s.update(**row["after"], root=row["root"], now=s["now"] + 1)
        if s["F"]:
            s["visited"].setdefault(s["F"]["end"], 0)
        if update:
            choice = row["choice"]
            q, end = choice["question"], choice["end"]
            row["firstEndpoint"] = end not in s["visits"]
            counts = s["visits"].setdefault(end, {})
            counts[q] = choice["visits"] + 1
            if row["learned"]:
                self.models[q].posterior.update(*update)
            s["visited"][s["F"]["end"]] += 1
            s["visited"].setdefault(end, 0)
        # Only earlier sheets can be consumed. Unflushed/admissible endpoints
        # belong to this sheet or later, even if a path shares older actions.
        if tuple(pool) != self.revision[1]:
            self.prune(pool)
            for role in ("F", "A"):
                if s[role] and s[role]["id"] not in pool:
                    row["dropped"][role] = "evicted after feedback"
                    s[role] = None
            if not s["F"]:
                self.boundary()
        return row

    def prune(self, pool):
        retained = {endpoint(m) for m in pool.values()}
        self.s["visits"] = {e: v for e, v in self.s["visits"].items() if e in retained}
