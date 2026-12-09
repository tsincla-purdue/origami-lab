"""Stage 2.8.1. Predict the field at the first available observation after an action."""

import base64
from hashlib import sha256
import random
import zlib

import torch
from torch.nn.functional import adaptive_avg_pool2d

from .bayes import Features, Posterior
from .observation import ACTION_DIM
from .train_temporal import actual_beliefs, pack_batch
from .visual_curiosity import floor_error_scale, probe_attention, reference_gain, tactile_attention

VERSION = "next-view-v1"
FAMILIARITY_LIMIT = 2048


def design_inputs(base, anchor, belief, tactile, actions, touch):
    fields = adaptive_avg_pool2d(torch.cat((anchor, belief.field), dim=1), 4).flatten(1)
    state = torch.cat((belief.h, tactile, belief.motor, belief.observed[:, None], fields), dim=-1)
    n = len(actions)
    query = base.query_vision(belief.field.expand(n, -1, -1, -1), torch.ones_like(belief.observed).expand(n),
                              belief.motor.expand(n, -1), actions)
    return state.expand(n, -1), torch.cat((actions, touch, query), dim=-1)


def intervals(episode):
    visible = episode["available"].nonzero().flatten().tolist()
    return list(zip(visible[:-1], visible[1:], strict=True))


def examples(model, episode, anchor, prefix):
    beliefs = actual_beliefs(model, pack_batch([episode]))
    anchor, prefix = torch.as_tensor(anchor), torch.as_tensor(prefix)
    return design_inputs(model.base, episode["field"][anchor], beliefs[prefix], episode["tactile"][prefix],
                         episode["actions"][prefix], episode["touch"][prefix])


def field_record(field):
    field = field.contiguous()
    return {"fieldSha256": sha256(field.numpy().tobytes()).hexdigest(),
            "center": field[:, 8, 8].tolist()}


def packed_field(field):
    data = field.numpy().astype("<f4", copy=False).tobytes()
    return base64.b64encode(zlib.compress(data)).decode("ascii")


def predict_field(posterior, features, anchor):
    return anchor + posterior.predict(features).reshape_as(anchor).float()


class NextView:
    version = VERSION

    def __init__(self, saved):
        if saved.get("version") != VERSION:
            raise ValueError("Unsupported Stage 2.8.1 predictor version.")
        self.features = Features(saved["features"])
        self.posterior = Posterior(saved["posterior"])
        self.reference = saved["referenceGain"]
        self.scales = saved["errorScales"]
        self.validation = saved["validation"]
        self.rng = random.Random()
        self.rng.setstate(saved["reservoirRng"])
        self.attention = torch.zeros(16, 16)
        self.anchor = self.pending = None
        self.censored = 0

    def state_dict(self):
        return {"version": VERSION, "features": self.features.state, "posterior": self.posterior.state_dict(),
                "referenceGain": self.reference, "errorScales": self.scales, "validation": self.validation,
                "reservoirRng": self.rng.getstate()}

    @classmethod
    @torch.no_grad()
    def initialize(cls, model, splits, seed):
        training = []
        sample = random.Random(28101)
        for episode in splits["train"]:
            pairs = intervals(episode)
            if pairs:
                start, end = zip(*pairs, strict=True)
                state, actions = examples(model, episode, start, [sample.randrange(a, b) for a, b in pairs])
                training.append((state, actions, (episode["field"][list(end)] -
                                                   episode["field"][list(start)]).flatten(1)))
        if not training:
            raise ValueError("Next-view initialization needs a completed interval in the developmental training split.")
        state, actions, targets = map(torch.cat, zip(*training, strict=True))
        features = Features.fit(state, actions, dimension=64, seed=28102)
        posterior = Posterior.fit(features(state, actions), targets)
        scales, validation = cls.calibrate(model, splits["validation"], features, posterior)
        return cls({"version": VERSION, "features": features.state, "posterior": posterior.state_dict(),
                    "referenceGain": reference_gain(posterior), "errorScales": scales, "validation": validation,
                    "reservoirRng": random.Random(seed + 281).getstate()})

    @staticmethod
    def calibrate(model, validation, features, posterior):
        totals = {kind: torch.zeros(3, 16, 16, dtype=torch.float64) for kind in ("direct", "return")}
        counts = dict.fromkeys(totals, 0)
        censored = warmup = 0
        for episode in validation:
            available = episode["available"]
            warmup += int(not available[0] and available.any())
            censored += int(not available[-1] and available.any())
            pairs = intervals(episode)
            if not pairs:
                continue
            start, end = map(torch.tensor, zip(*pairs, strict=True))
            last = end - 1
            anchor = start.repeat(2)
            state, actions = examples(model, episode, anchor, torch.cat((start, last)))
            target = episode["field"][end]
            beginning, revision = predict_field(posterior, features(state, actions), episode["field"][anchor]).chunk(2)
            persistence = episode["field"][start]
            errors = torch.stack(((beginning - target).square(), (revision - target).square(),
                                  (persistence - target).square())).mean(2)
            for kind, keep in (("direct", start == last), ("return", start != last)):
                totals[kind] += errors[:, keep].sum(1)
                counts[kind] += int(keep.sum())
        scales, report = {}, {"warmups": warmup, "censored": censored}
        for kind, count in counts.items():
            scales[kind] = floor_error_scale(totals[kind][1] / count) if count else None
            means = (totals[kind].mean((1, 2)) / count).tolist() if count else [None] * 3
            report[kind] = dict(zip(("initialMSE", "latestMSE", "lastVisibleMSE"), means, strict=True), count=count)
        return scales, report

    def reset(self, memory, row):
        self.censored = 0
        self.anchor = self.pending = None
        if memory:
            self.anchor = memory["anchor"]
            self.pending = memory["pending"].copy() if memory["pending"] else None
            if not row["available"] or (self.anchor is not None and self.pending is None):
                return
            # A reset frame is at the same logical time as the saved handoff.
            self.censor()
        if row["available"]:
            self.anchor = row["field"]

    def sheet_state(self):
        return {"anchor": self.anchor, "pending": self.pending.copy() if self.pending else None}

    def censor(self, forecast=None):
        self.censored += int(self.pending is not None or forecast is not None)
        self.pending = None

    def design(self, agent, inputs):
        actions, touch = inputs[:, :ACTION_DIM], inputs[:, ACTION_DIM:ACTION_DIM + agent.model.config.query_dim]
        state, actions = design_inputs(agent.model, self.anchor[None], agent.beliefs[0],
                                       agent.next_view_tactile[None], actions, touch)
        return self.features(state, actions)

    def score_terms(self, agent, inputs, tactile):
        motor = inputs[:, :ACTION_DIM]
        gain = (torch.zeros_like(tactile) if self.anchor is None else
                .5 * torch.log1p(self.posterior.leverage(self.design(agent, inputs))) / self.reference)
        return tactile / reference_gain(agent.bayes), gain, probe_attention(agent, motor, self.attention)

    def forecast(self, agent, action, inputs):
        if self.anchor is None:
            return None
        feature = self.design(agent, inputs)[0]
        field = predict_field(self.posterior, feature, self.anchor)
        return {"decision": [agent.episode_index, len(agent.experience)], "field": field, "feature": feature}

    @staticmethod
    def forecast_record(forecast):
        if forecast is not None:
            return {"decision": forecast["decision"], **field_record(forecast["field"])}

    def observe(self, forecast, row, tactile_error, tactile_noise, *, learn):
        self.attention.mul_(.5)
        result = {"version": VERSION, "status": "blind", "visualSurprise": None}
        visible = bool(row["available"])
        if forecast is not None:
            sealed = {"decision": forecast["decision"], "field": forecast["field"]}
            if self.pending is None:
                self.pending = {"initial": sealed, "latest": sealed, "sample": None, "steps": 0, "eligible": True}
            pending = self.pending
            pending["latest"] = sealed
            pending["steps"] += 1
            if not learn:
                pending.update(eligible=False, sample=None)
            if pending["eligible"] and (pending["steps"] == 1 or self.rng.randrange(pending["steps"]) == 0):
                pending["sample"] = forecast["feature"]
            if visible:
                target = row["field"]
                kind = "direct" if pending["steps"] == 1 else "return"
                error = (target - forecast["field"]).square().mean(0)
                scale = self.scales[kind]
                if scale is not None:
                    normalized = error / scale
                    result["visualSurprise"] = normalized.max().item()
                    self.attention = torch.maximum(self.attention, torch.log1p((normalized - 1).clamp(0, 15)))
                result.update(status=kind, steps=pending["steps"],
                              initial=self.forecast_record(pending["initial"]), latest=self.forecast_record(forecast),
                              endpoint=field_record(target), peakRawError=error.max().item(), latestMSE=error.mean().item(),
                              initialMSE=(target - pending["initial"]["field"]).square().mean().item(),
                              lastVisibleMSE=(target - self.anchor).square().mean().item(),
                              learned=pending["eligible"])
                if kind == "return":
                    result["returnFields"] = {"initial": packed_field(pending["initial"]["field"]),
                                              "latest": packed_field(forecast["field"]),
                                              "endpoint": packed_field(target)}
                if pending["eligible"]:
                    self.posterior.update(pending["sample"], (target - self.anchor).flatten())
                self.pending = None
        elif visible:
            result.update(status="warmup", endpoint=field_record(row["field"]))
        if visible:
            self.anchor = row["field"]
        result.update(tactileSurprise=tactile_attention(self.attention, row["motor"], tactile_error, tactile_noise),
                      visualObservations=self.posterior.count)
        return result

    def episode_metrics(self, samples):
        result = {"version": VERSION, "censored": self.censored, "pending": self.pending is not None,
                  "warmups": sum(row["status"] == "warmup" for row in samples),
                  "visualObservations": self.posterior.count, "validation": self.validation}
        for kind in ("direct", "return"):
            rows = [row for row in samples if row["status"] == kind]
            result[kind] = {"count": len(rows), "learned": sum(row["learned"] for row in rows)}
            for name in ("initialMSE", "latestMSE", "lastVisibleMSE", "peakRawError", "visualSurprise"):
                values = [row[name] for row in rows if row[name] is not None]
                result[kind][name] = sum(values) / len(values) if values else None
        return result
