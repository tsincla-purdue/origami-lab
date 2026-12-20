"""Opt-in inspection models. Only physical feedback may settle a forecast."""

import random

import torch
from torch.nn import functional as F

from .agent import Proposal
from .bayes import Posterior
from .observation import action_tensor
from .retinal_data import CAMERA, decode_frame

EXTENT = CAMERA["extent"] / 8
COST = 0.001
EXPLORE = 0.20
MODES = ("off", "random", "learned", "continuous", "script")
CAPACITY = 32


def camera(motor):
    return {"minX": motor["x"] - EXTENT / 2, "maxY": motor["y"] + EXTENT / 2, "extent": EXTENT, "scale": 8}


def shifted_field(field):
    """Diagnostic only. Move content four columns right, wrapping at the right edge."""
    return field.roll(4, dims=-1)


def query(field, motor, action):
    """Query the present frame, never a camera following a hypothetical move."""
    end = action.get("at", motor)
    dx = (end["x"] - motor["x"]) / EXTENT
    dy = (motor["y"] - end["y"]) / EXTENT
    grid = field.new_tensor([[0, 0], [2 * dx, 2 * dy]])
    mask = (grid.abs() <= 1).all(-1)
    # Same stride-two convolution origin as Visuotactile.query_vision.
    sampled = F.grid_sample(
        field[None], (grid + 1 / 32).view(1, 1, 2, 2), padding_mode="border", align_corners=False
    )[0, :, 0]
    return (sampled * mask).flatten(), mask, (dx, dy)


def chunks(x, n):
    return x.flatten().reshape(n, -1).mean(1)


class InspectionModel:
    """Equal-width ridge regressions and a separate value estimate for a paid look."""

    def __init__(self, saved=None):
        self.heads = [Posterior.prior(32 + 16 + 5 + 9 + 8 + 6 + 16, 64) for _ in range(2)]
        self.value = Posterior.prior(32 + 5 + 3, 1)
        self.patches = []
        if saved:
            self.heads = [Posterior(v) for v in saved["heads"]]
            self.value = Posterior(saved["value"])
            self.patches = list(saved["patches"])

    def state(self):
        return {
            "heads": [h.state_dict() for h in self.heads],
            "value": self.value.state_dict(),
            "patches": self.patches,
        }


class Acquisition:
    def __init__(self, model, seed, mode, learn):
        self.model, self.mode, self.learn = model, mode, learn
        self.rng = random.Random(seed ^ 0x351D)
        self.shuffle = random.Random(seed ^ 0x35AD)
        self.field = self.entry = self.pending = None
        self.previous = torch.zeros(64)
        self.error = 0.0
        self.active = False

    def boundary(self, agent, local):
        self.active = local is not None
        self.field = None
        if self.active:
            retina = decode_frame(local)
            if retina.available:
                self.field = agent.model.vision(retina)[1]

    def select(self, agent, legal, scripted=None):
        if self.pending is not None:
            raise ValueError("Pending physical forecast")
        x = torch.cat(
            (
                chunks(agent.state, 32),
                agent.motor_tensor,
                torch.tensor([1.0, self.error, float(agent.retina.available)]),
            )
        ).double()
        estimate = self.model.value.predict(x).item()
        p = 0.0
        if legal:
            if self.mode == "script":
                p = float(scripted["action"] == legal)
            elif self.mode == "continuous":
                p = float(not self.active)
            elif self.mode == "random" or (self.mode == "learned" and self.model.value.count < 8):
                p = 0.20
            elif self.mode == "learned":
                # Paying to enter requires a positive margin. Leaving also costs a choice.
                prefer = estimate < -COST if self.active else estimate > COST
                p = EXPLORE / 2 + (1 - EXPLORE) * prefer
        draw = self.rng.random() if 0 < p < 1 else None
        switch = legal if (draw < p if draw is not None else p == 1) else None
        self.context = x
        if switch == "beginInspect":
            self.entry = x
        elif switch == "endInspect":
            self.entry = None
        return switch, {
            "legal": legal,
            "passProbability": 1 - p,
            "probability": p,
            "draw": draw,
            "estimate": estimate,
            "cost": COST,
            "inputs": x.tolist(),
            "examples": self.model.value.count,
        }

    def design(self, agent, action):
        available = self.field is not None
        patch = self.field if available else agent.visual_field.new_zeros((8, 16, 16))
        values, mask, displacement = query(patch, agent.motor, action)
        common = torch.cat(
            (
                chunks(agent.state, 32),
                chunks(self.previous, 16),
                agent.motor_tensor,
                action_tensor(action),
                chunks(agent.visual_field, 8),
                torch.tensor(
                    [float(agent.retina.available), float(available), *displacement, *mask.tolist()]
                ),
            )
        ).double()
        return common, values.double()

    def seal(self, agent, action):
        if self.pending is not None:
            raise ValueError("Duplicate forecast")
        common, signal = self.design(agent, action)
        local = self.model.heads[1]
        features = [torch.cat((common, v)) for v in (torch.zeros_like(signal), signal)]
        predictions = [h.predict(x) for h, x in zip(self.model.heads, features, strict=True)]
        controls = {}
        if self.field is not None:
            controls["shifted"] = query(shifted_field(self.field), agent.motor, action)[0]
            if self.model.patches:
                donor = self.shuffle.choice(self.model.patches)
                controls["shuffled"] = query(donor, agent.motor, action)[0]
        counterfactual = {k: local.predict(torch.cat((common, v))) for k, v in controls.items()}
        self.pending = features, predictions, counterfactual
        return {
            "wide": predictions[0].tolist(),
            "local": predictions[1].tolist(),
            "available": self.field is not None,
            "displacement": common[-4:-2].tolist(),
            "inFrame": common[-2:].bool().tolist(),
        }

    def settle(self, target):
        features, predictions, controls = self.pending
        self.pending = None
        losses = [(pred - target).square().mean().item() for pred in predictions]
        references = {k: (pred - target).square().mean().item() for k, pred in controls.items()}
        gain = losses[0] - losses[1] if self.field is not None else None
        self.error = losses[0]
        self.previous = target
        source = None
        if gain is not None:
            source = "entry" if self.entry is not None else "continued"
        if self.learn:
            # Score every arm and control above before any update. No replay of static switches.
            for head, x in zip(self.model.heads, features, strict=True):
                head.update(x, target)
            if gain is not None:
                x = self.entry if self.entry is not None else self.context
                self.model.value.update(x, x.new_tensor([gain]))
                self.model.patches = (self.model.patches + [self.field])[-CAPACITY:]
        self.entry = None
        return {
            "target": target.tolist(),
            "losses": losses,
            "controls": references,
            "gain": gain,
            "credit": source,
        }

    def rerank(self, agent, action, log, *, apply=False):
        """Independent diagnostic intervention on a free primitive draw, using the same offers."""
        if (
            self.field is None
            or log["randomExploration"]
            or agent.bout_left
            or agent.opening_cue
            or getattr(agent, "autobiography", None)
            or agent.repertoire
        ):
            return action, None
        candidates = log["candidates"]
        actions = [c["action"] for c in candidates]
        head = self.model.heads[1]
        ordinary = log["selectedIndex"]
        control = shifted_field(self.field)
        records = []
        for candidate in candidates:
            a = candidate["action"]
            common, signal = self.design(agent, a)
            shifted = query(control, agent.motor, a)[0]
            # Remaining uncertainty in the tactile readout, on the same design matrix.
            records.append(
                [
                    candidate["score"] + 0.01 * head.leverage(torch.cat((common, v))).item()
                    for v in (signal, shifted, torch.zeros_like(signal))
                ]
            )
        best, shifted, blank = [max(range(len(actions)), key=lambda i: records[i][j]) for j in range(3)]
        if apply and best != ordinary:
            motors = torch.stack([action_tensor(a) for a in actions])
            inputs = agent.model.candidate_inputs(
                motors,
                torch.from_numpy(agent.spatial.query(actions)),
                agent.retina,
                agent.visual_field,
                agent.motor_tensor,
            )
            values, contexts, _ = agent.score_bayesian(actions, inputs)
            feat = values[0][best]
            agent.pending = Proposal(
                actions[best], motors[best], agent.bayes.predict(feat), records[best][0], feat, contexts[best]
            )
        return agent.pending.action, {
            "ordinary": ordinary,
            "local": best,
            "shifted": shifted,
            "blank": blank,
            "candidates": actions,
            "scores": records,
            "applied": apply,
        }
