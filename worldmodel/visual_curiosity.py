"""Stage 2.8 visual Bayesian head and short-lived sensory surprise, on frozen sensory coordinates."""
import math

import torch

from .bayes import Features, Posterior
from .observation import ACTION_DIM, ACTIONS
from .retinal_data import CAMERA
from .train_temporal import actual_beliefs, pack_batch
from .visuotactile import FIELD_DIM


def floor_error_scale(scale):
    scale = scale.float()
    return scale.clamp_min(max(1e-8, .05 * scale.mean().item()))


def reference_gain(head):
    return max(1e-12, .5 * math.log1p(torch.sum(head.M * head.G).item()))


def probe_attention(agent, motor, attention):
    n = len(motor)
    field = attention.expand(n, FIELD_DIM, -1, -1)
    read = agent.model.query_vision(field, torch.ones(n, dtype=torch.bool),
                                    agent.motor_tensor.expand(n, -1), motor)
    return read.reshape(n, -1, FIELD_DIM + 1)[:, 1:, 0].max(-1).values


def tactile_attention(attention, motor, tactile_error, tactile_noise):
    touch = tactile_error / max(1e-8, tactile_noise)
    x, y = (motor[:2] * 1.5 + .5).tolist()
    col = math.floor((x - CAMERA["minX"]) * 16 / CAMERA["extent"])
    line = math.floor((CAMERA["maxY"] - y) * 16 / CAMERA["extent"])
    if 0 <= line < 16 and 0 <= col < 16:
        attention[line, col] = max(attention[line, col].item(), math.log1p(min(15, max(0, touch - 1))))
    return touch


class VisualCuriosity:
    def __init__(self, saved):
        self.features = Features(saved["features"])
        self.posterior = Posterior(saved["posterior"])
        self.error_scale = saved["errorScale"].clone()
        return_scale = saved.get("returnErrorScale")
        self.return_error_scale = return_scale.clone() if return_scale is not None else None
        self.validation_returns = saved.get("validationReturns")
        self.visible_counts = saved["visibleCounts"].clone()
        self.attention = torch.zeros_like(self.error_scale)

    def state_dict(self):
        return {"features": self.features.state, "posterior": self.posterior.state_dict(),
                "errorScale": self.error_scale, "visibleCounts": self.visible_counts,
                "returnErrorScale": self.return_error_scale, "validationReturns": self.validation_returns}

    @staticmethod
    def training_rows(model, episode):
        available = episode["available"]
        valid = available[:-1] & available[1:]
        actions = episode["actions"][valid]
        motor = episode["motor"][:-1][valid]
        field = episode["field"][:-1][valid]
        if not len(actions):
            return None
        query = model.query_vision(field, available[:-1][valid], motor, actions)
        return (torch.cat((episode["visual"][:-1][valid], motor), -1),
                torch.cat((actions, query), -1), (episode["field"][1:][valid] - field).flatten(1))

    @classmethod
    @torch.no_grad()
    def initialize(cls, model, data):
        rows = [r for ep in data["train"] if (r := cls.training_rows(model, ep)) is not None]
        if not rows:
            raise ValueError("Visual initialization needs a visible pair of training frames.")
        states, actions, targets = map(torch.cat, zip(*rows, strict=True))
        features = Features.fit(states, actions, dimension=64, seed=2801)
        posterior = Posterior.fit(features(states, actions), targets)
        squared = torch.zeros(targets.shape[-1], dtype=torch.float64)
        count = 0
        for ep in data["validation"]:
            row = cls.training_rows(model, ep)
            if row is not None:
                state, action, actual = row
                squared += (posterior.predict(features(state, action)) - actual).square().sum(0)
                count += len(actual)
        if not count:
            raise ValueError("Visual noise calibration needs visible validation transitions.")
        scale = floor_error_scale((squared / count).reshape(FIELD_DIM, 16, 16).mean(0))
        # Beta(1,1) predictive visibility by observed hand mode and proposed primitive.
        counts = torch.ones(3, len(ACTIONS), 2, dtype=torch.float64)
        for ep in data["train"]:
            valid = ep["available"][:-1]
            modes = ep["motor"][:-1, 2:].argmax(-1)
            kinds = ep["actions"][:, :len(ACTIONS)].argmax(-1)
            ids = 2 * (modes[valid] * len(ACTIONS) + kinds[valid]) + ep["available"][1:][valid].long()
            counts += torch.bincount(ids, minlength=counts.numel()).reshape_as(counts)
        return cls({"features": features.state, "posterior": posterior.state_dict(),
                    "errorScale": scale, "visibleCounts": counts})

    @torch.no_grad()
    def calibrate_returns(self, model, validation):
        self.return_error_scale = None
        self.validation_returns = 0
        if not validation:
            return
        batch = pack_batch(validation)
        returns = [end for _, end, complete in batch["spans"] if complete]
        if not returns:
            return
        ends = torch.tensor(returns)
        before = ends - 1
        # The same one-step transition and tactile correction used during play
        # reconstruct the blind belief. The returning observation is the target only.
        belief = actual_beliefs(model, batch)[before]
        sealed = model.transition(belief, batch["actions"][before], batch["touch"][before]).belief.field
        squared = (batch["field"][ends] - sealed).square()
        self.return_error_scale = floor_error_scale(squared.mean((0, 1)))
        self.validation_returns = len(returns)

    def design(self, agent, inputs):
        n = len(inputs)
        state = torch.cat((agent.online[-1]["visual"], agent.motor_tensor)).expand(n, -1)
        return self.features(state, torch.cat((inputs[:, :ACTION_DIM], inputs[:, -agent.model.visual_query_dim:]), -1))

    def score_terms(self, agent, inputs, tactile):
        # Reference leverage on the original feature distribution supplies a common
        # dimensionless unit without dependence on candidate batch size or source.
        motor = inputs[:, :ACTION_DIM]
        mode = agent.motor_tensor[2:].argmax().item()
        kind = motor[:, :len(ACTIONS)].argmax(-1)
        available = bool(agent.retina.available)
        visual_gain = torch.zeros_like(tactile)
        if available:
            design = self.design(agent, inputs)
            prob = self.visible_counts[mode, kind]
            visual_gain = (.5 * torch.log1p(self.posterior.leverage(design)) / reference_gain(self.posterior)
                           * prob[:, 1] / prob.sum(-1))
        # Use the ordinary candidate locations and path. An unpositioned action
        # receives no bonus for contact with a surprising region.
        # The tactile input is already habituated. Familiar touch at a destination
        # must still allow an unexpected visual observation there to attract attention.
        return tactile / reference_gain(agent.bayes), visual_gain, probe_attention(agent, motor, self.attention)

    def forecast(self, agent, action, inputs):
        if not bool(agent.retina.available):
            return None
        phi = self.design(agent, inputs)[0]
        current = agent.visual_field
        predicted = current + self.posterior.predict(phi).reshape_as(current)
        return (phi, current, predicted, agent.motor_tensor[2:].argmax().item(), ACTIONS.index(action["action"]))

    def observe(self, forecast, row, tactile_error, tactile_noise, return_forecast, *, learn):
        self.attention.mul_(.5)
        visual_surprise = None
        raw_return_error = None
        if forecast is not None:
            phi, before, predicted, mode, kind = forecast
            if learn:
                self.visible_counts[mode, kind, int(row["available"])] += 1
        source = None
        if row["available"]:
            source = "bayesian" if forecast is not None else "adaptive"
            prediction = predicted if forecast is not None else return_forecast
            error = (row["field"] - prediction).square().mean(0).float()
            if source == "adaptive":
                raw_return_error = error.max().item()
            scale = self.error_scale if forecast is not None else self.return_error_scale
            if scale is not None:
                normalized = error / scale
                visual_surprise = normalized.max().item()
                self.attention = torch.maximum(self.attention, torch.log1p((normalized - 1).clamp(0, 15)))
            if learn and forecast is not None:
                self.posterior.update(phi, (row["field"] - before).flatten())
        touch = tactile_attention(self.attention, row["motor"], tactile_error, tactile_noise)
        return {"visualSurprise": visual_surprise, "tactileSurprise": touch,
                "visualForecastSource": source, "peakRawVisualReturnError": raw_return_error,
                "visualObservations": self.posterior.count}
