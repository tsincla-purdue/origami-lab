"""Long-lived Clydie-WM learner. Standard output is reserved for JSON Lines."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys

import torch
from torch import nn

from . import checkpoint
from .bayes import HABITUATED, INFORMATION_GAIN, LEARNING_PROGRESS, MECHANISMS, Features, Posterior, context_signature
from .bayes_init import BAYES, KIND, fingerprint
from .curiosity import disagreement, ensemble_predictions, head_update
from .model import Config, Predictor, WorldModel
from .observation import ACTION_DIM, SENSORY_VERSION, VERSION, action_tensor, encode, fields
from .train import MODEL


class Replay:
    """Keep a historical reserve alongside a bounded ring of new transitions."""

    def __init__(self, capacity, historical):
        if capacity < 2 or not len(historical[0]):
            raise ValueError("Replay needs historical experience and room for new transitions.")
        retain = min(capacity // 2, len(historical[0]))
        indices = torch.linspace(0, len(historical[0]) - 1, retain).round().long()
        self.historical = tuple(rows[indices] for rows in historical)
        self.capacity = capacity - retain
        self.online = tuple(rows.new_empty((self.capacity, rows.size(1))) for rows in historical)
        self.head = self.count = 0

    def add(self, row):
        for buffer, value in zip(self.online, row):
            buffer[self.head] = value
        self.head = (self.head + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def sample(self, size, generator):
        history_size = size // 2 if self.count else size
        history_indices = torch.randint(len(self.historical[0]), (history_size,), generator=generator)
        online_indices = torch.randint(self.count, (size - history_size,), generator=generator) if self.count else None
        return tuple(
            torch.cat((old[history_indices], new[online_indices])) if online_indices is not None else old[history_indices]
            for old, new in zip(self.historical, self.online)
        )

    def state_dict(self):
        return {"head": self.head, "count": self.count,
                "online": tuple(rows[:self.count].clone() for rows in self.online)}

    def restore(self, state):
        self.head, self.count = state["head"], state["count"]
        if not 0 <= self.head < self.capacity or not 0 <= self.count <= self.capacity:
            raise ValueError("Invalid replay buffer cursor.")
        for buffer, values in zip(self.online, state["online"]):
            buffer[:self.count] = values


@dataclass
class Proposal:
    action: dict
    motor: torch.Tensor
    prediction: torch.Tensor
    score: float
    feature: torch.Tensor | None = None
    context: tuple | None = None


class Agent:
    def __init__(self, trained, seed, control="curiosity", candidates=64, epsilon=.15,
                 continual=False, capacity=50_000, interval=32, updates=8, resume=None, *,
                 initialized=None, mechanism="disagreement", motor_bin=.25, intensity_bin=.1, alpha=1.,
                 durable=False):
        self.control, self.candidates, self.epsilon = control, candidates, epsilon
        self.interval, self.updates = interval, updates
        self.resume, self.replay = resume, None
        self.mechanism, self.durable = mechanism, durable
        self.motor_bin, self.intensity_bin, self.alpha = motor_bin, intensity_bin, alpha
        self.bayes = Posterior(initialized["posterior"]) if initialized else None
        self.features = Features(initialized["features"]) if initialized else None
        self.initial_fingerprint = None
        self.settings = {"capacity": capacity, "interval": interval, "updates": updates,
                         "control": control, "candidates": candidates, "epsilon": epsilon}
        if self.bayes:
            self.settings.update(mechanism=mechanism, motorBin=motor_bin, intensityBin=intensity_bin, alpha=alpha)
        self.rng = random.Random(seed)
        self.generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.model = (WorldModel(Config(**trained["modelConfig"])).eval().requires_grad_(False)
                      if control == "untrained" else checkpoint.restore_model(trained))
        head_count = 0 if self.bayes else trained["run"]["heads"]
        self.heads = nn.ModuleList(Predictor(self.model.config) for _ in range(head_count))
        if not self.bayes and control != "untrained":
            self.heads.load_state_dict(trained["ensemble"])
        self.optimizers = []
        self.executed = self.steps = 0
        if continual:
            self.replay = Replay(capacity, trained["historical"])
            self.optimizers = [torch.optim.AdamW(head.parameters(), lr=trained["run"]["lr"]) for head in self.heads]
        self.base_fingerprint = None

    def reset(self, observation, log_mode="full"):
        encoded = encode(observation)
        self.locations = {}
        self.familiarity, self.last_context = Counter(), {}
        self.log_mode = log_mode
        self.pending = None
        self.motor = observation["motor"]
        self.mode = observation["handMode"]
        self.sense = None
        with torch.no_grad():
            self.state, _ = self.model.advance(encoded, torch.zeros(ACTION_DIM))

    def destination(self):
        draw = self.rng.random()
        if draw < .35 and self.locations:
            return self.rng.choice(list(self.locations.values())).copy()
        if draw < .75:
            radius = self.rng.uniform(.04, .65)
            return {axis: min(2., max(-1., self.motor[axis] + self.rng.uniform(-radius, radius))) for axis in ("x", "y")}
        return {axis: self.rng.uniform(-1., 2.) for axis in ("x", "y")}

    def candidate(self):
        if self.mode == "idle":
            choices = ("beginTrace", "beginDrag", "move", "mark", "flip", "unfold")
            weights = (38, 36, 8, 4, 7, 7)
        else:
            choices = ("move", "release", "mark", "beginTrace", "beginDrag", "flip", "unfold")
            weights = (55, 24, 7, 3, 3, 4, 4)
        kind = self.rng.choices(choices, weights)[0]
        action = {"action": kind}
        if kind in ("move", "beginTrace", "beginDrag"):
            at = self.destination()
            if at == self.motor and (kind == "move" or (kind == "beginTrace" and self.mode == "tracing")):
                at = {axis: self.rng.uniform(-1., 2.) for axis in ("x", "y")}
            action["at"] = at
        return action

    @torch.no_grad()
    def decide(self):
        if self.pending is not None:
            raise ValueError("A motor choice is already awaiting execution.")
        actions = [self.candidate() for _ in range(self.candidates)]
        motors = torch.stack([action_tensor(action) for action in actions])
        states = self.state[0].expand(self.candidates, -1)
        if self.bayes:
            features = self.features(states, motors)
            q, ig, progress = self.bayes.scores(features)
            contexts = [context_signature(self.motor, self.mode, self.sense, action, self.motor_bin,
                                          self.intensity_bin) for action in actions]
            counts = [self.familiarity[context] for context in contexts]
            habituated = ig / (1 + torch.tensor(counts, dtype=ig.dtype)).pow(self.alpha)
            scores = {INFORMATION_GAIN: ig, LEARNING_PROGRESS: progress, HABITUATED: habituated}[self.mechanism]
        else:
            predictions = ensemble_predictions(self.heads, states, motors)
            scores = disagreement(predictions)
        exploratory = self.control == "random" or self.rng.random() < self.epsilon
        index = self.rng.randrange(len(actions)) if exploratory else int(scores.argmax())
        selected = scores[index].item()
        log = {"selectedAction": actions[index], "selectedIndex": index, "selectedScore": selected,
               "selectionMechanism": self.mechanism if self.control != "random" else "random",
               "randomExploration": exploratory, "motorBefore": self.motor, "handModeBefore": self.mode,
               "contactBefore": self.sense["contact"] if self.sense else None}
        if self.bayes:
            self.pending = Proposal(actions[index], motors[index], self.bayes.predict(features[index]), selected,
                                    features[index], contexts[index])
            def candidate_log(i):
                return {"action": actions[i], "score": scores[i].item(), "predictiveLeverage": q[i].item(),
                        "informationGain": ig[i].item(), "expectedLearningProgress": progress[i].item(),
                        "familiarityCount": counts[i], "adjustedCuriosityScore": habituated[i].item()}
            log["selectedCandidate"] = candidate_log(index)
            log["sensorimotorContext"] = contexts[index]
            if self.log_mode == "full":
                log["candidates"] = [candidate_log(i) for i in range(len(actions))]
        else:
            self.pending = Proposal(actions[index], motors[index], predictions[:, index].mean(0), selected)
            if self.log_mode == "full":
                log["candidates"] = [{"action": action, "score": score} for action, score in zip(actions, scores.tolist())]
        if self.log_mode == "compact":
            log["candidateDestinationCells"] = dict(Counter(
                f"{math.floor(action['at']['x'] * 4)},{math.floor(action['at']['y'] * 4)}"
                for action in actions if "at" in action))
        return actions[index], log

    def observe(self, action, observation, complete=True):
        if self.pending is None or self.pending.action != action:
            raise ValueError("Feedback does not match the outstanding motor choice.")
        encoded = encode(observation)
        if not encoded.tokens.numel():
            raise ValueError("Executed motor feedback requires readings.")
        proposal = self.pending
        self.pending = None
        previous = self.state[0, 0]
        with torch.no_grad():
            self.state, target = self.model.advance(encoded, proposal.motor, self.state)
        self.motor, self.mode = observation["motor"], observation["handMode"]
        self.sense = observation["readings"][-1]["sense"]
        for reading in observation["readings"]:
            sense = reading["sense"]
            if sense["contact"] or sense["proximity"] > 0:
                xy = sense["motor"]
                key = tuple(round(xy[axis] * 100) for axis in ("x", "y"))
                if key not in self.locations and len(self.locations) >= 512:
                    del self.locations[next(iter(self.locations))]
                self.locations[key] = xy.copy()
        result = {"complete": complete}
        if self.log_mode == "full":
            result["stateAfter"] = self.state.flatten().tolist()
        if not complete:
            return result
        self.executed += 1
        result["predictionLoss"] = (proposal.prediction - target).square().mean().item()
        if self.bayes:
            feature, context = proposal.feature, proposal.context
            prior = self.last_context.get(context)
            q_before = self.bayes.leverage(feature)
            self.bayes.update(feature, target)
            q_after = self.bayes.leverage(feature)
            self.familiarity[context] += 1
            self.last_context[context] = (previous, feature)
            result.update(
                predictionErrorBeforeUpdate=result["predictionLoss"],
                predictionErrorAfterUpdate=(self.bayes.predict(feature) - target).square().mean().item(),
                informationGainBeforeUpdate=(.5 * torch.log1p(q_before)).item(),
                informationGainAfterUpdate=(.5 * torch.log1p(q_after)).item(),
                featureDistanceFromPrevious=(feature - prior[1]).norm().item() if prior else None,
                recurrentStateDistanceFromPrevious=(previous - prior[0]).norm().item() if prior else None,
                familiarityCountAfter=self.familiarity[context], cumulativeExperienceCount=self.executed,
                posteriorObservationCount=self.bayes.count,
            )
        if self.replay:
            self.replay.add((previous, proposal.motor, target))
            if self.executed % self.interval == 0:
                losses = []
                for _ in range(self.updates):
                    for head, optimizer in zip(self.heads, self.optimizers):
                        losses.append(head_update(head, optimizer, self.replay.sample(64, self.generator)))
                self.steps += self.updates
                with torch.no_grad():
                    scores = disagreement(ensemble_predictions(self.heads, previous, proposal.motor))
                result.update(updateLoss=sum(losses) / len(losses), scoreAfterUpdate=scores.item(),
                              scoreBeforeUpdate=proposal.score, updateSteps=self.steps)
                self.save()
        return result

    def save(self):
        if self.replay and self.resume:
            checkpoint.save({
                "kind": "clydie-wm-continual", "version": 1, "base": self.base_fingerprint,
                "settings": self.settings, "model": self.model.state_dict(), "ensemble": self.heads.state_dict(),
                "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
                "replay": self.replay.state_dict(), "rng": self.rng.getstate(), "torchRng": torch.get_rng_state(),
                "replayRng": self.generator.get_state(), "executed": self.executed, "updateSteps": self.steps,
            }, self.resume)
        elif self.resume and (self.bayes or self.durable):
            checkpoint.save({
                "kind": self.checkpoint_kind(), "version": 1, "base": self.base_fingerprint,
                "initialized": self.initial_fingerprint, "settings": self.settings,
                "posterior": self.bayes.state_dict() if self.bayes else None,
                "rng": self.rng.getstate(), "torchRng": torch.get_rng_state(), "replayRng": self.generator.get_state(),
                "executed": self.executed, "updateSteps": self.steps,
            }, self.resume)

    def checkpoint_kind(self):
        if self.bayes:
            return "clydie-wm-bayes-play"
        return "clydie-wm-continual" if self.replay else "clydie-wm-frozen-play"

    def restore(self):
        value = checkpoint.load(self.resume, self.checkpoint_kind())
        if value["base"] != self.base_fingerprint or value["settings"] != self.settings:
            raise ValueError("Continual checkpoint model or settings differ. Use --fresh-start or a different --resume path.")
        if self.bayes:
            if value["initialized"] != self.initial_fingerprint:
                raise ValueError("The lifetime belongs to a different initialized Bayesian checkpoint.")
            self.bayes = Posterior(value["posterior"])
            if self.bayes.count != self.bayes.initial_count + value["executed"]:
                raise ValueError("Posterior count disagrees with executed experience.")
            self.bayes.diagnostics()
        if self.replay:
            self.model.load_state_dict(value["model"])
            self.heads.load_state_dict(value["ensemble"])
            for optimizer, state in zip(self.optimizers, value["optimizers"], strict=True):
                optimizer.load_state_dict(state)
            self.replay.restore(value["replay"])
        self.rng.setstate(value["rng"])
        torch.set_rng_state(value["torchRng"])
        self.generator.set_state(value["replayRng"])
        self.executed, self.steps = value["executed"], value["updateSteps"]

    def summary(self):
        result = {"executed": self.executed, "updateSteps": self.steps, "settings": self.settings,
                  "base": self.base_fingerprint}
        if self.bayes:
            result.update(initialized=self.initial_fingerprint, posteriorObservationCount=self.bayes.count,
                          posteriorDiagnostics=self.bayes.diagnostics())
        return result


def serve(agent):
    active = False
    last_id = -1
    for line in sys.stdin:
        message = json.loads(line)
        if not isinstance(message, dict) or message.get("version") != VERSION:
            raise ValueError("Unsupported JSON Lines protocol version.")
        kind = message.get("kind")
        common = ("version", "id", "kind")
        if type(message.get("id")) is not int or message["id"] <= last_id:
            raise ValueError("Expected a new request id.")
        last_id = message["id"]
        response = {"version": VERSION, "id": message["id"], "kind": kind}
        if kind == "reset":
            fields(message, (*common, "sensoryVersion", "observation"), ("logMode",))
            if message["sensoryVersion"] != SENSORY_VERSION:
                raise ValueError("Unsupported tactile sensory version.")
            if active:
                raise ValueError("Finish the active episode before resetting.")
            log_mode = message.get("logMode", "full")
            if log_mode not in ("compact", "full"):
                raise ValueError("Unsupported log mode.")
            agent.reset(message["observation"], log_mode)
            active = True
        elif not active:
            raise ValueError("Send reset before playing.")
        elif kind == "choose":
            fields(message, common)
            response["action"], response["log"] = agent.decide()
        elif kind == "observe":
            fields(message, (*common, "action", "observation", "complete"))
            action_tensor(message["action"])
            if type(message["complete"]) is not bool:
                raise ValueError("Expected a completion flag.")
            response["log"] = agent.observe(message["action"], message["observation"], message["complete"])
        elif kind == "finish":
            fields(message, common)
            response.update(agent.summary())
            agent.save()
            active = False
        else:
            raise ValueError("Unsupported motor protocol operation.")
        print(json.dumps(response, separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--control", choices=("curiosity", "random", "untrained"), default="curiosity")
    parser.add_argument("--curiosity-score", choices=MECHANISMS, default="disagreement")
    parser.add_argument("--bayes", type=Path, default=BAYES)
    parser.add_argument("--motor-bin", type=float, default=.25)
    parser.add_argument("--intensity-bin", type=float, default=.1)
    parser.add_argument("--habituation-alpha", type=float, default=1.)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--epsilon", type=float, default=.15)
    parser.add_argument("--continual", action="store_true")
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--update-interval", type=int, default=32)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--durable", action="store_true")
    args = parser.parse_args()
    if (not 0 <= args.epsilon <= 1 or min(args.candidates, args.threads, args.update_interval, args.updates) < 1
            or args.replay_capacity < 2 or (args.continual and args.control == "untrained")):
        parser.error("Invalid play configuration.")
    use_bayes = args.curiosity_score != "disagreement"
    if use_bayes and (args.continual or args.control == "untrained"):
        parser.error("Bayesian play uses the trained representation and updates the posterior on every action.")
    if (any(not math.isfinite(x) or x < 1e-6 for x in (args.motor_bin, args.intensity_bin))
            or not math.isfinite(args.habituation_alpha) or args.habituation_alpha < 0):
        parser.error("Use positive finite bin widths and a nonnegative habituation exponent.")
    resume = args.resume or (
        BAYES.parent / f"{args.curiosity_score}-{args.seed}-{args.control}.pt" if use_bayes
        else Path("runs/worldmodel/continual.pt")
    )
    if (args.continual or use_bayes or args.durable) and resume.resolve() in (args.model.resolve(), args.bayes.resolve()):
        parser.error("Use a lifetime checkpoint path separate from the immutable inputs.")
    torch.set_num_threads(args.threads)
    trained = checkpoint.load(args.model, "clydie-wm-trained")
    base = fingerprint(args.model)
    initialized = checkpoint.load(args.bayes, KIND) if use_bayes else None
    if initialized and initialized["provenance"]["base"] != base:
        raise ValueError("The Bayesian head was initialized with a different JEPA checkpoint.")
    agent = Agent(trained, args.seed, args.control, args.candidates, args.epsilon, args.continual,
                  args.replay_capacity, args.update_interval, args.updates, resume, initialized=initialized,
                  mechanism=args.curiosity_score, motor_bin=args.motor_bin, intensity_bin=args.intensity_bin,
                  alpha=args.habituation_alpha, durable=args.durable)
    agent.base_fingerprint = base
    agent.initial_fingerprint = fingerprint(args.bayes) if use_bayes else None
    if (args.continual or use_bayes or args.durable) and resume.exists() and not args.fresh_start:
        agent.restore()
    serve(agent)


if __name__ == "__main__":
    main()
