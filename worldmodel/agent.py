"""Long-lived Clydie-WM learner. Standard output is reserved for JSON Lines."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn

from . import checkpoint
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


class Agent:
    def __init__(self, trained, seed, control="curiosity", candidates=64, epsilon=.15,
                 continual=False, capacity=50_000, interval=32, updates=8, resume=None):
        self.control, self.candidates, self.epsilon = control, candidates, epsilon
        self.interval, self.updates = interval, updates
        self.resume, self.replay = resume, None
        self.settings = {"capacity": capacity, "interval": interval, "updates": updates,
                         "control": control, "candidates": candidates, "epsilon": epsilon}
        self.rng = random.Random(seed)
        self.generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.model = (WorldModel(Config(**trained["modelConfig"])).eval().requires_grad_(False)
                      if control == "untrained" else checkpoint.restore_model(trained))
        self.heads = nn.ModuleList(Predictor(self.model.config) for _ in range(trained["run"]["heads"]))
        if control != "untrained":
            self.heads.load_state_dict(trained["ensemble"])
        self.optimizers = []
        self.executed = self.steps = 0
        if continual:
            self.replay = Replay(capacity, trained["historical"])
            self.optimizers = [torch.optim.AdamW(head.parameters(), lr=trained["run"]["lr"]) for head in self.heads]
        self.base_fingerprint = None

    def reset(self, observation):
        self.locations = {}
        self.pending = None
        self.motor = observation["motor"]
        self.mode = observation["handMode"]
        self.contact = None
        with torch.no_grad():
            self.state, _ = self.model.advance(encode(observation), torch.zeros(ACTION_DIM))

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
        predictions = ensemble_predictions(self.heads, states, motors)
        scores = disagreement(predictions)
        exploratory = self.control == "random" or self.rng.random() < self.epsilon
        index = self.rng.randrange(len(actions)) if exploratory else int(scores.argmax())
        self.pending = (actions[index], motors[index], predictions[:, index].mean(0), scores[index])
        log = {"candidates": [{"action": action, "score": score} for action, score in zip(actions, scores.tolist())],
               "selectedIndex": index, "selectedScore": scores[index].item(), "randomExploration": exploratory,
               "motorBefore": self.motor, "handModeBefore": self.mode, "contactBefore": self.contact}
        return actions[index], log

    def observe(self, action, observation, complete=True):
        if self.pending is None or self.pending[0] != action:
            raise ValueError("Feedback does not match the outstanding motor choice.")
        _, motor, prediction, score = self.pending
        self.pending = None
        encoded = encode(observation)
        if not encoded.tokens.numel():
            raise ValueError("Executed motor feedback requires readings.")
        previous = self.state[0, 0]
        with torch.no_grad():
            self.state, target = self.model.advance(encoded, motor, self.state)
        self.motor, self.mode = observation["motor"], observation["handMode"]
        self.contact = observation["readings"][-1]["sense"]["contact"]
        for reading in observation["readings"]:
            sense = reading["sense"]
            if sense["contact"] or sense["proximity"] > 0:
                xy = sense["motor"]
                key = tuple(round(xy[axis] * 100) for axis in ("x", "y"))
                if key not in self.locations and len(self.locations) >= 512:
                    del self.locations[next(iter(self.locations))]
                self.locations[key] = xy.copy()
        result = {"stateAfter": self.state.flatten().tolist(), "complete": complete}
        if not complete:
            return result
        self.executed += 1
        result["predictionLoss"] = (prediction - target).square().mean().item()
        if self.replay:
            self.replay.add((previous, motor, target))
            if self.executed % self.interval == 0:
                losses = []
                for _ in range(self.updates):
                    for head, optimizer in zip(self.heads, self.optimizers):
                        losses.append(head_update(head, optimizer, self.replay.sample(64, self.generator)))
                self.steps += self.updates
                with torch.no_grad():
                    scores = disagreement(ensemble_predictions(self.heads, previous, motor))
                result.update(updateLoss=sum(losses) / len(losses), scoreAfterUpdate=scores.item(),
                              scoreBeforeUpdate=score.item(), updateSteps=self.steps)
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

    def restore(self):
        value = checkpoint.load(self.resume, "clydie-wm-continual")
        if value["base"] != self.base_fingerprint or value["settings"] != self.settings:
            raise ValueError("Continual checkpoint model or settings differ. Use --fresh-start or a different --resume path.")
        self.model.load_state_dict(value["model"])
        self.heads.load_state_dict(value["ensemble"])
        for optimizer, state in zip(self.optimizers, value["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        self.replay.restore(value["replay"])
        self.rng.setstate(value["rng"])
        torch.set_rng_state(value["torchRng"])
        self.generator.set_state(value["replayRng"])
        self.executed, self.steps = value["executed"], value["updateSteps"]


def serve(agent):
    active = False
    for line in sys.stdin:
        message = json.loads(line)
        if not isinstance(message, dict) or message.get("version") != VERSION:
            raise ValueError("Unsupported JSON Lines protocol version.")
        kind = message.get("kind")
        common = ("version", "id", "kind")
        if type(message.get("id")) is not int:
            raise ValueError("Expected a request id.")
        response = {"version": VERSION, "id": message["id"], "kind": kind}
        if kind == "reset":
            fields(message, (*common, "sensoryVersion", "observation"))
            if message["sensoryVersion"] != SENSORY_VERSION:
                raise ValueError("Unsupported tactile sensory version.")
            if active:
                raise ValueError("Finish the active episode before resetting.")
            agent.reset(message["observation"])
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
            agent.save()
            response.update(executed=agent.executed, updateSteps=agent.steps, settings=agent.settings,
                            base=agent.base_fingerprint)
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
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--epsilon", type=float, default=.15)
    parser.add_argument("--continual", action="store_true")
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--update-interval", type=int, default=32)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--resume", type=Path, default=Path("runs/worldmodel/continual.pt"))
    args = parser.parse_args()
    if (not 0 <= args.epsilon <= 1 or min(args.candidates, args.threads, args.update_interval, args.updates) < 1
            or args.replay_capacity < 2 or (args.continual and args.control == "untrained")):
        parser.error("Invalid play configuration.")
    torch.set_num_threads(args.threads)
    trained = checkpoint.load(args.model, "clydie-wm-trained")
    agent = Agent(trained, args.seed, args.control, args.candidates, args.epsilon, args.continual,
                  args.replay_capacity, args.update_interval, args.updates, args.resume)
    with args.model.open("rb") as model:
        agent.base_fingerprint = hashlib.file_digest(model, "sha256").hexdigest()
    if args.continual and args.resume.exists() and not args.fresh_start:
        agent.restore()
    serve(agent)


if __name__ == "__main__":
    main()
