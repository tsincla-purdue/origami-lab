"""Long-lived Clydie-WM learner. Standard output is reserved for JSON Lines."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
from torch import nn

from . import checkpoint
from .bayes import HABITUATED, INFORMATION_GAIN, LEARNING_PROGRESS, MECHANISMS, Features, Posterior, context_signature
from .bayes_init import BAYES, KIND, fingerprint
from .curiosity import disagreement, ensemble_predictions, head_update
from .model import Config, Predictor, WorldModel
from . import motor as motor_policy
from .observation import ACTION_DIM, SENSORY_VERSION, VERSION, action_tensor, encode, encode_grounded, fields
from .retinal_data import decode_frame
from .spatial_memory import SpatialMemory
from .train import MODEL
from .visuotactile import Visuotactile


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
                 durable=False, repertoire=None, repertoire_fingerprint=None, max_bout=4, spatial_model=None):
        self.control, self.candidates, self.epsilon = control, candidates, epsilon
        self.interval, self.updates = interval, updates
        self.resume, self.replay = resume, None
        self.mechanism, self.durable = mechanism, durable
        self.motor_bin, self.intensity_bin, self.alpha = motor_bin, intensity_bin, alpha
        self.bayes = Posterior(initialized["posterior"]) if initialized else None
        self.features = Features(initialized["features"]) if initialized else None
        self.initial_fingerprint = None
        self.repertoire, self.max_bout = repertoire, max_bout
        self.spatial_model = spatial_model
        self.visuotactile = isinstance(spatial_model, Visuotactile)
        self.motor_rng = torch.Generator().manual_seed(seed + 29) if repertoire else None
        self.settings = {"capacity": capacity, "interval": interval, "updates": updates,
                         "control": control, "candidates": candidates, "epsilon": epsilon}
        if self.bayes:
            self.settings.update(mechanism=mechanism, motorBin=motor_bin, intensityBin=intensity_bin, alpha=alpha)
        if self.repertoire:
            self.settings.update(motorFingerprint=repertoire_fingerprint, maxBout=max_bout,
                                 learnedCandidates=candidates // 2)
        if self.spatial_model is not None:
            self.settings["spatialConfig"] = self.spatial_model.config.describe()
        self.rng = random.Random(seed)
        self.generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        if self.spatial_model is not None:
            self.model = self.spatial_model
        else:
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

    def reset(self, observation, log_mode="full", visual=None, *, continued=False):
        if (visual is not None) != self.visuotactile:
            raise ValueError("Reset retinal observation must match the checkpoint modality.")
        retina = decode_frame(visual) if self.visuotactile else None
        encoded = encode(observation)
        self.locations = {}
        self.familiarity, self.last_context = Counter(), {}
        self.log_mode = log_mode
        self.pending = None
        self.bout_left = 0
        self.motor = observation["motor"]
        self.mode = observation["handMode"]
        self.sense = observation["readings"][-1]["sense"] if continued and observation["readings"] else None
        with torch.no_grad():
            motor = torch.zeros(ACTION_DIM)
            if self.spatial_model is not None:
                self.spatial = SpatialMemory(self.spatial_model.config, origin=observation if continued else None)
                initial = encode_grounded(observation, observation["motor"], tactile=encoded)
                self.advance_spatial(initial, motor, retina=retina)
            else:
                self.state, _ = self.model.advance(encoded, motor)
            if self.repertoire:
                self.motor_state = self.repertoire.advance(encoded, torch.zeros(ACTION_DIM))
                self.motor_input = encoded.motor

    def advance_spatial(self, grounded, action, state=None, *, retina=None):
        local = torch.from_numpy(self.spatial.local())
        if self.visuotactile:
            self.retina = retina
            self.motor_tensor = grounded.tactile.motor
            self.state, target, self.visual_field = self.model.advance(
                grounded, action, local, state, retina=self.retina)
        else:
            self.state, target = self.model.advance(grounded, action, local, state)
        return target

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
            if self.opening_cue:
                choices += ("release",)
                weights += (8,)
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

    @property
    def opening_cue(self):
        return (getattr(self, "opening_resistance", False) and self.mode == "idle" and self.sense
                and self.sense["outcome"] is None and any(
                    event["kind"] == "resistance" and event.get("outcome") == "unverified"
                    for event in self.sense["events"]))

    def score_bayesian(self, actions, predictor_inputs):
        features = self.features(self.state[0].expand(len(actions), -1), predictor_inputs)
        q, ig, progress = self.bayes.scores(features)
        contexts = [context_signature(self.motor, self.mode, self.sense, action, self.motor_bin,
                                      self.intensity_bin) for action in actions]
        counts = [self.familiarity[context] for context in contexts]
        habituated = ig / (1 + torch.tensor(counts, dtype=ig.dtype)).pow(self.alpha)
        scores = {INFORMATION_GAIN: ig, LEARNING_PROGRESS: progress, HABITUATED: habituated}[self.mechanism]
        return (features, q, ig, progress, habituated, scores), contexts, counts

    @torch.no_grad()
    def decide(self):
        if self.pending is not None:
            raise ValueError("A motor choice is already awaiting execution.")
        continuing = self.bout_left > 0
        solo = self.control == "motor-only"
        if continuing or solo:
            actions = self.repertoire.sample(self.motor_state, self.motor_input, 1, self.motor_rng)
            primitive_count, learned_count = 0, 0
        else:
            learned_count = self.candidates // 2 if self.repertoire else 0
            primitive_count = self.candidates - learned_count
            actions = [self.candidate() for _ in range(primitive_count)]
            if learned_count:
                actions += self.repertoire.sample(self.motor_state, self.motor_input, learned_count, self.motor_rng)
        motors = torch.stack([action_tensor(action) for action in actions])
        states = self.state[0].expand(len(actions), -1)
        predictor_inputs = motors
        spatial_log = {}
        if self.spatial_model is not None:
            started = perf_counter()
            queries = torch.from_numpy(self.spatial.query(actions))
            predictor_inputs = (self.model.candidate_inputs(motors, queries, self.retina, self.visual_field, self.motor_tensor)
                                if self.visuotactile else torch.cat((motors, queries), dim=-1))
            spatial_log = {"queryMilliseconds": (perf_counter() - started) * 1000, "epoch": self.spatial.epoch,
                           "traceCells": self.spatial.trace.size, "manipulationCells": self.spatial.manipulation.size}
        retrieval = {}
        native = len(actions)
        if self.bayes:
            values, contexts, counts = self.score_bayesian(actions, predictor_inputs)
            source = getattr(self, "social_catalogue", None)
            if source is not None:
                retrieval_started = perf_counter()
                extra, retrieval = source.propose(self, actions)
                if extra:
                    extra_motors = torch.stack([action_tensor(action) for action in extra])
                    touch = torch.from_numpy(self.spatial.query(extra))
                    inputs = self.model.candidate_inputs(extra_motors, touch, self.retina,
                                                         self.visual_field, self.motor_tensor)
                    extra_values, extra_contexts, extra_counts = self.score_bayesian(extra, inputs)
                    values = [torch.cat((x, y)) for x, y in zip(values, extra_values, strict=True)]
                    actions += extra
                    motors = torch.cat((motors, extra_motors))
                    contexts += extra_contexts
                    counts += extra_counts
                if retrieval:
                    retrieval["milliseconds"] = (perf_counter() - retrieval_started) * 1000
            social_end = len(actions)
            personal = getattr(self, "autobiography", None)
            if personal:
                actions, motors, values, contexts, counts = personal.expand(
                    self, actions, motors, values, contexts, counts, native, retrieval)
            features, q, ig, progress, habituated, scores = values
        else:
            predictions = ensemble_predictions(self.heads, states, predictor_inputs)
            scores = disagreement(predictions)
        exploratory = not (continuing or solo) and (self.control == "random" or self.rng.random() < self.epsilon)
        eye = getattr(self, "eye35", None)
        if eye is not None:
            scores = eye.adjust(self, actions, scores, exploratory or continuing or solo)
        index = self.rng.randrange(len(actions)) if exploratory else int(scores.argmax())
        thought = getattr(getattr(self, "autobiography", None), "thought", None)
        if thought is not None:
            index = personal.thought_rank(self, actions, features, scores, index, exploratory, continuing or solo)
        selected = scores[index].item()
        log = {"selectedAction": actions[index], "selectedIndex": index, "selectedScore": selected,
               "selectionMechanism": self.mechanism if self.control != "random" else "random",
               "randomExploration": exploratory, "motorBefore": self.motor, "handModeBefore": self.mode,
               "contactBefore": self.sense["contact"] if self.sense else None}
        if getattr(self, "record_opening_offers", False):
            log["unfoldOffered"] = any(action["action"] == "unfold" for action in actions)
        if spatial_log:
            spatial_log["selectedPath"] = self.spatial.path(actions[index])
            if self.log_mode == "full":
                spatial_log["paths"] = [self.spatial.path(action) for action in actions]
            log["spatial"] = spatial_log
        if self.repertoire:
            learned = index >= primitive_count
            if solo:
                source = "isolated-motor"
            elif continuing:
                source = "learned-continuation"
            else:
                source = ("random" if exploratory else "intrinsic") + ("-learned" if learned else "-primitive")
            if learned and not (continuing or solo):
                self.bout_left = self.max_bout
            log.update(proposalSource=source, learnedProposalsOffered=learned_count,
                       learnedBoutInitiator=learned and not (continuing or solo), learnedContinuation=continuing,
                       freeDecision=not (continuing or solo))
            if continuing or solo:
                log["selectionMechanism"] = "motor-policy"
        if self.bayes:
            self.pending = Proposal(actions[index], motors[index], self.bayes.predict(features[index]), selected,
                                    features[index], contexts[index])
            def candidate_log(i):
                return {"action": actions[i], "score": scores[i].item(), "predictiveLeverage": q[i].item(),
                        "informationGain": ig[i].item(), "expectedLearningProgress": progress[i].item(),
                        "familiarityCount": counts[i], "adjustedCuriosityScore": habituated[i].item()}
            log["selectedCandidate"] = candidate_log(index)
            if retrieval:
                order = sorted(range(len(actions)), key=lambda i: (-scores[i].item(), i))
                for offer in retrieval["offers"]:
                    i = offer["candidateIndex"]
                    offer.update(candidate_log(i), rank=order.index(i) + 1, selected=actions[i] == actions[index])
                log["socialRetrieval"] = {**retrieval, "nativeCandidates": native, "totalCandidates": len(actions),
                                          "exclusiveSelection": native <= index < social_end}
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
        if self.repertoire and "candidates" in log:
            for k, candidate in enumerate(log["candidates"]):
                candidate["proposalGenerator"] = "primitive" if k < primitive_count else "motor-model"
        return actions[index], log

    def observe(self, action, observation, complete=True, visual=None, *, learn=True):
        if self.pending is None or self.pending.action != action:
            raise ValueError("Feedback does not match the outstanding motor choice.")
        if (visual is not None) != (self.visuotactile and complete):
            raise ValueError("Outcome retinal observation must match the checkpoint and completion.")
        if self.visuotactile and not complete:
            # A partial decision ends the host episode. Its unobserved outcome cannot update the posterior.
            self.pending = None
            return {"complete": False}
        retina = decode_frame(visual) if self.visuotactile else None
        encoded = encode(observation)
        if not encoded.tokens.numel():
            raise ValueError("Executed motor feedback requires readings.")
        proposal = self.pending
        self.pending = None
        previous = self.state[0, 0]
        with torch.no_grad():
            if self.spatial_model is not None:
                grounded = encode_grounded(observation, self.motor, action, tactile=encoded)
                self.spatial.observe(action, observation)
                target = self.advance_spatial(grounded, proposal.motor, self.state, retina=retina)
            else:
                self.state, target = self.model.advance(encoded, proposal.motor, self.state)
            if self.repertoire:
                self.motor_state = self.repertoire.advance(encoded, proposal.motor, self.motor_state)
                self.motor_input = encoded.motor
                if self.bout_left:
                    replaced = self.bout_left < self.max_bout and (
                        action["action"] == "beginDrag" or
                        (action["action"] == "beginTrace" and action.get("at") != self.motor))
                    active = observation["handMode"] != "idle" and not replaced
                    self.bout_left = self.bout_left - 1 if complete and active else 0
        self.motor, self.mode = observation["motor"], observation["handMode"]
        self.sense = observation["readings"][-1]["sense"]
        if learn:
            for reading in observation["readings"]:
                sense = reading["sense"]
                if sense["contact"] or sense["proximity"] > 0:
                    xy = sense["motor"]
                    key = tuple(round(xy[axis] * 100) for axis in ("x", "y"))
                    if key not in self.locations and len(self.locations) >= 512:
                        del self.locations[next(iter(self.locations))]
                    self.locations[key] = xy.copy()
        result = {"complete": complete}
        if self.spatial_model is not None:
            result.update(sensoryReadings=len(observation["readings"]), sensoryTokens=len(encoded.tokens),
                          spatialEpochAfter=self.spatial.epoch)
        if self.log_mode == "full":
            result["stateAfter"] = self.state.flatten().tolist()
        if not complete or not learn:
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
        motor_rng = {"motorRng": self.motor_rng.get_state()} if self.repertoire else {}
        if self.replay and self.resume:
            checkpoint.save({
                "kind": "clydie-wm-continual", "version": 1, "base": self.base_fingerprint,
                "settings": self.settings, "model": self.model.state_dict(), "ensemble": self.heads.state_dict(),
                "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
                "replay": self.replay.state_dict(), "rng": self.rng.getstate(), "torchRng": torch.get_rng_state(),
                "replayRng": self.generator.get_state(), "executed": self.executed, "updateSteps": self.steps,
                **motor_rng,
            }, self.resume)
        elif self.resume and (self.bayes or self.durable):
            checkpoint.save(self.policy_state(), self.resume)

    def policy_state(self):
        return {
            "kind": self.checkpoint_kind(), "version": 1, "base": self.base_fingerprint,
            "initialized": self.initial_fingerprint, "settings": self.settings,
            "posterior": self.bayes.state_dict() if self.bayes else None,
            "rng": self.rng.getstate(), "torchRng": torch.get_rng_state(), "replayRng": self.generator.get_state(),
            "executed": self.executed, "updateSteps": self.steps,
            **({"motorRng": self.motor_rng.get_state()} if self.repertoire else {}),
        }

    def checkpoint_kind(self):
        if self.bayes:
            return "clydie-wm-bayes-play"
        return "clydie-wm-continual" if self.replay else "clydie-wm-frozen-play"

    def restore(self):
        self.restore_policy(checkpoint.load(self.resume, self.checkpoint_kind()))

    def restore_policy(self, value):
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
        if self.repertoire:
            self.motor_rng.set_state(value["motorRng"])
        self.executed, self.steps = value["executed"], value["updateSteps"]

    def summary(self):
        result = {"executed": self.executed, "updateSteps": self.steps, "settings": self.settings,
                  "base": self.base_fingerprint}
        if self.bayes:
            result.update(initialized=self.initial_fingerprint, posteriorObservationCount=self.bayes.count,
                          posteriorDiagnostics=self.bayes.diagnostics())
        return result


def serve(agent, extension=None):
    eye = getattr(agent, "eye35", None)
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
        if extension is not None and kind in ("status", "commit"):
            if active:
                raise ValueError("Finish the active episode before accessing the lifetime.")
            response.update(extension(kind, message))
        elif kind == "reset":
            fields(message, (*common, "sensoryVersion", "observation"), ("logMode", "visual"))
            if message["sensoryVersion"] != SENSORY_VERSION:
                raise ValueError("Unsupported tactile sensory version.")
            if active:
                raise ValueError("Finish the active episode before resetting.")
            log_mode = message.get("logMode", "full")
            if log_mode not in ("compact", "full"):
                raise ValueError("Unsupported log mode.")
            agent.reset(message["observation"], log_mode, message.get("visual"))
            if eye:
                eye.begin(agent)
            active = True
        elif not active:
            raise ValueError("Send reset before playing.")
        elif eye and kind == "inspect35":
            fields(message, (*common, "legal", "remaining"))
            response["switch"] = eye.request(agent, message["legal"], message["remaining"])
        elif eye and kind == "crop35":
            fields(message, (*common, "frame"))
            if not eye.waiting or not message["frame"]:
                raise ValueError("Unexpected optical observation")
            eye.frame(agent, message["frame"])
        elif kind == "choose":
            fields(message, common)
            response["action"], response["log"] = agent.decide()
            if eye:
                eye.seal(agent, response["action"], response["log"])
        elif kind == "human" and getattr(agent, "social_catalogue", None) is not None:
            fields(message, (*common, "action"))
            response["log"] = agent.prepare_human(message["action"])
        elif kind == "observe":
            fields(message, (*common, "action", "observation", "complete"), ("visual",))
            action_tensor(message["action"])
            if type(message["complete"]) is not bool:
                raise ValueError("Expected a completion flag.")
            response["log"] = agent.observe(message["action"], message["observation"], message["complete"], message.get("visual"))
            if eye:
                eye.observe(agent, message["action"], message["complete"])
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
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--control", choices=("curiosity", "random", "untrained", "motor-only"), default="curiosity")
    parser.add_argument("--motor-model", type=Path)
    parser.add_argument("--max-bout", type=int, default=4)
    parser.add_argument("--curiosity-score", choices=MECHANISMS)
    parser.add_argument("--bayes", type=Path)
    parser.add_argument("--spatial", action="store_true")
    parser.add_argument("--visuotactile", action="store_true")
    parser.add_argument("--movement-step", type=float)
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
    if args.visuotactile:
        args.spatial = True
        if args.model is None or args.bayes is None:
            parser.error("Provide the visuotactile JEPA and Bayesian checkpoints.")
    if (not 0 <= args.epsilon <= 1 or min(args.candidates, args.threads, args.update_interval, args.updates) < 1
            or args.replay_capacity < 2 or (args.continual and args.control == "untrained")):
        parser.error("Invalid play configuration.")
    args.curiosity_score = args.curiosity_score or (HABITUATED if args.spatial else "disagreement")
    use_bayes = args.curiosity_score != "disagreement"
    if args.spatial and (args.curiosity_score != HABITUATED or args.control not in ("curiosity", "random")
                         or args.motor_model or args.continual):
        parser.error("Stage 1 uses primitive actions with habituated information gain or matched random selection.")
    if args.spatial:
        from .train_spatial import STAGE
        from .spatial_model import KIND as SPATIAL_KIND, restore as restore_spatial
        args.model = args.model or STAGE / "spatial-model.pt"
        args.bayes = args.bayes or STAGE / "spatial-bayes.pt"
        if args.visuotactile:
            from .visuotactile import KIND as SPATIAL_KIND, restore as restore_spatial
    else:
        args.model, args.bayes = args.model or MODEL, args.bayes or BAYES
    if (args.control == "motor-only" and (not args.motor_model or use_bayes or args.continual)
            or args.motor_model and args.candidates < 2 or not 1 <= args.max_bout <= 4):
        parser.error("Use a repertoire with at least two candidate slots, and a bout limit of one to four.")
    if use_bayes and (args.continual or args.control == "untrained"):
        parser.error("Bayesian play uses the trained representation and updates the posterior on every action.")
    if (any(not math.isfinite(x) or x < 1e-6 for x in (args.motor_bin, args.intensity_bin))
            or not math.isfinite(args.habituation_alpha) or args.habituation_alpha < 0):
        parser.error("Use positive finite bin widths and a nonnegative habituation exponent.")
    resume = args.resume or (
        args.bayes.parent / f"{'spatial-' if args.spatial else ''}{args.curiosity_score}-{args.seed}-{args.control}.pt"
        if use_bayes
        else Path("runs/worldmodel/continual.pt")
    )
    immutable = {path.resolve() for path in (args.model, args.bayes, args.motor_model) if path}
    if (args.continual or use_bayes or args.durable) and resume.resolve() in immutable:
        parser.error("Use a lifetime checkpoint path separate from the immutable inputs.")
    torch.set_num_threads(args.threads)
    trained = checkpoint.load(args.model, SPATIAL_KIND if args.spatial else "clydie-wm-trained")
    spatial_model = restore_spatial(trained) if args.spatial else None
    if spatial_model is not None and (args.movement_step or .01) != spatial_model.config.step:
        parser.error("Use the movement interval recorded in the spatial checkpoint.")
    base = fingerprint(args.model)
    initialized = checkpoint.load(args.bayes, KIND) if use_bayes else None
    if initialized and initialized["provenance"]["base"] != base:
        raise ValueError("The Bayesian head was initialized with a different JEPA checkpoint.")
    repertoire = motor_policy.restore(checkpoint.load(args.motor_model, motor_policy.KIND)) if args.motor_model else None
    agent = Agent(trained, args.seed, args.control, args.candidates, args.epsilon, args.continual,
                  args.replay_capacity, args.update_interval, args.updates, resume, initialized=initialized,
                  mechanism=args.curiosity_score, motor_bin=args.motor_bin, intensity_bin=args.intensity_bin,
                  alpha=args.habituation_alpha, durable=args.durable, repertoire=repertoire,
                  repertoire_fingerprint=fingerprint(args.motor_model) if repertoire else None, max_bout=args.max_bout,
                  spatial_model=spatial_model)
    agent.base_fingerprint = base
    agent.initial_fingerprint = fingerprint(args.bayes) if use_bayes else None
    if (args.continual or use_bayes or args.durable) and resume.exists() and not args.fresh_start:
        agent.restore()
    serve(agent)


if __name__ == "__main__":
    main()
