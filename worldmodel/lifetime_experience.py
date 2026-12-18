"""Paired prequential predictions and independent frozen-perception verification."""

import base64
from bisect import bisect_right
from collections import Counter
from hashlib import sha256

import torch

from .agent import Agent, Proposal
from .spatial_memory import SpatialMemory
from .evaluate_temporal import mode_metrics, tactile_metrics, visual_metrics
from .next_view import NextView
from .observation import Encoded, Grounded, action_tensor
from .spatial_dataset import SpatialEpisode, prepare_episode
from .spatial_sensory import TARGETS, extract_targets
from .temporal import Belief
from .temporal_cache import cache_episode

PREDICTORS = ("adaptive", "frozen")
LEARN_FIELDS = ("id", "h", "field", "visual", "tactile", "grounded", "motor", "available", "previous",
                "local", "actions", "touch", "senses", "applicable")


GAIN_EDGES = (0., .001, .003, .01, .03, .1, .3, 1.)
MOTOR_OBSERVATIONS = ("gripAttempts", "successfulGrips", "foldAttempts", "unfoldAttempts", "snapAcquisitions",
                      "validationOutcomes", "afterGripActions")


def selected_gain_histogram(decisions):
    counts = [0] * (len(GAIN_EDGES) + 1)
    for row in decisions:
        counts[bisect_right(GAIN_EDGES, row["selectedCandidate"]["informationGain"])] += 1
    return counts


def autonomous_contact_categories(rows, sources):
    return dict(Counter(reading["sense"]["contact"]
                        for row, source in zip(rows, sources, strict=True) if source != "human"
                        for reading in row["next"]["readings"] if reading["sense"]["contact"]))


def merge_metrics(result, other):
    for group, entries in other.items():
        target = result.setdefault(group, {})
        for name, (count, adaptive, frozen) in entries.items():
            previous = target.get(name, (0, 0., 0.))
            target[name] = [previous[0] + count, previous[1] + adaptive, previous[2] + frozen]
    return result


def rates(records):
    return {group: {metric: {"count": count, "adaptive": adaptive / count, "frozen": frozen / count}
                    for metric, (count, adaptive, frozen) in data.items() if count}
            for group, data in records.items()}


def summary_metrics(predictions, projected, scenes, transforms, availability, keep=None):
    report = {}
    last = scenes[0]
    for i, (row, pair) in enumerate(zip(projected, predictions, strict=True)):
        after = row["next"]["readings"]
        sensed = [reading["sense"] for reading in after]
        events = {e["kind"] for sense in sensed for e in sense["events"]}
        contact = any(sense["contact"] is not None for sense in sensed) or "contact" in events
        group = ["all", "contact" if contact else "withoutContact"]
        if row["action"]["action"] == "beginDrag" or any(r["handMode"] == "dragging" for r in after) or (
                i and projected[i - 1]["next"]["handMode"] == "dragging"):
            group.append("manipulation")
        if transforms[i]:
            group.append("materialTransformation")
        if availability[i + 1]:
            if last is not None:
                group.append("opticalChange" if scenes[i + 1] != last else "opticallyUnchanged")
            last = scenes[i + 1]
            if not availability[i]:
                group.append("restoredVision")
        else:
            group.append("withoutVision")
        group.extend(event for event in ("grip-acquired", "grip-failed", "snap-acquired", "snap-lost", "resistance")
                     if event in events)
        if keep is not None and not keep[i]:
            continue
        values = {name: [1, value, pair[1][name]] for name, value in pair[0].items()}
        merge_metrics(report, {key: values for key in group})
    return report


class PairedAgent(Agent):
    """The Stage 1.5 agent chooses actions and updates its own Bayesian posterior."""

    autobiography = None

    def __init__(self, *args, models, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_models = models
        self.online = None
        self.visual_curiosity = None
        self.sheet_origin = None
        self.on_episode_start = None
        self.episode_index = 0

    @property
    def next_view(self):
        if isinstance(self.visual_curiosity, NextView):
            return self.visual_curiosity

    def reset(self, observation, log_mode="compact", visual=None):
        if self.online is not None:
            raise ValueError("Publish the previous episode before resetting the hand.")
        if self.on_episode_start is not None:
            self.on_episode_start()
        self.online, self.experience, self.errors, self.choices, self.sealed = [], [], [], [], []
        self.prequential_trace = []
        self.sources = []
        self.personal_logs = []
        self.pending_source = "autonomous-native"
        self.retinal = sha256()
        self.forecast_digest = sha256()
        self.selected = None
        self.start_count = self.executed
        continued = bool(observation["readings"] or observation["handMode"] != "idle"
                         or observation["motor"] != {"x": 0, "y": 0})
        saved_origin = origin = self.sheet_origin
        if self.visual_curiosity is not None:
            spatial = origin.get("spatial") if origin else None
            if origin and (spatial is None or spatial["position"] != observation["motor"]
                           or spatial["mode"] != observation["handMode"]):
                # An interrupted motor command can leave an unobserved hand pose.
                self.sheet_origin = origin = None
                if self.autobiography:
                    self.autobiography.boundary("continuity")
            self.visual_curiosity.attention = (origin["attention"].clone() if origin else
                                               torch.zeros_like(self.visual_curiosity.attention))
        super().reset(observation, log_mode, visual, continued=continued or self.sheet_origin is not None)
        if self.sheet_origin:
            self.locations = self.sheet_origin["locations"].copy()
        self.record_retina(visual)
        self.initial = observation
        actual = self.actual_belief()
        self.beliefs = [actual] * len(PREDICTORS)
        if self.sheet_origin and not bool(actual.observed[0]):
            fields = self.sheet_origin.get("beliefFields")
            if fields is not None:
                self.beliefs = [Belief(actual.h, fields[name].clone(), actual.motor, actual.observed)
                                for name in PREDICTORS]
        if self.next_view is not None:
            memory = self.sheet_origin.get("nextView") if self.sheet_origin else None
            self.next_view.reset(memory, self.online[-1])
            self.next_view_tactile = memory["tactile"] if memory else self.online[-1]["tactile"]
            if saved_origin:
                self.familiarity.update(saved_origin.get("familiarity", {}))
                if not memory and saved_origin.get("nextView", {}).get("pending"):
                    self.next_view.censored += 1
        catalogue = getattr(self, "social_catalogue", None)
        if catalogue is not None:
            catalogue.reload()

    def record_retina(self, visual):
        self.retinal.update(base64.b64decode(visual, validate=True))

    @torch.no_grad()
    def advance_spatial(self, grounded, action, state=None, *, retina=None):
        carry = self.sheet_origin if state is None else None
        if carry:
            self.spatial = SpatialMemory.from_checkpoint(self.model.config, carry["spatial"])
        target = super().advance_spatial(grounded, action, state, retina=retina)
        if carry:
            self.state = carry["hidden"].clone()
        tactile = grounded.tactile
        context = (self.model.encode([tactile.tokens], [grounded.spatial])[1][0]
                   if len(tactile.tokens) else action.new_zeros(48))
        embedding = (self.model.vision.pool(self.visual_field[None])[0]
                     if bool(retina.available) else self.visual_field.new_zeros(32))
        self.online.append({"h": self.state[0, 0], "tactile": target, "field": self.visual_field,
                            "visual": embedding, "motor": tactile.motor, "grounded": context,
                            "available": retina.available, "local": torch.from_numpy(self.spatial.local()),
                            "previous": action})
        return target

    def sheet_memory(self, *, complete=True):
        result = {}
        if self.next_view is not None:
            result["familiarity"] = dict(self.familiarity)
        if complete:
            result.update(spatial=self.spatial.checkpoint(), hidden=self.state.clone(), locations=self.locations.copy(),
                          attention=self.visual_curiosity.attention.clone(),
                          beliefFields={name: belief.field.clone()
                                        for name, belief in zip(PREDICTORS, self.beliefs, strict=True)})
            if self.next_view is not None:
                result["nextView"] = {**self.next_view.sheet_state(), "tactile": self.next_view_tactile}
        return result

    def score_bayesian(self, actions, predictor_inputs):
        values, contexts, counts = super().score_bayesian(actions, predictor_inputs)
        if self.visual_curiosity is not None:
            scores = sum(self.visual_curiosity.score_terms(self, predictor_inputs, values[-1]))
            values = (*values[:-1], scores)
        return values, contexts, counts

    def actual_belief(self):
        row = self.online[-1]
        return Belief(row["h"][None], row["field"][None], row["motor"][None], row["available"][None])

    def candidate_inputs(self, actions):
        motor = torch.stack([action_tensor(action) for action in actions])
        touch = torch.from_numpy(self.spatial.query(actions))
        return self.model.candidate_inputs(motor, touch, self.retina, self.visual_field, self.motor_tensor)

    @torch.no_grad()
    def candidate_terms(self, actions):
        inputs = self.candidate_inputs(actions)
        values, _, _ = super().score_bayesian(actions, inputs)
        scores = self.visual_curiosity.score_terms(self, inputs, values[-1])
        return [{"tactileGain": t, "visualGain": v, "attention": a, "total": t + v + a}
                for t, v, a in zip(*(term.tolist() for term in scores), strict=True)]

    @torch.no_grad()
    def decide(self):
        if self.autobiography:
            self.autobiography.prepare(self)
        action, log = super().decide()
        if self.autobiography:
            self.autobiography.selected(self, log)
        self.pending_source = ("autonomous-retrieved" if log.get("socialRetrieval", {}).get("exclusiveSelection")
                               else "autonomous-native")
        self.seal(action)
        if self.autobiography and self.autobiography.pursuit:
            self.autobiography.seal_pursuit(self)
        if self.visual_curiosity is not None:
            log["selectionMechanism"] = "random" if log["randomExploration"] else "visuotactile-curiosity"
            log["curiosityTerms"] = self.selected_terms
        if self.next_view is not None:
            log.update(visualPredictor=self.next_view.version,
                       nextViewForecast=self.next_view.forecast_record(self.visual_forecast))
            for group in (log.get("candidates"), log.get("socialRetrieval", {}).get("offers")):
                if group:
                    terms = self.candidate_terms([candidate["action"] for candidate in group])
                    for candidate, scores in zip(group, terms, strict=True):
                        candidate["curiosityTerms"] = scores
        if self.autobiography:
            self.last_personal = log["stage31"]
        return action, log

    @torch.no_grad()
    def prepare_human(self, action):
        if self.pending is not None:
            raise ValueError("A motor choice is already awaiting execution.")
        if self.autobiography:
            self.autobiography.boundary("transfer")
        self.pending_source = "human"
        self.human_learning_before = (self.executed, self.bayes.count, self.familiarity.copy(), self.locations.copy())
        self.pending = Proposal(action, action_tensor(action), None, 0.)
        hashes, forecasts = self.seal(action)
        result = {"selectedAction": action, "source": "human", "context": self.social_catalogue.context(self),
                "forecastSha256": dict(zip(PREDICTORS, hashes, strict=True)), "forecast": [
                    {"tactile": f.tactile.tolist(), "visual": f.visual.tolist(),
                     "field": f.belief.field.tolist(), "modeLogits": f.mode_logits.tolist()} for f in forecasts]}
        if self.next_view is not None:
            result.update(visualPredictor=self.next_view.version,
                          nextViewForecast=self.next_view.forecast_record(self.visual_forecast))
        return result

    def seal(self, action):
        touch = torch.from_numpy(self.spatial.query([action]))
        if self.visual_curiosity is not None:
            inputs = self.model.candidate_inputs(self.pending.motor[None], touch,
                                                 self.retina, self.visual_field, self.motor_tensor)
            self.visual_forecast = self.visual_curiosity.forecast(self, action, inputs)
            if self.pending_source != "human":
                values, _, _ = super().score_bayesian([action], inputs)
                terms = self.visual_curiosity.score_terms(self, inputs, values[-1])
                self.selected_terms = dict(zip(("tactileGain", "visualGain", "attention"),
                                               (term.item() for term in terms), strict=True))
            else:
                feature = self.features(self.state[0], inputs)[0]
                self.human_tactile_forecast = self.bayes.predict(feature)
        forecasts = [model.transition(belief, self.pending.motor[None], touch)
                     for model, belief in zip(self.temporal_models, self.beliefs, strict=True)]
        hashes = []
        for forecast in forecasts:
            digest = sha256()
            for value in (forecast.tactile, forecast.visual, forecast.belief.field, forecast.mode_logits):
                digest.update(value.contiguous().numpy().tobytes())
            hashes.append(digest.hexdigest())
        self.selected = (action, touch[0], forecasts, hashes)
        return hashes, forecasts

    @torch.no_grad()
    def observe(self, action, observation, complete=True, visual=None):
        if self.selected is None or self.selected[0] != action:
            raise ValueError("No paired prequential forecast exists for the selected action.")
        _, touch, forecasts, hashes = self.selected
        source = self.pending_source
        result = super().observe(action, observation, complete, visual, learn=source != "human")
        self.selected = None
        if source == "human":
            before = self.human_learning_before
            if before != (self.executed, self.bayes.count, self.familiarity, self.locations):
                raise RuntimeError("Human observation changed an autonomous learning counter or familiarity.")
            result["learningBoundary"] = {"autonomousDecisions": self.executed, "posteriorObservations": self.bayes.count,
                                          "familiarityObservations": sum(self.familiarity.values())}
        if not complete:
            if self.autobiography:
                self.autobiography.boundary("interruption")
            if self.next_view is not None:
                self.next_view.censor(self.visual_forecast)
            return result
        self.record_retina(visual)
        row = {"decision": len(self.experience), "action": action, "next": observation}
        self.experience.append(row)
        self.sources.append(source)
        sensed, applicable = extract_targets(row)
        observation = self.online[-1]
        if self.visual_curiosity is not None:
            tactile_error = ((self.human_tactile_forecast - observation["tactile"]).square().mean().item()
                             if source == "human" else result["predictionErrorBeforeUpdate"])
            if self.next_view is not None:
                result["stage281"] = self.next_view.observe(
                    self.visual_forecast, observation, tactile_error, self.bayes.noise, learn=source != "human")
                self.next_view_tactile = observation["tactile"]
            else:
                result["stage28"] = self.visual_curiosity.observe(
                    self.visual_forecast, observation, tactile_error, self.bayes.noise,
                    forecasts[0].belief.field[0], learn=source != "human")
        if self.autobiography and source != "human":
            self.personal_logs.append(self.last_personal)
            self.autobiography.feedback(self, result)
        mode = observation["motor"][None, 2:].argmax(-1)
        pair = []
        for forecast in forecasts:
            decoded = self.model.sensory_decoder.readout(forecast.tactile)
            measures = {**tactile_metrics(forecast.tactile, observation["tactile"][None], decoded,
                                         sensed[None], applicable[None]), **mode_metrics(forecast.mode_logits, mode)}
            if bool(observation["available"]):
                measures.update(visual_metrics(forecast.visual, forecast.belief.field,
                    observation["visual"][None], observation["field"][None]))
            for name in ("gripAcquired", "gripFailed", "snapAcquired", "snapLost"):
                column = TARGETS.index(name)
                if bool(applicable[column]):
                    measures[name + "Accuracy"] = (decoded[0, column] >= .5) == sensed[column].bool()
            pair.append({key: float(value) for key, value in measures.items()})
        self.errors.append(pair)
        self.choices.append(touch)
        self.prequential_trace.append({
            "decision": row["decision"], "forecastSha256": dict(zip(PREDICTORS, hashes, strict=True)),
            "metrics": dict(zip(PREDICTORS, pair, strict=True)),
        })
        self.sealed.append([{"tactile": f.tactile[0], "visual": f.visual[0], "field": f.belief.field[0],
                              "modeLogits": f.mode_logits[0]} for f in forecasts])
        for digest in hashes:
            self.forecast_digest.update(bytes.fromhex(digest))
        actual = self.actual_belief()
        if bool(actual.observed[0]):
            self.beliefs = [actual] * 2
        else:
            self.beliefs = [Belief(actual.h, model.correct(f.belief.field, actual.h, observation["tactile"][None],
                            actual.motor), actual.motor, actual.observed)
                            for model, f in zip(self.temporal_models, forecasts, strict=True)]
        if source == "human":
            result["postContext"] = self.social_catalogue.context(self)
        return result


@torch.no_grad()
def replay_cache(base, identifier, public, retina, scenes, transforms, *, continued=False, origin=None):
    prepared = prepare_episode({"id": identifier, **public}, base.config, continued=continued or origin is not None,
                               memory=origin["spatial"] if origin else None)
    observations = [Grounded(Encoded(token, motor, target), spatial) for token, motor, target, spatial in zip(
        prepared["tokens"].split(prepared["lengths"]), prepared["motor"], prepared["targets"],
        prepared["ground"].split(prepared["lengths"]), strict=True)]
    targets, masks = zip(*(extract_targets(row) for row in public["transitions"]), strict=True)
    ep = SpatialEpisode(identifier, observations, prepared["actions"], prepared["local"], prepared["query"],
                        (torch.stack(targets), torch.stack(masks)))
    return cache_episode(base, ep, retina, public, scenes, transforms, initial_h=origin["hidden"] if origin else None)


def verify_online(agent, data):
    for key in agent.online[0]:
        actual = torch.stack([row[key] for row in agent.online])
        torch.testing.assert_close(actual, data[key], atol=2e-5, rtol=2e-5, msg=f"Independent replay differs for {key}.")
    torch.testing.assert_close(torch.stack(agent.choices), data["touch"], atol=0., rtol=0.)


def behavior(projected, decisions, sources=None, initial=None):
    coverage, encounters, actions, events = set(), set(), Counter(), Counter()
    contact, revisits, failed, repeated_failures = 0, 0, 0, 0
    trace, grip = [], []
    trace_length = grip_length = 0
    previous_failure, prior_mode = None, initial["handMode"] if initial else "idle"
    snap_followup = Counter()
    after_snap = False
    selected = []
    prior_autonomous = sources is None
    for i, row in enumerate(projected):
        mode = row["next"]["handMode"]
        if sources is not None and sources[i] == "human":
            if prior_autonomous and prior_mode == "tracing":
                trace.append(trace_length)
            if prior_autonomous and prior_mode == "dragging":
                grip.append(grip_length)
            trace_length = grip_length = 0
            prior_autonomous, prior_mode = False, mode
            previous_failure, after_snap = None, False
            continue
        selected.append(decisions[row["decision"] if sources is not None else i])
        observations = row["next"]["readings"]
        reach = row["next"]["motor"]
        cell = tuple(int((reach[axis] + 1) * 8) for axis in ("x", "y"))
        revisits += cell in encounters
        for sample in observations:
            sense = sample["sense"]
            pos = tuple(int((sense["motor"][axis] + 1) * 8) for axis in ("x", "y"))
            coverage.add(pos)
            if sense["contact"] is not None or sense["proximity"] > 0:
                encounters.add(pos)
        kinds = [e["kind"] for reading in observations for e in reading["sense"]["events"]]
        events.update(kinds)
        action = row["action"]["action"]
        actions[action] += 1
        if after_snap:
            snap_followup[action] += 1
        after_snap = "snap-acquired" in kinds or "snap-lost" in kinds
        did_fail = any(r["sense"]["outcome"] in ("rejected", "unverified") for r in observations) or "grip-failed" in kinds
        failed += did_fail
        sig = action if did_fail else None
        repeated_failures += sig is not None and sig == previous_failure
        previous_failure = sig
        contact += any(r["sense"]["contact"] is not None for r in observations) or "contact" in kinds
        if prior_autonomous and prior_mode == "tracing" and mode != "tracing":
            trace.append(trace_length)
            trace_length = 0
        if prior_autonomous and prior_mode == "dragging" and (mode != "dragging" or "grip-acquired" in kinds):
            grip.append(grip_length)
            grip_length = 0
        trace_length += mode == "tracing"
        grip_length += mode == "dragging" and prior_mode == "dragging" and action == "move"
        prior_autonomous, prior_mode = True, mode
    if prior_autonomous and prior_mode == "tracing":
        trace.append(trace_length)
    if prior_autonomous and prior_mode == "dragging":
        grip.append(grip_length)
    return {"actions": dict(actions), "events": dict(events), "workspaceCells": len(coverage), "contactDecisions": contact,
            "encounteredLocationRevisits": revisits, "failedDecisions": failed,
            "consecutiveFailedActions": repeated_failures, "traceBoutLengths": trace, "gripContinuationMoves": grip,
            "actionsFollowingSnap": dict(snap_followup),
            "selection": dict(Counter(row["selectionMechanism"] if not row["randomExploration"] else "random"
                                      for row in selected)),
            "meanSelectedInformationGain": (sum(r["selectedCandidate"]["informationGain"] for r in selected) / len(selected)
                                            if selected else None),
            "meanSelectedFamiliarity": (sum(r["selectedCandidate"]["familiarityCount"] for r in selected) / len(selected)
                                        if selected else None)}
