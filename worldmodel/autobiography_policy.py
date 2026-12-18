"""Pure alternative forecasts and single-decision comparisons around ordinary play."""

import random

import numpy as np
import torch

from .autobiography import (
    CHANNELS,
    CONFIG,
    Memory,
    cue_index,
    distance,
    distances,
    gaps,
    project,
    sensory,
)
from .lifetime_social import action_key
from .observation import action_tensor
from .thought import digest


def offers(agent, cue, path):
    delta = gaps(cue, cue_index([p["cue"] for p in path]))
    result = {}
    for i in np.argsort(delta, kind="stable"):
        if delta[i] > CONFIG["cutoff"]:
            break
        action = path[i]["action"]
        kind = action["action"]
        if kind == "release" and agent.mode == "idle" and not agent.opening_cue:
            continue
        if "at" in action and (
            not all(-1 <= x <= 2 for x in action["at"].values())
            or (
                action["at"] == agent.motor
                and (kind == "move" or kind == "beginTrace" and agent.mode == "tracing")
            )
        ):
            continue
        result.setdefault(action_key(action), dict(action=action, step=int(i), gap=float(delta[i])))
        if len(result) == CONFIG["offerLimit"]:
            break
    return result


def rerank(scores, original, current, forecasts, target, strength):
    scale = float(np.diff(np.percentile(scores[:original], [25, 75]))[0])
    before = distances(current, target)
    predicted = {k: distance(forecasts[k], target[k], k) for k in before if k in forecasts}
    gains = [before[k] - v for k, v in predicted.items()]
    bonus = strength * scale * np.mean(gains, axis=0) if gains else np.zeros_like(scores)
    return scores + bonus, scale, before, predicted


def comparison_case(s, cue):
    """Freeze one control target per activation. A separate observer measures the realized path."""
    a = s["active"]
    target = s["pool"][a["id"]]["target"]
    candidates = []

    def broad(m):
        v = gaps(cue, cue_index([p["cue"] for p in m["path"]]))
        return min(float(v.min()), 1.0)

    reference = broad(s["pool"][a["id"]])
    for m in s["pool"].values():
        if m["sheet"] >= s["sheet"] or m["id"] == a["id"]:
            continue
        if m["last"] is not None and s["now"] - m["last"] < CONFIG["reuse"]:
            continue
        if any((m["target"][k] is None) != (target[k] is None) for k in CHANNELS):
            continue
        initial = distances(cue, m["target"])
        if (
            initial
            and max(abs(v - a["initial"][k]) for k, v in initial.items()) <= CONFIG["comparisonTolerance"]
            and abs(broad(m) - reference) <= CONFIG["comparisonTolerance"]
        ):
            candidates.append((m, initial))
    if candidates:
        m, initial = random.Random(CONFIG["evaluationSeed"] + a["start"]).choice(candidates)
        return dict(
            id=m["id"],
            initial=initial,
            target={k: None if v is None else v.tolist() for k, v in m["target"].items()},
        )


class PersonalPolicy(Memory):
    thought = None
    pursuit = None

    def boundary(self, reason):
        if self.pursuit:
            self.evidence34.boundary(reason, self.s["now"], self.pursuit.boundary(reason))
        if self.thought:
            self.observer.boundary(reason, self.s["now"])
            self.thought.boundary()
        super().boundary(reason)
        if self.thought:
            self.thought.prune(self.s["pool"])

    def thought_rank(self, agent, actions, features, scores, selected, random_draw, forced):
        """Compare once, after the original draw and before any execution bookkeeping."""
        row = self.thought.pending[0]
        f = row["before"].get("F")
        reason = ("recall" if self.s["active"] else "random" if random_draw else
                  "forced" if forced else "empty" if not f else None)
        forecasts = {}
        if not reason or (self.pursuit and self.pursuit.s["focus"] and reason == "empty"):
            if self.cue["touch"] is not None:
                forecasts["touch"] = agent.bayes.predict(features).numpy()
            head = agent.next_view
            if self.cue["vision"] is not None and head.anchor is not None:
                design = head.design(agent, agent.candidate_inputs(actions))
                fields = head.posterior.predict(design).float().reshape(-1, 8, 16, 16)
                forecasts["vision"] = project(fields + head.anchor).numpy()
        target = self.s["pool"][f["id"]]["target"] if f else dict.fromkeys(CHANNELS)
        config = self.thought.config
        strength = 0 if reason else config["strength"] * (config["F"] + 1 - f["age"]) / config["F"]
        base = scores.numpy()
        ranked, scale, before, predicted = rerank(base, self.original, self.cue, forecasts, target, strength)
        if not reason:
            reason = ("no channel" if not predicted else "no spread" if not scale else
                      "flat" if all(np.ptp(v) == 0 for v in predicted.values()) else None)
        if not reason and np.ptp(ranked - base) == 0:
            reason = "flat"
        if reason:
            ranked = base
        alt = int(ranked.argmax())
        prior = int(scores.argmax())
        change = actions[alt] != actions[prior]
        live = change and self.thought.mode != "shadow"
        actual = alt if live else selected
        ordinary = self.comparison["winners"][0]["index"] if self.comparison else prior

        def margin(values):
            top = np.sort(values)[-2:]
            return float(top[-1] - top[0]) if len(top) == 2 else None

        row["physical"] = dict(ordinary=actions[ordinary], personal=actions[prior], alternative=actions[alt],
                               actual=actions[actual], changed=change, live=live, reason=reason,
                               random=random_draw, forced=forced, scale=scale, strength=strength,
                               margin=margin(base), alternativeMargin=margin(ranked), before=before,
                               channels=list(predicted), index=actual,
                               ordinaryMargin=self.comparison["winners"][0]["margin"] if self.comparison else margin(base))
        row["candidates"] = [dict(action=a, personal=float(base[i]), alternative=float(ranked[i]),
                                  ordinary=self.record(i)["ordinary"] if self.comparison else float(base[i]),
                                  forecast={k:float(v[i]) for k,v in predicted.items()})
                             for i,a in enumerate(actions)]
        if self.pursuit:
            override = reason if reason in ("random", "forced", "recall") else None
            actual = self.pursuit.choose(row["decision"], (row["incoming"] or {}).get("id"),
                                         self.thought.index.items, self.cue, forecasts, base, actions,
                                         actual, override)
            event = self.pursuit.pending[1]
            if event.get("start"):
                event["decisionHash"] = digest([
                    actions, base.tolist(), {k: v.tolist() for k, v in forecasts.items()},
                    agent.rng.getstate(), agent.next_view.rng.getstate(), self.rng.getstate(),
                    self.thought.pending[2], torch.get_rng_state().tolist(),
                ])
            if event.get("applied") or (event.get("phase") == "active" and event.get("yield") and not override):
                # Keep the original 3.3 attribution confined to the same foreground and root.
                same = f and f["id"] == event["id"] and row["previousRoot"] == self.pursuit.s["focus"]["root"]
                credited = bool(same and event.get("switch"))
                row["physical"].update(actual=actions[actual], index=actual, alternative=actions[actual],
                                       changed=credited, live=credited, strength=0, reason="pursuit")
        return actual

    def seal_pursuit(self, agent):
        predictions = dict(touch=agent.pending.prediction.tolist())
        if agent.visual_forecast is not None:
            predictions["vision"] = project(agent.visual_forecast["field"]).tolist()
        self.pursuit.seal(predictions)
        self.evidence34.seal(self.pursuit, self.thought.pending[0], self.cue, self.thought.index.items,
                             predictions, self.observer)

    def prepare(self, agent):
        self.cue = sensory(agent.online[-1], agent.mode, agent.motor, agent.sense is not None)
        self.begin(self.cue)
        if self.s["active"] and self.s["active"]["start"] == self.s["now"]:
            self.ledger.freeze(comparison_case(self.s, self.cue))
        if self.thought:
            a = self.s["active"]
            incoming = (dict(id=a["id"], kind=a["kind"]) if a and a["start"] == self.s["now"] else None)
            row = self.thought.prepare(self.s["pool"], self.s["sheet"], self.s["now"], incoming)
            self.observer.prepare(row, self.cue, self.thought.index.items, self.s)
        self.comparison = None
        self.personal = {}

    def expand(self, agent, actions, motors, values, contexts, counts, native, retrieval):
        self.native = native
        self.original = len(actions)
        self.social = {action_key(actions[o["candidateIndex"]]) for o in retrieval.get("offers", [])}
        a = self.s["active"]
        if not a:
            return actions, motors, values, contexts, counts
        self.native_keys = set(map(action_key, actions[:native]))
        item = self.s["pool"][a["id"]]
        self.personal = offers(agent, self.cue, item["path"])
        seen = set(map(action_key, actions))
        extra = [v["action"] for k, v in self.personal.items() if k not in seen]
        self.count("shadowOffers" if self.arm == "control" else "liveOffers", len(self.personal))
        if extra:
            new, ctx, n = agent.score_bayesian(extra, agent.candidate_inputs(extra))
            values = [torch.cat((x, y)) for x, y in zip(values, new, strict=True)]
            contexts = contexts + ctx
            counts = counts + n
            actions = actions + extra
            motors = torch.cat((motors, torch.stack([action_tensor(x) for x in extra])))
        inputs = agent.candidate_inputs(actions)
        head = agent.next_view
        predictions = {"touch": agent.bayes.predict(values[0]).numpy()}
        current = dict(self.cue)
        current["vision"] = None if head.anchor is None else project(head.anchor)
        if head.anchor is not None:
            fields = head.posterior.predict(head.design(agent, inputs)).float().reshape(-1, 8, 16, 16)
            predictions["vision"] = project(fields + head.anchor).numpy()
        scores = values[-1].numpy()
        strength = CONFIG["strength"] * (1 - (self.s["now"] - a["start"]) / (CONFIG["duration"] - 1))
        ranked, scale, before, predicted = rerank(
            scores, self.original, current, predictions, item["target"], strength
        )
        terms = agent.candidate_terms(actions)

        def record(i):
            return dict(
                index=i,
                action=actions[i],
                terms=terms[i],
                ordinary=float(scores[i]),
                augmented=float(ranked[i]),
                bonus=float(ranked[i] - scores[i]),
                forecast={k: float(v[i]) for k, v in predicted.items()},
            )

        winners = []
        for vector in (scores[: self.original], scores, ranked):
            top = np.sort(vector)[-2:]
            winners.append(
                dict(record(int(vector.argmax())), margin=float(top[-1] - top[0]) if len(top) > 1 else None)
            )
        self.comparison = dict(
            winners=winners,
            strength=strength,
            scale=scale,
            before=before,
            offers=list(self.personal.values()),
            stale=self.cue["vision"] is None,
            zero="no channel" if not predicted else "no spread" if not scale else None,
        )
        self.record = record
        if self.arm == "control":
            return (
                actions[: self.original],
                motors[: self.original],
                [v[: self.original] for v in values],
                contexts[: self.original],
                counts[: self.original],
            )
        if self.arm == "full":
            values = [*values[:-1], torch.from_numpy(ranked)]
        return actions, motors, values, contexts, counts

    def selected(self, agent, log):
        i = log["selectedIndex"]
        key = action_key(log["selectedAction"])
        a = self.s["active"]
        flags = dict(
            priorSocial=self.s.get("socialSetup", False),
            priorPersonal=self.s.get("personalSetup", False),
            native=i < self.native,
            social=key in self.social,
            personal=key in self.personal and self.arm != "control",
            shadow=key in self.personal and self.arm == "control",
            personalOnly=i >= self.original,
        )
        if flags["social"]:
            self.s["socialSetup"] = True
        if a and self.arm != "control":
            self.s["personalSetup"] = True
        flags.update(
            socialSetup=self.s.get("socialSetup", False),
            personalSetup=self.s.get("personalSetup", False),
            shared=self.s["shared"],
        )
        self.step = dict(
            episode=agent.episode_index,
            physical=len(agent.experience),
            decision=self.s["now"],
            action=log["selectedAction"],
            flags=flags,
            parent=a and a["id"],
            cue=self.cue,
        )
        log["stage31"] = dict(
            schema=CONFIG["schema"], flags=flags, parent=self.step["parent"], original=self.original
        )
        if self.thought:
            row = self.thought.pending[0]
            row.update(episode=agent.episode_index, step=self.step["physical"], flags=flags)
            log["stage33"] = dict(decision=row["decision"], **row["physical"])
        if a:
            c = self.comparison
            random = log["randomExploration"]
            c.update(actual=self.record(i), random=random)
            c["offerMembership"] = [
                dict(
                    native=action_key(w["action"]) in self.native_keys,
                    social=action_key(w["action"]) in self.social,
                    personal=action_key(w["action"]) in self.personal,
                )
                for w in c["winners"]
            ]
            first, second, third = [x["index"] for x in c["winners"]]
            self.count("exploratory", int(random))
            self.count("personalOnly", int(flags["personalOnly"]))
            self.count("overlap", int(flags["personal"] and not flags["personalOnly"]))
            if not random:
                self.count("shadowMotor" if self.arm == "control" else "liveMotor", int(first != second))
                self.count("liveRank" if self.arm == "full" else "shadowRank", int(second != third))

    def feedback(self, agent, metrics):
        post = sensory(agent.online[-1], agent.mode, agent.motor, True)
        self.step.update(visible=post["vision"] is not None, touched=True)
        a = self.s["active"]
        if a:
            event = self.display.get(str(a["start"]))
            target = self.s["pool"][a["id"]]["target"]
            row = {k: v for k, v in self.step.items() if k != "cue"}
            row.update(
                self.comparison,
                observed=distances(post, target),
                errors=dict(touch=metrics["predictionErrorBeforeUpdate"]),
            )
            self.ledger.choice(a, self.s["now"], self.step["flags"], row)
            if event:
                event["rows"].append(row)
            if agent.visual_forecast is not None:
                if len(self.s["pending"]) >= CONFIG["pendingLimit"]:
                    key, i, _, _ = self.s["pending"].pop(0)
                    self.ledger.resolve(int(key) + i)
                    self.count("forecastCensored")
                self.s["pending"].append(
                    (
                        str(a["start"]),
                        self.s["now"] - a["start"],
                        project(agent.visual_forecast["field"]),
                        target["vision"],
                    )
                )
        for key, i, _, _ in self.s["pending"]:
            event = self.display.get(key)
            if event and i < len(event.get("rows", [])):
                row = event["rows"][i]
                if row["decision"] < self.s["now"]:
                    if len(row.setdefault("intervening", [])) < CONFIG["interveningLimit"]:
                        row["intervening"].append(self.step["action"])
                    else:
                        row["omittedActions"] = row.get("omittedActions", 0) + 1
        if post["vision"] is not None:
            for key, i, forecast, target in self.s["pending"]:
                value = float(distance(post["vision"], target, "vision")) if target is not None else None
                self.ledger.resolve(int(key) + i, value)
                event = self.display.get(key)
                if event and i < len(event.get("rows", [])):
                    row = event["rows"][i]
                    row["nextView"] = self.s["now"]
                    row["errors"]["vision"] = float((forecast - post["vision"]).square().mean())
                    if target is not None:
                        row["nextDistance"] = value
            self.s["pending"].clear()
        self.finish(self.step, post, metrics["stage281"])
        if self.thought:
            row = self.thought.commit(self.s["pool"])
            if self.pursuit:
                event = self.pursuit.commit(row, post, self.s["pool"])
                self.evidence34.commit(row, event, post)
            self.observer.commit(row, post)
