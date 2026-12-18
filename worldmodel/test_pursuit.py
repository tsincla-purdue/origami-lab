"""Engineered decisions, plus a real prediction, action and learning path."""

import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
import torch

from .autobiography_policy import PersonalPolicy
from .compare34 import contrast, outcome
from .pursuit import RULES, Pursuit, empty_thread, promotion, rank
from .pursuit_evidence import Evidence
from .test_thought import model, record
from .test_thought_observer import Trace
from .thought_ledger import Observer


def binding(mode):
    return dict(
        mode=mode,
        sheet=100,
        calibration=dict(
            delta=dict(vision=0.03, touch=0.03), thresholds=dict(touch=0.12, direct=0.12, **{"return": 0.12})
        ),
    )


class Play:
    def __init__(self, mode="guided", channel="touch", baseline=0.50):
        self.policy = Pursuit(binding(mode), 100)
        self.channel = channel
        self.source = {"Q": record("Q", 20, 0, 0)}
        self.x = self.vector(baseline)
        self.policy.s["focus"] = dict(
            id="Q", at=99, end=20, root=98, phase="waiting", channel=channel, target=self.vector(0).tolist()
        )
        self.actions = [dict(action="move", at=dict(x=i, y=0)) for i in range(2)]

    def vector(self, d):
        if d is not None:
            return np.full(64 if self.channel == "touch" else 128, d * RULES["scales"][self.channel])

    def resume(self):
        f = BytesIO()
        torch.save(self.policy.state(), f)
        f.seek(0)
        self.policy = Pursuit(self.policy.binding, self.policy.s["now"], torch.load(f, weights_only=True))

    def tick(self, forecast=0.35, actual=0.38, override=None, incoming=None, evict=False, full=0):
        t, k = self.policy.s["now"], self.channel
        forecasts = np.stack([self.vector(forecast + 0.2), self.vector(forecast)])
        index = self.policy.choose(
            t,
            incoming,
            self.source,
            {k: self.x},
            {k: forecasts},
            np.array([1.0, 0.0]),
            self.actions,
            full,
            override,
        )
        self.policy.seal({k: forecasts[index].tolist()})
        self.x = self.vector(actual)
        row = dict(decision=t, incoming=None, root=42, choice=None, sheet=100)
        event = self.policy.commit(row, {k: self.x}, {} if evict else self.source)
        return index, event


class PursuitTests(unittest.TestCase):
    def test_original_question_and_committed_eligibility(self):
        for kwargs, expected in [
            ({}, "waiting"),
            ({"collision": True}, "collision"),
            ({"quiet_recall": "Q"}, "collision"),
            ({"quiet_recall": "P"}, None),
            ({"after": True}, "present"),
        ]:
            trace = Trace()
            trace.promote(**kwargs)
            policy = Pursuit(binding("guided"), 100)
            for r in trace.rows:
                self.assertIsNone(policy.s["focus"])
                i = policy.choose(r["decision"], None, {}, {}, {}, [], [], 7, None)
                self.assertEqual(i, 7)
                event = policy.commit(r, r["post"], trace.pool)
            offer = event.get("offer", {})
            self.assertEqual(offer.get("status"), expected)
            if offer:
                self.assertEqual(
                    (offer["id"], offer["question"], offer["channel"]), ("Q", "touch-view", "vision")
                )
                self.assertTrue(policy.s["thread"]["registered"])

    def test_registration_only_once_and_movement_target(self):
        trace = Trace()
        row = trace.promote()
        row["after"]["F"]["origin"] = "movement-touch"
        h = empty_thread()
        for r in trace.rows:
            offer = promotion(h, r)
        self.assertEqual(offer["channel"], "touch")
        h["descent"] = "Q"
        self.assertIsNone(promotion(h, row))

    def test_review_trace_recovery_and_progress_despite_surprise(self):
        for mode, expected in [("persistent", None), ("guided", "prediction")]:
            runs = [Play(mode), Play(mode)]
            for j, (forecast, actual) in enumerate([(0.34, 0.38), (0.41, 0.43), (0.18, 0.34), (0.15, 0.30)]):
                if j in (0, 3):
                    runs[1].resume()
                a, b = [run.tick(forecast, actual) for run in runs]
                self.assertEqual(a, b)
                self.assertEqual(a[0], 1)
                if j < 3:
                    self.assertNotIn("end", a[1])
            self.assertEqual(a[1].get("end"), expected)
            self.assertTrue(a[1]["check"]["credit"])
            self.assertAlmostEqual(a[1]["check"]["excess"], -0.15)
            self.assertEqual(a[1]["errors"], [False, True, True])

    def test_arrival_precedence_and_weak_arrival(self):
        run = Play()
        run.tick(0.2, 0.4)
        _, event = run.tick(0.3, 0.05, evict=True)
        self.assertEqual(event["conditions"], ["realized", "prediction", "evicted"])
        self.assertEqual(Play(baseline=0.11).tick(0.05, 0.07)[1]["end"], "weak")

    def test_persistent_beyond_sixteen_and_inactivity(self):
        run = Play(baseline=1.0)
        for n in range(22):
            d = 0.95 - n * 0.04
            _, event = run.tick(d, d)
            self.assertNotIn("end", event)
        self.assertEqual(run.tick(0.05, 0.05)[1]["end"], "realized")
        run = Play()
        for _ in range(16):
            _, event = run.tick(0.45, 0.5)
        self.assertEqual(event["end"], "stalled")
        run = Play()
        run.tick(0.35, 0.4)
        for _ in range(16):
            _, event = run.tick(0.4, 0.4)
        self.assertEqual(event["end"], "stalled")

    def test_blindness_and_return_on_last_tick(self):
        for returns in [True, False]:
            run = Play(channel="vision")
            run.tick(0.3, None)
            run.resume()
            for _ in range(30):
                i, e = run.tick(0.01, None, full=1)
                self.assertEqual(i, 0)
                self.assertIsNone(e["check"])
            i, e = run.tick(0.01, 0.31 if returns else None, "random", full=1)
            self.assertEqual(i, 1)
            if returns:
                self.assertAlmostEqual(e["check"]["error"], 0.01)
                self.assertEqual(e["check"]["horizon"], "return")
                self.assertEqual(e["checks"], 1)
                self.assertEqual(e["missing"], 0)
                self.assertIsNone(run.tick(override="forced")[1]["check"])
            else:
                self.assertEqual(e["end"], "insufficient")

    def test_wait_yield_decline_and_cancel(self):
        for last, end in [(None, None), ("random", "expired")]:
            run = Play()
            for _ in range(7):
                self.assertEqual(run.tick(0.4, 0.5, "recall")[0], 0)
            run.resume()
            self.assertEqual(run.tick(override=last)[1].get("end"), end)
        self.assertEqual(Play().tick(0.49, 0.5)[1]["end"], "declined")
        self.assertEqual(Play().tick(0.4, 0.05, "forced")[1]["end"], "present")
        run = Play()
        run.tick()
        self.assertEqual(run.tick(override="random")[1]["checks"], 1)
        self.assertEqual(run.tick(incoming="Q", override="recall")[1]["end"], "reminder")
        self.assertEqual(Play().tick(evict=True)[1]["end"], "evicted")
        for reason in ("transfer", "interruption", "sheet", "continuity"):
            run = Play(channel="vision")
            run.tick(actual=None)
            self.assertEqual(run.policy.boundary(reason)["end"], reason)
            self.assertIsNone(run.policy.s["focus"])
            self.assertFalse(run.tick()[1])

    def test_two_of_three_and_no_duplicate_feedback(self):
        run = Play()
        run.tick(0.2, 0.4)
        run.tick(0.3, 0.3)
        self.assertEqual(run.tick(0.1, 0.3)[1]["end"], "prediction")
        with self.assertRaises(ValueError):
            run.policy.commit(dict(decision=102), {}, {})

    def test_ties_unclipped_and_negative_gains(self):
        for values, expected in [([3.0, 2.0, 2.01], 1), ([2.0, 2.0, 2.0], 0), ([2.5, 2.6, 2.1], 2)]:
            i, e = rank(np.ones(3), np.asarray(values)[:, None], [1.0], [0.0], "touch", 0.03)
            self.assertEqual(i, expected)
            self.assertTrue(e["setback"])

    def test_same_first_choice_across_arms(self):
        for mode, first, second in [
            ("ordinary", 0, 0),
            ("one", 1, 0),
            ("guided", 1, 1),
            ("persistent", 1, 1),
        ]:
            run = Play(mode)
            self.assertEqual(run.tick()[0], first)
            self.assertEqual(run.tick()[0], second)

    def test_missing_bounds_and_window_edges(self):
        def entry(hit):
            return dict(
                pursuit=dict(
                    follow=[dict(start=0, reminder=False, case=dict(realized=hit, gain=0.1, full=False))]
                )
            )

        data = {t: entry(t == 64) for t in range(65)}
        self.assertFalse(outcome(data, 0, "case")["hit"])
        del data[5]
        self.assertIsNone(outcome(data, 0, "case")["hit"])
        data[63] = entry(True)
        self.assertTrue(outcome(data, 0, "case")["hit"])

        def case(a, b):
            return dict(
                sheet=1, firstDifference={}, arms={k: dict(target=dict(hit=v)) for k, v in zip("ab", (a, b))}
            )

        result = contrast([case(True, False), case(None, True), case(False, None)], "a", "b")
        self.assertEqual(result["bounds"], [-1 / 3, 1 / 3])
        self.assertIsNone(result["difference"])

    def test_real_seal_and_learning_after_foreground_loss(self):
        from .test_next_view import NextViewTests
        from .test_spatial import move

        fixture = NextViewTests()
        agent = fixture.setup_view()
        fixture.execute(agent, 0)
        actions = [move(0.0), move(0.1), move(0.2), fixture.steps[1][0], move(1.5)]
        values, contexts, counts = agent.score_bayesian(actions, agent.candidate_inputs(actions))
        target = agent.bayes.predict(values[0])[3].float()
        m = agent.autobiography = PersonalPolicy("full", 17, "test", 0, 100, "test")
        m.thought, m.observer, m.evidence34 = model(), Observer(), Evidence()
        run = Play()
        m.pursuit = run.policy
        run.source["Q"]["target"]["touch"] = target
        m.pursuit.s["focus"]["target"] = target.tolist()
        m.s.update(pool=run.source, ready=200)
        # Artificial gain scale only in this test. The forecast and consequence remain real.
        m.pursuit.cal["delta"]["touch"] = 1e-9
        scores = torch.arange(5, dtype=torch.double)
        with (
            patch.object(agent, "score_bayesian", return_value=((*values[:-1], scores), contexts, counts)),
            patch.dict(RULES, near=0),
        ):
            action, log = fixture.choose(agent, actions)
            self.assertEqual(action, actions[3])
            self.assertEqual(agent.selected[0], action)
            self.assertEqual(agent.pending.context, contexts[3])
            before = agent.bayes.count
            agent.observe(action, fixture.steps[1][1], visual=fixture.frame(2))
        m.observer.verify([log])
        event = m.observer.rows[0]["pursuit"]
        self.assertTrue(event["switch"])
        self.assertFalse(event["foreground"])
        self.assertEqual(event["checks"], 1)
        self.assertEqual(agent.bayes.count, before + 1)

    def test_preselected_comparison_and_prefix_rejection(self):
        from .compare34 import ARMS, pair

        runs = {}
        for mode in ARMS:
            run = Play(mode)
            rows = []
            for t in range(100, 164):
                i, p = run.tick(0.2, 0.4)
                if t == 100:
                    p.update(decisionHash="same", target=[0.0], matched=None)
                p.update(
                    forecastHash=str(i),
                    outcomeHash="same",
                    follow=[
                        dict(
                            start=100,
                            reminder=False,
                            case=dict(realized=t == 163 and mode == "guided", full=False, gain=0.1),
                        )
                    ],
                )
                rows.append(dict(decision=t, sheet=100, pursuit=p, physical=dict(actual=run.actions[i])))
            episode = dict(episode=1, retinalScheduleSeed=17, stage34=dict(starts=[100]))
            runs[mode] = dict(
                binding=dict(mode=mode, sheet=100, parent="same", length=64, first=100, stop=164),
                rows=rows,
                episodes=[episode],
            )
        result = pair(runs)
        self.assertEqual(result["firstDifference"], dict(one=100, persistent=101, guided=102))
        self.assertEqual(result["errorExit"]["decision"], 101)
        self.assertEqual(result["arms"]["guided"]["target"]["afterRelease"], [163])
        runs["ordinary"]["rows"][0]["pursuit"]["decisionHash"] = "different"
        with self.assertRaises(ValueError):
            pair(runs)

    def test_no_queue_and_interrupted_proposal(self):
        run = Play()
        run.policy.s["thread"] = dict(root=42, descent="Q", registered=False)
        run.policy.choose(100, None, run.source, {"touch": run.x}, {}, [1.0, 0.0], run.actions, 0, "forced")
        row = dict(
            decision=100,
            sheet=100,
            incoming=None,
            root=42,
            choice=dict(cue="Q", id="R", role="A"),
            after=dict(F=dict(id="Q", end=20, sheet=0, origin="view-touch")),
        )
        self.assertEqual(run.policy.commit(row, {"touch": run.x}, run.source)["offer"]["status"], "busy")
        self.assertEqual(run.policy.s["focus"]["at"], 99)
        run.policy.choose(101, None, run.source, {"touch": run.x}, {}, [1.0, 0.0], run.actions, 0, "forced")
        with self.assertRaises(ValueError):
            run.policy.state()
        run.policy.boundary("interruption")
        self.assertEqual(run.policy.state()["now"], 101)
        self.assertIsNone(run.policy.s["focus"])

    def test_calibration_requires_actual_eligible_examples_and_digest(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from .pursuit_store import configuration
        from .report34 import calibrate

        samples = [
            dict(error=0.1, persistence=0.2, predicted=0.4, actual=0.45, at=5),
            dict(error=0.2, persistence=0.1, predicted=0.1, actual=0.20, at=7),
        ]
        rows = [dict(sheet=0, pursuit=dict(samples={h: s})) for h, s in zip(("direct", "return"), samples)]
        run = dict(binding=dict(mode="observe"), rows=rows, episodes=[], encoder="fixture", gaps=[])
        with patch("worldmodel.report34.summary", return_value={}):
            report = calibrate(run)
        self.assertAlmostEqual(report["calibration"]["delta"]["vision"], 0.075)
        self.assertTrue(report["diagnostics"]["touchResolution"]["unsupported"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report))
            configuration("guided", path, None, "fixture")
            report["calibration"]["delta"]["vision"] = 0.01
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                configuration("guided", path, None, "fixture")
