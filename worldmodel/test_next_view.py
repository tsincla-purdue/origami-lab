"""Prospective next-view scoring, episode boundaries, and causal learning."""

import base64
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import islice, product
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import torch

from . import test_lifetime as fixtures
from .agent import Agent
from .bayes import context_signature
from .lifetime_social import Catalogue
from .next_view import NextView, examples
from .test_spatial import INITIAL, move, observation, reading
from .verify_lifetime_resume import compare


class NextViewTests(unittest.TestCase):
    def setup_view(self, availability=(1, 1, 0, 0, 1, 1), *, validation=True):
        self.fixture = fixtures.LifetimeLearningTests()
        adaptive, _, agent, _, self.frames = self.fixture.setup_agent()
        self.frames["available"] = availability
        self.steps, self.cached = self.fixture.drag_recording(agent, self.frames)
        agent.visual_curiosity = NextView.initialize(adaptive, {"train": [self.cached],
                                                               "validation": [self.cached] if validation else []}, 17)
        agent.epsilon = 0.
        agent.reset(INITIAL, log_mode="full", visual=self.frame(0))
        return agent

    def frame(self, index):
        return self.fixture.frame(self.frames, index)

    def choose(self, agent, actions):
        with patch.object(agent, "candidate", side_effect=actions):
            agent.candidates = len(actions)
            return agent.decide()

    def execute(self, agent, step, outcome=None, frame=None):
        action, recorded = self.steps[step]
        _, log = self.choose(agent, [action])
        result = agent.observe(action, outcome or recorded, visual=self.frame(step + 1 if frame is None else frame))
        return log, result["stage281"]

    def test_delayed_visual_credit_can_win_and_declines_with_endpoint_learning(self):
        agent = self.setup_view()
        self.execute(agent, 0)
        familiar, delayed = {"action": "unfold"}, self.steps[1][0]
        head = agent.next_view
        outcome = agent.online[-1]

        def observe_repeated(action, *, gap=False, count=200):
            for _ in range(count):
                head.reset(None, outcome)
                inputs = agent.candidate_inputs([action])
                forecast = head.forecast(agent, action, inputs)
                if gap:
                    head.observe(forecast, dict(outcome, available=False), 0., 1., learn=True)
                endpoint = dict(outcome, field=outcome["field"] + .1) if gap else outcome
                head.observe(forecast, endpoint, 0., 1., learn=True)
            head.reset(None, outcome)
            head.attention.zero_()

        observe_repeated(familiar)
        real_score = Agent.score_bayesian

        def equal_tactile(agent, actions, inputs):
            values, contexts, counts = real_score(agent, actions, inputs)
            return (*values[:-1], torch.zeros_like(values[-1])), contexts, counts

        with patch.object(Agent, "score_bayesian", equal_tactile):
            chosen, initial = self.choose(agent, [familiar, delayed])
            self.assertEqual(chosen, delayed)
            agent.pending = None
            before = head.posterior.count
            observe_repeated(delayed, gap=True)
            self.assertEqual(head.posterior.count - before, 200)
            _, learned = self.choose(agent, [familiar, delayed])
        before, after = ([entry["curiosityTerms"] for entry in row["candidates"]] for row in (initial, learned))
        self.assertTrue(all(terms["attention"] == terms["tactileGain"] == 0. for terms in before + after))
        self.assertGreater(before[1]["visualGain"], before[0]["visualGain"])
        self.assertLess(after[1]["visualGain"], .1 * before[1]["visualGain"])
        self.assertLess(after[1]["visualGain"] - after[0]["visualGain"],
                        .1 * (before[1]["visualGain"] - before[0]["visualGain"]))

    def test_tactile_snap_revises_forecast_and_blind_candidate_scores(self):
        agent = self.setup_view()
        self.execute(agent, 0)
        snapped = deepcopy(agent, {id(agent.retinal): agent.retinal.copy(),
                                   id(agent.forecast_digest): agent.forecast_digest.copy()})
        after = observation(reading(.35, .35, mode="dragging", proximity=.6,
                                    events=[{"kind": "snap-acquired", "constraint": "point"}]))
        first, _ = self.execute(agent, 1)
        first_snap, _ = self.execute(snapped, 1, outcome=after)
        self.assertEqual(first["nextViewForecast"], first_snap["nextViewForecast"])
        candidates = [move(.85, .05), move(.85, .85)]
        scores = agent.candidate_terms(candidates)
        revised_scores = snapped.candidate_terms(candidates)
        self.assertTrue(all(row["visualGain"] > 0 for row in scores + revised_scores))
        self.assertNotEqual(scores, revised_scores)
        forecasts = [path.next_view.forecast(path, candidates[0], path.candidate_inputs(candidates[:1]))
                     for path in (agent, snapped)]
        self.assertFalse(torch.equal(forecasts[0]["field"], forecasts[1]["field"]))
        self.assertEqual(self.choose(agent, candidates)[0], candidates[0])
        revised_action, revised_log = self.choose(snapped, candidates)
        self.assertEqual(revised_action, candidates[1])
        self.assertEqual(revised_log["nextViewForecast"]["decision"], [0, 2])
        self.assertFalse(snapped.online[-1]["available"])

    def test_first_available_view_closes_interval_and_missing_frames_do_not_learn(self):
        agent = self.setup_view((1, 1, 0, 1, 0, 1))
        head = agent.next_view
        count = head.posterior.count
        log, direct = self.execute(agent, 0)
        self.assertEqual(direct["status"], "direct")
        self.assertEqual(direct["initial"], log["nextViewForecast"])
        self.assertEqual(direct["latest"], direct["initial"])
        first, blind = self.execute(agent, 1)
        self.assertEqual(blind["status"], "blind")
        self.assertEqual(blind["visualObservations"], count + 1)
        latest, preview = self.execute(agent, 2)
        self.assertEqual(agent.mode, "dragging")
        self.assertEqual(preview["status"], "return")
        self.assertEqual(preview["initial"], first["nextViewForecast"])
        self.assertEqual(preview["latest"], latest["nextViewForecast"])
        self.assertEqual(preview["steps"], 2)
        self.assertGreater(preview["peakRawError"], 0)
        for stage, encoded in preview["returnFields"].items():
            self.assertEqual(sha256(zlib.decompress(base64.b64decode(encoded))).hexdigest(),
                             preview[stage]["fieldSha256"])
        self.assertEqual(preview["visualObservations"], count + 2)
        self.assertEqual(self.execute(agent, 3)[1]["status"], "blind")
        head.censor()
        self.assertEqual(head.censored, 1)
        self.assertEqual(head.posterior.count, count + 2)

        agent = self.setup_view((0, 1, 0, 0, 1, 1), validation=False)
        head = agent.next_view
        count = head.posterior.count
        self.assertEqual(self.execute(agent, 0)[1]["status"], "warmup")
        for step in (1, 2, 3):
            _, result = self.execute(agent, step)
        self.assertEqual(result["status"], "return")
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["visualObservations"], count + 1)
        self.assertGreater(result["peakRawError"], 0)
        self.assertIsNone(result["visualSurprise"])

    def test_future_rows_cannot_change_prefix_features_and_long_gaps_keep_one_sample(self):
        agent = self.setup_view()
        changed = deepcopy(self.cached)
        changed["field"][4] += 100.
        changed["actions"][2:] = 0.
        changed["touch"][2:] = 100.
        adaptive = agent.temporal_models[0]
        with torch.no_grad():
            torch.testing.assert_close(examples(adaptive, self.cached, [1], [1]),
                                       examples(adaptive, changed, [1], [1]), atol=0., rtol=0.)

        self.execute(agent, 0)
        head = agent.next_view
        action = self.steps[1][0]
        initial_gain = agent.candidate_terms([action])[0]["visualGain"]
        count = head.posterior.count
        row = agent.online[-1]
        for i in range(101):
            forecast = head.forecast(agent, action, agent.candidate_inputs([action]))
            head.observe(forecast, dict(row, available=False), 0., 1., learn=True)
            if i == 1:
                stream = BytesIO()
                torch.save(head.sheet_state(), stream)
                expected = stream.tell()
        stream = BytesIO()
        torch.save(head.sheet_state(), stream)
        self.assertLessEqual(stream.tell(), expected + 1024)
        self.assertEqual(head.posterior.count, count)
        self.assertEqual(agent.candidate_terms([action])[0]["visualGain"], initial_gain)
        final = head.observe(forecast, row, 0., 1., learn=True)
        self.assertEqual(final["steps"], 102)
        self.assertEqual(head.posterior.count, count + 1)

    def test_blind_resume_fresh_sheet_and_human_takeover(self):
        continuous = self.setup_view()
        self.execute(continuous, 0)
        self.execute(continuous, 1)
        saved = self.fixture.round_trip({"head": continuous.next_view.state_dict(), "policy": continuous.policy_state(),
                                         "sheet": continuous.sheet_memory()})

        def resume(sheet, touch):
            agent = self.fixture.setup_agent()[2]
            agent.episode_index = 1
            agent.restore_policy(saved["policy"])
            agent.visual_curiosity = NextView(saved["head"])
            agent.sheet_origin = sheet
            agent.reset(touch, log_mode="full", visual=self.frame(2))
            return agent

        resumed = resume(saved["sheet"], self.steps[1][1])
        candidates = [self.steps[2][0], self.steps[3][0]]
        self.assertEqual(resumed.candidate_terms(candidates), continuous.candidate_terms(candidates))
        for agent in (continuous, resumed):
            self.execute(agent, 2)
        original, expected = self.execute(continuous, 3)
        revised, actual = self.execute(resumed, 3)
        self.assertEqual(expected["initial"], actual["initial"])
        self.assertEqual(original["nextViewForecast"]["fieldSha256"], revised["nextViewForecast"]["fieldSha256"])
        self.assertEqual(expected["visualSurprise"], actual["visualSurprise"])
        torch.testing.assert_close(continuous.next_view.attention, resumed.next_view.attention, atol=0., rtol=0.)
        compare(continuous.next_view.state_dict(), resumed.next_view.state_dict())
        fresh = resume(None, INITIAL)
        self.assertIsNone(fresh.next_view.anchor)
        self.assertIsNone(fresh.next_view.pending)
        mismatch = resume(saved["sheet"], self.steps[2][1])
        self.assertIsNone(mismatch.next_view.pending)
        self.assertEqual(mismatch.next_view.censored, 1)

        mixed = resume(saved["sheet"], self.steps[1][1])
        mixed.social_catalogue = SimpleNamespace(context=lambda _: {}, propose=lambda *_: ([], {}))
        action, sensed = self.steps[2]
        before = deepcopy(mixed.next_view.state_dict())
        exploration_rng = mixed.rng.getstate()
        mixed.prepare_human(action)
        mixed.observe(action, sensed, visual=self.frame(3))
        self.assertEqual(mixed.rng.getstate(), exploration_rng)
        compare(mixed.next_view.state_dict(), before)
        self.assertFalse(self.execute(mixed, 3)[1]["learned"])
        compare(mixed.next_view.state_dict(), before)
        self.assertTrue(self.execute(mixed, 3, frame=5)[1]["learned"])

    def test_tactile_familiarity_lasts_until_fresh_paper(self):
        agent = self.setup_view()
        familiar = {"action": "unfold"}
        sensed = observation(reading(0., 0., mode="idle"))

        def execute(action, player):
            self.choose(player, [action])
            player.observe(action, sensed, visual=self.frame(0))

        for _ in range(3):
            execute(familiar, agent)

        # Seed later encounters from a longer sheet, then go through the live
        # observation path with two new contexts.
        for x, y, dx, dy in islice(product(range(-4, 8), repeat=4), 2048):
            context = context_signature({"x": x / 4, "y": y / 4}, "tracing", None, move(dx / 4, dy / 4))
            agent.familiarity[context] = 1
        for kind in ("mark", "flip"):
            execute({"action": kind}, agent)

        origin = agent.sheet_memory()
        saved = self.fixture.round_trip({"head": agent.next_view.state_dict(), "policy": agent.policy_state(),
                                         "sheet": origin, "interrupted": agent.sheet_memory(complete=False)})
        _, before = self.choose(agent, [familiar])
        previous = before["selectedCandidate"]
        self.assertEqual(previous["familiarityCount"], 2)
        self.assertGreater(previous["informationGain"], 0.)
        self.assertAlmostEqual(previous["adjustedCuriosityScore"], previous["informationGain"] / 3)

        agent.online = None
        agent.sheet_origin = origin
        agent.reset(sensed, visual=self.frame(0))
        _, handoff = self.choose(agent, [familiar])

        def resume(sheet, initial):
            restored = self.fixture.setup_agent()[2]
            restored.restore_policy(saved["policy"])
            restored.visual_curiosity = NextView(saved["head"])
            restored.sheet_origin = sheet
            restored.reset(initial, visual=self.frame(0))
            return restored

        resumed = resume(saved["sheet"], sensed)
        _, checkpoint = self.choose(resumed, [familiar])
        for log in (handoff, checkpoint):
            self.assertEqual(log["sensorimotorContext"], before["sensorimotorContext"])
            self.assertEqual(log["selectedCandidate"]["familiarityCount"], 2)
            self.assertAlmostEqual(log["selectedCandidate"]["adjustedCuriosityScore"],
                                   previous["adjustedCuriosityScore"], delta=1e-12)
            self.assertAlmostEqual(log["curiosityTerms"]["tactileGain"], before["curiosityTerms"]["tactileGain"],
                                   delta=1e-12)

        interrupted = resume(saved["interrupted"], sensed)
        self.assertIsNone(interrupted.sheet_origin)
        self.assertEqual(interrupted.familiarity, origin["familiarity"])

        fresh = resume(None, INITIAL)
        self.assertFalse(fresh.familiarity)
        execute({"action": "mark"}, fresh)
        _, after = self.choose(fresh, [familiar])
        self.assertEqual(after["sensorimotorContext"], before["sensorimotorContext"])
        self.assertEqual(after["selectedCandidate"]["familiarityCount"], 0)
        self.assertEqual(after["selectedCandidate"]["adjustedCuriosityScore"],
                         after["selectedCandidate"]["informationGain"])

    def test_retrieved_candidate_uses_the_same_next_view_score(self):
        agent = self.setup_view()
        self.execute(agent, 0)
        self.execute(agent, 1)
        native, retrieved = self.steps[2][0], self.steps[3][0]
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE ledger(idx INTEGER PRIMARY KEY)")
            catalogue = Catalogue(db, "fixture", True)
            catalogue.entries = [("fixture", retrieved, catalogue.context(agent))]
            catalogue.prepare_entries()
            agent.social_catalogue = catalogue
            expected = agent.candidate_terms([native, retrieved])
            _, log = self.choose(agent, [native])
        offer = log["socialRetrieval"]["offers"][0]
        self.assertEqual(offer["action"], retrieved)
        self.assertGreater(offer["curiosityTerms"]["visualGain"], 0.)
        self.assertEqual(offer["curiosityTerms"], expected[1])
        self.assertAlmostEqual(offer["score"], expected[1]["total"], delta=1e-10)
