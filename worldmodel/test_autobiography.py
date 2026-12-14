"""Disposable Stage 3.1 memory and fixed-history ranking regressions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import test_next_view as fixtures
from .autobiography import CONFIG, cue_index, distance, gaps, rank, sensory, unit
from .autobiography_evidence import load, publish
from .retinal_data import RECORD
from .autobiography_policy import PersonalPolicy, offers, rerank
from .export_autobiography import render
from .test_spatial import move
from .verify31 import compare


def memory(arm="full", saved=None):
    return PersonalPolicy(arm, 17, "foundation", 1, 250, "parent", saved)


def cue(value=0.0):
    return dict(
        context=torch.eye(48)[0],
        sight=None,
        mode="dragging",
        pose=[0.2, 0.3],
        touch=torch.full((64,), float(value)),
        vision=None,
    )


def finish(m, i, post=None):
    m.finish(
        dict(cue=cue(), action=move(0.5), decision=i),
        post or cue(),
        dict(tactileSurprise=1.0, visualSurprise=None, status="blind"),
    )


class MemoryTests(unittest.TestCase):
    def test_pilot_calibration(self):
        self.assertEqual(CONFIG["calibration"], "stage282-touch-v2")
        self.assertEqual(CONFIG["scales"], dict(touch=1.5, vision=0.011))
        self.assertEqual((CONFIG["near"], CONFIG["progress"]), (0.08, 0.06))
        raw = np.array([0.119, 0.121, 0.45, 0.9, 1.8])[:, None] * np.ones(64)
        gaps = distance(raw, np.zeros(64), "touch")
        np.testing.assert_allclose(gaps, [0.119 / 1.5, 0.121 / 1.5, 0.3, 0.6, 1.0])
        np.testing.assert_array_equal(gaps <= CONFIG["near"], [True, False, False, False, False])

    def test_cannot_resume_fixture_calibration(self):
        with patch.dict(CONFIG, calibration="fixture17-v1", scales=dict(touch=0.05, vision=0.011)):
            saved = fixtures.fixtures.LifetimeLearningTests.round_trip(memory().state())
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            memory(saved=saved)

    def test_endpoint_is_frozen_before_future_and_excludes_current_sheet(self):
        m = memory()
        for i in range(6):
            finish(m, i)
        candidate = m.s["block"][2]
        parts = candidate["parts"].copy()
        for i in range(6, 32):
            finish(m, i)
        self.assertEqual(len(candidate["path"]), 3)
        self.assertEqual(parts, candidate["parts"])
        self.assertIsNone(candidate["target"]["vision"])
        with patch.object(m.rng, "randrange", return_value=0):
            m.begin(cue())
            self.assertIsNone(m.s["active"])
            m.boundary("sheet")
            m.begin(cue())
            self.assertEqual(m.s["active"]["kind"], "spontaneous")
        m.boundary("transfer")
        finish(m, 32)
        m.boundary("sheet")
        self.assertEqual(len(m.s["pool"]), 1)

    def test_cold_ties_missing_and_no_pose_match(self):
        values = []
        self.assertIsNone(rank(values, None))
        self.assertEqual([rank(values, 1) for _ in range(4)], [0.5] * 4)
        self.assertIsNone(unit(torch.zeros(48)))
        empty = dict(cue(), context=None)
        self.assertTrue(np.isinf(gaps(cue(), cue_index([empty]))[0]))
        self.assertTrue(np.isinf(gaps(cue(), cue_index([cue(), cue()]))).all())
        self.assertTrue(np.isinf(gaps(dict(cue(), mode="idle"), cue_index([cue()]))[0]))

    def test_quiet_reservoir_and_protection(self):
        m = memory()
        with patch.dict(CONFIG, interesting=1, ordinary=1, block=1, every=2):
            finish(m, 1)
            finish(m, 1)
            self.assertEqual([x["kind"] for x in m.s["pool"].values()], ["interesting", "ordinary"])
            m.s["active"] = {"id": "M00002"}
            m.s["blocks"] = 3
            m.s["block"] = [dict(score=1.0, parts=[1] * 4, distinct=1.0)]
            with patch.object(m.rng, "randrange", return_value=0):
                m.flush()
            self.assertEqual(m.stats["protected"], 1)

    def test_blind_joint_target_restore_and_no_retroactive_credit(self):
        m = memory()
        finish(m, 0, dict(cue(), vision=torch.ones(128)))
        m.boundary("sheet")
        with patch.object(m.rng, "randrange", return_value=0):
            m.begin(dict(cue(0.4 * CONFIG["scales"]["touch"]), vision=torch.ones(128) * 1.004))
        m.s["pending"] = [("251", 0, torch.ones(128), torch.ones(128))]
        finish(m, 1)
        saved = fixtures.fixtures.LifetimeLearningTests.round_trip(m.state())
        resumed = memory(saved=saved)
        self.assertEqual(resumed.s["active"]["stall"], 0)
        self.assertEqual(len(resumed.s["block"]), 1)
        with self.assertRaises(ValueError):
            memory("motor", saved)
        for x in (m, resumed):
            finish(x, 2, dict(cue(), vision=torch.ones(128)))
            self.assertEqual(x.stats["return"], 1)
            self.assertIsNone(x.s["active"])
        compare(m.state(), resumed.state())

    def test_already_present_is_not_recovery_and_expires_on_blindness(self):
        for visible in (True, False):
            m = memory()
            post = dict(cue(), vision=torch.ones(128))
            finish(m, 0, post)
            m.boundary("sheet")
            with patch.object(m.rng, "randrange", return_value=0):
                m.begin(post)
            for i in range(8):
                finish(m, 1, post if visible else cue())
            self.assertEqual(m.stats["return"], 0)
            self.assertEqual(m.stats["stalled" if visible else "expired"], 1)

    def test_fixed_rankings_and_noop(self):
        scores = np.array([1.0, 0.99, 0.0, 1.01])
        touch = CONFIG["scales"]["touch"]
        now = cue(0.8 * touch)
        forecasts = {"touch": touch * np.array([[1.0] * 64, [0.0] * 64, [0.8] * 64, [1.0] * 64])}
        augmented, scale, _, _ = rerank(scores, 3, now, forecasts, cue(), 0.5)
        self.assertEqual((scores[:3].argmax(), scores.argmax(), augmented.argmax()), (0, 3, 1))
        self.assertAlmostEqual(scale, 0.5)
        np.testing.assert_allclose(augmented, scores + 0.25 * np.array([-0.2, 0.8, 0.0, -0.2]), atol=1e-7)
        np.testing.assert_equal(rerank(scores, 1, now, forecasts, cue(), 0.5)[0], scores)
        np.testing.assert_equal(rerank(scores, 3, now, {}, cue(), 0.5)[0], scores)
        agent = SimpleNamespace(mode="dragging", motor={"x": 0.5, "y": 0.4})
        self.assertFalse(offers(agent, now, [dict(action=move(0.5), cue=now)]))

    def test_overlap_exclusive_social_and_personal_exploration(self):
        for selected in (0, 1, 2):
            fixture = fixtures.NextViewTests()
            agent = fixture.setup_view()
            fixture.execute(agent, 0)
            fixture.execute(agent, 1)
            m = agent.autobiography = memory()
            current = sensory(agent.online[-1], agent.mode, agent.motor, True)
            release = {"action": "release"}
            native = move(0.6)
            extra = move(0.7)
            m.s.update(now=agent.executed, sheet=agent.executed)
            path = [
                dict(cue=current, action=release),
                dict(cue=dict(current, context=-current["context"]), action=native),
                dict(cue=current, action=extra),
            ]
            m.s["pool"]["m"] = dict(
                id="m",
                path=path,
                sheet=0,
                last=None,
                recalls=0,
                birth=0,
                score=0.4,
                distinct=0.5,
                returns=0,
                target=dict(touch=current["touch"], vision=None),
            )
            agent.social_catalogue = SimpleNamespace(
                propose=lambda *_: ([release], dict(offers=[dict(candidateIndex=1)]))
            )
            agent.epsilon = 1.0
            count = agent.bayes.count
            with (
                patch.object(m.rng, "randrange", return_value=0),
                patch.object(agent.rng, "randrange", return_value=selected),
            ):
                action, log = fixture.choose(agent, [native])
            self.assertEqual(action, [native, release, extra][selected])
            self.assertEqual(log["socialRetrieval"]["exclusiveSelection"], selected == 1)
            flags = log["stage31"]["flags"]
            self.assertEqual(flags["personalOnly"], selected == 2)
            self.assertEqual(flags["personal"], selected > 0)
            self.assertTrue(log["randomExploration"])
            self.assertEqual(m.stats["liveRank"], 0)
            self.assertEqual(agent.bayes.count, count)
            agent.observe(action, fixture.steps[2][1], visual=fixture.frame(3))
            self.assertEqual(agent.bayes.count, count + 1)

    def test_disk_pressure_sheds_only_display_data(self):
        m = memory()
        m.frames = {}
        before = m.rng.getstate()
        with TemporaryDirectory() as d:

            def full(_):
                raise RuntimeError("low space")

            store = SimpleNamespace(root=Path(d), check_budget=full)
            self.assertIsNone(publish(store, m, 1, bytes(RECORD.itemsize), dict(initial={}, transitions=[])))
            self.assertEqual(m.stats["evidenceSkipped"], 1)
            self.assertEqual(m.rng.getstate(), before)
            self.assertFalse(list(Path(d).iterdir()))

    def test_export_escaping_and_missing_optional_evidence(self):
        with TemporaryDirectory() as d:
            self.assertTrue(load(Path(d), dict(digest="0" * 64))["missing"])
        self.assertNotIn(b"</script><img", render(dict(label="</script><img>")))
