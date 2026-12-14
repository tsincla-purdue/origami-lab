"""Fixed paths, independent of the live rerun and viewer retention."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch

from . import test_lifetime as fixture
from . import test_next_view as choices
from .autobiography import CONFIG
from .report31 import aggregate, examples
from .test_autobiography import cue, finish, memory
from .verify31 import compare


def activate(touch, vision=None, channels=("touch", "vision")):
    m = memory()
    initial = {k: v for k, v in dict(touch=touch, vision=vision).items() if v is not None}
    target = dict(
        touch=torch.zeros(64) if "touch" in channels else None,
        vision=torch.zeros(128) if "vision" in channels else None,
    )
    finish(m, 0, target)
    m.boundary("sheet")
    m.s["now"] = 542
    with (
        patch.object(m.rng, "randrange", return_value=0),
        patch("worldmodel.autobiography.distances", return_value=initial),
    ):
        m.begin(cue())
    return m


def observe(m, touch=None, vision=None, surprise=0):
    assert m.s["active"]
    m.s["now"] += 1
    m.observe_distances({k: v for k, v in dict(touch=touch, vision=vision).items() if v is not None}, surprise)


class RecoveryTests(TestCase):
    def test_reviewed_M00004_and_reverse(self):
        # Fixed distances from the aedfe2f learner.html. Do not read the regenerated fixture.
        path = [
            (0.5093158483505249, 0.010239427909255028),
            (0.4678535759449005, 0.011120947077870369),
            (0.005787331610918045, 0.018056781962513924),
        ]
        for reverse in (False, True):
            initial, first, last = [v[::-1] if reverse else v for v in path]
            m = activate(*initial)
            observe(m, *first)
            self.assertIsNotNone(m.s["active"])
            observe(m, *last)
            self.assertIsNone(m.s["active"])
            e = m.display["542"]
            self.assertEqual((e["outcome"], e["reason"], e["end"]), ("complete", "return", 544))
            self.assertEqual(
                e["matches"], [dict(afterAction=543, channels=["vision" if reverse else "touch"], together=True)]
            )
            self.assertEqual(e["present"], ["touch" if reverse else "vision"])
            m.end("sheet")
            self.assertEqual(m.s["pool"][e["id"]]["returns"], 1)

    def test_maintenance_and_partial_expiry(self):
        m = activate(0.08, 0.01)
        for _ in range(3):
            observe(m, 0.01, 0.05)
        self.assertEqual(m.display["542"]["outcome"], "maintenance")
        self.assertEqual(m.display["542"]["reason"], "stalled")
        for complete in (False, True):
            m = activate(0.3, 0.02)
            for _ in range(7):
                observe(m, 0.01)
            self.assertEqual(m.s["active"]["stall"], 0)
            observe(m, 0.01, 0.01 if complete else None)
            e = m.display["542"]
            self.assertTrue(e["hadPartial"])
            self.assertEqual(
                (e["outcome"], e["reason"]), ("complete", "return") if complete else ("partial", "expired")
            )
            self.assertEqual(m.s["pool"][e["id"]]["returns"], int(complete))
            self.assertEqual(m.s["pool"][e["id"]]["failures"], 0)

    def test_missing_baseline_and_separate_minima(self):
        m = activate(0.01)
        for _ in range(3):
            observe(m, 0.02, 0.01)
        e = m.display["542"]
        self.assertEqual((e["missingBaseline"], e["outcome"]), (["vision"], "insufficient"))
        self.assertFalse(e["recovered"])
        m = activate(0.4)
        observe(m, 0.02, 0.01)
        self.assertEqual(m.display["542"]["outcome"], "complete")
        m = activate(0.3, 0.3)
        observe(m, 0.01, 0.3)
        observe(m, 0.3, 0.01)
        m.boundary("transfer")
        e = m.display["542"]
        self.assertEqual((e["outcome"], e["reason"]), ("partial", "transfer"))
        self.assertEqual(e["best"], dict(touch=0.01, vision=0.01))
        self.assertFalse(any(row["together"] for row in e["matches"]))

    def test_cumulative_reference_and_checkpoint(self):
        m = activate(0.30, channels=("touch",))
        observe(m, 0.25)
        self.assertEqual(m.s["active"]["reference"], {"touch": 0.3})
        saved = fixture.LifetimeLearningTests.round_trip(m.state())
        restored = memory(saved=saved)
        decisions = []
        for agent in (m, restored):
            trial = choices.NextViewTests()
            learner = trial.setup_view()
            learner.autobiography = agent
            sequence = []

            def choose():
                action, log = trial.choose(
                    learner, [dict(action="flip"), dict(action="unfold"), dict(action="mark")]
                )
                sequence.append((action, log["selectedScore"]))
                learner.pending = None

            choose()
            observe(agent, 0.2)
            choose()
            observe(agent, 0.15)
            self.assertEqual(agent.s["active"]["stall"], 1)
            self.assertAlmostEqual(agent.s["active"]["reference"]["touch"], 0.2)
            choose()
            observe(agent, 0.10)
            choose()
            observe(agent, 0.05)
            self.assertEqual(agent.stats["outcome/complete"], 1)
            decisions.append(sequence)
        self.assertEqual(*decisions)
        compare(m.state(), restored.state())

    def test_stationary_jitter_oscillation_and_threshold(self):
        for sequence in ((0.3, 0.3, 0.3), (0.29, 0.31, 0.27), (0.24, 0.30, 0.24, 0.30)):
            m = activate(0.3, channels=("touch",))
            for x in sequence:
                observe(m, x)
            self.assertEqual(m.display["542"]["reason"], "stalled")
            self.assertEqual(m.display["542"]["stall"], 3)
        m = activate(0.14, channels=("touch",))
        observe(m, 0.08, surprise=1.0)
        self.assertEqual(m.display["542"]["outcome"], "complete")
        m = activate(0.13, channels=("touch",))
        observe(m, 0.08)
        self.assertFalse(m.s["active"]["recovered"])
        observe(m, 0.07)
        self.assertEqual(m.stats["return"], 1)

    def test_vision_only_and_interruption(self):
        m = activate(None, 0.2, channels=("vision",))
        observe(m, vision=0.07)
        self.assertEqual(m.display["542"]["outcome"], "complete")
        m = activate(0.25, 0.23)
        observe(m, 0.01, None, surprise=1.0)
        self.assertEqual(m.display["542"]["reason"], "surprise")
        self.assertEqual(m.display["542"]["outcome"], "partial")
        self.assertTrue(m.display["542"]["insufficientObservations"])

    def test_legacy_checkpoint_rejected(self):
        state = deepcopy(memory().state())
        state["config"]["schema"] = 1
        with self.assertRaisesRegex(ValueError, "Legacy"):
            memory(saved=state)


def fixed_stream(mode):
    # Same three activations and exact sensory stream in every test. Only
    # retention after the observation and optional playback availability vary.
    records = []
    stamp = dict(arm="full", schema=CONFIG["schema"], calibration=CONFIG["calibration"], sheet=251)
    retained = {}
    for index, values in enumerate(((0.25, 0.04), (0.3, 0.3, 0.3), (0.25, 0.239))):
        m = activate(0.3, channels=("touch",))
        if index != 1:
            offset = 0.05 * CONFIG["scales"]["touch"]
            m.ledger.freeze(
                dict(id="other", initial={"touch": 0.25}, target=dict(touch=[offset] * 64, vision=None))
            )
        for i, value in enumerate(values):
            if i == 1:
                records.append(dict(**stamp, scientific=m.ledger.close_episode()))
                state = fixture.LifetimeLearningTests.round_trip(m.state())
                restored = memory(saved=state)
                if mode != "missing":
                    restored.display = deepcopy(m.display)
                m = restored
            flags = dict(native=True, personal=False, personalOnly=False, social=True, socialSetup=True)
            row = dict(
                winners=[dict(index=j) for j in (0, 1, 2)],
                offers=[{}],
                random=i == 0,
                actual=dict(index=2, forecast={}),
            )
            m.ledger.choice(m.s["active"], 542 + i, flags, row)
            if m.display:
                m.display["542"]["rows"].append(row)
            m.s["now"] += 1
            m.progress(cue(value * CONFIG["scales"]["touch"]), 0)
        if m.s["active"]:
            m.end("interruption")
        e = m.display.get("542")
        if mode == "evict" and index == 1:
            m.s["pool"].clear()
            m.display.clear()
        if e and mode == "summary":
            e.pop("rows")
        if m.display:
            retained[index] = e
        records.append(dict(**stamp, scientific=m.ledger.close_episode()))
    return aggregate(records, "full"), examples(retained)


class LedgerTests(TestCase):
    def test_unfinished_ledger_preserves_attribution_and_reference(self):
        m = activate(0.3, 0.01)
        observe(m, 0.25)
        first = m.ledger.close_episode()
        self.assertEqual(first["spontaneous"]["activations"], 1)
        restored = memory(saved=fixture.LifetimeLearningTests.round_trip(m.state()))
        observe(restored, 0.04, 0.01)
        last = restored.ledger.close_episode()
        rows = [
            dict(schema=2, calibration=CONFIG["calibration"], arm="full", sheet=251, scientific=r)
            for r in (first, last)
        ]
        for previous in (None, "fixture17-v1"):
            with self.assertRaisesRegex(ValueError, "calibration"):
                aggregate([rows[0], dict(rows[1], calibration=previous)], "full")
        self.assertEqual(aggregate(rows[:1], "full")["lifetime"]["spontaneous"]["active"], 1)
        totals = aggregate(rows, "full")["lifetime"]["spontaneous"]
        self.assertEqual((totals["activations"], totals["ended"], totals["active"]), (1, 1, 0))
        self.assertEqual(totals["completedBy/touch"], 1)
        self.assertEqual(totals["vision/alreadyPresent"], 1)
        self.assertEqual(totals["source/unknown"], 1)
        with self.assertRaises(ValueError):
            aggregate(rows + [rows[-1]], "full")

    def test_survival_cannot_change_pilot_rates(self):
        baseline, coverage = fixed_stream("all")
        c = baseline["lifetime"]["spontaneous"]
        self.assertEqual((c["activations"], c["ended"], c["active"]), (3, 3, 0))
        self.assertEqual((c["outcome/complete"], c["outcome/miss"]), (1, 2))
        self.assertEqual((c["matched"], c["unmatched"], c["censored"]), (2, 1, 1))
        self.assertEqual(c["touch/pairedProgress/n"], 2)
        self.assertAlmostEqual(c["touch/pairedProgress/sum"], 0.321, places=5)
        self.assertAlmostEqual(c["touch/comparisonProgress/sum"], 0.301, places=5)
        self.assertEqual(c["liveConsequence"], c["decisions"] - 3)
        for mode in ("evict", "summary", "missing"):
            totals, other = fixed_stream(mode)
            self.assertEqual(totals, baseline)
            self.assertLess(other["detailed"], coverage["detailed"])
