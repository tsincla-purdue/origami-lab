"""Regression tests for observation, intervention identity and historical attribution."""

import unittest
from types import SimpleNamespace

import torch

from .compare34 import contrast, outcome, pair
from .pursuit_evidence import Evidence
from .report34 import summary
from .test_autobiography import cue
from .test_pursuit import Play, paired_fixture
from .test_thought import record
from .test_thought_observer import Trace, sensed


def window(hit=None):
    rows = {}
    for t in range(65):
        value = dict(realized=t == hit, gain=0.1, full=False)
        entry = dict(start=0, reminder=False, otherReminder=False, case=value, other=value)
        rows[t] = dict(pursuit=dict(follow=[entry]))
    return rows


class WindowTests(unittest.TestCase):
    def test_unobserved_and_observed_bounds(self):
        runs = paired_fixture()
        for arm in ("guided", "persistent"):
            for r in runs[arm]["rows"]:
                r["pursuit"]["follow"][0]["case"] = None
        result = pair(runs)
        out = result["arms"]["guided"]["target"]
        self.assertIsNone(out["hit"])
        self.assertEqual(out["missing"], [])
        self.assertEqual(out["unavailable"], list(range(100, 164)))
        self.assertEqual((out["comparable"], out["observedReturns"]), (0, 0))
        stats = contrast([result], "guided", "persistent")
        self.assertEqual(stats["bounds"], [-1, 1])
        self.assertEqual(stats["neither"], 0)
        self.assertEqual(stats["unresolved"], [100])
        result["arms"]["persistent"]["target"] = outcome(window(), 0, "case")
        self.assertEqual(contrast([result], "guided", "persistent")["bounds"], [0, 1])

    def test_mixed_windows_and_last_view(self):
        for key in ("case", "other"):
            rows = window(64)
            self.assertIs(outcome(rows, 0, key)["hit"], False)
            for t in range(64):
                rows[t]["pursuit"]["follow"][0][key] = None
            self.assertIsNone(outcome(rows, 0, key)["hit"])
            rows[1] = window()[1]
            out = outcome(rows, 0, key)
            self.assertIs(out["hit"], False)
            self.assertEqual(out["comparable"], 1)
            self.assertIn(63, out["unavailable"])
            del rows[60]
            self.assertIsNone(outcome(rows, 0, key)["hit"])
            rows[5] = window(5)[5]
            out = outcome(rows, 0, key)
            self.assertIs(out["hit"], True)
            self.assertEqual(out["observedReturns"], 1)
            self.assertEqual(out["missing"], [60])
            self.assertNotIn(60, out["unavailable"])

    def test_control_eligibility_and_separate_reminders(self):
        for d, expected in [(0.06, None), (0.14, "R")]:
            play = Play(baseline=0.15)
            policy = play.policy
            pool = play.source
            pool["R"] = record("R", 40, (0.15 - d) * 1.5, 0)
            pool["R"]["sheet"] = 10
            current = cue(0.15 * 1.5)
            # Give the common motor matcher nonconstant comparable cues.
            for item in pool.values():
                item["path"][1]["cue"]["context"] = torch.eye(48)[1]
            observer = SimpleNamespace(s={"history": []}, checks={})
            evidence = Evidence()
            rows = {}
            for t, reminder in enumerate([None, "Q", "R"], 100):
                row = dict(
                    decision=t,
                    previousRoot=98,
                    before={},
                    sheet=100,
                    root=98,
                    choice=None,
                    incoming=dict(id=reminder) if reminder else None,
                    physical=dict(reason=None),
                )
                forecasts = {"touch": torch.tensor([[0.21] * 64, [0.03] * 64]).numpy()}
                i = policy.choose(t, reminder, pool, current, forecasts, [1, 0], play.actions, 0, None)
                predictions = {"touch": forecasts["touch"][i].tolist()}
                policy.seal(predictions)
                evidence.seal(policy, row, current, pool, predictions, observer)
                event = policy.commit(row, current, pool)
                evidence.commit(row, event, current)
                rows[t] = row
            match = rows[100]["pursuit"]["matched"]
            self.assertEqual(match and match["id"], expected)
            self.assertEqual(outcome(rows, 100, "case")["reminders"], [101])
            if match:
                self.assertEqual(outcome(rows, 100, "other")["reminders"], [102])
                for row in rows.values():
                    del row["pursuit"]["follow"][0]["otherReminder"]
                self.assertEqual(outcome(rows, 100, "other")["reminders"], [102])
            else:
                self.assertEqual(outcome(rows, 100, "case")["comparable"], 3)


class InterventionTests(unittest.TestCase):
    def test_first_intervention_tampering(self):
        for arm, key in [
            ("one", "action"),
            ("one", "forecastHash"),
            ("one", "outcomeHash"),
            ("one", "predicted"),
            ("one", "actual"),
            ("one", "applied"),
            ("persistent", "applied"),
            ("guided", "applied"),
            ("ordinary", "action"),
        ]:
            with self.subTest(arm=arm, key=key):
                runs = paired_fixture()
                first = runs[arm]["rows"][0]
                if key == "action":
                    first["physical"]["actual"] = dict(action="move", at=dict(x=0.002, y=0))
                else:
                    first["pursuit"][key] = False if key == "applied" else "wrong"
                with self.assertRaises(ValueError):
                    pair(runs)

    def test_nonzero_pair_and_clean_unmatched_target(self):
        result = pair(paired_fixture())
        self.assertIsNone(result["arms"]["guided"]["control"])
        self.assertTrue(result["prefixVerified"])
        self.assertEqual(result["errorExit"]["decision"], 101)
        self.assertEqual(result["firstDifference"]["guided"], 102)
        stats = contrast([result], "guided", "persistent")
        self.assertEqual((stats["n"], stats["wins"], stats["bounds"]), (1, 1, [1, 1]))
        runs = paired_fixture()
        for run in runs.values():
            run["rows"][0]["pursuit"]["matched"] = dict(id="R", baseline=0.06)
        self.assertIsNone(pair(runs)["matched"])

    def test_all_agree_and_missing_prefix(self):
        runs = paired_fixture()
        first = runs["ordinary"]["rows"][0]
        first["physical"]["actual"] = first["pursuit"]["full"] = runs["one"]["rows"][0]["physical"]["actual"]
        first["pursuit"]["forecastHash"] = "1"
        self.assertTrue(pair(runs)["eligible"])
        del runs["guided"]["rows"][1]
        result = pair(runs)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["prefixGap"], 101)
        self.assertFalse(result["prefixVerified"])
        self.assertNotIn("guided", result["firstDifference"])
        self.assertNotIn("errorExit", result)
        self.assertEqual(result["arms"]["guided"]["target"]["missing"], [101])
        self.assertEqual(contrast([result], "guided", "persistent")["incomplete"], [100])
        self.assertEqual(contrast([result], "guided", "persistent")["bounds"], [1, 1])
        self.assertEqual(contrast([result], "guided", "persistent")["incompletePrefix"], [100])


class AttributionTests(unittest.TestCase):
    def history(self, changes=(9, 11), match=False, collision=False, current=False):
        tr = Trace()
        tr.promote(collision=collision)
        for age in range(1, 17):
            if age == 8:
                tr.pool["X"] = record("X", 40, 2.0, start=0.15)
            post = sensed(match=True) if (age == 6 and match) or (age == 8 and current) else sensed()
            r = tr.tick(change=age in changes, post=post)
            r["pursuit"] = dict(
                flat=False,
                setback=False,
                applied=True,
                at=103,
                switch=age in changes,
                recentCue=r.get("recentCue", dict(matched=False, expected=2, checked=2)),
            )
        for r in tr.rows:
            r.setdefault("pursuit", {})
        episode = dict(
            episode=1,
            stage34=dict(counts={}, boundaries=[]),
            captureSeconds=1.0,
            stage33=dict(sheet=100, counts=tr.observer.s["totals"], archive={}, policyBytes=0),
            behavior=dict(actions={}, events={}, failedDecisions=0, traceBoutLengths=[]),
            stage281=dict(workerCpuMsPerDecision=0),
            training=None,
        )
        return summary(dict(episodes=[episode], rows=tr.rows, binding=dict(mode="guided"), gaps=[]))

    def test_agreement_partial_positive_direct_and_clean(self):
        for kwargs, expected in [
            ({"changes": ()}, (0, 0, 0)),
            ({"changes": (1, 3)}, (1, 1, 0)),
            ({"match": True}, (1, 1, 0)),
            ({"current": True}, (1, 0, 0)),
            ({"collision": True}, (1, 0, 0)),
            ({}, (1, 1, 1)),
        ]:
            with self.subTest(kwargs=kwargs):
                result = self.history(**kwargs)
                historical = result["historical16"]
                self.assertEqual(
                    tuple(historical[k] for k in ("sustained", "strict", "strictPriorEight")), expected
                )
                self.assertEqual(result["applicationCues"]["applications"], 16)

    def test_unrestricted_changes_after_foreground_loss(self):
        rows = [
            dict(
                decision=t,
                physical=dict(actual=dict(action="move", at=dict(x=t, y=0)), reason="pursuit"),
                pursuit=dict(
                    applied=True,
                    at=100,
                    phase="active",
                    foreground=False,
                    flat=False,
                    setback=False,
                    switch=True,
                    currentCue=False,
                    recentCue=dict(checked=8, expected=8, matched=False),
                ),
            )
            for t in (120, 122)
        ]
        result = summary(dict(rows=rows, episodes=[], binding=dict(mode="guided"), gaps=[]))
        self.assertEqual(result["historical16"]["strictPriorEight"], 0)
        self.assertEqual(result["applicationCues"]["negative"], 2)
        self.assertEqual(result["continuity"]["sustained"], 1)


class CompatibilityTests(unittest.TestCase):
    def test_profile_binds_only_predictor_features_experiment_and_stream(self):
        import random

        from .thought import CONFIG, Thought, digest
        from .thought_store import profile33b
        from .verify31 import compare

        rng = random.Random(37)
        initial = rng.getstate()
        config = profile33b(CONFIG, "disposable", dict(rng=initial), rng, None)
        self.assertEqual(initial, rng.getstate())
        kwargs = dict(mode="full", seed=17, parent={"decision": 100}, encoder="fixture", excluded=[50])
        default = Thought(**kwargs)
        tuned = Thought(**kwargs, config=config)
        self.assertNotIn("experiment33b", default.binding)
        self.assertEqual(default.binding["fingerprint"], digest(CONFIG))
        self.assertEqual(tuned.config["scales"]["vision"], 0.011)
        self.assertEqual(set(tuned.config["cutoff"].values()), {0.2})
        for q, model in tuned.models.items():
            if q == "view-touch":
                self.assertTrue(torch.all(model.features.state["scale"] == 0.352))
                self.assertTrue(torch.all(default.models[q].features.state["scale"] == 0.011))
            else:
                compare(model.state(), default.models[q].state())
        saved = default.state()
        compare(saved, Thought(**kwargs, saved=saved).state())
        rng.random()
        current = rng.getstate()
        saved = dict(tuned.state(), physicalRng=digest(current))
        resumed = profile33b(CONFIG, "disposable", dict(rng=current), rng, saved)
        compare(tuned.state(), Thought(**kwargs, saved=saved, config=resumed).state())
        self.assertEqual(rng.getstate(), current)
        with self.assertRaises(ValueError):
            profile33b(CONFIG, "changed", dict(rng=current), rng, saved)
        with self.assertRaises(ValueError):
            profile33b(CONFIG, "disposable", dict(rng=initial), random.Random(37), saved)
        with self.assertRaises(ValueError):
            profile33b(CONFIG, "disposable", dict(rng=initial), rng, None)
        with self.assertRaises(ValueError):
            Thought(**kwargs, config=config, saved=default.state())
        with self.assertRaises(ValueError):
            Thought(**dict(kwargs, excluded=[]), config=config, saved=saved)
        with self.assertRaises(ValueError):
            profile33b(dict(CONFIG, cutoff={}), "disposable", dict(rng=current), rng, None)
