"""Counterexamples for the Stage 3.3 observer. Rankings here are deliberately scripted."""

from collections import deque
from copy import deepcopy
from io import BytesIO
import unittest

import torch

from .report33 import inspect_choices
from .test_autobiography import cue
from .test_thought import model, record
from .thought_ledger import Observer, control


def sensed(at_target=False, match=False):
    x = cue(0.15 if at_target else 1.0)
    x.update(
        vision=torch.full((128,), 0.01 if at_target else 0.016), context=torch.eye(48)[0 if match else 1]
    )
    return x


def inspect(rows):
    sample = dict(changes=[], shortCycles=0)
    inspect_choices(rows, deque(maxlen=8), {}, sample)
    return sample["changes"]


class Trace:
    def __init__(self):
        self.thought = model(explore=0)
        self.observer = Observer()
        self.pool = {"P": record("P", 10, 0)}
        for step in self.pool["P"]["path"]:
            step["cue"] = sensed()
        self.rows = []
        self.current = sensed()

    def tick(self, incoming=None, *, post=None, change=False, recall=False):
        t = self.thought.s["now"]
        row = self.thought.prepare(
            self.pool, 100, t, dict(id=incoming, kind="associative") if incoming else None
        )
        self.observer.prepare(row, self.current, self.pool, dict(pool=self.pool, sheet=100))
        ordinary = dict(action="release")
        action = dict(action="move", at=dict(x=t / 200, y=0.5)) if change else ordinary
        row["physical"] = dict(
            actual=action,
            alternative=action,
            personal=ordinary,
            ordinary=ordinary,
            margin=0.001,
            alternativeMargin=0.002,
            live=change,
            changed=change,
            strength=0.1,
            reason="recall" if recall else None,
            random=False,
            forced=False,
        )
        self.current = post if post is not None else self.current
        self.observer.commit(self.thought.commit(self.pool), self.current)
        self.rows.append(row)
        return row

    def resume(self):
        buf = BytesIO()
        torch.save((self.thought.state(), self.observer.state()), buf)
        buf.seek(0)
        thought, observer = torch.load(buf, weights_only=True)
        self.thought = model(saved=thought, explore=0)
        self.observer = Observer(observer)

    def promote(
        self,
        *,
        collision=False,
        before=False,
        after=False,
        restart=False,
        match=False,
        missing=False,
        quiet_recall=None
    ):
        self.tick("P", recall=True)
        self.pool["Q"] = record("Q", 20, 0.15, 0.01)
        gap = dict(sensed(), context=None, sight=None) if missing else None
        link = self.tick("Q" if collision else None, post=gap or sensed(match=match), recall=collision)
        assert link["choice"]["cue"] == "P" and link["choice"]["id"] == "Q"
        if restart:
            self.resume()
        quiet = self.tick(quiet_recall, post=gap or sensed(before), recall=collision)
        assert quiet["choice"] is None
        self.pool["R"] = record("R", 30, 0.6, 0.01055)
        r = self.tick(post=gap or sensed(after), recall=collision)
        assert r["choice"]["role"] == "A" and r["after"]["F"]["id"] == "Q"
        if restart:
            self.resume()
        return r


class ObserverTests(unittest.TestCase):
    def test_direct_collision_and_clean_descent_across_resume(self):
        for collision in (True, False):
            with self.subTest(collision=collision):
                run = Trace()
                run.promote(collision=collision, restart=True)
                for age in range(1, 17):
                    row = run.tick(change=age in (9, 11), recall=age <= 5)
                    if age == 9:
                        run.resume()
                result = row["resolution"][0]
                self.assertEqual(
                    (result["sustained"], result["strict"], result["direct"]),
                    (True, not collision, collision),
                )
                self.assertEqual(result["late"], 2)
                self.assertEqual(run.observer.s["totals"]["seed"], 1)
                self.assertEqual(run.observer.s["totals"]["registered"], 1)
                self.assertEqual(run.observer.s["totals"]["registered/direct"], int(collision))
                self.assertEqual(run.rows[1]["reminder"], collision)
                self.assertEqual([c["direct"] for c in inspect(run.rows)], [collision] * 2)

    def test_reminders_during_quiet_ticks_and_new_occurrences(self):
        unrelated = Trace()
        self.assertNotIn("registration", unrelated.promote(quiet_recall="P"))
        duplicate = Trace()
        self.assertEqual(duplicate.promote(quiet_recall="Q")["registration"]["directAt"], 102)
        duplicate.observer.boundary("sheet", 104)
        duplicate.thought.boundary()
        duplicate.pool.pop("R")
        duplicate.pool["S"] = record("S", 50, 0.8, 0.01)
        fresh = duplicate.tick("S")
        self.assertTrue(fresh["seed"])
        self.assertEqual(fresh["after"]["A"]["id"], "Q")
        self.assertNotIn("directAt", fresh["after"]["A"])

    def test_baseline_and_inclusive_window(self):
        for before, after, recover, expected in [
            (False, True, 1, "already-present"),
            (True, False, 1, "complete"),
            (False, False, 16, "complete"),
            (False, False, 17, "miss"),
        ]:
            with self.subTest(expected=expected, recover=recover):
                run = Trace()
                r = run.promote(before=before, after=after, restart=True)
                for age in range(1, 18):
                    if age == 8:
                        # Renew Q so that both boundary decisions can change rank.
                        run.pool["X"] = record("X", 40, 2.0, start=0.15)
                    step = run.tick(post=sensed(age >= recover), change=age >= 16)
                    if age >= 16:
                        self.assertEqual(step["before"]["F"]["id"], "Q")
                    if age == 16:
                        result = step["resolution"][0]
                        self.assertEqual(result["outcome"], expected)
                        self.assertEqual(result["changes"], 1)
                self.assertNotIn("follow", step)
                self.assertNotIn("resolution", step)
                self.assertNotIn("initial", r["registration"]["case"])
                self.assertEqual(run.rows[4]["baseline"]["decision"], r["decision"] + 1)

    def test_control_and_target_share_first_response_baseline(self):
        run = Trace()
        promotion = run.promote(before=False, after=True, restart=True)
        self.assertNotIn("other", promotion["registration"])
        other = deepcopy(run.pool["Q"])
        other.update(id="alternate", sheet=15)
        run.pool["alternate"] = other
        first = run.tick(post=sensed(False))
        b = first["baseline"]
        self.assertEqual(b["other"]["id"], "alternate")
        self.assertEqual(b["initial"], b["other"]["initial"])
        self.assertEqual(b["initial"], {"touch": 0.0, "vision": 0.0})
        self.assertGreater(first["follow"][0]["actual"]["touch"], 0)
        run.resume()
        self.assertNotIn("baseline", run.tick())

    def test_boundary_before_first_response(self):
        run = Trace()
        r = run.promote(after=True)
        run.observer.boundary("sheet", 104)
        self.assertEqual(r["resolution"][0]["outcome"], "censored")
        self.assertFalse(run.observer.s["follow"])
        self.assertNotIn("initial", r["registration"]["case"])

    def test_common_reference_preserves_hand_mode_and_evidence(self):
        p = record("target", 10, 0.15, 0.01)
        idle = record("idle", 20, 0.15, 0.01)
        idle["sheet"] = 12
        for step in idle["path"]:
            step["cue"] = dict(sensed(), mode="idle")
        pool = {"target": p, "idle": idle}
        self.assertIsNone(control(sensed(match=True), p, pool, 103))
        other = deepcopy(p)
        other.update(id="valid", sheet=25)
        pool["valid"] = other
        for _ in range(2):
            self.assertEqual(control(sensed(match=True), p, pool, 103)["id"], "valid")
        for step in other["path"]:
            step["cue"]["context"] = None
        self.assertIsNone(control(sensed(match=True), p, pool, 103))

    def test_history_covers_associate_and_incomplete_and_negative_windows(self):
        for match, missing, expected in [(True, False, True), (False, True, None), (False, False, False)]:
            with self.subTest(expected=expected):
                run = Trace()
                run.promote(match=match, restart=True, missing=missing)
                for i in range(4, 10):
                    run.tick(post=sensed() if i == 8 else None)
                row = run.tick(change=True)
                self.assertIs(row["compatible"], False)
                result = inspect(run.rows)[0]
                self.assertIs(result["recentMatch"], expected)
                self.assertEqual(result["recentCoverage"]["expected"], 8)
                self.assertEqual(result["recentCoverage"]["checked"], 1 if missing else 8)
                self.assertEqual(result["recentCoverage"]["matches"], [102] if match else [])
                self.assertEqual(
                    result["recentCoverage"]["missing"], list(range(102, 109)) if missing else []
                )
                for t in range(111, 120):
                    row = run.tick(change=t == 112)
                self.assertTrue(row["resolution"][0]["strict"])

    def test_legacy_one_negative_with_seven_unexamined(self):
        run = Trace()
        run.promote()
        for i in range(4, 10):
            run.tick()
        row = run.tick(change=True)
        row.pop("recentCue", None)
        for earlier in run.rows[:-2]:
            earlier["before"] = {}
        result = inspect(run.rows)[0]
        self.assertIsNone(result["recentMatch"])
        self.assertEqual(result["recentCoverage"]["checked"], 1)
        self.assertEqual(result["recentCoverage"]["missing"], list(range(102, 109)))
