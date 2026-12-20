"""Stage 3.5 regression tests. The optical host requires npm run worldmodel:build."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from . import fixture31
from .inspect35 import ROOT, check_equal, experiment, host, physical, run_sheet
from .inspection import Acquisition, InspectionModel, query, shifted_field
from .report35 import representation, summary


class LearningTests(unittest.TestCase):
    def test_camera_coordinates_and_mask(self):
        field = torch.arange(256).view(1, 16, 16).float().expand(8, -1, -1)
        motor = {"x": 1.93, "y": -0.4}
        center, mask, _ = query(field, motor, {"action": "mark"})
        self.assertEqual(mask.tolist(), [True, True])
        above, _, _ = query(field, motor, {"action": "move", "at": {"x": 1.93, "y": -0.3}})
        self.assertLess(above[1], center[1])
        outside, mask, _ = query(field, motor, {"action": "move", "at": {"x": 1.5, "y": -0.4}})
        self.assertFalse(mask[1])
        self.assertFalse(outside[1::2].any())

    def test_shift_changes_content_without_moving_either_endpoint(self):
        motor = {"x": 0, "y": 0}
        constant = torch.ones(8, 16, 16)
        pattern = torch.arange(1, 17).float().expand_as(constant)
        # Endpoint coordinates in the normalized camera are +0.768 and -1.1264.
        for x, visible in [(0.15, True), (-0.22, False)]:
            action = {"action": "move", "at": {"x": x, "y": 0}}
            for field in (constant, pattern):
                actual, mask, position = query(field, motor, action)
                shifted, valid, control_position = query(shifted_field(field), motor, action)
                self.assertEqual(valid.tolist(), [True, visible])
                self.assertTrue(torch.equal(mask, valid))
                self.assertEqual(position, control_position)
                self.assertEqual(bool(shifted[1::2].all()), visible)
                self.assertEqual(bool(shifted[1::2].any()), visible)
                if field is constant:
                    torch.testing.assert_close(actual, shifted)
                else:
                    self.assertEqual(shifted_field(field)[0, 0, 0].item(), 13)
                    torch.testing.assert_close(actual[::2] - shifted[::2], torch.full((8,), 4.0))
                    if visible:
                        self.assertFalse(torch.equal(shifted[1::2], actual[1::2]))

    def test_pre_entry_context_learns_only_from_later_touch(self):
        from types import SimpleNamespace

        model = InspectionModel()
        a = Acquisition(model, 17, "learned", True)
        agent = SimpleNamespace(
            state=torch.ones(1, 1, 128),
            motor_tensor=torch.zeros(5),
            retina=SimpleNamespace(available=True),
            motor={"x": 0.4, "y": 0.4},
            visual_field=torch.zeros(8, 16, 16),
        )
        self.assertEqual(a.select(agent, "beginInspect")[0], "beginInspect")
        before = a.entry
        agent.state.zero_()
        a.field = torch.ones(8, 16, 16)
        a.active = True
        a.select(agent, None)
        model.heads[1].B[-1] = 1
        a.seal(agent, {"action": "mark"})
        self.assertEqual(model.value.count, 0)
        result = a.settle(torch.ones(64))
        self.assertEqual(result["gain"], 1.0)
        self.assertEqual(model.value.count, 1)
        self.assertTrue(torch.equal(model.value.B[:, 0], before))
        for _ in range(7):
            model.value.update(before, torch.ones(1))
        a.active = False
        agent.state.fill_(1)
        _, selection = a.select(agent, "beginInspect")
        self.assertGreater(selection["estimate"], selection["cost"])
        self.assertEqual(selection["probability"], 0.9)
        self.assertEqual(a.select(agent, None)[1]["probability"], 0)
        self.assertEqual([m.count for m in model.heads], [1, 1])


@unittest.skipUnless(
    (ROOT / ".worldmodel-build/index.js").is_file(), "Build the motor host for integration checks"
)
class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        cls.data = cls.root / "data"
        fixture31.build(cls.data)
        cls.script = json.loads((ROOT / "scripts/inspection-example.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_motor_limit_takes_priority_over_choice_limit(self):
        first_pull = self.script[:3] + [{"action": "unfold"}]
        traces = []
        for commands, tension in [(103, False), (104, True)]:
            t, state = run_sheet(self.data, 17, 4, "script", script=first_pull, commands=commands)
            self.assertEqual((t["B"], t["M"], t["I"]), (4, 4, 0))
            self.assertEqual(t["evidence"]["replay"], "verified")
            self.assertEqual(t["evidence"]["tension"], tension)
            self.assertEqual(t["evidence"]["depth"], 1)
            self.assertEqual(len(t["evidence"]["labels"]), 4)
            self.assertEqual(len(t["rows"]), 4)
            self.assertEqual(t["rows"][-1]["commands"], 103)
            self.assertEqual(state["model"]["heads"][0]["count"], 4)
            traces.append(t["rows"])
        self.assertEqual(*traces)

    def test_resume_pending_second_pull_at_last_command(self):
        args = {
            "data": self.data,
            "seed": 17,
            "budget": 5,
            "commands": 104,
            "episode": 4,
            "mode": "script",
            "script": self.script[:3] + [{"action": "unfold"}] * 2,
        }
        out, full = self.root / "pull", self.root / "both"
        paused = experiment(output=out, pause=True, **args)
        self.assertTrue(paused["evidence"]["tension"])
        self.assertFalse(paused["complete"])
        resumed = experiment(output=out, resume=True, **args)
        self.assertEqual(resumed, experiment(output=full, **args))
        self.assertEqual(resumed["evidence"]["depth"], 0)
        self.assertFalse(resumed["evidence"]["tension"])
        self.assertEqual(resumed["rows"][-1]["commands"], 104)
        self.assertEqual([r["B"] for r in resumed["rows"] if r["outcome"] == "accepted"], [3, 5])
        check_equal(*(torch.load(d / "inspection.pt", weights_only=True)["state"] for d in (out, full)))

    def test_diagnostic_shift_cannot_change_ordinary_learning(self):
        def run():
            return run_sheet(self.data, 17, 12, "continuous", rerank=False)

        actual, state = run()
        with patch("worldmodel.inspection.shifted_field", side_effect=lambda field: field):
            identity, reference = run()
        # Includes both physical and diagnostic RNGs, posteriors and the retained field buffer.
        check_equal(state, reference)
        changed = False
        ranked = False
        for a, b in zip(actual["rows"], identity["rows"], strict=True):
            if a.get("ranking"):
                ranked = True
                for r in (a, b):
                    ranking = r["ranking"]
                    ranking.pop("shifted")
                    ranking["scores"] = [(local, blank) for local, _, blank in ranking["scores"]]
            if a.get("forecast", {}).get("available"):
                shifted = a["forecast"]["controls"].pop("shifted")
                control = b["forecast"]["controls"].pop("shifted")
                self.assertEqual(control, b["forecast"]["losses"][1])
                changed |= shifted != control
            self.assertEqual(a, b)
        self.assertTrue(ranked and changed)

    def test_probe_partition_uses_realized_folds(self):
        result = representation(self.data)
        self.assertIn([351, 352, 364], result["geometryGroups"])
        split = result["geometryDisjoint"]
        train, test = split["train"], split["test"]
        self.assertEqual((train["shapes"], train["sheets"], train["points"]), (2, 4, 44))
        self.assertEqual((test["shapes"], test["sheets"], test["points"]), (3, 3, 33))
        self.assertEqual(train["positive"], {"contact": 21, "edge": 3})
        self.assertEqual(test["positive"], {"contact": 19, "edge": 2})
        for group in result["geometryGroups"]:
            self.assertTrue(set(group) <= set(train["seeds"]) or set(group) <= set(test["seeds"]))
        fixed = result["exploratoryTrainingFixed"]
        self.assertEqual(fixed["train"], result["originalSeedSplit"]["train"])
        self.assertEqual(fixed["test"], test)
        for key, score in (("wide", 0.2666), ("enlarged", 0.0631), ("pixels", 0.0551)):
            self.assertAlmostEqual(fixed["probes"][key]["contactMSE"], score, delta=0.0001)

    def test_restart_mid_trace_and_stale_frame(self):
        args = {
            "data": self.data,
            "seed": 17,
            "budget": len(self.script),
            "mode": "script",
            "script": self.script,
            "episode": 6,
        }
        out = self.root / "resume"
        first = experiment(output=out, pause=True, **args)
        self.assertEqual((first["B"], first["M"], first["I"]), (6, 5, 1))
        self.assertEqual(first["rows"][-1]["mode"], "tracing")
        self.assertEqual(first["rows"][-1]["channel"], "observed")
        complete = experiment(output=out, resume=True, **args)
        full = self.root / "full"
        reference = experiment(output=full, **args)
        self.assertEqual(reference, complete)
        checkpoint = torch.load(out / "inspection.pt", weights_only=True)
        check_equal(checkpoint, torch.load(full / "inspection.pt", weights_only=True))
        self.assertEqual(complete["evidence"]["replay"], "verified")
        self.assertEqual(complete["rows"][-1]["updates"], 14)
        self.assertEqual(complete["rows"][-1]["valueUpdates"], 2)
        self.assertEqual(summary(complete)["counts"]["available"], 2)
        checkpoint["trace"]["rows"][5]["local"] = "stale"
        torch.save(checkpoint, out / "inspection.pt")
        with self.assertRaises(ValueError):
            experiment(output=out, resume=True, **args)
        with self.assertRaises(ValueError):
            experiment(output=out, resume=True, **dict(args, seed=18))

    def test_reranking_is_an_independent_switch(self):
        trace, _ = run_sheet(self.data, 17, 7, "continuous", rerank=True)
        active = [r for r in trace["rows"] if r.get("ranking")]
        self.assertTrue(active)
        for r in active:
            ranking = r["ranking"]
            self.assertEqual(r["choice"], ranking["candidates"][ranking["local"]])
            self.assertFalse(r["exploratory"])
        for r in trace["rows"]:
            if r.get("exploratory"):
                self.assertIsNone(r["ranking"])

    def test_only_switches_and_partial_motor(self):
        trace, state = run_sheet(
            self.data,
            17,
            3,
            "script",
            script=[{"action": a} for a in ("beginInspect", "endInspect", "beginInspect")],
            episode=1,
        )
        self.assertEqual((trace["M"], trace["I"]), (0, 3))
        self.assertFalse(state["inspecting"])
        self.assertIsNone(state["crop"])
        self.assertEqual(state["model"]["heads"][0]["count"], 0)
        self.assertEqual(trace["evidence"]["closure"], "sheet")
        self.assertTrue(trace["rows"][-1]["censored"])
        self.assertTrue(all("forecast" not in r for r in trace["rows"]))
        partial, state = run_sheet(self.data, 17, 2, "script", script=self.script[:2], commands=2)
        self.assertEqual(partial["M"], 1)
        self.assertTrue(partial["rows"][-1]["partial"])
        self.assertEqual(state["model"]["heads"][0]["count"], 1)
        self.assertNotIn("target", partial["rows"][-1]["forecast"])

    def test_off_equivalent_and_acquisition_does_not_change_physical_draws(self):
        off, s = run_sheet(self.data, 17, 10, "off")
        ordinary = physical(self.data, 17)
        with host(17, 10, 32768) as send:
            r = send("reset")
            ordinary.reset(r["observation"], visual=r["wide"])
            for row in off["rows"]:
                self.assertIsNone(row["local"])
                a, _ = ordinary.decide()
                self.assertEqual(row["choice"], a)
                r = send("choose", choice=a)
                ordinary.observe(a, r["observation"], visual=r["wide"])
            send("seal")
        check_equal(ordinary.policy_state(), s["policy"])
        active, _ = run_sheet(self.data, 17, 10, "learned")
        self.assertGreater(active["I"], 0)

        def evidence(t):
            return [
                (r["choice"], r["wide"], r["touch"], r["physicalLoss"]) for r in t["rows"] if "touch" in r
            ]

        self.assertEqual(evidence(active), evidence(off)[: active["M"]])
        self.assertTrue(any("shuffled" in r.get("forecast", {}).get("controls", {}) for r in active["rows"]))
        self.assertTrue(any(r["selector"]["estimate"] != 0 for r in active["rows"]))
