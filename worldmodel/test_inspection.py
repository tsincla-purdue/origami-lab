"""Stage 3.5 regression tests. The optical host requires npm run worldmodel:build."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from . import fixture31
from .inspect35 import ROOT, check_equal, experiment, host, physical, run_sheet
from .inspection import Acquisition, InspectionModel, query
from .report35 import summary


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
