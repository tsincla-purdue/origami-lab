"""Stage 2.5 prequential, replay, parameter-freezing and durability regressions."""

import base64
from copy import deepcopy
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .agent import Agent
from .bayes import HABITUATED, Features, Posterior
from .continual_lifetime import sample_sources, step_loss
from .lifetime_experience import PairedAgent, replay_cache, summary_metrics, verify_online
from .lifetime_store import Store, retained_episodes, writer_lock
from .observation import action_tensor
from .retinal_data import RECORD, tensors
from .spatial_sensory import class_balance
from .temporal import Temporal
from .test_spatial import INITIAL, move, observation, reading, rows
from .visual_curiosity import VisualCuriosity
from .visuotactile import Visuotactile


class LifetimeLearningTests(unittest.TestCase):
    def setup_agent(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        base = Visuotactile().eval().requires_grad_(False)
        first = Temporal(base)
        frozen = deepcopy(first).requires_grad_(False)
        actions = torch.randn(12, 9 + base.config.query_dim + base.visual_query_dim)
        states = torch.randn(12, 128)
        features = Features.fit(states, actions, dimension=16, seed=17)
        posterior = Posterior.fit(features(states, actions), torch.randn(12, 64))
        initialized = {"features": features.state, "posterior": posterior.state_dict()}
        pair = PairedAgent({}, 17, initialized=initialized, mechanism=HABITUATED, spatial_model=base,
                           candidates=6, models=(first, frozen))
        stage15 = Agent({}, 17, initialized=initialized, mechanism=HABITUATED, spatial_model=base, candidates=6)
        frames = np.zeros(6, dtype=RECORD)
        frames["offsets"] = [[-.25, -.25], [.25, -.25], [-.25, .25], [.25, .25]]
        frames["pixels"][:] = np.random.default_rng(13).integers(0, 255, frames["pixels"].shape, dtype=np.uint8)
        frames["available"] = [1, 0, 0, 1, 1, 1]
        return first, frozen, pair, stage15, frames

    @staticmethod
    def frame(array, index):
        return base64.b64encode(array[index:index + 1].tobytes()).decode()

    @staticmethod
    def round_trip(state):
        stream = BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        return torch.load(stream, weights_only=True)

    def drag_recording(self, agent, frames):
        positions = [(.2, .2), (.35, .35), (.45, .5)]
        actions = [move(*positions[0], kind="beginDrag"), *(move(*p) for p in positions[1:]), {"action": "release"}]
        outcomes = [observation(reading(*positions[0], mode="dragging", events=[{"kind": "grip-acquired"}])),
                    *(observation(reading(*p, mode="dragging", proximity=.6)) for p in positions[1:]),
                    observation(reading(*positions[-1], mode="idle"))]
        history = {"initial": INITIAL, "transitions": rows(zip(actions, outcomes, strict=True))}
        cached = replay_cache(agent.model, "validation-drag", history, tensors(frames[:5]),
                              ["start", None, None, None, "return"], [False] * 4)
        return list(zip(actions, outcomes, strict=True)), cached

    def execute_recorded(self, agent, step, frame):
        action, outcome = step
        with patch.object(agent, "candidate", return_value=action):
            chosen, _ = agent.decide()
        self.assertEqual(chosen, action)
        forecasts = agent.selected[2]
        result = agent.observe(action, outcome, visual=frame)
        return forecasts, result.get("stage28")

    @staticmethod
    def visible_pair(agent, action, residual=0.):
        return {"available": torch.ones(2, dtype=torch.bool), "motor": agent.motor_tensor.repeat(2, 1),
                "actions": action_tensor(action)[None], "visual": agent.online[-1]["visual"].repeat(2, 1),
                "field": torch.stack((agent.visual_field, agent.visual_field + residual))}

    def test_blind_sheet_handoff_preserves_both_release_forecasts(self):
        adaptive, frozen, continuous, _, frames = self.setup_agent()
        frozen.dynamics.field_delta.bias.fill_(.5)
        frames[3]["available"] = 0
        steps, cached = self.drag_recording(continuous, frames)
        continuous.reset(INITIAL, visual=self.frame(frames, 0))
        visible = self.visible_pair(continuous, steps[0][0])
        head = VisualCuriosity.initialize(continuous.model, {"train": [visible], "validation": [visible]})
        head.calibrate_returns(adaptive, [cached])
        continuous.visual_curiosity = head

        for i in range(2):
            self.execute_recorded(continuous, steps[i], self.frame(frames, i + 1))
        saved = self.round_trip({"policy": continuous.policy_state(),
                                 "stage28": {"head": head.state_dict(), "sheet": continuous.sheet_memory()},
                                 "models": [m.dynamics.state_dict() for m in continuous.temporal_models]})
        sheet = saved["stage28"]["sheet"]

        def resume(origin, initial, index):
            _, _, agent, _, _ = self.setup_agent()
            for model, weights in zip(agent.temporal_models, saved["models"], strict=True):
                model.dynamics.load_state_dict(weights)
            agent.restore_policy(saved["policy"])
            agent.visual_curiosity = VisualCuriosity(saved["stage28"]["head"])
            agent.sheet_origin = origin
            agent.reset(initial, visual=self.frame(frames, index))
            return agent

        handoff_pose = steps[1][1]
        resumed = resume(sheet, handoff_pose, 2)
        for agent in (continuous, resumed):
            self.execute_recorded(agent, steps[2], self.frame(frames, 3))
        expected, expected_result = self.execute_recorded(continuous, steps[3], self.frame(frames, 5))
        actual, actual_result = self.execute_recorded(resumed, steps[3], self.frame(frames, 5))
        self.assertGreater((expected[0].belief.field - expected[1].belief.field).abs().max().item(), .05)
        for before, after in zip(expected, actual, strict=True):
            torch.testing.assert_close((after.belief.field, after.visual, after.tactile, after.mode_logits),
                                       (before.belief.field, before.visual, before.tactile, before.mode_logits),
                                       atol=2e-5, rtol=2e-5)
        self.assertEqual(actual_result["visualForecastSource"], "adaptive")
        self.assertAlmostEqual(actual_result["visualSurprise"], expected_result["visualSurprise"], delta=2e-5)
        torch.testing.assert_close(resumed.visual_curiosity.attention, continuous.visual_curiosity.attention,
                                   atol=2e-5, rtol=2e-5)

        visible_resume = resume(sheet, handoff_pose, 0)
        for belief in visible_resume.beliefs:
            torch.testing.assert_close(belief.field, visible_resume.visual_field[None])
        fresh = resume(None, INITIAL, 2)
        mismatched = resume(sheet, steps[2][1], 3)
        legacy_sheet = {key: value for key, value in sheet.items() if key != "beliefFields"}
        legacy = resume(legacy_sheet, handoff_pose, 2)
        for agent in (fresh, mismatched, legacy):
            for belief in agent.beliefs:
                self.assertEqual(belief.field.count_nonzero().item(), 0)
        self.assertEqual(fresh.visual_curiosity.attention.count_nonzero().item(), 0)
        self.assertIsNone(mismatched.sheet_origin)
        self.assertIsNotNone(legacy.sheet_origin)

    def test_adaptive_return_surprise_uses_held_out_return_scale(self):
        adaptive, _, live, _, frames = self.setup_agent()
        frames[3]["available"] = 0
        steps, cached = self.drag_recording(live, frames)
        live.reset(INITIAL, visual=self.frame(frames, 0))
        for i, step in enumerate(steps, 1):
            forecasts, _ = self.execute_recorded(live, step, self.frame(frames, i))
        release = forecasts[0].belief.field[0]
        ordinary_error = torch.full_like(release, 2.)
        ordinary_error[:, 8:11, 6:8] = 1.
        cached["field"][-1] = release + ordinary_error

        _, _, probe, _, _ = self.setup_agent()
        probe.reset(INITIAL, visual=self.frame(frames, 0))
        actions = [move(.25, .25, kind="beginTrace"), move(.95, .95, kind="beginTrace")]
        head = VisualCuriosity.initialize(probe.model, {"train": [self.visible_pair(probe, actions[0])],
            "validation": [self.visible_pair(probe, actions[0], .25), cached]})
        head.calibrate_returns(adaptive, [cached])
        self.assertEqual(head.validation_returns, 1)
        torch.testing.assert_close(head.error_scale, torch.full((16, 16), .0625))
        torch.testing.assert_close(head.return_error_scale, ordinary_error.square().mean(0), atol=2e-5, rtol=2e-5)
        restored = VisualCuriosity(self.round_trip(head.state_dict()))
        torch.testing.assert_close(restored.state_dict(), head.state_dict(), atol=0., rtol=0.)

        motors = torch.stack([action_tensor(a) for a in actions])
        inputs = probe.model.candidate_inputs(motors, torch.from_numpy(probe.spatial.query(actions)),
                                              probe.retina, probe.visual_field, probe.motor_tensor)
        outcome = dict(probe.online[-1], field=release + ordinary_error)
        typical = restored.observe(None, outcome, 2., 1., release, learn=True)
        self.assertEqual(typical["visualForecastSource"], "adaptive")
        self.assertAlmostEqual(typical["visualSurprise"], 1., delta=2e-5)
        _, _, attention = restored.score_terms(probe, inputs, torch.zeros(2))
        torch.testing.assert_close(attention, torch.zeros_like(attention), atol=2e-5, rtol=0.)
        tactile_attention = restored.attention.clone()
        self.assertGreater(tactile_attention.max().item(), 0.)

        restored.attention.zero_()
        localized = dict(outcome, field=outcome["field"].clone())
        localized["field"][:, 8:11, 6:8] += .5
        unusual = restored.observe(None, localized, 2., 1., release, learn=True)
        self.assertAlmostEqual(unusual["visualSurprise"], 2.25, delta=2e-5)
        self.assertEqual(unusual["tactileSurprise"], typical["tactileSurprise"])
        _, _, attention = restored.score_terms(probe, inputs, torch.zeros(2))
        self.assertGreater(attention[0].item(), attention[1].item())
        self.assertEqual(restored.posterior.count, head.posterior.count)

        forecast = restored.forecast(probe, actions[0], inputs[:1])
        visible = restored.observe(forecast, dict(outcome, field=forecast[2] + .5), 2., 1., release, learn=True)
        self.assertEqual(visible["visualForecastSource"], "bayesian")
        self.assertAlmostEqual(visible["visualSurprise"], 4., delta=2e-5)
        self.assertIsNone(visible["peakRawVisualReturnError"])
        self.assertEqual(restored.posterior.count, head.posterior.count + 1)
        old_attention = restored.attention.clone()
        missing = restored.observe(forecast, dict(outcome, available=False), 0., 1., release, learn=True)
        self.assertIsNone(missing["visualForecastSource"])
        self.assertIsNone(missing["visualSurprise"])
        self.assertIsNone(missing["peakRawVisualReturnError"])
        self.assertEqual(restored.posterior.count, head.posterior.count + 1)
        torch.testing.assert_close(restored.attention, old_attention * .5)

        unanchored = dict(cached, available=torch.tensor([False, True, True, False, False]))
        restored.calibrate_returns(adaptive, [unanchored])
        self.assertEqual(restored.validation_returns, 0)
        self.assertIsNone(restored.return_error_scale)
        restored.attention.zero_()
        fallback = restored.observe(None, localized, 2., 1., release, learn=True)
        self.assertEqual(fallback["visualForecastSource"], "adaptive")
        self.assertIsNone(fallback["visualSurprise"])
        self.assertAlmostEqual(fallback["peakRawVisualReturnError"], 4., delta=2e-5)
        torch.testing.assert_close(restored.attention, tactile_attention, atol=2e-5, rtol=0.)

    def test_stage15_policy_and_partial_outcomes_are_unchanged(self):
        _, _, pair, stage15, frames = self.setup_agent()
        for agent in (pair, stage15):
            agent.reset(INITIAL, "compact", self.frame(frames, 0))
        for index in range(4):
            command, log = pair.decide()
            old_command, old_log = stage15.decide()
            self.assertEqual(command, old_command)
            self.assertEqual(log["selectedCandidate"], old_log["selectedCandidate"])
            self.assertEqual(pair.executed, index)
            hashes = pair.selected[3]
            self.assertEqual(hashes[0], hashes[1])
            reached = command.get("at", pair.motor)
            observed = observation(reading(reached["x"], reached["y"], mode="tracing" if index % 2 else "idle"))
            for agent in (pair, stage15):
                agent.observe(command, observed, True, self.frame(frames, index + 1))
            self.assertEqual(list(pair.prequential_trace[-1]["forecastSha256"].values()), hashes)
        action, _ = pair.decide()
        result = pair.observe(action, observed, False)
        self.assertFalse(result["complete"])
        self.assertEqual(len(pair.experience), 4)
        self.assertEqual(pair.bayes.count, stage15.bayes.count)
        torch.testing.assert_close(pair.bayes.B, stage15.bayes.B, rtol=0., atol=0.)
        torch.testing.assert_close(pair.bayes.M, stage15.bayes.M, rtol=0., atol=0.)
        scenes = ["start", None, None, "return", "return"]
        projected = {"initial": INITIAL, "transitions": pair.experience}
        cached = replay_cache(pair.model, "self-1", projected, tensors(frames[:5]), scenes, [False] * 4)
        verify_online(pair, cached)
        summary = summary_metrics(pair.errors, pair.experience, scenes, [False] * 4, cached["available"].tolist())
        self.assertEqual(summary["all"]["tactileMSE"][0], 4)
        self.assertEqual(summary["restoredVision"]["visualEmbeddingMSE"][0], 1)
        self.assertEqual(summary["all"]["visualFieldMSE"][0], 2)

    def test_visual_surprise_steers_a_local_probe_and_respects_learning_boundaries(self):
        from types import SimpleNamespace
        from .observation import action_tensor
        from .test_spatial import move

        _, _, agent, _, frames = self.setup_agent()
        agent.reset(INITIAL, "compact", self.frame(frames, 0))
        actions = [move(.25, .25, kind="beginTrace"), move(.95, .95, kind="beginTrace")]
        episode = {"available": torch.ones(3, dtype=torch.bool), "motor": agent.motor_tensor.repeat(3, 1),
                   "actions": torch.stack([action_tensor(a) for a in actions]),
                   "field": agent.visual_field.repeat(3, 1, 1, 1),
                   "visual": agent.online[-1]["visual"].repeat(3, 1)}
        head = VisualCuriosity.initialize(agent.model, {"train": [episode], "validation": [episode]})
        agent.visual_curiosity = head
        motors = episode["actions"]
        inputs = agent.model.candidate_inputs(motors, torch.from_numpy(agent.spatial.query(actions)),
                                              agent.retina, agent.visual_field, agent.motor_tensor)
        forecast = head.forecast(agent, actions[0], inputs[:1])
        expected = forecast[2].clone()
        observed = dict(agent.online[-1], field=expected.clone())
        # A localized failure of the sealed visual prediction with exactly expected touch.
        observed["field"][:, 8:11, 6:8] += 1
        original = deepcopy(head.state_dict())
        result = head.observe(forecast, observed, 0., 1., expected, learn=False)
        self.assertGreater(result["visualSurprise"], 0.)
        self.assertEqual(result["tactileSurprise"], 0.)
        _, _, attention = head.score_terms(agent, inputs, torch.zeros(2))
        self.assertGreater(attention[0], attention[1])
        torch.testing.assert_close(original, head.state_dict(), rtol=0, atol=0)
        previous = head.posterior.count
        result = head.observe(forecast, dict(observed, available=False), 0., 1., expected, learn=True)
        self.assertIsNone(result["visualSurprise"])
        self.assertEqual(head.posterior.count, previous)
        head.observe(forecast, observed, 0., 1., expected, learn=True)
        self.assertEqual(head.posterior.count, previous+1)

        agent.social_catalogue = SimpleNamespace(context=lambda _: {})
        action = actions[0]
        agent.prepare_human(action)
        before = deepcopy(head.state_dict())
        touch = observation(reading(.25,.25))
        response = agent.observe(action, touch, True, self.frame(frames, 4))
        self.assertIsNotNone(response["stage28"]["visualSurprise"])
        torch.testing.assert_close(before, head.state_dict(), rtol=0, atol=0)

    def test_sheet_map_round_trip_preserves_touch_queries(self):
        from .test_spatial import move
        from .spatial_memory import SpatialMemory
        _, _, agent, _, frames = self.setup_agent()
        self.assertIsNone(agent.sheet_origin)
        agent.reset(INITIAL, "compact", self.frame(frames, 0))
        actions = [move(.25, kind="beginTrace"), move(.35)]
        for action in actions:
            agent.spatial.observe(action, observation(reading(action["at"]["x"], contact="crease")))
        saved = agent.spatial.checkpoint()
        restored = SpatialMemory.from_checkpoint(agent.model.config, saved)
        np.testing.assert_array_equal(restored.query(actions), agent.spatial.query(actions))
        self.assertEqual(restored.snapshot(), agent.spatial.snapshot())

    def test_neural_updates_only_change_adaptive_dynamics_and_keep_gaps_optional(self):
        first, frozen, pair, _, frames = self.setup_agent()
        pair.reset(INITIAL, "compact", self.frame(frames, 0))
        for i in range(3):
            action, _ = pair.decide()
            pos = action.get("at", pair.motor)
            pair.observe(action, observation(reading(pos["x"], pos["y"], mode="idle")), True,
                         self.frame(frames, i + 1))
        episode = replay_cache(first.base, "self-1", {"initial": INITIAL, "transitions": pair.experience},
                               tensors(frames[:4]), ["start", None, None, "end"], [False] * 3)
        weights, _ = class_balance([(episode["senses"], episode["applicable"])])
        scale = {"h": 1., "visual": 1., "field": 1.}
        state = {name: value.clone() for name, value in first.state_dict().items()}
        frozen_state = {name: value.clone() for name, value in frozen.state_dict().items()}
        generator = torch.Generator().manual_seed(17)
        optimizer = torch.optim.AdamW(first.dynamics.parameters(), lr=.0001)
        loss, terms = step_loss(first, [episode], scale, weights, generator)
        self.assertEqual(terms["C"]["visualTargets"], 1)
        loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(value, state[name]) for name, value in first.state_dict().items()
                            if name.startswith("dynamics.")))
        for name, parameter in first.named_parameters():
            if not name.startswith("dynamics."):
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter, state[name], rtol=0., atol=0.)
        for name, value in frozen.state_dict().items():
            torch.testing.assert_close(value, frozen_state[name], rtol=0., atol=0.)
        ungapped = {**episode, "available": torch.ones_like(episode["available"])}
        _, terms = step_loss(first, [ungapped], scale, weights, generator)
        self.assertIsNone(terms["C"])

    def test_sampling_preserves_whole_episodes_and_prefers_recent_and_older(self):
        replay = [{"index": i, "count": 11} for i in range(1, 8)]
        replay = retained_episodes(replay, 58)
        self.assertEqual([r["index"] for r in replay], [3, 4, 5, 6, 7])
        train = [{"id": f"train-{i}"} for i in range(12)]
        selected, historical = sample_sources(replay, 7, 2, train, torch.Generator().manual_seed(17))
        self.assertIn(selected[0]["index"], (6, 7))
        self.assertIn(selected[1]["index"], (3, 4, 5))
        self.assertEqual(len({ep["id"] for ep in historical}), 2)
        self.assertTrue(all(ep in train for ep in historical))


class LifetimeDurabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = {"retainTraces": 2, "retainDiagnostics": 2, "storageBytes": 1024 ** 3, "minFreeBytes": 0}

    def state(self, generation):
        return {"index": generation, "replay": [], "configuration": self.config}

    def test_unpublished_generation_and_torn_metric_tail_do_not_duplicate(self):
        store = Store(self.root, self.config)
        store.prepare()
        try:
            store.publish(self.state(0), {"episode": 0})
            with patch.dict(os.environ, {"CLYDIE_TEST_INTERRUPT_GENERATION": "1"}), patch(
                    "os._exit", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    store.publish(self.state(1), {"episode": 1})
        finally:
            store.db.close()
        with (self.root / "metrics.jsonl").open("ab") as stream:
            stream.write(b'{"incomplete":')
        resumed = Store(self.root, self.config)
        resumed.prepare()
        try:
            self.assertEqual(resumed.index, 0)
            self.assertFalse(resumed.generation(1).exists())
            resumed.publish(self.state(1), {"episode": 1})
            self.assertEqual([json.loads(line)["episode"] for line in (self.root / "metrics.jsonl").read_text().splitlines()], [0, 1])
        finally:
            resumed.db.close()

    def test_corrupt_latest_recovers_previous_and_keeps_single_writer(self):
        lock = self.root / ".writer.lock"
        with writer_lock(lock):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with writer_lock(lock):
                    pass
            store = Store(self.root, self.config)
            store.prepare()
            try:
                for n in range(3):
                    store.publish(self.state(n), {"episode": n})
                self.assertFalse(store.generation(0).exists())
                store.generation(2).write_bytes(b"damaged checkpoint")
            finally:
                store.db.close()
            recovered = Store(self.root, self.config)
            recovered.prepare()
            try:
                self.assertEqual(recovered.index, 1)
                self.assertEqual(len(list(recovered.journal())), 2)
                recovered.publish(self.state(2), {"episode": 2})
                self.assertEqual(len(list(recovered.journal())), 3)
            finally:
                recovered.db.close()

    def test_metric_view_rebuilds_from_a_committed_journal(self):
        store = Store(self.root, self.config)
        store.prepare()
        try:
            for n in range(3):
                store.publish(self.state(n), {"episode": n})
        finally:
            store.db.close()
        stream = self.root / "metrics.jsonl"
        stream.write_bytes(b'{"episode":0}\n{"episode":')
        recovered = Store(self.root, self.config)
        recovered.prepare()
        try:
            self.assertEqual(recovered.index, 2)
            self.assertEqual([json.loads(line)["episode"] for line in stream.read_text().splitlines()], [0, 1, 2])
        finally:
            recovered.db.close()
