"""Causal regression tests using public tactile streams and synthetic receptors."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import checkpoint, visuotactile
from .bayes_init import fingerprint
from .observation import action_tensor, encode_grounded
from .retinal_data import CAMERA, Retina
from .spatial_dataset import prepare_episode, SpatialEpisode
from .spatial_sensory import SCHEMA, class_balance, extract_targets
from .temporal import KIND, Experience, Temporal, restore
from .temporal_cache import cache_episode, gaps, observe_cached
from .test_spatial import INITIAL, move, observation, reading, rows
from .train_temporal import actual_beliefs, forward, loss_terms, pack_batch, roll_examples


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = Temporal(visuotactile.Visuotactile())
        self.actions = [move(.4, kind="beginDrag"), move(.32), {"action": "release"}, {"action": "flip"}, move(.9)]
        self.steps = rows([
            (self.actions[0], observation(reading(.4, mode="dragging", events=[{"kind": "grip-acquired"}]))),
            (self.actions[1], observation(reading(.32, mode="dragging", proximity=.7, events=[
                {"kind": "snap-acquired", "constraint": "axis"}]))),
            (self.actions[2], observation(reading(.32, mode="idle", outcome="accepted"))),
            (self.actions[3], observation(reading(.32, mode="idle", outcome="accepted"))),
            (self.actions[4], observation(reading(.9, mode="idle"))),
        ])
        self.retina = Retina(torch.randint(0, 256, (6, 4, 64, 64), dtype=torch.uint8),
                             torch.tensor([[-.2, -.2], [.2, -.2], [-.2, .2], [.2, .2]]).repeat(6, 1, 1),
                             torch.tensor([True, False, False, True, True, False]))
        self.cache = self.encode(self.steps, self.retina)

    @torch.no_grad()
    def encode(self, steps, retina):
        public = {"id": "synthetic-grip", "initial": INITIAL, "transitions": steps}
        prepared = prepare_episode(public, self.model.base.config)
        obs = [encode_grounded(INITIAL, INITIAL["motor"])]
        for row in steps:
            obs.append(encode_grounded(row["next"], public["initial"]["motor"] if len(obs) == 1
                                       else steps[len(obs) - 2]["next"]["motor"], row["action"]))
        targets = tuple(torch.stack(values) for values in zip(*(extract_targets(row) for row in steps)))
        ep = SpatialEpisode(public["id"], obs, prepared["actions"], prepared["local"], prepared["query"], targets)
        scene = [str(i) if a else None for i, a in enumerate(retina.available)]
        transforms = [any(row["action"]["action"] in ("release", "flip") and s["sense"]["outcome"] == "accepted"
                          for s in row["next"]["readings"]) for row in steps]
        return cache_episode(self.model.base, ep, retina, public, scene, transforms)

    def assert_forecast(self, original, changed):
        for a, b in zip((*vars(original.belief).values(), original.tactile, original.visual),
                        (*vars(changed.belief).values(), changed.tactile, changed.visual), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    @torch.no_grad()
    def test_imagination_ignores_future_visual_grips_snaps_transforms_and_memory(self):
        alternatives = list(self.steps)
        alternatives[1] = {**self.steps[1], "next": observation(reading(.32, mode="idle", events=[
            {"kind": "resistance", "outcome": "rejected"}]))}
        alternatives[2] = {**self.steps[2], "next": observation(reading(.32, mode="idle", outcome="rejected"))}
        alternatives[3] = {**self.steps[3], "next": observation(reading(.32, mode="idle", outcome="unverified"))}
        pixels = self.retina.pixels.clone()
        pixels[1:] = 0
        altered = self.encode(alternatives, replace(self.retina, pixels=pixels))
        original, changed = (pack_batch([ep]) for ep in (self.cache, altered))
        self.assertFalse(torch.equal(original["h"][2:], changed["h"][2:]))
        self.assertFalse(torch.equal(original["touch"][2:], changed["touch"][2:]))
        self.assertNotEqual(self.cache["transform"].tolist(), altered["transform"].tolist())
        start = torch.tensor([0])
        first, second = [list(roll_examples(self.model, actual_beliefs(self.model, batch), batch, start, torch.tensor([4])))
                         for batch in (original, changed)]
        for (_, a, _), (_, b, _) in zip(first, second, strict=True):
            self.assert_forecast(a, b)
        worlds = [Experience.observe(self.model, INITIAL, history[:2], self.retina[:3])
                  for history in (self.steps, alternatives)]
        self.assertFalse(torch.equal(worlds[0].belief.field, worlds[1].belief.field))
        self.assertFalse(torch.equal(worlds[0].imagine(self.actions[2:3])[0].visual,
                                     worlds[1].imagine(self.actions[2:3])[0].visual))

    @torch.no_grad()
    def test_observe_and_cache_match_and_score_restored_vision_before_assimilation(self):
        actual = actual_beliefs(self.model, pack_batch([self.cache]))
        world = Experience(self.model, INITIAL, self.retina[0])
        for i, row in enumerate(self.steps):
            expect = world.imagine([row["action"]])[0]
            proposal, corrected = world.assimilate(row["action"], row["next"], self.retina[i + 1])
            self.assert_forecast(proposal, expect)
            torch.testing.assert_close(actual.h[i + 1], corrected.h[0])
            torch.testing.assert_close(actual.field[i + 1], corrected.field[0])
            if self.retina.available[i + 1]:
                self.assertFalse(torch.equal(proposal.belief.field, corrected.field))
                torch.testing.assert_close(corrected.field[0], self.cache["field"][i + 1])
        self.assertEqual(gaps(self.retina.available), [(0, 3, True), (4, 6, False)])

    @torch.no_grad()
    def test_blackout_cache_cannot_supply_withheld_embeddings_or_fields(self):
        available = self.retina.available.clone()
        available[3] = False
        changed = {**self.cache, "visual": self.cache["visual"].clone(), "field": self.cache["field"].clone()}
        changed["visual"][3] = 1000
        changed["field"][3] = 1000
        orig = observe_cached(self.model.base, self.cache, available)
        altered = observe_cached(self.model.base, changed, available)
        torch.testing.assert_close(orig, altered, atol=0, rtol=0)
        self.assertFalse(torch.equal(orig[3], self.cache["h"][3]))
        fields = [actual_beliefs(self.model, pack_batch([{**ep, "h": orig, "available": available}])).field
                  for ep in (self.cache, changed)]
        torch.testing.assert_close(*fields, atol=0, rtol=0)

    @torch.no_grad()
    def test_imagine_does_not_update_actual_memory_or_belief(self):
        world = Experience.observe(self.model, INITIAL, self.steps[:2], self.retina[:3])
        old = world.belief
        memory = world.memory.snapshot()
        actions = self.actions[2:]
        forecasts = world.imagine(actions)
        self.assertIs(world.belief, old)
        self.assertEqual(world.memory.snapshot(), memory)
        for i, row in enumerate(forecasts):
            self.assertFalse(row.belief.observed.any())
            self.assertTrue((row.belief.motor[0, 2:] > 0).all())
            if i == 2:
                torch.testing.assert_close(row.belief.motor[0, :2], action_tensor(actions[i])[-2:])
        # Even when the actual memory query is all zero, the transition receives a presence bit.
        action = action_tensor(actions[0])[None]
        empty = torch.zeros(1, self.model.base.config.query_dim)
        self.assertFalse(torch.equal(self.model.transition(old, action).belief.h,
                                     self.model.transition(old, action, empty).belief.h))

    def test_gradients_reach_dynamics_through_frozen_decoder_and_pool_without_fabricated_targets(self):
        packed = pack_batch([self.cache])
        weights, _ = class_balance([(self.cache["senses"], self.cache["applicable"])])
        scale = dict(h=1., field=1., visual=1.)
        components = dict((name, (losses, counts)) for name, losses, counts, _ in forward(
            self.model, packed, scale, weights, torch.Generator().manual_seed(17)))
        self.assertEqual(components["C"][1]["visualTargets"], 1)
        self.assertEqual(components["C"][1]["decisions"], 3)
        values = components["A"][0]
        grads = torch.autograd.grad(values["grounding"], self.model.dynamics.tactile[0].weight, retain_graph=True)
        self.assertGreater(grads[0].abs().sum().item(), 0)
        (values["visual"] + values["grounding"]).backward()
        self.assertGreater(self.model.dynamics.correction_delta.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None and not parameter.requires_grad for parameter in self.model.base.parameters()))
        with torch.no_grad():
            states = actual_beliefs(self.model, packed)
            start = torch.tensor([0])
            outputs = self.model.transition(states[start], packed["actions"][start])
            prediction = (start, outputs, torch.ones(1, dtype=torch.bool))
            terms, stats = loss_terms(self.model, packed, prediction, scale, weights)
            self.assertEqual(stats["visualTargets"], 0)
            self.assertEqual(terms["visual"].item(), 0.)

    @torch.no_grad()
    def test_frozen_checkpoint_reopens_unchanged_and_temporal_requires_its_fingerprint(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            base, temporal = path / "stage15.pt", path / "stage2.pt"
            original = self.model.base
            value = {"kind": visuotactile.KIND, "version": 1, "model": original.state_dict(), "camera": CAMERA,
                     "sensorySchema": SCHEMA, "spatialConfig": original.config.describe()}
            checkpoint.save(value, base)
            digest = fingerprint(base)
            checkpoint.save({"kind": KIND, "version": 1, "provenance": {"foundation": digest},
                             "dynamics": self.model.dynamics.state_dict()}, temporal)
            first, again = [Experience(child, INITIAL, self.retina[0]).imagine(self.actions)
                            for child in (self.model, restore(temporal, base))]
            for a, b in zip(first, again, strict=True):
                self.assert_forecast(a, b)
            self.assertEqual(fingerprint(base), digest)
            self.assertEqual(visuotactile.restore(checkpoint.load(base, visuotactile.KIND)).config, original.config)
            checkpoint.save({**value, "otherProvenance": True}, base)
            with self.assertRaisesRegex(ValueError, "exact Stage 1.5"):
                restore(temporal, base)
