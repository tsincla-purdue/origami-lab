from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from .bayes import Features, Posterior
from .bayes_init import KIND as BAYES_KIND, fingerprint
from .checkpoint import load as load_checkpoint, save
from .evaluate_spatial import contrast, seal_forecasts
from .observation import ACTION_DIM, encode_grounded
from .spatial_dataset import load, spatial_collate
from .spatial_model import KIND, SpatialWorldModel, restore
from .spatial_sensory import GROUP_MEMBERSHIP, SCHEMA, TARGETS, class_balance, extract_targets, grounding_loss
from .test_spatial import INITIAL, ORIGIN, move, observation, reading, rows


def targets(action, *readings):
    value, mask = extract_targets({"action": action, "next": observation(*readings)})
    return dict(zip(TARGETS, value.tolist())), dict(zip(TARGETS, mask.tolist()))


class SensoryGroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_extracts_endpoints_events_and_observed_path(self):
        first = reading(.3, contact="edge", proximity=.4, mode="dragging")
        mid = reading(.31, contact="corner", proximity=.9, mode="dragging",
                      events=[{"kind": "snap-acquired", "constraint": "point"}])
        mid["sense"]["landmark"] = {"kind": "corner", "intensity": .7}
        final = reading(.32, proximity=.2, mode="dragging", events=[{"kind": "snap-lost"},
                        {"kind": "resistance", "outcome": "rejected"}])
        final["sense"]["landmark"] = {"kind": "mark", "intensity": .3}
        sensed, mask = targets(move(.32), first, mid, final)
        self.assertEqual(sensed["contact"], 0)
        self.assertEqual(sensed["contact/corner"], 0)
        self.assertEqual(sensed["contactAnywhere"], 1)
        self.assertAlmostEqual(sensed["proximity"], .2)
        self.assertAlmostEqual(sensed["maxProximity"], .9)
        self.assertAlmostEqual(sensed["landmarkIntensity"], .3)
        self.assertAlmostEqual(sensed["maxLandmarkIntensity"], .7)
        self.assertAlmostEqual(sensed["proximityChange"], -.2)
        self.assertEqual([sensed[key] for key in ("proximityIncreased", "proximityDecreased", "snapAcquired",
                                                 "snapLost", "resistance")], [1] * 5)
        self.assertFalse(mask["gripAcquired"])
        self.assertFalse(mask["gripFailed"])
        self.assertTrue(mask["proximityChange"])
        self.assertEqual(targets(move(.31), mid)[0]["contact/corner"], 1)

    def test_relocation_and_omitted_events_have_explicit_applicability(self):
        start = reading(.2, proximity=.2)
        end = reading(.8, proximity=.9, mode="dragging", events=[{"kind": "grip-acquired"}])
        end["sense"].update(omittedEvents=1, snapped=True)
        sensed, mask = targets(move(.8, kind="beginDrag"), start, end)
        self.assertEqual(sensed["gripAcquired"], 1)
        self.assertEqual(sensed["snapped"], 1)
        for name in ("snapLost", "gripFailed", "contactAnywhere", "proximityChange",
                     "proximityIncreased", "proximityDecreased"):
            self.assertFalse(mask[name], name)
        self.assertTrue(mask["gripAcquired"])
        self.assertTrue(mask["snapped"])
        self.assertFalse(targets(move(.8), end)[1]["proximityChange"])
        self.assertFalse(targets(move(.8), start, end)[1]["proximityChange"])
        felt, applicable = targets(move(.8, kind="beginDrag"), reading(.8, mode="idle",
                                   events=[{"kind": "grip-failed"}]))
        self.assertEqual(felt["gripFailed"], 1)
        self.assertTrue(applicable["gripFailed"])

    def test_weighting_and_masked_gradients(self):
        torch.testing.assert_close(GROUP_MEMBERSHIP.sum(0), torch.ones(len(TARGETS)))
        observed = torch.zeros(100, len(TARGETS))
        mask = torch.zeros_like(observed, dtype=torch.bool)
        contact, rare = (TARGETS.index(name) for name in ("contact", "gripAcquired"))
        mask[:, [contact, rare]] = True
        observed[0, rare] = 1
        weights, report = class_balance([(observed, mask)])
        self.assertEqual(weights[contact].item(), 1)
        self.assertEqual(weights[rare].item(), 8)
        self.assertEqual(report["gripAcquired"]["positives"], 1)
        self.assertIsNone(report["gripFailed"]["prevalence"])
        changed = torch.where(mask, observed, 200.)
        logits = torch.zeros_like(observed, requires_grad=True)
        loss = grounding_loss(logits, changed, mask, weights)
        torch.testing.assert_close(loss, torch.tensor(2.).log())
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[~mask]).item(), 0)
        self.assertAlmostEqual((logits.grad[0, rare] / logits.grad[1, rare]).item(), -8.)
        self.assertEqual(grounding_loss(logits, observed, torch.zeros_like(mask), weights).item(), 0.)

    def test_shifting_motor_coordinates_preserves_the_tactile_latent_and_labels(self):
        model = SpatialWorldModel(grounding=True)
        shifted = []
        for x in (.2, .7):
            action = move(x + .01)
            next_obs = observation(reading(x, contact="edge", proximity=.4),
                                   reading(x + .01, contact="corner", proximity=.7))
            experience = encode_grounded(next_obs, ORIGIN, action)
            tactile, _ = model.encode([experience.tactile.tokens], [experience.spatial])
            shifted.append((tactile, *extract_targets({"action": action, "next": next_obs})))
        for original, translated in zip(*shifted):
            torch.testing.assert_close(original, translated)

    def test_two_losses_reach_the_encoder_and_predictor_through_one_decoder(self):
        model = SpatialWorldModel(grounding=True)
        experience = encode_grounded(observation(reading(.2, contact="edge", proximity=.7)), ORIGIN, move(.2))
        latent, _ = model.encode([experience.tactile.tokens], [experience.spatial])
        inputs = torch.zeros(1, ACTION_DIM + model.config.query_dim)
        predicted = model.predict(torch.zeros(1, 128), inputs)
        target, mask = extract_targets({"action": move(.2), "next": observation(reading(.2, contact="edge"))})
        weights = torch.ones_like(target)
        actual_loss = grounding_loss(model.sensory_decoder(latent), target[None], mask[None], weights)
        forecast_loss = grounding_loss(model.sensory_decoder(predicted), target[None], mask[None], weights)
        for loss, parameter in ((actual_loss, model.embedding.weight), (forecast_loss, model.predict.output.weight)):
            for gradient in torch.autograd.grad(loss, (parameter, model.sensory_decoder.weight), retain_graph=True):
                self.assertGreater(gradient.norm().item(), 0.)

    def test_reusing_the_prefix_cache_keeps_targets_out_of_candidate_forecasts(self):
        transitions = rows([(move(.1, kind="beginTrace"), observation(reading(.1))),
                            (move(.25), observation(reading(.25, contact="edge", proximity=.7)))])
        data = {"schemaVersion": 1, "sensoryVersion": 3, "engineRevision": "e", "sourceRevision": "s",
                "seed": 17, "policy": "developmental-bouts-v1", "settings": {"step": .01},
                "splits": {"train": ["one"], "validation": ["two"], "test": ["three"]},
                "episodes": [{"id": name, "initial": INITIAL, "transitions": transitions}
                             for name in ("one", "two", "three")]}
        model = SpatialWorldModel(grounding=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cache = root / "dataset.json", root / "cache.pt"
            source.write_text(json.dumps(data))
            load(source, model.config, cache)
            cache_sha = fingerprint(cache)
            _, before, _ = load(source, model.config, cache, grounding=True)
            self.assertEqual(fingerprint(cache), cache_sha)
            changed = deepcopy(data)
            changed["episodes"][0]["transitions"][1]["next"] = observation(reading(.25))
            source.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                load(source, model.config, cache, grounding=True)
            _, after, _ = load(source, model.config, grounding=True)
        batches = [spatial_collate([(split["train"][0], 0, 1, 2)]) for split in (before, after)]
        self.assertEqual(batches[0].score.tolist(), [[False, True]])
        self.assertNotEqual(batches[0].grounding[0][0, 1, 0], batches[1].grounding[0][0, 1, 0])
        torch.testing.assert_close(batches[0].query, batches[1].query)
        first, second = (model(batch) for batch in batches)
        torch.testing.assert_close(first[0], second[0])
        self.assertFalse(torch.equal(first[1][:, -1], second[1][:, -1]))

    def test_legacy_and_grounded_checkpoints_and_bayesian_forecast_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model.pt"
            for grounding in (False, True):
                torch.manual_seed(17)
                model = SpatialWorldModel(grounding=grounding)
                saved = {"kind": KIND, "version": 1, "spatialConfig": model.config.describe(),
                         "model": model.state_dict()}
                if grounding:
                    saved["sensorySchema"] = SCHEMA
                save(saved, path)
                restored = restore(load_checkpoint(path, KIND))
                self.assertEqual(restored.sensory_decoder is not None, grounding)
                self.assertTrue(all(not value.requires_grad for value in restored.parameters()))
                if not grounding:
                    original = model.predict.output.weight.detach().clone()
                else:
                    torch.testing.assert_close(original, model.predict.output.weight)
            states = torch.zeros(3, 128)
            inputs = torch.zeros(3, ACTION_DIM + model.config.query_dim)
            features = Features.fit(states, inputs, dimension=4)
            posterior = Posterior.fit(features(states, inputs), torch.ones(3, 64))
            bayes, request, output = (root / name for name in ("bayes.pt", "request.json", "sealed.json"))
            save({"kind": BAYES_KIND, "version": 1, "provenance": {"base": fingerprint(path)},
                  "features": features.state, "posterior": posterior.state_dict()}, bayes)
            payload = {"version": 1, "step": .01, "initial": INITIAL, "requests": {
                "test": {"history": [], "actions": [move(.2), move(.3)]},
            }}
            request.write_text(json.dumps(payload))
            seal_forecasts(path, request, output, bayes)
            report = json.loads(output.read_text())
            self.assertEqual(report["bayesSha256"], fingerprint(bayes))
            self.assertEqual(len(report["predictions"]["test"]["bayesGenuine"]), 2)
            payload["requests"]["test"]["outcomes"] = [observation(reading(.2))]
            request.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                seal_forecasts(path, request, root / "invalid.json", bayes)
            ratio = contrast(torch.tensor([[2.], [0.]]), torch.tensor([[1.], [0.]], dtype=torch.float64))
            self.assertEqual(ratio["contrastNormRatio"], .5)


if __name__ == "__main__":
    unittest.main()
