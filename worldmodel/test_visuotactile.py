import base64
from dataclasses import replace
import unittest

import numpy as np
import torch

from .agent import Agent
from .bayes import HABITUATED, Features, Posterior
from .observation import ACTION_DIM, action_tensor, encode_grounded
from .retinal_data import RECORD, Retina, decode_frame
from .sigreg import SIGReg
from .spatial_dataset import SpatialEpisode, prepare_episode, spatial_collate
from .spatial_memory import SpatialMemory
from .spatial_sensory import class_balance, extract_targets
from .test_spatial import INITIAL, move, observation, reading, rows
from .train_visuotactile import losses
from .visuotactile import Visuotactile


class VisuotactileTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = Visuotactile()
        self.episode = {"id": "paired", "initial": INITIAL, "transitions": rows([
            (move(.1, kind="beginTrace"), observation(reading(.1))),
            (move(.25), observation(reading(.25, contact="edge", proximity=.7))),
            (move(.1), observation(reading(.1))),
            (move(.25, kind="beginTrace"), observation(reading(.25, contact="corner", proximity=.8))),
        ])}
        records = prepare_episode(self.episode, self.model.config)
        previous = INITIAL["motor"]
        experiences = [encode_grounded(INITIAL, previous)]
        for row in self.episode["transitions"]:
            experiences.append(encode_grounded(row["next"], previous, row["action"]))
            previous = row["next"]["motor"]
        targets = tuple(torch.stack(values) for values in zip(*(extract_targets(x) for x in self.episode["transitions"])))
        ep = SpatialEpisode("paired", experiences, records["actions"], records["local"], records["query"], targets)
        self.batch = spatial_collate([(ep, 0, 0, len(ep.actions))])
        self.retina = Retina(torch.randint(0, 256, (1, 5, 4, 64, 64), dtype=torch.uint8),
                             torch.tensor([[-.25, -.25], [.25, -.25], [-.25, .25], [.25, .25]]).repeat(1, 5, 1, 1),
                             torch.ones(1, 5, dtype=torch.bool))
        self.weights = class_balance([targets])[0]

    def test_future_frame_cannot_change_earlier_states_predictions_or_candidate_features(self):
        changed = self.retina.pixels.clone()
        changed[:, 2] = 0
        altered = replace(self.retina, pixels=changed)
        h1, query1, tactile1, visual1 = self.model.context(self.batch, self.retina)
        h2, query2, tactile2, visual2 = self.model.context(self.batch, altered)
        torch.testing.assert_close(h1[:, :2], h2[:, :2], atol=0, rtol=0)
        torch.testing.assert_close(query1[:, :2], query2[:, :2], atol=0, rtol=0)
        torch.testing.assert_close(tactile1, tactile2, atol=0, rtol=0)
        self.assertFalse(torch.equal(visual1[:, 2], visual2[:, 2]))
        for original, counterfactual in zip(self.model(self.batch, self.retina)[::2], self.model(self.batch, altered)[::2]):
            torch.testing.assert_close(original[:, :2], counterfactual[:, :2], atol=0, rtol=0)

    def test_both_objectives_backpropagate_and_missing_visual_is_masked(self):
        values, _, _, _, _ = losses(self.model, self.batch, self.retina, SIGReg(), self.weights, None, None)
        for key in ("predictionGroundingLoss", "visualPredictionLoss"):
            gradients = torch.autograd.grad(values[key], self.model.vision.convolve[0].weight, retain_graph=True)
            self.assertGreater(float(gradients[0].abs().sum()), 0)
        missing = replace(self.retina, available=torch.zeros_like(self.retina.available))
        values, _, _, _, visual_mask = losses(self.model, self.batch, missing, SIGReg(), self.weights, None, None)
        self.assertFalse(visual_mask.any())
        self.assertEqual(values["visualPredictionLoss"], 0)
        self.assertEqual(values["visualSIGRegLoss"], 0)
        self.assertGreater(float(values["predictionGroundingLoss"].detach()), 0)

    @torch.no_grad()
    def test_live_bayesian_context_matches_batch_and_counts_only_complete_decisions(self):
        def wire(frame):
            row = np.zeros(1, dtype=RECORD)
            row["available"] = frame.available.item()
            row["offsets"] = frame.offsets.numpy()
            row["pixels"] = frame.pixels.numpy()
            return base64.b64encode(row.tobytes()).decode()

        state, inputs, tactile, _ = self.model.context(self.batch, self.retina)
        features = Features.fit(state[0], inputs[0], 8, 17)
        posterior = Posterior.fit(features(state[0], inputs[0]), tactile[0, 1:])
        agent = Agent({}, 17, candidates=1, mechanism=HABITUATED, spatial_model=self.model,
                      initialized={"features": features.state, "posterior": posterior.state_dict()})
        agent.reset(INITIAL, visual=wire(self.retina[0, 0]))
        for i, row in enumerate(self.episode["transitions"]):
            agent.candidate = lambda: row["action"]
            _, _log = agent.decide()
            torch.testing.assert_close(agent.state[0], state[:, i])
            torch.testing.assert_close(agent.pending.feature, features(state[0, i], inputs[0, i]), atol=1e-5, rtol=1e-5)
            if i == 3:
                agent.observe(row["action"], row["next"], complete=False)
            else:
                agent.observe(row["action"], row["next"], visual=wire(self.retina[0, i + 1]))
        self.assertEqual(agent.bayes.count, posterior.count + 3)

    def test_visual_paths_are_ordered_and_ignore_relocations(self):
        motor = encode_grounded(observation(reading(.1)), INITIAL["motor"]).tactile.motor.expand(3, -1)
        field = torch.arange(16.).expand(3, 8, 16, 16)
        actions = torch.stack([action_tensor(action) for action in (
            move(.9), move(.9, kind="beginTrace"), {"action": "release"})])
        query = self.model.query_vision(field, torch.ones(3, dtype=torch.bool), motor, actions).reshape(3, 10, 9)
        self.assertTrue(torch.all(query[0, 2:, -1] == 1))
        self.assertTrue(torch.all(query[0, 3:, 0] > query[0, 2:-1, 0]))
        self.assertTrue(torch.all(query[1, 2:] == 0))
        self.assertTrue(torch.all(query[2, 1:] == 0))

    def test_wire_rejects_duplicate_quadrants(self):
        frame = np.zeros(1, dtype=RECORD)
        with self.assertRaisesRegex(ValueError, "offsets"):
            decode_frame(base64.b64encode(frame.tobytes()).decode())


if __name__ == "__main__":
    unittest.main()
