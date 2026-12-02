import json
from pathlib import Path
import tempfile
import unittest

import torch

from .agent import Agent
from .dataset import Windows, collate, load
from .model import Config, Predictor, WorldModel
from .observation import ACTION_DIM, action_tensor, encode
from .sigreg import SIGReg


START = {"readings": [], "motor": {"x": 0, "y": 0}, "handMode": "idle"}


def sensation(x=.25, mode="tracing"):
    motor = {"x": x, "y": .5}
    return {"motor": motor, "handMode": mode, "readings": [{"handMode": mode, "sense": {
        "motor": motor.copy(), "contact": "edge", "proximity": .75, "snapped": False,
        "outcome": None, "events": [{"kind": "contact", "contact": "edge"}, {"kind": "snap-lost"}],
        "omittedEvents": 0,
    }}]}


def trained_fixture():
    torch.manual_seed(17)
    config = {"sample": 8, "tactile": 8, "latent": 8, "state": 12, "action": 6, "predictor": 12}
    model = WorldModel(Config(**config))
    heads = torch.nn.ModuleList(Predictor(model.config) for _ in range(3))
    return {
        "modelConfig": config, "run": {"heads": 3, "lr": .001}, "model": model.state_dict(),
        "ensemble": heads.state_dict(),
        "historical": (torch.randn(8, 12), torch.randn(8, ACTION_DIM), torch.randn(8, 8)),
    }


class WorldModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_projection_rejects_privileged_fields_and_excludes_proprioception_from_target(self):
        observed = sensation()
        self.assertTrue(torch.equal(encode(observed).tokens, encode(sensation(.65, "dragging")).tokens))
        self.assertFalse(torch.equal(encode(observed).motor, encode(sensation(.65, "dragging")).motor))
        reversed_events = sensation()
        reversed_events["readings"][0]["sense"]["events"].reverse()
        self.assertFalse(torch.equal(encode(observed).tokens, encode(reversed_events).tokens))
        observed["readings"][0]["sense"]["events"][0]["facetId"] = 42
        with self.assertRaises(ValueError):
            encode(observed)
        with self.assertRaises(ValueError):
            encode({**START, "layerMultiplicity": 2})
        with self.assertRaises(ValueError):
            action_tensor({"action": "flip", "engine": "host-only"})

    def test_episode_alignment_burn_in_and_padding(self):
        actions = [
            {"action": "beginTrace", "at": {"x": .25, "y": .5}}, {"action": "flip"},
            {"action": "move", "at": {"x": .65, "y": .5}}, {"action": "release"},
        ]
        ids = ["a", "b", "c"]
        episodes = [{"id": id_, "seed": 17, "initial": START, "transitions": [
            {"decision": i, "action": action, "next": sensation(x=i / 10)} for i, action in enumerate(actions)
        ]} for id_ in ids]
        data = {
            "schemaVersion": 1, "sensoryVersion": 3, "engineRevision": "test", "sourceRevision": None,
            "seed": 17, "policy": "test", "settings": {"maxDecisions": 4, "maxCommands": 10},
            "splits": {split: [id_] for split, id_ in zip(("train", "validation", "test"), ids)},
            "episodes": episodes,
        }
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "dataset.json"
            file.write_text(json.dumps(data))
            _, splits = load(file)
            self.assertEqual([row.id for row in splits["train"]], ["a"])
            dataset = Windows(splits["train"], length=3, burn=2)
            batch = collate([dataset[0], dataset[1]])
            self.assertEqual(batch.score.tolist(), [[True, True, True], [False, False, True]])
            self.assertFalse(batch.present[0, 0])
            self.assertTrue(torch.equal(batch.previous[1, 0], action_tensor(actions[0])))
            self.assertTrue(torch.equal(batch.actions[1, 2], action_tensor(actions[3])))
            self.assertTrue(torch.equal(batch.tokens[-1], encode(sensation(.3)).tokens))
            padded = collate([dataset[0], (splits["test"][0].observations[:2],
                                          splits["test"][0].actions[:1], torch.zeros(ACTION_DIM), 0)])
            self.assertEqual(padded.valid[1].tolist(), [True, False, False])
            self.assertEqual(padded.present[1].tolist(), [False, True, False, False])
            data["episodes"][2]["transitions"][0]["decision"] = 1
            file.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "contiguous"):
                load(file)

    def test_recurrent_reset_and_checkpoint_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "play.pt"
            trained = trained_fixture()

            def new(seed):
                return Agent(trained, seed, continual=True, resume=path, capacity=8, interval=1, updates=1,
                             candidates=5)

            agent = new(17)
            agent.reset(START)
            initial = agent.state.clone()
            representation = [p.clone() for p in agent.model.parameters()]
            for _ in range(6):
                action, _ = agent.decide()
                agent.observe(action, sensation())
            self.assertFalse(torch.equal(initial, agent.state))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(representation, agent.model.parameters())))
            agent.save()
            restored = new(99)
            restored.restore()
            self.assertEqual(restored.executed, 6)
            self.assertEqual(restored.steps, 6)
            self.assertEqual(restored.replay.count, 4)
            self.assertEqual(restored.replay.head, 2)
            self.assertTrue(torch.equal(restored.replay.online[0], agent.replay.online[0]))
            self.assertEqual(restored.rng.getstate(), agent.rng.getstate())
            self.assertTrue(torch.equal(restored.generator.get_state(), agent.generator.get_state()))
            for a in (agent, restored):
                a.reset(START)
                self.assertTrue(torch.equal(initial, a.state))
                self.assertFalse(a.locations)
            choice1, report1 = agent.decide()
            choice2, report2 = restored.decide()
            self.assertEqual((choice1, report1), (choice2, report2))
            self.assertEqual(agent.observe(choice1, sensation()), restored.observe(choice2, sensation()))
            for a, b in zip(agent.heads.parameters(), restored.heads.parameters()):
                self.assertTrue(torch.equal(a, b))
            action, _ = restored.decide()
            restored.observe(action, sensation(), complete=False)
            self.assertEqual(restored.executed, 7)

    def test_sigreg_matches_upstream_and_masks_missing_values(self):
        batch = torch.randn(5, 3, 8, requires_grad=True)
        reg = SIGReg(projections=12)
        directions = torch.randn(8, 12, generator=torch.Generator().manual_seed(17))
        directions = directions / directions.norm(p=2, dim=0)
        phases = (batch.transpose(0, 1) @ directions).unsqueeze(-1) * reg.t
        error = (phases.cos().mean(-3) - reg.phi).square() + phases.sin().mean(-3).square()
        expected = ((error @ reg.weights) * batch.shape[0]).mean()
        all_present = torch.ones(batch.shape[:2], dtype=torch.bool)
        actual = reg(batch, all_present, torch.Generator().manual_seed(17))
        torch.testing.assert_close(actual, expected)
        mask = all_present.clone()
        mask[-1, -1] = False
        masked = reg(batch, mask, torch.Generator().manual_seed(17))
        masked.backward()
        self.assertTrue(torch.equal(batch.grad[-1, -1], torch.zeros(8)))
        self.assertGreater(batch.grad.abs().sum().item(), 0.)

    def test_jepa_prediction_backpropagates_into_the_target(self):
        model = WorldModel(Config())
        observation = [encode(START), encode(sensation())]
        actions = action_tensor({"action": "beginTrace", "at": {"x": .25, "y": .5}}).unsqueeze(0)
        predictions, latents = model(collate([(observation, actions, torch.zeros(ACTION_DIM), 0)]))
        latents.retain_grad()
        (predictions - latents[:, 1:]).square().mean().backward()
        self.assertGreater(latents.grad[0, 1].abs().sum().item(), 0.)
        self.assertGreater(model.embedding.weight.grad.abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
