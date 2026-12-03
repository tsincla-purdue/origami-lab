import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from .agent import Agent
from .bayes import HABITUATED, Features, Posterior
from .dataset import collate
from .development_metrics import episode_metrics
from .diagnostic_development import LABELS, measure
from .evaluate_development import contrasts, factorial
from .motor import MotorPolicy
from .observation import ACTION_DIM, action_tensor, encode
from .test_worldmodel import START, sensation, trained_fixture


def fixture():
    trained = trained_fixture()
    rng = torch.Generator().manual_seed(63)
    states = torch.randn(20, 12, generator=rng)
    actions = torch.randn(20, ACTION_DIM, generator=rng)
    targets = torch.randn(20, 8, generator=rng)
    features = Features.fit(states, actions, dimension=12)
    posterior = Posterior.fit(features(states, actions), targets)
    return trained, {"features": features.state, "posterior": posterior.state_dict()}


class ObserverMotor:
    """Behavior controlled by the current observation, independent of any JEPA."""

    def advance(self, observation, previous, state=None):
        return observation.motor

    def sample(self, state, motor, count, rng):
        assert torch.equal(state, motor)
        kind = "move" if int(motor[2:].argmax()) == 1 else "beginTrace"
        direction = .07 if kind == "move" else .24
        destination = float(motor[0]) * 1.5 + .5 + direction
        return [{"action": kind, "at": {"x": destination, "y": .5}} for _ in range(count)]


class DevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_motor_context_is_causal_and_spatial_distribution_is_finite(self):
        policy = MotorPolicy()
        observations = [encode(START), encode(sensation(.22)), encode(sensation(.37)), encode(sensation(.42))]
        actions = torch.stack([action_tensor({"action": kind, "at": {"x": x, "y": .5}})
                               for kind, x in (("beginTrace", .22), ("move", .37), ("move", .42))])

        def batch(senses):
            return collate([(senses, actions, torch.zeros(ACTION_DIM), 0)])

        before = policy.context(batch(observations))
        observations[2] = encode(sensation(.92, "dragging"))
        after = policy.context(batch(observations))
        torch.testing.assert_close(before[:, :2], after[:, :2])
        self.assertFalse(torch.equal(before[:, 2], after[:, 2]))
        ce, nll, _ = policy.losses(before.flatten(0, 1), batch(observations).motor[0, :-1], actions)
        self.assertTrue(torch.isfinite(ce).all() and torch.isfinite(nll).all())
        self.assertLess(sum(p.numel() for p in policy.parameters()), 200_000)

    def new_agent(self, repertoire, resume=None):
        trained, initialized = fixture()
        return Agent(trained, 17, control="random", candidates=2, initialized=initialized,
                     mechanism=HABITUATED, repertoire=repertoire, repertoire_fingerprint="shared", resume=resume)

    def test_primitive_generator_order_matches_the_existing_generator(self):
        agent = self.new_agent(None)
        agent.reset(START)
        rng = agent.rng.getstate()
        expected = [agent.candidate() for _ in range(agent.candidates)]
        agent.rng.setstate(rng)
        _, log = agent.decide()
        self.assertEqual(expected, [row["action"] for row in log["candidates"]])
        self.assertNotIn("proposalGenerator", log["candidates"][0])

    def test_actual_feedback_guides_one_to_four_primitive_bout_and_updates_once(self):
        agent = self.new_agent(ObserverMotor())
        unchanged = self.new_agent(ObserverMotor())
        agent.reset(START)
        with patch.object(agent.rng, "randrange", return_value=1):
            initiating, log = agent.decide()
            self.assertTrue(log["learnedBoutInitiator"])
            self.assertEqual(log["learnedProposalsOffered"], 1)
            self.assertEqual(initiating["action"], "beginTrace")
            agent.observe(initiating, sensation(.70))
            for observed in (.18, .56, .80):
                pre = agent.motor["x"]
                move, selection = agent.decide()
                self.assertEqual(selection["proposalSource"], "learned-continuation")
                self.assertAlmostEqual(move["at"]["x"], pre + .07, places=6)
                agent.observe(move, sensation(observed))
            next_free, selection = agent.decide()
            self.assertTrue(selection["freeDecision"])
            self.assertEqual(agent.bayes.count, unchanged.bayes.count + 4)
            agent.observe(next_free, sensation(.51), complete=False)
            self.assertEqual(agent.bayes.count, unchanged.bayes.count + 4)
            self.assertEqual(agent.bout_left, 0)

    def test_ending_a_gesture_returns_control_early(self):
        agent = self.new_agent(ObserverMotor())
        agent.reset(START)
        with patch.object(agent.rng, "randrange", return_value=1):
            action, _ = agent.decide()
            agent.observe(action, sensation(.25))
            follow, log = agent.decide()
            self.assertTrue(log["learnedContinuation"])
            agent.observe(follow, sensation(.24, "idle"))
            _, log = agent.decide()
            self.assertTrue(log["freeDecision"])

    def test_motor_rng_and_repertoire_checkpoint_are_restored_at_episode_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lifetime.pt"
            torch.manual_seed(8)
            shared = MotorPolicy().eval().requires_grad_(False)
            original = self.new_agent(shared, path)
            original.reset(START)
            for _ in range(3):
                action, _ = original.decide()
                original.observe(action, sensation(.21))
            original.save()
            resumed = self.new_agent(shared, path)
            resumed.restore()
            self.assertTrue(torch.equal(original.bayes.M, resumed.bayes.M))
            self.assertTrue(torch.equal(original.motor_rng.get_state(), resumed.motor_rng.get_state()))
            original.reset(START)
            resumed.reset(START)
            for x in (.2, .24, .28):
                action, log = original.decide()
                self.assertEqual((action, log), resumed.decide())
                original.observe(action, sensation(x))
                resumed.observe(action, sensation(x))
            self.assertTrue(torch.equal(original.bayes.B, resumed.bayes.B))

    def test_per_bout_snap_and_failures_use_projected_occurrences(self):
        grab = sensation(.40, "dragging")
        grab["readings"][0]["sense"]["events"] = [{"kind": "grip-acquired"}]
        moves = []
        for x in (.28, .25, .22):
            feel = sensation(x, "dragging")
            feel["readings"][0]["sense"]["events"] = [{"kind": "snap-acquired", "constraint": "point"}]
            moves.append({"action": {"action": "move"}, "next": feel})
        metrics = episode_metrics([{"action": {"action": "beginDrag"}, "next": grab}, *moves])
        self.assertEqual(metrics["sustainedGrips"], 1)
        self.assertEqual(metrics["snapAcquisitions"], 3)
        self.assertEqual(metrics["snapBouts"], 1)

    def test_factorial_effects_use_matched_lifetimes(self):
        cells = {"P0M0": 2., "P1M0": 5., "P0M1": 6., "P1M1": 12.}
        self.assertEqual(contrasts(cells), {
            "perceptionAtM0": 3., "perceptionAtM1": 6., "motorAtP0": 4., "motorAtP1": 7.,
            "meanPerceptionEffect": 4.5, "meanMotorEffect": 5.5, "interaction": 3.,
        })
        lives = [{"seed": seed, "selection": "random", "perception": name[:2], "motor": name[2:],
                  "total": {"rate": value}, "episodes": [1, 2]}
                 for seed in (17, 18) for name, value in cells.items()]
        lives.pop()
        report = factorial(lives, "random", 2)
        self.assertEqual(report["matchedBlocks"], [17])
        self.assertEqual(report["outcomes"]["rate"]["cellMeans"], cells)
        self.assertIsNone(contrasts({**cells, "P0M0": None})["interaction"])

    def test_sparse_metrics_expose_zero_predictor_failure(self):
        replay = torch.zeros(100, len(LABELS))
        replay[0, LABELS.index("snapAcquired")] = 1.
        report = measure(torch.zeros_like(replay), replay)["targets"]["snapAcquired"]
        self.assertTrue(math.isclose(report["prevalence"], .01))
        self.assertEqual(report["recall"], 0.)
        self.assertEqual(report["positiveMse"], 1.)


if __name__ == "__main__":
    unittest.main()
