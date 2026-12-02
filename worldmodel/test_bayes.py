import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from .agent import Agent, serve
from .bayes import HABITUATED, INFORMATION_GAIN, Features, Posterior, context_signature
from .bayes_init import initialize
from .observation import ACTION_DIM, SENSORY_VERSION, VERSION
from .test_worldmodel import START, sensation, trained_fixture


class BayesianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.Generator().manual_seed(23)
        self.features = torch.randn(270, 8, generator=rng, dtype=torch.float64)
        self.targets = torch.randn(270, 3, generator=rng, dtype=torch.float64)

    def test_rank_one_matches_batch_posterior_and_stays_positive_definite(self):
        posterior = Posterior.fit(self.features[:10], self.targets[:10], regularization=.3)
        reference = posterior.G.clone()
        for row, target in zip(self.features[10:], self.targets[10:]):
            posterior.update(row, target)
        direct = Posterior.fit(self.features, self.targets, regularization=.3)
        for key in ("A", "B", "M"):
            torch.testing.assert_close(getattr(posterior, key), getattr(direct, key), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(posterior.predict(self.features), direct.predict(self.features))
        self.assertEqual(posterior.M.dtype, torch.float64)
        self.assertTrue(torch.equal(posterior.M.T, posterior.M))
        self.assertGreater(torch.linalg.eigvalsh(posterior.M).min().item(), 0.)
        self.assertLess(posterior.diagnostics()["inverseResidualMax"], 1e-10)
        self.assertTrue(torch.equal(reference, posterior.G))
        self.assertEqual(posterior.count, len(self.features))

    def test_fixed_feature_gain_has_closed_form_decay(self):
        posterior = Posterior.fit(self.features[:10], self.targets[:10])
        feature, target = self.features[10], self.targets[10]
        q0 = posterior.leverage(feature).item()
        qs = []
        for n in range(20):
            q, gain, _ = posterior.scores(feature)
            qs.append(gain.item())
            self.assertAlmostEqual(q.item(), q0 / (1 + n * q0), places=12)
            posterior.update(feature, target)
        self.assertTrue(all(a > b for a, b in zip(qs, qs[1:])))

    def test_progress_is_direct_integrated_variance_reduction(self):
        posterior = Posterior.fit(self.features[:10], self.targets[:10])
        features = self.features[10:30]
        _, _, proxy = posterior.scores(features)
        old_variance = torch.trace(posterior.G @ posterior.M)
        for candidate, expected in zip(features, proxy):
            next_inverse = torch.linalg.inv(posterior.A + torch.outer(candidate, candidate))
            self.assertAlmostEqual((old_variance - torch.trace(posterior.G @ next_inverse)).item(),
                                   expected.item(), places=12)

    def test_synthetic_sensorimotor_repetition_attracts_gain_as_state_drifts(self):
        def feature(values):
            return torch.tensor(values, dtype=torch.float64) / 2

        target = torch.tensor([.25], dtype=torch.float64)
        observation = sensation()
        before = observation["readings"][0]["sense"]
        repeated, alternative = {"action": "unfold"}, {"action": "flip"}
        exploratory = feature([1, 0, 0, .55])
        drift = [feature([1, .6, 0, 0]), feature([1, 0, .85, 0]), feature([1, 0, .95, 0])]

        def experiment(habituate):
            posterior = Posterior.fit(feature([1, 0, 0, 0]).repeat(30, 1), target.repeat(30, 1))
            counts, choices, raw = {}, [], []
            for changed_state in drift:
                _, gain, _ = posterior.scores(torch.stack([changed_state, exploratory]))
                raw.append(gain[0].item())
                signatures = [context_signature(observation["motor"], observation["handMode"], before, action)
                              for action in (repeated, alternative)]
                scores = [value / (1 + counts.get(key, 0)) if habituate else value
                          for value, key in zip(gain.tolist(), signatures)]
                choice = int(scores[1] > scores[0])
                key = signatures[choice]
                counts[key] = counts.get(key, 0) + 1
                choices.append(choice)
                posterior.update([changed_state, exploratory][choice], target)
            return choices, raw

        curiosity, raw = experiment(False)
        habituated, _ = experiment(True)
        self.assertEqual(curiosity, [0, 0, 0])
        self.assertGreater(raw[1], raw[0])
        self.assertEqual(habituated[:2], [0, 1])
        self.assertNotEqual(context_signature(observation["motor"], "tracing", None, repeated),
                            context_signature(observation["motor"], "tracing", before, repeated))

    def test_initialization_uses_training_evidence_and_validation_noise_only(self):
        def rows(n, offset):
            states = self.features[offset:offset + n, :2]
            motors = self.features[offset:offset + n, 2:]
            return [(states, motors, self.targets[offset:offset + n])]

        split = {"train": rows(12, 0), "validation": rows(6, 25), "test": object()}
        provenance = {"sha256": "training-corpus", "splits": {"train": ["episode-train"]}}
        trained = {"provenance": provenance}
        with (patch("worldmodel.bayes_init.checkpoint.load", return_value=trained),
              patch("worldmodel.bayes_init.checkpoint.restore_model"),
              patch("worldmodel.bayes_init.load", return_value=(provenance, split)),
              patch("worldmodel.bayes_init.representations", side_effect=lambda _, rows: rows) as extract,
              patch("worldmodel.bayes_init.fingerprint", return_value="frozen-jeppa")):
            initialized = initialize("model.pt", "corpus.json", dimension=7)
        self.assertEqual([call.args[1] is split["train"] for call in extract.call_args_list], [True, False])
        self.assertIs(extract.call_args_list[1].args[1], split["validation"])
        state, actions, targets = split["train"][0]
        features = Features(initialized["features"])
        torch.testing.assert_close(features.state["mean"], torch.cat((state, actions), dim=1).mean(0))
        phi = features(state, actions)
        posterior = Posterior(initialized["posterior"])
        self.assertEqual(posterior.count, 12)
        torch.testing.assert_close(posterior.G, phi.T @ phi / 12)
        torch.testing.assert_close(posterior.B, phi.T @ targets)
        state, actions, targets = split["validation"][0]
        self.assertAlmostEqual(posterior.noise, (posterior.predict(features(state, actions)) - targets).square().mean().item())

    def new_agents(self):
        trained = trained_fixture()
        generator = torch.Generator().manual_seed(42)
        states = torch.randn(20, 12, generator=generator)
        actions = torch.randn(20, ACTION_DIM, generator=generator)
        targets = torch.randn(20, 8, generator=generator)
        mapper = Features.fit(states, actions, dimension=16)
        posterior = Posterior.fit(mapper(states, actions), targets)
        initialized = {"features": mapper.state, "posterior": posterior.state_dict()}

        def new(seed=17, resume=None, mechanism=HABITUATED):
            agent = Agent(trained, seed, candidates=6, resume=resume, initialized=initialized, mechanism=mechanism)
            agent.base_fingerprint, agent.initial_fingerprint = "base", "initial"
            return agent

        return new

    def test_evidence_counts_only_on_finished_choices_and_does_not_duplicate(self):
        new = self.new_agents()
        agent, independent = new(), new(mechanism=INFORMATION_GAIN)
        agent.reset(START)
        choice, first = agent.decide()
        self.assertEqual(list(agent.familiarity), [])
        self.assertEqual(first["selectedCandidate"]["familiarityCount"], 0)
        recorded = agent.observe(choice, sensation())
        self.assertEqual(sum(agent.familiarity.values()), 1)
        self.assertEqual(recorded["cumulativeExperienceCount"], 1)
        self.assertGreater(recorded["informationGainBeforeUpdate"], recorded["informationGainAfterUpdate"])
        with self.assertRaisesRegex(ValueError, "outstanding"):
            agent.observe(choice, sensation())
        self.assertEqual(agent.bayes.count, independent.bayes.count + 1)
        self.assertFalse(torch.equal(agent.bayes.A, independent.bayes.A))
        next_action, _ = agent.decide()
        agent.observe(next_action, sensation(), complete=False)
        self.assertEqual(sum(agent.familiarity.values()), 1)
        self.assertEqual(agent.bayes.count, independent.bayes.count + 1)
        agent.reset(START)
        self.assertEqual(sum(agent.familiarity.values()), 0)
        self.assertEqual(agent.bayes.count, independent.bayes.count + 1)

    def test_resume_preserves_posterior_and_rng_and_compact_preserves_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pt"
            new = self.new_agents()
            agent = new(resume=path)
            agent.reset(START)
            for _ in range(8):
                action, _ = agent.decide()
                agent.observe(action, sensation())
            agent.save()
            restored = new(seed=42, resume=path)
            restored.restore()
            for key in ("A", "B", "M", "G"):
                self.assertTrue(torch.equal(getattr(agent.bayes, key), getattr(restored.bayes, key)))
            agent.reset(START)
            restored.reset(START, log_mode="compact")
            for _ in range(6):
                action, log = agent.decide()
                other, compact = restored.decide()
                self.assertEqual(action, other)
                self.assertEqual(log["selectedCandidate"], compact["selectedCandidate"])
                self.assertTrue("candidates" in log and "candidates" not in compact)
                agent.observe(action, sensation())
                restored.observe(other, sensation())
            self.assertEqual(agent.bayes.count, restored.bayes.count)
            self.assertTrue(torch.equal(agent.bayes.M, restored.bayes.M))

    def test_protocol_rejects_new_privileged_fields_and_reused_request_ids(self):
        agent = self.new_agents()()
        base = {"kind": "reset", "id": 0, "version": VERSION, "sensoryVersion": SENSORY_VERSION}
        raw = json.dumps({**base, "observation": START, "layerMultiplicity": 2}) + "\n"
        with patch("sys.stdin", io.StringIO(raw)), self.assertRaisesRegex(ValueError, "Invalid fields"):
            serve(agent)
        messages = [{**base, "observation": START}, {"kind": "choose", "id": 0, "version": VERSION}]
        with (patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, messages)))),
              patch("sys.stdout", io.StringIO()),
              self.assertRaisesRegex(ValueError, "new request id")):
            serve(agent)


if __name__ == "__main__":
    unittest.main()
