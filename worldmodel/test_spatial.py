import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .agent import Agent
from .bayes import HABITUATED, Features, Posterior
from .checkpoint import save
from .evaluate_spatial import Replay, seal_forecasts
from .observation import ACTION_DIM, encode_grounded
from .spatial_dataset import SpatialEpisode, Windows, prepare_episode, spatial_collate
from .spatial_memory import MASK, MEAN, PROXIMITY, READ_DIM, SpatialConfig, SpatialMemory
from .spatial_model import KIND, SpatialWorldModel

ORIGIN = {"x": 0., "y": 0.}
INITIAL = {"motor": ORIGIN, "handMode": "idle", "readings": []}


def reading(x, y=.4, mode="tracing", contact=None, proximity=0., events=(), outcome=None):
    return {"handMode": mode, "sense": {"motor": {"x": x, "y": y}, "contact": contact, "proximity": proximity,
                                       "snapped": False, "outcome": outcome, "events": list(events), "omittedEvents": 0}}


def observation(*readings):
    return {"motor": readings[-1]["sense"]["motor"], "handMode": readings[-1]["handMode"], "readings": list(readings)}


def move(x, y=.4, kind="move"):
    return {"action": kind, "at": {"x": x, "y": y}}


def rows(data):
    return [{"decision": i, "action": action, "next": obs} for i, (action, obs) in enumerate(data)]


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_each_reading_has_spatial_context_but_events_have_no_point_and_target_has_no_coordinates(self):
        first = reading(.11, proximity=.2, events=[{"kind": "contact", "contact": "edge"}])
        later = reading(.12, proximity=.5)
        motor = {"x": .1, "y": .4}
        result = encode_grounded(observation(first, later), motor, move(.12))
        self.assertEqual(result.spatial.shape, (3, 8))
        self.assertAlmostEqual(float(result.spatial[0, 2]), .01)
        self.assertAlmostEqual(float(result.spatial[2, 2]), .01)
        self.assertTrue(torch.equal(result.spatial[1], torch.zeros(8)))
        shifted = encode_grounded(observation(
            reading(.11, y=.41, proximity=.2, events=[{"kind": "contact", "contact": "edge"}]),
            reading(.12, y=.42, proximity=.5)), motor, move(.12, .42))
        torch.testing.assert_close(result.tactile.tokens, shifted.tactile.tokens)
        self.assertNotEqual(float(shifted.spatial[2, 3]), float(result.spatial[2, 3]))
        relocated = encode_grounded(observation(later), motor, move(.12, kind="beginTrace"))
        self.assertAlmostEqual(float(relocated.spatial[0, 2]), .02)
        self.assertEqual(float(relocated.spatial[0, -1]), 0.)

    def test_empty_and_observed_absence_are_distinct_and_idle_does_not_write(self):
        memory = SpatialMemory()
        memory.observe(move(.42), observation(reading(.42, mode="idle")))
        self.assertEqual(memory.trace.size, 0)
        where = np.array([[.42, .4], [.9, .4]])
        memory.observe(move(.42, kind="beginTrace"), observation(reading(.42)))
        reads = memory.trace.read(where, memory.tick)
        self.assertEqual(list(reads[:, MASK]), [1., 0.])
        self.assertEqual(reads[0, MEAN], 1.)
        self.assertTrue(np.all(reads[1] == 0))
        memory.observe(move(.9), observation(reading(.9)))
        self.assertEqual(memory.trace.read(where, memory.tick)[0, MASK], 1.)

    def test_contact_variation_and_freshness_survive_aggregation(self):
        memory = SpatialMemory(SpatialConfig(trace_cells=2))
        memory.observe(move(.2, kind="beginTrace"), observation(reading(.2), reading(.2, contact="edge", proximity=.8)))
        values = memory.trace.read(np.array([[.2, .4]]), memory.tick)[0]
        self.assertAlmostEqual(float(values[MEAN]), .5)
        self.assertAlmostEqual(float(values[MEAN + PROXIMITY]), .4)
        memory.observe(move(.5), observation(reading(.5)))
        self.assertLess(memory.trace.read(np.array([[.2, .4]]), memory.tick)[0, 2], 1.)
        memory.observe(move(.8), observation(reading(.8)))
        self.assertEqual(memory.trace.size, 2)
        self.assertEqual(memory.trace.read(np.array([[.2, .4]]), memory.tick)[0, MASK], 0.)

    def test_grip_fields_and_revision_follow_public_outcomes(self):
        memory = SpatialMemory()
        memory.observe(move(.42, kind="beginTrace"), observation(reading(.42, contact="edge")))
        memory.observe(move(.42, kind="beginDrag"), observation(reading(.42, mode="idle", outcome="rejected")))
        self.assertEqual((memory.epoch, memory.trace.size), (0, 1))
        memory.observe(move(.42, kind="beginDrag"), observation(reading(.42, mode="dragging",
                       events=[{"kind": "grip-acquired"}])))
        memory.observe(move(.56), observation(reading(.56, mode="dragging", proximity=.6,
                       events=[{"kind": "snap-acquired", "constraint": "point"}])))
        queries = memory.query([move(.42), move(.56)])
        self.assertEqual(queries[0, READ_DIM + MEAN], 1.)  # Drag readings do not use tracing contact.
        self.assertEqual(len(memory.segments), 1)
        self.assertEqual(memory.segments[0][:2], ((.42, .4), (.56, .4)))
        memory.observe({"action": "release"}, observation(reading(.56, mode="idle", outcome="rejected")))
        self.assertEqual((memory.manipulation.size, memory.trace.size, memory.epoch), (0, 1, 0))
        memory.observe({"action": "flip"}, observation(reading(.56, mode="idle", outcome="accepted")))
        self.assertEqual((memory.trace.size, memory.epoch), (0, 1))
        memory.observe(move(.5, kind="beginTrace"), observation(reading(.5, contact="edge")))
        memory.observe({"action": "mark"}, observation(reading(.5, contact="mark", outcome="accepted")))
        self.assertEqual((memory.trace.size, memory.epoch), (0, 2))

    def test_curves_keep_order_and_relocations_never_query_the_intervening_path(self):
        memory = SpatialMemory()
        memory.observe(move(.17, kind="beginTrace"), observation(reading(.17, proximity=.95)))
        memory.observe(move(.1), observation(reading(.1), reading(.2), reading(.4), reading(.5), reading(.1)))
        before = json.dumps(memory.snapshot(), sort_keys=True)
        paths = memory.query([move(.5), move(.5, kind="beginTrace"), move(.5, kind="beginDrag")])
        width = (memory.config.query_dim - 2 * READ_DIM - 2) // memory.config.bins
        forward = paths[0, 2 * READ_DIM:-2].reshape(-1, width)
        self.assertGreater(forward[:, MEAN + PROXIMITY].max(), .8)
        self.assertTrue(np.all(paths[1:, 2 * READ_DIM:-2] == 0))
        self.assertEqual(before, json.dumps(memory.snapshot(), sort_keys=True))
        memory.position = {"x": .5, "y": .4}
        back = memory.query([move(.1)])[0, 2 * READ_DIM:-2].reshape(-1, width)
        self.assertNotEqual(int(forward[:, MEAN + PROXIMITY].argmax()), int(back[:, MEAN + PROXIMITY].argmax()))

    def episode(self):
        return {"id": "paired", "initial": INITIAL, "transitions": rows([
            (move(.1, kind="beginTrace"), observation(reading(.1))),
            (move(.25), observation(reading(.25, contact="edge", proximity=.7))),
            (move(.1), observation(reading(.1))),
            (move(.25, kind="beginTrace"), observation(reading(.25, contact="corner", proximity=.8))),
        ])}

    def test_offline_windows_keep_prefix_memory_and_never_see_target_or_suffix(self):
        episode = self.episode()
        config = SpatialConfig()
        first = prepare_episode(episode, config)
        episode["transitions"][3]["next"] = observation(reading(.25))
        changed = prepare_episode(episode, config)
        torch.testing.assert_close(first["query"], changed["query"])
        self.assertFalse(torch.equal(first["tokens"], changed["tokens"]))
        ep = SpatialEpisode("test", [], first["actions"], first["local"], first["query"])
        window = Windows([ep], 1, 0)[3]
        self.assertEqual(window[1], 3)
        self.assertEqual(window[0].query[3, READ_DIM + MASK].item(), 1.)
        self.assertEqual(first["query"][1, READ_DIM + MASK].item(), 0.)

    def test_online_and_offline_encodings_and_state_agree(self):
        e = self.episode()
        model = SpatialWorldModel().eval()
        cached = prepare_episode(e, model.config)
        replay = Replay(model, INITIAL)
        experiences = [encode_grounded(INITIAL, ORIGIN)]
        predictions = []
        with torch.no_grad():
            for i, row in enumerate(e["transitions"]):
                pred, query = replay.forecast([row["action"]])
                torch.testing.assert_close(torch.from_numpy(query[0]), cached["query"][i])
                predictions.append(pred[0])
                experiences.append(encode_grounded(row["next"], replay.memory.position, row["action"]))
                replay.observe(row)
            episode = SpatialEpisode("test", experiences, cached["actions"], cached["local"], cached["query"])
            batched, _ = model(spatial_collate([(episode, 0, 0, len(episode.actions))]))
            torch.testing.assert_close(batched[0], torch.stack(predictions), atol=1e-6, rtol=1e-5)

    def test_live_queries_do_not_mutate_evidence_and_updates_require_completed_feedback(self):
        model = SpatialWorldModel().eval()
        states = torch.randn(6, 128)
        inputs = torch.randn(6, ACTION_DIM + model.config.query_dim)
        encoded = torch.randn(6, 64)
        features = Features.fit(states, inputs, dimension=8)
        posterior = Posterior.fit(features(states, inputs), encoded)
        initialized = {"posterior": posterior.state_dict(), "features": features.state}
        agent = Agent({}, 17, candidates=4, initialized=initialized, mechanism=HABITUATED, spatial_model=model)
        agent.reset(INITIAL)
        snapshot = agent.spatial.snapshot()
        action, _ = agent.decide()
        self.assertEqual(snapshot, agent.spatial.snapshot())
        self.assertTrue(torch.equal(agent.bayes.A, posterior.A))
        agent.observe(action, observation(reading(.1)))
        self.assertEqual(agent.bayes.count, 7)
        with self.assertRaises(ValueError):
            agent.observe(action, observation(reading(.1)))
        next_action, _ = agent.decide()
        agent.observe(next_action, observation(reading(.2)), complete=False)
        self.assertEqual(agent.bayes.count, 7)
        agent.reset(INITIAL)
        self.assertEqual(agent.spatial.snapshot(), snapshot)
        self.assertEqual(agent.bayes.count, 7)

    def test_pre_execution_forecast_accepts_only_a_prefix_and_candidate_actions(self):
        model = SpatialWorldModel()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path, request_path, output_path = (root / name for name in ("model.pt", "request.json", "predicted.json"))
            save({"kind": KIND, "version": 1, "model": model.state_dict(), "spatialConfig": model.config.describe()}, model_path)
            request = {"version": 1, "step": .01, "initial": INITIAL, "requests": {
                "one": {"history": [], "actions": [move(.2), move(.3)]},
            }}
            request_path.write_text(json.dumps(request))
            seal_forecasts(model_path, request_path, output_path)
            result = json.loads(output_path.read_text())
            self.assertEqual(len(result["predictions"]["one"]["genuine"]), 2)
            request["requests"]["one"]["outcomes"] = [observation(reading(.2))]
            request_path.write_text(json.dumps(request))
            with self.assertRaises(ValueError):
                seal_forecasts(model_path, request_path, output_path)


if __name__ == "__main__":
    unittest.main()
