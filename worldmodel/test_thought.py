"""Engine-free, engineered fixtures. Natural play is checked by verify33."""

from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .autobiography_policy import PersonalPolicy
from .observation import action_tensor
from .test_autobiography import cue
from .thought import CONFIG, QUESTIONS, Index, Thought, channels, inputs, slot
from .thought_ledger import Observer, observe, outcome, sustained
from .thought_store import archive, load
from .verify31 import compare


def record(i, end, touch, vision=None, start=None):
    def vector(n, v):
        return torch.full((n,), float(v)) if v is not None else None

    path = [
        dict(
            episode=0,
            physical=end - 2 + j,
            decision=end - 2 + j,
            action=dict(action=action),
            flags={},
            parent=None,
            cue=cue(),
        )
        for j, action in enumerate(["flip", "unfold", "release"])
    ]
    path[0]["cue"]["touch"] = vector(64, start)
    return dict(id=i, sheet=0, path=path, target=dict(touch=vector(64, touch), vision=vector(128, vision)))


def pool():
    return {
        r["id"]: r
        for r in (
            record("P", 10, 0),
            record("Q", 20, 0.15, 0.01),
            record("R", 30, 0.6, 0.01),
            record("S", 40, 0.6, 0.03),
        )
    }


def model(mode="full", saved=None, **config):
    return Thought(mode, 17, dict(decision=100), "test", config=dict(CONFIG, **config), saved=saved)


def tick(t, p, incoming=None):
    row = t.prepare(p, 100, t.s["now"], dict(id=incoming, kind="spontaneous") if incoming else None)
    t.commit(p)
    return row


class EngineFree(unittest.TestCase):
    def test_trace_refresh_branch_and_eviction(self):
        p = pool()
        t = model(explore=0)
        original = deepcopy(p)
        a = tick(t, p, "P")
        self.assertEqual(a["before"], {})
        self.assertAlmostEqual(a["choice"]["score"], math.exp(-0.5))
        self.assertEqual(a["choice"]["question"], "touch-view")
        b = tick(t, p)
        self.assertEqual(b["choice"]["role"], "A")
        self.assertEqual(b["choice"]["question"], "view-touch")
        self.assertEqual(b["choice"]["score"], 1.0)
        self.assertEqual(b["after"]["F"]["parent"], "P")
        self.assertEqual(b["after"]["A"]["parent"], "Q")
        self.assertEqual(b["after"]["A"]["depth"], 2)
        c = tick(t, p)
        self.assertEqual(c["choice"]["id"], "S")
        self.assertEqual(c["root"], 100)
        compare(p, original)
        d = tick(t, p)
        self.assertTrue(d["branch"] and d["cycle"])
        self.assertEqual(d["choice"]["id"], "Q")
        del p["R"]
        e = tick(t, p)
        self.assertEqual(e["dropped"], dict(F="evicted", A="orphan"))
        self.assertIsNone(e["root"])

    def test_read_only_geometry_and_no_answer_leak(self):
        p = pool()
        for item in p.values():
            item["path"][0]["cue"]["touch"] = torch.zeros(64)
        noisy = deepcopy(p)
        for r in noisy.values():
            r.update(
                acceptance=False,
                depth=9,
                layers=["unrelated"],
                viewer="test",
                score=1e9,
                anchor=torch.ones(128),
            )
        a, b = model(), model()
        for i in range(25):
            incoming = "P" if not i else None
            compare(tick(a, p, incoming), tick(b, noisy, incoming))
        for q in QUESTIONS:
            changed = deepcopy(p)
            key = channels(q)[1]
            changed["Q"]["target"][key], changed["S"]["target"][key] = (
                changed["S"]["target"][key],
                changed["Q"]["target"][key],
            )

            def proposals(catalogue):
                t = model()
                t.refresh(catalogue, 100)
                return [
                    x for x in t.proposals({"F": slot(p["P"], 100, "seed")}, set()) if x[0]["question"] == q
                ]

            if q == "view-touch":
                p["P"]["target"]["vision"] = changed["P"]["target"]["vision"] = torch.full((128,), 0.01)
            self.assertTrue(proposals(p))
            compare(proposals(p), proposals(changed))

    def test_movement_suffix_blind_and_breaks(self):
        m = record("Q", 10, 0.5, None, 0.25)
        key, x = inputs(m, QUESTIONS[2], CONFIG)
        self.assertEqual(len(x), 91)
        torch.testing.assert_close(x, torch.cat([key] + [action_tensor(p["action"]) for p in m["path"]]))
        self.assertIsNone(inputs(m, QUESTIONS[0], CONFIG))
        m["path"][1]["cue"]["touch"] = torch.ones(64)
        torch.testing.assert_close(inputs(m, QUESTIONS[2], CONFIG)[1], x)
        m["path"][0]["decision"] -= 1
        self.assertIsNone(inputs(m, QUESTIONS[2], CONFIG))
        m["path"][0]["decision"] += 1
        m["path"][0]["cue"]["touch"] = None
        self.assertIsNone(inputs(m, QUESTIONS[2], CONFIG))

    def test_stable_ties_masks_overlap_aliases_and_exclusions(self):
        p = pool()
        for i, end in enumerate([20, 19, 11, 23, 24, 25]):
            p[str(i)] = record(str(i), end, 0.15, 0.01)
        idx = Index(p, 100, set(), CONFIG)
        rows = list(idx.neighbors(p["P"], QUESTIONS[0], set()))
        self.assertEqual([m["path"][-1]["decision"] for m, d, x in rows], [19, 20, 23])
        p["3"]["target"]["touch"] -= 1e-6
        self.assertEqual(
            next(Index(p, 100, set(), CONFIG).neighbors(p["P"], QUESTIONS[0], set()))[0]["id"], "3"
        )
        self.assertFalse(Index(p, 100, {0}, CONFIG).items)
        self.assertFalse(Index(p, 0, set(), CONFIG).items)
        t = model()
        self.assertIsNone(tick(t, {}, None)["choice"])
        self.assertIsNone(tick(t, {"X": record("X", 2, None)}, "X")["choice"])
        self.assertIsNone(tick(Thought("full", 17, dict(decision=100), "test", [0]), p, "Q")["root"])

    def test_unit_gain_ridge_and_restarts(self):
        p = pool()
        p["T"] = record("T", 50, 0.15, 0.01)
        global_state = torch.get_rng_state()
        t = model(explore=0)
        a = tick(t, p, "P")
        self.assertAlmostEqual(a["choice"]["gain"], 0.5 * math.log(2))
        t.boundary()
        clone = model(saved=t.state(), explore=0)
        b = tick(t, p, "P")
        compare(b, tick(clone, p, "P"))
        self.assertAlmostEqual(b["choice"]["gain"], 0.5 * math.log(1.5))
        self.assertEqual(b["proposals"][0]["score"], 0)
        q = t.models[QUESTIONS[0]]
        features = q.encode(torch.stack([p[i]["target"]["touch"] for i in ("Q", "T")]))
        y = torch.stack([p[i]["target"]["vision"] for i in ("Q", "T")]).double()
        solution = torch.linalg.solve(torch.eye(64) + features.T @ features, features.T @ y)
        torch.testing.assert_close(q.posterior.predict(features), features @ solution)
        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))
        self.assertEqual(q.posterior.count, 2)
        self.assertEqual(t.models[QUESTIONS[1]].posterior.count, 0)
        with self.assertRaises(ValueError):
            model("shadow", saved=t.state(), explore=0)
        bad = t.state()
        bad["binding"]["parent"]["digest"] = "wrong"
        with self.assertRaises(ValueError):
            model(saved=bad, explore=0)
        bad = t.state()
        bad["models"][QUESTIONS[0]]["posterior"]["B"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            model(saved=bad, explore=0)

    def test_revisits_refresh_and_direct_reminder_does_not(self):
        p = {i: r for i, r in pool().items() if i in ("P", "Q")}
        t = model(explore=1)
        tick(t, p, "P")
        for _ in range(5):
            t.boundary()
            r = tick(t, p, "P")
            self.assertFalse(r["learned"])
            self.assertEqual(r["choice"]["score"], 0)
        self.assertEqual(t.models[QUESTIONS[0]].posterior.count, 1)
        # A is eligible again after age eight. Force exploration and verify a refresh.
        for _ in range(9):
            replay = tick(t, p)
        self.assertEqual(replay["after"]["F"]["age"], 0)
        self.assertTrue(replay["cycle"])
        t = model(explore=0)
        tick(t, p, "P")
        for i in range(1, 18):
            r = tick(t, p, "P" if i == 8 else None)
            if i == 8:
                self.assertTrue(r["reminder"])
            self.assertEqual("A" in r["before"], i <= 8)
            self.assertEqual("F" in r["before"], i <= 16)
        self.assertFalse(t.s["F"])
        # An incoming winner displaces a seed. No implicit promotion.
        t = model(explore=0)
        p["X"] = record("X", 80, 1.5)
        tick(t, p, "X")
        self.assertTrue(tick(t, p, "P")["seed"])
        self.assertEqual(t.s["root"], 101)

    def test_alias_cannot_reopen_one_direction_and_comparison_keeps_learning(self):
        p = pool()
        p["P"]["target"]["vision"] = torch.full((128,), 0.01)
        p["alias"] = record("alias", 20, 0.15, 0.01)
        p["near"] = record("near", 80, 0.15, 0.01)
        for mode in ("full", "comparison"):
            m = model(mode, explore=0)
            # Consume only T -> V at endpoint 20, then change its retained ID.
            records = {"P": p["P"], "Q": p["Q"]}
            records["P"]["target"]["vision"] = None
            tick(m, records, "P")
            m.boundary()
            records = {"P": p["P"], "alias": p["alias"], "near": p["near"]}
            records["P"]["target"]["vision"] = torch.full((128,), 0.01)
            m.prune(records)
            resumed = model(mode, saved=m.state(), explore=0)
            row = tick(resumed, records, "P")
            scores = {(r["end"], r["question"]): r for r in row["proposals"]}
            self.assertEqual(scores[(20, "touch-view")]["score"], 0)
            self.assertGreater(scores[(20, "view-touch")]["score"], 0)
            ratio = 1.0 if mode == "comparison" else math.log(1.5) / math.log(2)
            self.assertAlmostEqual(scores[(80, "touch-view")]["score"], math.exp(-0.5) * ratio)
            self.assertEqual(sum(q.posterior.count for q in resumed.models.values()), 2)

    def test_proposal_bound_and_private_random_state(self):
        p = {str(i): record(str(i), 5 * i, 0, 0.01, 0) for i in range(1, 18)}
        t = model()
        tick(t, p, "1")
        incoming = next(i for i in p if i not in (t.s["F"]["id"], t.s["A"]["id"]))
        r = tick(t, p, incoming)
        self.assertEqual(len(r["proposals"]), 27)
        self.assertEqual(sum(q.posterior.count for q in t.models.values()), 2)
        self.assertEqual(t.s["now"], 102)

    def test_active_restart_and_discard_before_learning(self):
        p = pool()
        for reason in ("transfer", "sheet", "interruption", "continuity"):
            m = PersonalPolicy("full", 17, "test", 0, 100, "test")
            m.s["pool"] = p
            m.observer = Observer()
            m.thought = t = model()
            tick(t, p, "P")
            clone = model(saved=t.state())
            compare(tick(t, p), tick(clone, p))
            before = t.state()
            t.prepare(p, 100, 102)
            with self.assertRaises(ValueError):
                t.state()
            m.boundary(reason)
            self.assertIsNone(t.pending)
            self.assertIsNone(t.s["F"])
            compare(t.state()["models"], before["models"])
            compare(t.state()["rng"], before["rng"])

    def test_physical_ranking_is_delayed_and_blind(self):
        p = pool()
        scores = torch.tensor([0.0, 1.0, 1.001, 2.0, 2.001, 1.0, 0.0], dtype=torch.double)
        actions = [{"action": str(i)} for i in range(len(scores))]
        agent = SimpleNamespace(
            next_view=SimpleNamespace(anchor=torch.zeros(8, 16, 16)),
            bayes=SimpleNamespace(predict=lambda x: x),
        )
        predictions = torch.full((len(actions), 64), 1.5)
        predictions[3].zero_()
        for mode in ("shadow", "full", "comparison"):
            m = PersonalPolicy("full", 17, "test", 0, 100, "test")
            m.original = len(scores)
            m.comparison = None
            m.s["pool"] = p
            m.cue = cue(1.5)
            m.thought = t = model(mode)

            def rank(random_draw=False, forced=False):
                return m.thought_rank(agent, actions, predictions, scores, 4, random_draw, forced)

            t.prepare(p, 100, 100, dict(id="P", kind="spontaneous"))
            self.assertEqual(rank(), 4)
            t.commit(p)
            row = t.prepare(p, 100, 101)
            state = t.rng.getstate()
            self.assertEqual(rank(), 4 if mode == "shadow" else 3)
            self.assertEqual(row["physical"]["channels"], ["touch"])
            self.assertEqual(row["physical"]["alternative"], actions[3])
            self.assertEqual(rank(True), 4)
            self.assertEqual(rank(False, True), 4)
            m.s["active"] = dict(id="P")
            self.assertEqual(rank(), 4)
            self.assertEqual(row["physical"]["reason"], "recall")
            self.assertEqual(t.rng.getstate(), state)

    def test_native_change_seals_and_learns_the_executed_choice(self):
        from .test_next_view import NextViewTests
        from .test_spatial import move

        fixture = NextViewTests()
        agent = fixture.setup_view()
        fixture.execute(agent, 0)
        actions = [move(0.0), move(0.1), move(0.2), fixture.steps[1][0], move(1.5)]
        values, contexts, counts = agent.score_bayesian(actions, agent.candidate_inputs(actions))
        target = agent.bayes.predict(values[0])[3].float()
        m = agent.autobiography = PersonalPolicy("full", 17, "test", 0, 101, "test")
        m.observer = Observer()
        m.thought = t = model()
        item = record("P", 10, 0)
        item["target"]["touch"] = target
        m.s.update(pool={"P": item}, ready=200)
        tick(t, m.s["pool"], "P")
        # Arrange a close ranking. The candidate generation, forecasts, seal,
        # feedback and learning all use the ordinary agent path.
        scores = torch.tensor([0.0, 0.25, 0.5, 1.0, 1.0000001], dtype=torch.double)
        with patch.object(agent, "score_bayesian", return_value=((*values[:-1], scores), contexts, counts)):
            action, log = fixture.choose(agent, actions)
        self.assertEqual(action, actions[3])
        self.assertTrue(log["stage33"]["live"])
        self.assertEqual(log["stage33"]["personal"], actions[4])
        self.assertEqual(agent.selected[0], action)
        self.assertEqual(agent.pending.context, contexts[3])
        before = agent.bayes.count
        agent.observe(action, fixture.steps[1][1], visual=fixture.frame(2))
        self.assertEqual(agent.bayes.count, before + 1)
        self.assertEqual(m.s["window"][-1]["action"], action)
        m.observer.verify([log])

    def test_observer_and_optional_failures(self):
        changes = [dict(decision=i, action=str(i)) for i in (1, 2, 3)]
        self.assertFalse(sustained(changes[:2]))
        self.assertTrue(sustained(changes))
        case = dict(
            initial=dict(touch=0.5, vision=0.5),
            target=dict(touch=[0.0] * 64, vision=[0.0] * 128),
            comparable=0,
            partial=False,
            complete=False,
        )
        observe(case, cue())
        self.assertEqual(outcome(case, "window"), "partial")
        observe(case, dict(touch=torch.zeros(64), vision=torch.zeros(128)))
        self.assertEqual(outcome(case, "window"), "complete")
        with TemporaryDirectory() as d:
            store = SimpleNamespace(root=Path(d), check_budget=lambda n: None)
            with patch("worldmodel.thought_store.atomic_bytes", side_effect=OSError()):
                self.assertIn("gap", archive(store, [{}], 1, 1))
            with patch.object(store, "check_budget", side_effect=RuntimeError()):
                self.assertIn("gap", archive(store, [{}], 1, 1))
            self.assertTrue(load(store.root, dict(digest="0" * 64, bytes=1))["missing"])
