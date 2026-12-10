"""Stage 2.8.2 measurements and construction publication."""

from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .lifetime_construction import begin_sheet, gallery_path, observe_episode, update_gallery
from .lifetime_social import material_transformations, observations
from .lifetime_store import KIND, Store, save_checkpoint
from .observation import CONTACTS, LANDMARKS, OUTCOMES, PROBE_LABELS, TOKEN_DIM, encode
from .spatial_memory import SpatialMemory
from .test_spatial import move, observation, reading


def work(ops, previous=None, *, start_at=0, episode=1, continuing=False, opening=None):
    """At most one material operation or pull at each sampled decision."""
    active = list(previous["active"]) if previous else []
    raw = {"initialDepth": len(active), "initialActive": active.copy(), "rows": [], "terminalRelaxation": False}
    actions, choices, sources = [], [], []
    for i, operation in enumerate(ops):
        kind = operation and operation["kind"]
        action = "release" if kind else "unfold" if opening and i in opening else "move"
        if kind == "fold":
            active.append(operation["index"])
        if kind == "unfold":
            assert active.pop() == operation["fold"]
        actions.append({"decision": i, "action": {"action": action}, "next": {"handMode": "idle"}})
        choices.append({"decision": i, "unfoldOffered": True, "randomExploration": False})
        sources.append("autonomous-native")
        raw["rows"].append({"decision": i, "operations": [operation] if operation else [], "depth": len(active),
                            "opening": opening.get(i) if opening else None, "actorRelaxation": False,
                            "snapAcquisitions": 0, "snapLosses": 0})
    raw["finalDepth"] = len(active)
    return observe_episode(previous, raw, choices, actions, sources, initial_mode="idle",
                           start=0, start_count=start_at, index=episode, continuing=continuing)


class ConstructionTests(unittest.TestCase):
    def test_social_openings_follow_the_committing_source_after_a_grip_handoff(self):
        def decision(i, action, mode="idle"):
            return {"decision": i, "action": {"action": action},
                    "next": {"handMode": mode, "readings": [{"sense": {"contact": None, "events": []}}]}}

        def evidence(i, depth, *ops, opening=None):
            return {"decision": i, "operations": list(ops), "depth": depth, "opening": opening,
                    "actorRelaxation": False, "snapAcquisitions": 0, "snapLosses": 0}

        def episode(initial_active, rows, verified, sources, flags, previous=None):
            raw = {"initialDepth": len(initial_active), "initialActive": initial_active, "rows": verified,
                   "finalDepth": verified[-1]["depth"], "terminalRelaxation": False}
            choices = [{"decision": row["decision"], "unfoldOffered": True, "randomExploration": False} for row in rows]
            next_sheet, ledger = observe_episode(previous, raw, choices, rows, sources,
                                                  initial_mode="dragging" if previous else "idle",
                                                  start=0, start_count=previous["last"] if previous else 0,
                                                  index=2 if previous else 1, continuing=previous is None)
            by_source = material_transformations(sources, rows, verified)
            social = observations(sources, rows, flags, [], 0, accepted_by_source=by_source)
            return next_sheet, ledger, social["acceptedTransformations"]

        native, retrieved, human = "autonomous-native", "autonomous-retrieved", "human"
        fold = {"kind": "fold", "index": 1, "depth": 1, "distinct": 1, "overlap": 0., "openedOverlap": 0.}
        unfold = {"kind": "unfold", "index": 2, "depth": 0, "fold": 1}
        first_rows = [decision(0, "release"), decision(1, "unfold"), decision(2, "release"),
                      decision(3, "beginDrag", "dragging"), decision(4, "move", "dragging")]
        first_ops = [evidence(0, 1, fold), evidence(1, 1, opening={"phase": "pull"}),
                     evidence(2, 1, opening={"phase": "relaxed"}), evidence(3, 1), evidence(4, 1)]
        held, _, first_sources = episode([], first_rows, first_ops, [native] * 5, [True, False, False, False, False])
        self.assertEqual(first_sources, {native: {"fold": 1}})
        for source in (native, retrieved, human):
            with self.subTest(source=source):
                tail = [decision(0, "release"), decision(1, "move")]
                _, ledger, split = episode([1], tail, [evidence(0, 0, unfold), evidence(1, 0)],
                                            [source, native], [True, False], held)
                self.assertEqual(split, {source: {"unfold": 1}})
                sheet, = ledger["finishedSheets"]
                self.assertEqual(sheet["counts"]["fold"], 1)
                self.assertEqual(sheet["finalDepth"], 0)
                actor_counts = sheet["human"] if source == human else sheet["counts"]
                self.assertEqual(actor_counts["unfold"], 1)
                self.assertEqual(actor_counts["dragOpenings"], 1)
                self.assertEqual(observations([source], tail[:1], [True], [], 0)["acceptedTransformations"],
                                 {source: {"fold": 1}})

    def test_depth_four_excursion_counts_every_fold_and_exposure(self):
        folds = [{"kind": "fold", "depth": n, "index": n, "distinct": 1, "overlap": 0., "openedOverlap": 0.}
                 for n in range(1, 5)]
        reversals = [{"kind": "unfold", "depth": 3 - i, "index": i + 5, "fold": 4 - i} for i in range(4)]
        _, ledger = work(folds + reversals)
        sheet, = ledger["finishedSheets"]
        self.assertEqual(sheet["peak"], {"decision": 4, "depth": 4, "operation": 4, "episode": 1, "actor": "autonomous"})
        self.assertEqual(sheet["histogram"], {1: 2, 2: 2, 3: 2, 4: 1, 0: 1})
        self.assertEqual(sheet["duration"]["folds"]["completed"], {"count": 4, "sum": 16, "max": 7})
        self.assertEqual(sheet["duration"]["bouts"]["completed"], {"count": 1, "sum": 7, "max": 7})
        self.assertEqual(sheet["counts"]["dragOpenings"], 4)
        self.assertEqual(sheet["counts"]["nextAfterOneUp"], 1)
        self.assertEqual(sheet["counts"]["nextAfterOneDown"], 1)
        self.assertEqual(sheet["finalDepth"], 0)

    def test_ongoing_fold_counts_last_sample_at_replacement_after_resume(self):
        fold = {"kind": "fold", "depth": 1, "index": 1, "distinct": 1, "overlap": 0., "openedOverlap": 0.}
        held, _ = work([fold, None], continuing=True)
        _, record = work([None, None], held, start_at=2, episode=2)
        sheet = record["finishedSheets"][0]
        self.assertEqual(sheet["foldExposures"], 4)
        self.assertEqual(sheet["duration"]["folds"]["censored"], {"count": 1, "sum": 4, "max": 4})
        self.assertEqual(sheet["counts"]["endsAtDepthOneBeforeChange"], 1)
        self.assertEqual(sheet["finalDepth"], 1)
        self.assertEqual(sheet["activeFoldsAtReplacement"], [1])

        primed, _ = work([None], begin_sheet(0, [1]), continuing=True, opening={0: {"phase": "pull"}})
        _, record = work([None], primed, start_at=1, episode=2, opening={0: {"phase": "relaxed"}})
        self.assertEqual(record["episodeCounts"]["handoffOpportunities"], 1)
        self.assertEqual(record["episodeCounts"]["relaxations"], 1)

    def test_gallery_recovery_only_exposes_ledger_owned_peaks(self):
        config = {"retainTraces": 2, "retainDiagnostics": 2, "storageBytes": 1 << 30, "minFreeBytes": 0}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "capture"
            stage.mkdir()
            store = Store(root, config)
            store.prepare()

            def state(index, gallery):
                return {"index": index, "replay": [], "stage282": {"gallery": gallery}}

            def peak(index, depth, raw):
                (stage / "construction-depth.json").write_bytes(raw)
                return update_gallery(store, [], [{"reason": "depth", "score": depth, "depth": depth,
                                                   "index": depth, "decision": 0}], stage, 0, index, 0,
                                      ["autonomous-native"])[0]

            published = peak(0, 4, b'{"foldCount":4}')
            store.publish(state(0, published), {})
            orphan = peak(1, 5, b'{"foldCount":5}')
            save_checkpoint(store.generation(1), {"kind": KIND, "version": 1, **state(1, orphan)})
            store.db.close()
            store = Store(root, config)
            store.prepare()
            self.assertEqual(store.active["stage282"]["gallery"], published)
            self.assertFalse(gallery_path(store, orphan[0]["digest"]).exists())
            next_gallery = peak(1, 6, b'{"foldCount":6}')
            store.publish(state(1, next_gallery), {})
            store.db.close()
            store = Store(root, config)
            self.assertEqual(store.active["stage282"]["gallery"], next_gallery)
            self.assertTrue(gallery_path(store, published[0]["digest"]).exists())
            store.db.close()
            gallery_path(store, next_gallery[0]["digest"]).write_bytes(b"corrupt")
            store = Store(root, config)
            self.assertTrue(store.recovery_required)
            self.assertEqual(store.active["stage282"]["gallery"], published)
            store.db.close()

    def test_missing_construction_shared_by_both_generations_requires_restoring_exact_file(self):
        config = {"retainTraces": 2, "retainDiagnostics": 2, "storageBytes": 1 << 30, "minFreeBytes": 0}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root, config)
            store.prepare()
            candidates = []
            for reason, score, depth in (("depth", 4, 4), ("creases", 3, 2)):
                (root / f"construction-{reason}.json").write_text(f'{{"depth":{depth}}}')
                candidates.append({"reason": reason, "score": score, "depth": depth, "index": depth, "decision": 0})
            gallery, alternates, _ = update_gallery(store, [], candidates, root, 0, 1, 0, ["autonomous-native"])
            self.assertEqual(len(gallery), 1)
            self.assertEqual(len(alternates), 1)
            for index in (0, 1):
                store.publish({"index": index, "replay": [],
                               "stage282": {"gallery": gallery, "galleryAlternates": alternates}}, {})
            store.db.close()
            for entry in gallery + alternates:
                with self.subTest(reason=entry["reason"]):
                    file = gallery_path(store, entry["digest"])
                    backup = file.read_bytes()
                    file.unlink()
                    with self.assertRaisesRegex(RuntimeError, r"No complete lifetime generation\..*generation 1:.*generation 0:"):
                        Store(root, config, existing=True)
                    with sqlite3.connect(root / "lifetime.sqlite3") as db:
                        self.assertEqual(db.execute("SELECT idx FROM ledger ORDER BY idx").fetchall(), [(0,), (1,)])
                    file.write_bytes(backup)
                    recovered = Store(root, config, existing=True)
                    try:
                        self.assertEqual(recovered.index, 1)
                        self.assertFalse(recovered.recovery_required)
                        self.assertEqual(recovered.previous["index"], 0)
                    finally:
                        recovered.db.close()

    def test_gallery_reassigns_a_displaced_sheet_to_its_best_crease_prefix(self):
        config = {"retainTraces": 2, "retainDiagnostics": 2, "storageBytes": 1 << 30, "minFreeBytes": 0}
        with TemporaryDirectory() as tmp, patch("worldmodel.lifetime_construction.SLOTS", {"depth": 1, "creases": 1}):
            root = Path(tmp)
            store = Store(root, config)
            self.addCleanup(store.db.close)
            store.prepare()

            def candidates(depth, creases):
                for reason, value in (("depth", depth), ("creases", creases)):
                    (root / f"construction-{reason}.json").write_text(f"{reason}={value}")
                return [{"reason": "depth", "score": depth, "depth": depth, "index": depth, "decision": 1},
                        {"reason": "creases", "score": creases, "depth": 1, "index": 1, "decision": 0}]

            gallery, alternates, _ = update_gallery(store, [], candidates(3, 7), root, 0, 1, 0,
                                                     ["autonomous-native"] * 2)
            store.publish({"index": 0, "replay": [], "stage282": {"gallery": gallery, "galleryAlternates": alternates}}, {})
            gallery, alternates, _ = update_gallery(store, gallery + alternates, candidates(4, 2), root, 250, 2, 250,
                                                     ["autonomous-native"] * 2)
            self.assertEqual([(row["reason"], row["sheetStart"], row["score"]) for row in gallery],
                             [("depth", 250, 4), ("creases", 0, 7)])
            with patch("worldmodel.lifetime_construction.GALLERY_BYTES", 1):
                _, _, recorded = update_gallery(store, gallery + alternates, candidates(5, 3), root, 500, 3, 500,
                                                 ["autonomous-native"] * 2)
            self.assertTrue(any(row["sheetStart"] == 500 and row["cause"] == "galleryBudget"
                                for row in recorded["skipped"]))

    def test_felt_encoding_distinguishes_tension_from_a_failed_pull_and_keeps_the_grip(self):
        event = {"kind": "resistance", "outcome": "unverified"}
        tense = encode(observation(reading(.4, mode="idle", events=[event])))
        failure = encode(observation(reading(.4, mode="dragging", events=[event], outcome="unverified")))
        self.assertEqual(tense.tokens.shape, (2, TOKEN_DIM))
        outcome = 5 + len(CONTACTS) + len(LANDMARKS)
        self.assertEqual(tense.tokens[0, outcome + OUTCOMES.index(None)], 1)
        self.assertEqual(tense.tokens[1, outcome + OUTCOMES.index("unverified")], 1)
        self.assertEqual(tense.targets[PROBE_LABELS.index("outcome_unverified")], 0)
        self.assertEqual(failure.targets[PROBE_LABELS.index("outcome_unverified")], 1)

        grip = SpatialMemory()
        grip.observe(move(1, kind="beginDrag"), observation(reading(1, mode="dragging", events=[{"kind": "grip-acquired"}])))
        actions = [move(.5)]
        before = grip.query(actions)
        grip.observe({"action": "unfold"}, observation(reading(1, mode="dragging", events=[event], outcome="unverified")))
        self.assertEqual(grip.mode, "dragging")
        self.assertEqual(grip.grip, (1., .4))
        np.testing.assert_allclose(grip.query(actions)[:, :-1], before[:, :-1], atol=.01)
