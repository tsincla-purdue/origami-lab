from collections import Counter
from hashlib import sha256
import json
import random
import sqlite3
from types import SimpleNamespace
import unittest

import torch

from .continual_lifetime import Lifetime
from .lifetime_experience import behavior
from .lifetime_longitudinal import Window
from .lifetime_social import (INDEX, Catalogue, SOCIAL_SCHEMA, action_key, autonomous_segments, detailed_selection, distance,
                              publish_social, reconcile, retrieval_specimen, retrieval_statistics)
from .train_temporal import pack_batch, short_paths


class SocialLearningTests(unittest.TestCase):
    def test_human_targets_are_excluded_from_all_path_shapes(self):
        sources = ["autonomous-native","autonomous-retrieved","human","autonomous-native","human","autonomous-native"]
        n = len(sources)
        fields = ("h","field","visual","tactile","motor","actions","touch","senses","applicable","available")
        data = {"id":"fixture", **{key:torch.arange(n+1) for key in fields[:5]},
                **{key:torch.arange(n) for key in fields[5:-1]},
                "available":torch.tensor([True,False,True,False,True,False,True])}
        parts = autonomous_segments(data, sources, ("id", *fields))
        self.assertEqual([part["actions"].tolist() for part in parts], [[0,1],[3],[5]])
        self.assertEqual([part["h"].tolist() for part in parts], [[0,1,2],[3,4],[5,6]])
        batch = pack_batch(parts)
        starts, lengths = short_paths(batch,torch.Generator().manual_seed(12))
        self.assertEqual(starts.tolist(), [0])
        self.assertEqual(lengths.tolist(), [2])
        self.assertEqual([row for row in batch["spans"] if row[2]], [(0,2,True)])
        self.assertEqual(autonomous_segments(data, ["human"] * n, data), [])

    def test_human_only_capture_cannot_publish_or_enter_training(self):
        runner = Lifetime.__new__(Lifetime)
        runner.store = SimpleNamespace(index=3)
        runner.agent = SimpleNamespace(executed=750, start_count=750, sources=["human"])
        runner.report = lambda _: None
        runner.verify_capture = lambda *_: ({}, {"decisions": [{"source": "human"}]}, b"", {},
                                            {"transitions": [{"action": {"action": "flip"}}]}, None)
        with self.assertRaisesRegex(RuntimeError, "human-only"):
            runner.commit(None)
        self.assertEqual(runner.store.index, 3)

    def test_retrieval_matches_public_modalities_and_deduplicates(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE ledger(idx INTEGER PRIMARY KEY)")
            db.execute("INSERT INTO ledger VALUES(1)")
            catalogue = Catalogue(db,"test",True)
            live = {"mode":"idle","motor":[1/3,1/3],"tactile":[1.0,0.0],"visual":None}
            missing = {**live,"tactile":None,"visual":[1.0]}
            self.assertEqual(distance(live, missing),float("inf"))
            catalogue.context = lambda _: live
            agent = SimpleNamespace(mode="idle",motor={"x":0,"y":0})
            flip, unfold, mark = ({"action":name} for name in ("flip","unfold","mark"))
            catalogue.entries = [("b",unfold,live),("a",unfold,live),("c",flip,live),("d",mark,missing)]
            catalogue.prepare_entries()
            extra, record = catalogue.propose(agent,[flip,flip])
            self.assertEqual(extra,[unfold])
            self.assertEqual(record["deduplicatedRecords"],1)
            self.assertEqual([(row["catalogueId"],row["nativeOverlap"]) for row in record["offers"]],
                             [("a",False),("c",True)])
            catalogue.entries = []
            self.assertEqual(catalogue.propose(agent,[flip]),([],{}))

    def test_full_index_preserves_scalar_ranking_and_candidate_slots(self):
        rng = random.Random(27)
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE ledger(idx INTEGER PRIMARY KEY)")
            catalogue = Catalogue(db, "test", True)
            live = {"mode": "idle", "motor": [1/3, 1/3], "tactile": [1., 0.], "visual": [0., 1.]}
            move = {"action": "move", "at": {"x": 0., "y": 0.}}
            flip = {"action": "flip"}
            entries = []
            for i in range(INDEX["maxRecords"] - 6):
                action = {"action": "move", "at": {"x": (i % 19) * .035, "y": (i % 17) * .024}}
                context = {**live, "mode": "tracing" if i % 6 == 0 else "idle",
                           "motor": [rng.random(), rng.random()], "visual": None if i % 2 else [0., 1.],
                           "tactile": [1., 0.] if i % 3 else None}
                entries.append((f"{i:04}", action, context))
            near = {**live, "motor": [1/3 + INDEX["maxDistance"] * (6 ** .5), 1/3]}
            entries.extend([("tie-b", flip, live), ("tie-a", flip, live), ("same-location", move, live),
                            ("not-held", {"action": "release"}, live), ("at-radius", {"action": "unfold"}, near),
                            ("past-radius", {"action": "mark"}, {**near, "motor": [near["motor"][0] + 1e-14, 1/3]})])
            catalogue.entries = entries
            catalogue.prepare_entries()
            for visual in (None, live["visual"]):
                current = {**live, "visual": visual}
                catalogue.context = lambda _: current
                agent = SimpleNamespace(mode="idle", motor=move["at"])
                native = [flip, flip]
                eligible = sorted((distance(current, context), identity, action) for identity, action, context in entries
                                  if action != move and action["action"] != "release"
                                  and distance(current, context) <= INDEX["maxDistance"])
                _, result = catalogue.propose(agent, native)
                seen = set()
                expected = []
                for gap, identity, action in eligible:
                    key = action_key(action)
                    if key not in seen and len(expected) < INDEX["maxOffers"]:
                        expected.append((identity, gap, action == flip, 0 if action == flip else 1 + len(expected)))
                    seen.add(key)
                self.assertEqual(result["eligibleRecords"], len(eligible))
                self.assertEqual(result["deduplicatedRecords"], len(eligible) - len(seen))
                self.assertEqual([(o["catalogueId"], o["distance"], o["nativeOverlap"], o["candidateIndex"])
                                  for o in result["offers"]], expected)

    def test_retrieval_statistics_do_not_store_provenance_and_preserve_selection_classes(self):
        offers = [{"catalogueId": "one", "nativeOverlap": False, "selected": True},
                  {"catalogueId": "native", "nativeOverlap": True, "selected": False}]
        result = retrieval_statistics([({"offers": offers}, True, True), ({"offers": offers}, False, True),
                                       ({"offers": offers}, True, False), ({"offers": []}, False, True)])
        self.assertEqual(result, {"queries": 4, "queriesWithOffers": 3, "overlappingOffers": 3, "exclusiveOffers": 3,
                                  "randomExclusiveSelections": 1, "informationGainExclusiveSelections": 1,
                                  "overlappingSelections": 0, "milliseconds": 0, "distinctExclusiveEntries": 1})
        anchor = 1_000_000
        samples = [value for start in range(anchor, anchor + 1_100_000, 250)
                   if (value := retrieval_specimen(anchor, start, start + 250))]
        self.assertEqual(samples, [f"socialRetrieval:{mark}" for mark in range(1_050_000, 2_000_000, 100_000)])

    def test_detailed_specimen_strata_are_bounded_and_selected_once(self):
        anchor = 1_000_000
        sources = ["autonomous-native", "human", "autonomous-retrieved"]
        transforms = [True, True, True]
        retrieval = {"informationGainExclusiveSelections": 1, "randomExclusiveSelections": 0, "overlappingSelections": 0}
        selected = detailed_selection(anchor, anchor, sources, transforms, retrieval, set())
        self.assertEqual(set(selected), {f"socialDetailed:0:{stratum}" for stratum in (
            "encounter", "humanTransformation", "retrieval", "exclusiveInformationGain", "autonomousTransformationAfterHuman")})
        self.assertEqual(detailed_selection(anchor, anchor + 250, sources, transforms, retrieval, set(selected)), [])
        self.assertEqual(len(detailed_selection(anchor, anchor + 100_000, sources, transforms, retrieval, set(selected))), 5)
        self.assertEqual(detailed_selection(anchor, anchor + 1_000_000, sources, transforms, retrieval, set()), [])


class MixedBehaviorTests(unittest.TestCase):
    def test_human_actions_split_bouts_failures_and_sequences(self):
        def state(mode, x=.25, events=(), outcome=None):
            motor = {"x": x, "y": .25}
            return {"motor": motor, "handMode": mode, "readings": [{"sense": {
                "motor": motor, "contact": None, "proximity": 0., "outcome": outcome,
                "events": [{"kind": event} for event in events]}}]}

        specs = [("beginTrace", state("tracing")), ("move", state("tracing", events=("contact", "snap-acquired"), outcome="rejected")),
                 ("release", state("tracing", x=.75, events=("contact", "snap-acquired"))),
                 ("move", state("tracing", outcome="rejected")), ("beginTrace", state("tracing")),
                 ("beginDrag", state("dragging", x=1.)), ("move", state("dragging"))]
        rows = [{"decision": i, "action": {"action": action}, "next": after} for i, (action, after) in enumerate(specs)]
        sources = ["autonomous-native", "autonomous-native", "human", "autonomous-native", "autonomous-native", "human", "autonomous-retrieved"]
        choices = [{"selectionMechanism": "intrinsic", "randomExploration": False,
                    "selectedCandidate": {"informationGain": 0., "familiarityCount": 0}} for _ in rows]
        initial = state("idle")
        summary = behavior(rows, choices, sources, initial)
        self.assertEqual(summary["traceBoutLengths"], [2, 2])
        self.assertEqual(summary["gripContinuationMoves"], [1])
        self.assertEqual(summary["consecutiveFailedActions"], 0)
        self.assertEqual(summary["actionsFollowingSnap"], {})
        self.assertEqual(summary["workspaceCells"], 1)

        window = Window(0, 10)
        window.add_projection({"initial": initial, "transitions": rows}, sources)
        self.assertEqual(window.raw_counts["projectedDecisions"], 5)
        self.assertEqual(window.categories["actionsFollowingNewContact"], {})
        self.assertEqual(window.categories["conditionalActionTransitions"], {"beginTrace/tracing → move": 1,
                                                                               "move/tracing → beginTrace": 1})
        self.assertEqual(window.categories["projectedWorkspaceOccupancy"], {"2,2": 1})
        for seq in window.sequences.values():
            self.assertEqual(sum(seq.grams[2].values()), 2)
            self.assertEqual(seq.grams[3], {})
            self.assertTrue(any(key.startswith("move@") and "[dragging]" in key for key in seq.outcomes))

    def test_material_trajectories_only_pair_autonomous_operations_in_one_segment(self):
        attempts = [{"operation": kind, "validation": {"status": "accepted"},
                     "state": {"facets": [], "creases": [None] * i}}
                    for i, kind in enumerate(("fold", "flip", "unfold", "fold"))]
        host = {"initial": {"attempts": []}, "experiment": {"attempts": attempts}, "materialAttemptsAfter": [1, 2, 3, 4]}
        window = Window(0, 10)
        window.add_motor(host, [[0], [2, 3]])
        self.assertEqual(window.categories["transformationTransitions"], {"unfold → fold": 1})
        self.assertEqual(window.categories["materialAttemptOutcomes"], {"fold/accepted": 2, "unfold/accepted": 1})
        self.assertEqual(len(window.configuration_counts), 3)
        self.assertEqual(window.raw_counts["canonicalMotorDecisions"], 3)


class SocialRecoveryTests(unittest.TestCase):
    def test_publication_is_atomic_and_fallback_keeps_orphan_evidence(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript(SOCIAL_SCHEMA)
            db.execute("CREATE TABLE ledger(idx INTEGER PRIMARY KEY)")
            db.execute("INSERT INTO ledger VALUES(4)")
            db.execute("INSERT INTO social_requests VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ("id","lineage","encounter","nonce",5,"revision","[]","executed","staged","{}"))
            evidence = json.dumps({"complete":True,"action":{"action":"flip"},"context":{}})
            db.execute("INSERT INTO social_primitives VALUES(?,?,?,?)",
                       ("id",0,evidence,sha256(evidence.encode()).hexdigest()))
            self.assertEqual(db.execute("SELECT count(*) FROM social_episodes").fetchone()[0],0)
            db.commit()
            record = {"social":{"lineage":"lineage","episodeNonce":"nonce","evidence":{"directory":"replay"}}}
            with self.assertRaises(RuntimeError):
                with db:
                    db.execute("INSERT INTO ledger VALUES(5)")
                    publish_social(db,5,record)
                    raise RuntimeError("simulated process interruption")
            self.assertEqual(db.execute("SELECT max(idx) FROM ledger").fetchone()[0],4)
            self.assertEqual(db.execute("SELECT disposition FROM social_requests").fetchone()[0],"staged")
            with db:
                db.execute("INSERT INTO ledger VALUES(5)")
                publish_social(db,5,record)
            self.assertEqual(db.execute("SELECT disposition FROM social_requests").fetchone()[0],"committed")
            with db:
                db.execute("DELETE FROM ledger WHERE idx=5")
                reconcile(db,4)
            self.assertEqual(db.execute("SELECT disposition,status FROM social_requests").fetchone(),("orphaned","executed"))
            self.assertEqual(db.execute("SELECT evidence FROM social_primitives").fetchone()[0],evidence)
