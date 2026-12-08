from collections import Counter
from hashlib import sha256
import json
import sqlite3
from types import SimpleNamespace
import unittest

import torch

from .continual_lifetime import Lifetime
from .lifetime_social import Catalogue, SOCIAL_SCHEMA, autonomous_segments, distance, publish_social, reconcile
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
            extra, record = catalogue.propose(agent,[flip,flip])
            self.assertEqual(extra,[unfold])
            self.assertEqual(record["deduplicatedRecords"],1)
            self.assertEqual([(row["catalogueId"],row["nativeOverlap"]) for row in record["offers"]],
                             [("a",False),("c",True)])
            catalogue.entries = []
            self.assertEqual(catalogue.propose(agent,[flip]),([],{}))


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
