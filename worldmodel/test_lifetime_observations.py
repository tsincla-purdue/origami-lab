"""Regression tests for retained-observation analysis and checksum reporting."""

from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from .lifetime_longitudinal import MatchedBehavior
from .lifetime_specimens import SPECIMEN_FILES, verify_specimens


class MatchedBehaviorTests(unittest.TestCase):
    def test_equal_episode_budgets_missing_slots_and_configuration_rarefaction(self):
        sample = MatchedBehavior(2, interval=10, offsets=(3, 8))
        state = {"motor": {"x": 0, "y": 0}, "handMode": "free", "readings": []}
        projection = {"initial": state, "transitions": [{"action": {"action": "move"}, "next": state}] * 2,
                      "choices": [{"selectedCandidate": {"informationGain": .1}}] * 2}

        def add(mark, episode, signatures, *, projection=projection, completed=2):
            transforms = [{"validation": {"status": "accepted"},
                           "state": {"facets": [], "creases": [None] * signature}} for signature in signatures]
            trajectory = {"worldmodelBehavior": {"decisions": completed, "gripAttempts": 0, "successfulGrips": 0,
                          "foldAttempts": 0, "unfoldAttempts": 0, "snapAcquisitions": 0,
                          "validationOutcomes": {}, "afterGripActions": {}},
                          "initial": {"attempts": []}, "experiment": {"attempts": transforms}}
            row = {"episode": episode, "completed": completed, "ending": "decision-limit", "partialDecisions": 0,
                   "prospective": {}, "behavior": {"workspaceCells": 1, "acceptedMaterialTransformations": {},
                   "meanSelectedInformationGain": .1, "meanSelectedFamiliarity": .2}}
            sample.consider(mark, row, trajectory, projection)

        add(3, 2, [1])
        add(8, 4, [2])
        add(13, 7, [1, 1])
        add(18, 9, [1, 2])
        add(23, 12, [1], projection=None)
        add(28, 14, [2], completed=1)
        result = sample.result(28)
        self.assertEqual(result["intervalsWithFullBudget"], 2)
        self.assertEqual(result["commonAcceptedConfigurationBudget"], 2)
        first, second, excluded = result["intervals"]
        self.assertIsNone(excluded["metrics"])
        self.assertEqual(excluded["slots"][0]["unavailable"], ["projectedDecisions"])
        self.assertIn("fullDecisionBudget", excluded["slots"][1]["unavailable"])
        for interval in (first, second):
            metrics = interval["metrics"]
            self.assertEqual((metrics["decisions"], metrics["episodes"]), (4, 2))
            self.assertEqual(metrics["sequences"]["0.25"]["nGrams"]["2"]["observations"], 2)
        self.assertEqual(first["metrics"]["expectedDistinctConfigurationsAtCommonBudget"], 2)
        self.assertAlmostEqual(second["metrics"]["expectedDistinctConfigurationsAtCommonBudget"], 1.5)


class SpecimenVerificationTests(unittest.TestCase):
    def test_missing_corrupt_and_recorded_unavailable_are_distinct(self):
        with TemporaryDirectory() as scratch, sqlite3.connect(":memory:") as db:
            root = Path(scratch)
            folder = root / "specimens" / "00000001"
            folder.mkdir(parents=True)
            verified = {"episode.json.gz": b"original motor record", "retina.bin.gz": b"original retina"}
            manifest = {"episode": 1, "sha256": {n: sha256(data).hexdigest() for n, data in verified.items()},
                        "unavailable": [name for name in SPECIMEN_FILES if name not in verified]}
            (folder / "manifest.json").write_text(json.dumps(manifest))
            for name, data in verified.items():
                (folder / name).write_bytes(data)
            self.assertTrue(verify_specimens(root)["ok"])
            (folder / "episode.json.gz").write_bytes(b"corrupt")
            (folder / "retina.bin.gz").unlink()
            db.execute("CREATE TABLE ledger (idx INTEGER PRIMARY KEY, record BLOB)")
            db.execute("INSERT INTO ledger VALUES (2, ?)", (json.dumps({"episode": 2, "specimen": "specimens/00000002"}),))
            result = verify_specimens(root, db)
            self.assertFalse(result["ok"])
            first, second = result["specimens"]
            self.assertEqual(first["corrupted"], ["episode.json.gz"])
            self.assertEqual(first["missing"], ["retina.bin.gz"])
            self.assertEqual(first["unavailableAtArchive"], manifest["unavailable"])
            self.assertEqual(second["missing"], ["manifest.json"])
