"""Exercise the exporter on a private-data-free stopped fixture."""

from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
import unittest

from .autobiography import CONFIG
from .export_autobiography import snapshot
from .lifetime_store import KIND, save_checkpoint, writer_lock


class ExportTests(unittest.TestCase):
    def test_stopped_copy_is_read_only_and_corruption_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            (root / ".writer.lock").touch()
            (root / "generations").mkdir()
            file = root / "generations" / "00000001.pt"
            stage = dict(config=CONFIG, arm="full", memory=dict(pool={}, now=1, start=0, totals={}))
            save_checkpoint(file, dict(kind=KIND, version=1, index=1, stage31=stage, decisions=1))
            db = sqlite3.connect(root / "lifetime.sqlite3")
            db.execute("CREATE TABLE ledger(idx INTEGER,state_hash TEXT)")
            db.execute("INSERT INTO ledger VALUES(1,?)", (sha256(file.read_bytes()).hexdigest(),))
            db.commit()
            db.close()

            def inventory():
                return {
                    p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).hexdigest())
                    for p in root.rglob("*")
                    if p.is_file()
                }

            before = inventory()
            data = snapshot(root)
            self.assertEqual(data["items"], [])
            self.assertEqual(data["calibration"], CONFIG["calibration"])
            self.assertEqual(inventory(), before)
            with writer_lock(root / ".writer.lock"), self.assertRaises(OSError):
                snapshot(root)
            file.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                snapshot(root)
