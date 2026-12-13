"""Synthetic storage stress using a disposable run's longest retained windows."""

import copy
import sqlite3
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import torch

from .autobiography import Memory, cue_index, gaps
from .export_autobiography import render, snapshot, stopped
from .lifetime_store import KIND, save_checkpoint
from .temporal_cache import peak_rss


def run(root, capacity):
    torch.set_num_threads(1)
    with stopped(root) as original:
        stage = original["stage31"]
        m = Memory(stage["arm"], 17, stage["encoder"], 0, 0, "", stage)
        template = max(m.s["pool"].values(), key=lambda x: len(x["path"]))
        m.s["pool"] = {}
        for i in range(capacity):
            item = copy.deepcopy(template)
            item.update(id=f"M{i:05}", recalls=0, kind="interesting" if i < 896 else "ordinary")
            for row in item["path"]:
                row["episode"] = i
            m.s["pool"][item["id"]] = item
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / ".writer.lock").touch()
            (folder / "generations").mkdir()
            path = folder / "generations" / "00000003.pt"
            start, cpu = perf_counter(), process_time()
            state = m.state()
            save_checkpoint(path, dict(kind=KIND, version=1, index=3, decisions=m.s["now"], stage31=state))
            write = perf_counter() - start
            with sqlite3.connect(folder / "lifetime.sqlite3") as db:
                db.execute("CREATE TABLE ledger(idx INTEGER,state_hash TEXT)")
                db.execute("INSERT INTO ledger VALUES(3,?)", (sha256(path.read_bytes()).hexdigest(),))
            export = perf_counter()
            data = render(snapshot(folder))
            elapsed = perf_counter() - export
            lookup = 0
            if capacity:
                index = cue_index([p["cue"] for x in m.s["pool"].values() for p in x["path"]])
                t = perf_counter()
                for _ in range(100):
                    gaps(template["path"][0]["cue"], index)
                    m.nearest(template["target"])
                lookup = (perf_counter() - t) * 10
            print(
                capacity, path.stat().st_size, len(data), write, elapsed, lookup, process_time() - cpu, peak_rss()
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
