"""Read a stopped verified generation without creating a lifetime writer."""

import argparse
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

from . import checkpoint
from .autobiography import CONFIG, priority
from .autobiography_evidence import load, refs
from .bayes_init import fingerprint
from .lifetime_store import KIND, atomic_bytes


@contextmanager
def stopped(root, *, with_db=False):
    with (root / ".writer.lock").open("rb") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBRLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        ledger = root / "lifetime.sqlite3"
        if any(Path(str(ledger) + suffix).exists() for suffix in ("-wal", "-journal")):
            raise ValueError("Use a clean, stopped snapshot.")
        with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            index, digest = db.execute("SELECT idx,state_hash FROM ledger ORDER BY idx DESC LIMIT 1").fetchone()
            path = root / "generations" / f"{index:08}.pt"
            if path.stat().st_size > 2**31 or fingerprint(path) != digest:
                raise ValueError("Unverified latest generation")
            state = checkpoint.load(path, KIND)
            if state["index"] != index or state.get("stage31", {}).get("config") != CONFIG:
                raise ValueError("Generation, schema or calibration mismatch. Use the snapshot's original checkout.")
            for episode in state.get("replay", ()):
                for name, expected in episode["fingerprints"].items():
                    artifact = (root / episode["directory"] / name).resolve()
                    if not artifact.is_relative_to(root) or fingerprint(artifact) != expected:
                        raise ValueError("Missing or altered replay dependency")
            yield (state,db) if with_db else state


def snapshot(root, selected=None, *, thought=True):
    with stopped(root, with_db=True) as (state,db):
        stage = state["stage31"]
        s = stage["memory"]
        pool = s["pool"]
        if len(pool) > CONFIG["ordinary"] + CONFIG["interesting"] or s["now"] != state["decisions"]:
            raise ValueError("Invalid memory clock or capacity")
        if selected and selected not in pool:
            raise ValueError("Unknown retained ID")
        data = load(root, stage.get("evidence"))
        by_id = defaultdict(list)
        for event in data["events"].values():
            by_id[event["id"]].append(event)
        items, keys = [], set()
        for m in pool.values():
            if selected and m["id"] != selected:
                continue
            item = {k: m[k] for k in ("id", "kind", "sheet", "birth", "recalls", "score", "parts", "distinct")}
            item["priority"] = priority(m, s["now"])
            item["path"] = [{k: v for k, v in p.items() if k != "cue"} for p in m["path"]]
            item["events"] = by_id[m["id"]]
            for e in item["events"]:
                for row in e.get("rows", []):
                    keys.update(refs(row))
            for row in item["path"]:
                keys.update(refs(row))
            items.append(item)
        frames = {k: v for k, v in data["frames"].items() if k in keys}
        extra = {}
        if thought and not selected and "stage33" in state:
            from .thought_store import load as load_thought
            stage33 = state["stage33"]
            detail = load_thought(root, stage33.get("detail"))
            threads = []
            for raw, in db.execute("SELECT record FROM ledger WHERE idx>? ORDER BY idx",
                                  (stage33["binding"]["parent"]["generation"],)):
                threads.extend(json.loads(raw)["stage33"]["threads"])
            extra["thought"] = dict(**detail, mode=stage33["binding"]["mode"], threads=threads,
                                    counts=stage33["observer"]["totals"], horizon=CONFIG["duration"])
        return dict(
            **extra,
            schema=CONFIG["schema"],
            calibration=CONFIG["calibration"],
            generation=state["index"],
            arm=stage["arm"],
            start=s["start"],
            end=s["now"],
            total=len(pool),
            items=items,
            frames=frames,
            missing=len(keys - frames.keys()),
            coverage=(stage.get("evidence") or {}).get("detail", "missing"),
            counts=s["totals"],
        )


def render(data):
    template = Path(__file__).with_name("autobiography.html").read_text(encoding="utf8")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    if len(raw) > 256 * 1024**2:
        raise ValueError("Snapshot too large. Use --memory ID.")
    script = Path(__file__).with_name("thought_view.js").read_text() if "thought" in data else ""
    return template.replace("/*THOUGHT*/", script).replace("/*DATA*/", raw).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory")
    parser.add_argument("--compact",action="store_true",help="Omit optional thought examples")
    args = parser.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    if out.is_relative_to(root) or out.suffix.lower() != ".html" or out.exists():
        parser.error("Choose a new .html file outside the lifetime.")
    atomic_bytes(out, render(snapshot(root, args.memory, thought=not args.compact)))


if __name__ == "__main__":
    main()
