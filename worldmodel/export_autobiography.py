"""Read a stopped verified generation without creating a lifetime writer."""

import argparse
import json
import os
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path

from . import checkpoint
from .autobiography import CONFIG, distance, priority
from .autobiography_evidence import load, refs
from .bayes_init import fingerprint
from .lifetime_store import KIND, atomic_bytes


@contextmanager
def stopped(root):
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
                raise ValueError("Unsupported generation or memory schema")
            for episode in state.get("replay", ()):
                for name, expected in episode["fingerprints"].items():
                    artifact = (root / episode["directory"] / name).resolve()
                    if not artifact.is_relative_to(root) or fingerprint(artifact) != expected:
                        raise ValueError("Missing or altered replay dependency")
            yield state


def score(event):
    other = event.get("comparison")
    if other:
        target = other.pop("target")
        best = other["initial"].copy()
        for row in event.get("rows", []):
            sensed = row.pop("sensed", {})
            for k in best:
                if k in sensed:
                    best[k] = min(best[k], float(distance(sensed[k], target[k], k)))
        other["best"] = best if "rows" in event else None


def snapshot(root, selected=None):
    with stopped(root) as state:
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
                score(e)
                for row in e.get("rows", []):
                    keys.update(refs(row))
            for row in item["path"]:
                keys.update(refs(row))
            items.append(item)
        frames = {k: v for k, v in data["frames"].items() if k in keys}
        return dict(
            schema=1,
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
    return template.replace("/*DATA*/", raw).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory")
    args = parser.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    if out.is_relative_to(root) or out.suffix.lower() != ".html" or out.exists():
        parser.error("Choose a new .html file outside the lifetime.")
    atomic_bytes(out, render(snapshot(root, args.memory)))


if __name__ == "__main__":
    main()
