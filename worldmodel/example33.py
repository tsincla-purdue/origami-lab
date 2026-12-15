"""Short extract of recorded decisions for offline inspection. No scripted actions."""

from pathlib import Path
import sys

from .autobiography_evidence import refs
from .export_autobiography import render, snapshot


def excerpt(root):
    data = snapshot(root)
    d = data["thought"]
    focus = next(r for r in d["rows"] if r.get("registration"))
    keep = {focus["decision"] + j for j in range(-1, 5)}
    keep.add(next(r["decision"] for r in d["rows"] if not r["choice"]))
    rows = d["rows"] = [r for r in d["rows"] if r["decision"] in keep]
    links = {v["id"] for r in rows for slots in (r["before"], r["after"]) for v in slots.values() if v}
    data["items"] = [m for m in data["items"] if m["id"] in links]
    for m in data["items"]:
        m["events"] = []
    frames = {k for m in data["items"] for p in m["path"] for k in refs(p)}
    data["frames"] = {k: v for k, v in data["frames"].items() if k in frames}
    actual = {f"{r['episode']}/{r['step']+j}" for r in rows for j in (0, 1)}
    d["frames"] = {k: v for k, v in d["frames"].items() if k in actual}
    d["sample"] = True
    return data


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    with out.open("xb") as stream:
        stream.write(render(excerpt(root.resolve())))
