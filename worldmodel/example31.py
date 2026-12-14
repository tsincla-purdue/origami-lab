"""Produce a compact genuine extract and a clearly scripted viewer exercise."""

import sys
from copy import deepcopy
from pathlib import Path

from .export_autobiography import render, snapshot


def exercise(real):
    data = deepcopy(real)
    data["scripted"] = True
    item = data["items"][0]
    item["kind"] = "ordinary"
    event = item["events"][0]
    event.update(kind="spontaneous", step=None, gap=None)
    # Simulate a blind drag spanning a handoff. The rest of the choices
    # and all the visible thumbnails come from disposable playback.
    rows = event["rows"]
    first = rows[0]
    item["path"][first["offers"][0]["step"]]["action"]["action"]="beginDrag"
    first["action"]["action"] = "beginDrag"
    first["actual"]["action"]["action"] = "beginDrag"
    first["winners"][1]["action"]["action"] = "beginDrag"
    first["winners"][2]["action"]["action"] = "beginDrag"
    first["offers"][0]["action"]["action"] = "beginDrag"
    first.update(visible=False, nextView=rows[1]["decision"], nextDistance=rows[1].get("nextDistance"))
    first["observed"].pop("vision", None)
    first["intervening"]=[rows[1]["action"]]
    first["errors"].pop("vision",None)
    event["samples"]["vision"] -= 1
    event["comparable"] -= 1
    frames = data["frames"]
    blind = frames[f"{first['episode']}/{first['physical'] + 1}"]
    blind.update(image=None, mode="dragging")
    for i, r in enumerate(rows[1:]):
        for j in (0, 1):
            frames[f"4/{i + j}"] = frames[f"{r['episode']}/{r['physical'] + j}"]
        r.update(episode=4, physical=i)
    rows[1]["stale"] = True
    data["generation"] = 4
    data["counts"] = {}
    return data


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True)
    real = snapshot(root, "M00004")
    (out / "learner.html").write_bytes(render(real))
    scripted=exercise(real)
    # A separate source with a genuine stalled attempt for the miss filter.
    failed = snapshot(root, "M00001")
    scripted["items"].extend(failed["items"])
    scripted["frames"].update(failed["frames"])
    (out / "scripted.html").write_bytes(render(scripted))
