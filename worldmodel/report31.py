"""Offline retained-case denominators. Counts in the episode ledger include evicted cases."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .export_autobiography import snapshot


def summarize(data):
    groups = defaultdict(Counter)
    first = {}
    quiet = []
    events = sorted(((e["start"], m["id"], m, e) for m in data["items"] for e in m["events"]))
    for start, identity, m, event in events:
        c = groups[f"{event['sheet']}/{event['kind']}"]
        c["recalls"] += 1
        c[m["kind"]] += 1
        c[event.get("reason", "active")] += 1
        c["duration"] += event.get("end", data["end"]) - start
        link = f"#{identity}/{start}"
        first.setdefault(event.get("reason", "active"), link)
        if "rows" not in event:
            c["summaryOnly"] += 1
            continue
        other = event.get("comparison")
        c["matched" if other else "unmatched"] += 1
        if any(p["flags"]["social"] for p in m["path"]):
            c["socialSource"] += 1
        for k in ("touch", "vision"):
            if k in event["present"]:
                c[k + "Present"] += 1
            if not event["samples"].get(k) or k not in event["initial"]:
                c[k + "Missing"] += 1
                continue
            progress = event["initial"][k] - event["best"][k]
            c[k + "Comparable"] += 1
            c[k + "ProgressSum"] += progress
            if other and k in other["initial"]:
                c[k + "Paired"] += 1
                c[k + "PairedProgressSum"] += progress
                c[k + "ComparisonProgressSum"] += other["initial"][k] - other["best"][k]
        changed = False
        for r in event["rows"]:
            c["decisions"] += 1
            c["offers"] += len(r["offers"])
            c["random"] += r["random"]
            c["socialReturn"] += r["flags"]["social"]
            c["personalOnly"] += r["flags"]["personalOnly"]
            c["overlap"] += r["flags"]["personal"] and not r["flags"]["personalOnly"]
            a, b, d = r["winners"]
            for name, flag in (("movement", a["index"] != b["index"]), ("consequence", b["index"] != d["index"])):
                if flag and not r["random"]:
                    live = data["arm"] == "full" or (data["arm"] == "motor" and name == "movement")
                    category = ("live/" if live else "shadow/") + name
                    first.setdefault(category, link)
                    c[category] += 1
                    changed = True
            for k, prediction in r["actual"]["forecast"].items():
                actual = r.get("nextDistance") if k == "vision" else r["observed"].get(k)
                if actual is not None:
                    c[k + "Forecasts"] += 1
                    c[k + "DirectionAgrees"] += (prediction < r["before"][k]) == (actual < r["before"][k])
        if not changed:
            quiet.append(link)
    return dict(
        arm=data["arm"],
        counts=data["counts"],
        retainedBySheetAndTrigger=groups,
        earliestRetained=first,
        uneventful=random.Random(3107).sample(quiet, min(5, len(quiet))),
    )


if __name__ == "__main__":
    print(json.dumps(summarize(snapshot(Path(sys.argv[1]).resolve())), indent=2))
