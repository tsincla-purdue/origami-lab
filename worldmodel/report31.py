"""Pilot denominators come from the complete verified ledger. Examples have separate coverage."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .autobiography import CONFIG
from .autobiography_evidence import load
from .export_autobiography import stopped
from .recall_ledger import TRIGGERS, summary


def aggregate(records, arm):
    by_sheet = defaultdict(Counter)
    lifetime = {k: Counter() for k in TRIGGERS}
    for stage in records:
        if stage["schema"] != CONFIG["schema"] or stage["arm"] != arm:
            raise ValueError("Mixed arm or legacy scoring in ledger")
        if stage.get("calibration") != CONFIG["calibration"]:
            raise ValueError("Missing or mixed Stage 3.1 calibration in ledger")
        for kind in TRIGGERS:
            counts = stage["scientific"][kind]
            by_sheet[f"{stage['sheet']}/{kind}"].update(counts)
            lifetime[kind].update(counts)
    return dict(
        bySheetAndTrigger={k: summary(v) for k, v in by_sheet.items()},
        lifetime={k: summary(v) for k, v in lifetime.items()},
    )


def examples(events):
    first, quiet = {}, []
    for e in sorted(events.values(), key=lambda x: x["start"]):
        link = f"#{e['id']}/{e['start']}"
        for category in (e["kind"], e.get("reason", "active"), e.get("outcome", "active")):
            first.setdefault(category, link)
        if not e.get("rows"):
            continue
        changed = False
        for r in e["rows"]:
            a, b, d = r["winners"]
            if not r["random"]:
                for name, flag in (
                    ("movement", a["index"] != b["index"]),
                    ("consequence", b["index"] != d["index"]),
                ):
                    if flag:
                        first.setdefault(name, link)
                        changed = True
        if not changed:
            quiet.append(link)
    return dict(
        retainedEvents=len(events),
        detailed=sum(bool(e.get("rows")) for e in events.values()),
        earliestRetained=first,
        uneventful=random.Random(CONFIG["evaluationSeed"]).sample(quiet, min(5, len(quiet))),
    )


def report(root):
    with stopped(root, with_db=True) as (state, db):
        stage = state["stage31"]
        s = stage["memory"]
        rows = db.execute(
            "SELECT record FROM ledger WHERE idx>? AND idx<=? ORDER BY idx", (s["generation"], state["index"])
        )
        result = aggregate((json.loads(raw)["stage31"] for (raw,) in rows), stage["arm"])
        for kind, counts in stage["accounting"]["totals"].items():
            if result["lifetime"][kind] != summary(counts):
                raise ValueError("Scientific ledger disagrees with checkpoint")
        active = sum(c["active"] for c in result["lifetime"].values())
        if active != int(s["active"] is not None):
            raise ValueError("Active recall disagrees with checkpoint")
        assets = load(root, stage.get("evidence"))
        return dict(
            arm=stage["arm"],
            schema=CONFIG["schema"],
            calibration=CONFIG["calibration"],
            scales=CONFIG["scales"],
            generation=state["index"],
            **result,
            viewer=dict(
                missing=bool(assets.get("missing")), retainedMemories=len(s["pool"]), **examples(assets["events"])
            ),
        )


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]).resolve()), indent=2))
