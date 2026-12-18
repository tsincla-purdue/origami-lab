"""Small, inert extracts from the full verified archive."""

import json
from pathlib import Path

from .thought import digest


def timeline(run):
    cases = {}
    for r in run["rows"]:
        t, p = r["decision"], r["pursuit"]
        if "offer" in p:
            offer = p["offer"]
            cases[t] = dict(offer=offer, end=offer["status"], steps=[])
        if p.get("at") in cases:
            case = cases[p["at"]]
            data = {k: v for k, v in p.items() if k not in ("follow", "forecastHash", "outcomeHash")}
            data["chosen"] = r["physical"]["actual"]
            data["decision"] = t
            case["steps"].append(data)
            if p.get("end"):
                case["end"] = p["end"]
    for e in run["episodes"]:
        for boundary in e["stage34"]["boundaries"]:
            exit_event = boundary["exit"]
            if exit_event and exit_event["at"] in cases:
                case = cases[exit_event["at"]]
                case["end"] = exit_event["end"]
                case["boundary"] = exit_event
    values = list(cases.values())
    successes = [c for c in values if c["end"] == "realized"]
    failures = [
        c for c in values if c["end"] in ("weak", "stalled", "prediction", "insufficient", "declined")
    ]
    nulls = [c for c in values if not any(s.get("switch") for s in c["steps"])]
    sample = min(nulls, key=lambda c: digest([3401, c["offer"]["at"]]), default=None)
    chosen = failures[:1] + ([sample] if sample else []) + successes[:3] + values[:12]
    unique = {c["offer"]["at"]: c for c in chosen}
    for c in unique.values():
        if c is sample:
            c["null"] = True
        if failures and c is failures[0]:
            c["firstFailure"] = True
    return dict(
        mode=run["binding"]["mode"],
        gaps=run["gaps"],
        total=len(values),
        successes=len(successes),
        cases=list(unique.values()),
    )


def export(run, path):
    data = json.dumps(timeline(run), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    source = Path(__file__).with_name("pursuit_view.html").read_text()
    with path.open("x", encoding="utf8") as stream:
        stream.write(source.replace("{{data}}", data))
