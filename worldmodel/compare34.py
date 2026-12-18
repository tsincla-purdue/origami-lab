"""Paired 64-choice contrasts. No action after the measurement window can earn a return."""

from collections import Counter

from .pursuit import MODES, RULES
from .thought import digest

ARMS = MODES[1:]
PAIRS = (("guided", "persistent"), ("persistent", "one"), ("one", "ordinary"))


def outcome(rows, start, key):
    hits, missing, reminders, after, values = [], [], [], [], []
    unavailable = []
    released = None
    other = rows.get(start, {}).get("pursuit", {}).get("matched")
    for t in range(start, start + RULES["window"]):
        p = rows.get(t, {}).get("pursuit", {})
        entry = next((f for f in p.get("follow", []) if f["start"] == start), None)
        if entry is None:
            missing.append(t)
            continue
        reminder = entry["reminder"]
        if key == "other":
            # Before separate reminder bits, the ordinary incoming ID was archived.
            incoming = (rows[t].get("incoming") or {}).get("id")
            reminder = entry.get("otherReminder", other is not None and incoming == other["id"])
        if reminder:
            reminders.append(t)
        value = entry[key]
        if value is None:
            unavailable.append(t)
        else:
            values.append(value)
            if value["realized"]:
                hits.append(t)
                if released is not None or p.get("end") == "reminder":
                    after.append(t)
        if p.get("end") and released is None:
            released = t
    return dict(
        hit=True if hits else None if missing or not values else False,
        observedReturns=len(hits),
        unavailable=unavailable,
        missing=missing,
        reminders=reminders,
        release=released,
        first=next(iter(hits), None),
        afterRelease=after,
        bestGain=max((v["gain"] for v in values), default=None),
        full=any(v["full"] for v in values),
        comparable=len(values),
    )


def execution(row):
    """Include motor coordinates and the seals of the actual action, not the candidate table."""
    event = row["pursuit"]
    if not event.get("forecastHash") or not event.get("outcomeHash"):
        raise ValueError("Missing executed forecast or consequence")
    return row["physical"]["actual"], event["forecastHash"], event["outcomeHash"]


def verify_start(rows, start):
    ordinary = rows["ordinary"][start]
    full = ordinary["pursuit"]["full"]
    if ordinary["pursuit"].get("applied") or ordinary["physical"]["actual"] != full:
        raise ValueError("Ordinary did not execute its Full choice")
    expected = execution(rows["guided"][start])
    guided = rows["guided"][start]["pursuit"]
    for arm in ("guided", "persistent", "one"):
        row = rows[arm][start]
        event = row["pursuit"]
        if (
            event.get("applied") is not True
            or execution(row) != expected
            or any(
                event.get(key) != guided.get(key) for key in ("expected", "predicted", "observed", "actual")
            )
        ):
            raise ValueError(f"{arm} did not share the first priority action, forecast and consequence")
    if expected[0] == full and execution(ordinary) != expected:
        raise ValueError("Ordinary disagrees despite executing the same action")


def pair(runs):
    common = [{k: v for k, v in run["binding"].items() if k != "mode"} for run in runs.values()]
    if len(set(map(digest, common))) != 1 or common[0]["sheet"] is None:
        raise ValueError("Pair only preselected copies with identical parent, sheet, plan and calibration")
    b = common[0]
    sheet = b["sheet"]
    clocks = [[i for e in run["episodes"] for i in e["stage34"]["starts"]] for run in runs.values()]
    if any(c != clocks[0] for c in clocks) or len(clocks[0]) > 1:
        raise ValueError("Branches disagree on the first qualifying start")
    start = next(iter(clocks[0]), None)
    stop = min(sheet + b["length"], b["stop"])
    rows = {arm: {r["decision"]: r for r in run["rows"]} for arm, run in runs.items()}
    # A truncated follow-up is missing evidence. Conflicting schedules invalidate the pair.
    schedules = {}
    for run in runs.values():
        for episode in run["episodes"]:
            seed = episode["retinalScheduleSeed"]
            if schedules.setdefault(episode["episode"], seed) != seed:
                raise ValueError("Different future sensory schedules")
    for t in range(b["first"], start if start is not None else stop):
        if any(t not in data for data in rows.values()) or len({digest(v[t]) for v in rows.values()}) != 1:
            raise ValueError(f"Unverified common prefix at {t}")
    result = dict(
        sheet=sheet, start=start, parent=b["parent"], eligible=False, funnel={a: Counter() for a in ARMS}
    )
    for arm, data in rows.items():
        for r in data.values():
            if r["sheet"] == sheet:
                p = r["pursuit"]
                if "offer" in p:
                    result["funnel"][arm][p["offer"]["status"]] += 1
                if "yield" in p and p["phase"] == "waiting":
                    result["funnel"][arm]["wait/" + p["yield"]] += 1
                if p.get("opportunity"):
                    result["funnel"][arm]["opportunity"] += 1
    if start is None:
        return result
    if not sheet <= start < stop or any(start not in data for data in rows.values()):
        raise ValueError("Missing or invalid shared decision")
    signatures = {
        digest(
            [
                data[start]["pursuit"][k]
                for k in ("decisionHash", "at", "id", "channel", "before", "target", "matched")
            ]
        )
        for data in rows.values()
    }
    if len(signatures) != 1 or not all(data[start]["pursuit"].get("start") for data in rows.values()):
        raise ValueError("Candidate forecasts, RNG, control or target disagree at the shared decision")
    verify_start(rows, start)
    result["matched"] = rows["ordinary"][start]["pursuit"]["matched"]
    if result["matched"] and result["matched"]["baseline"] <= RULES["near"]:
        # A control from a pre-revision archive cannot be rematched using future evidence.
        result["excludedNearControl"] = result["matched"]
        result["matched"] = None
    if start + RULES["window"] > stop:
        return result
    result["eligible"] = True
    result["arms"] = {
        a: dict(
            target=outcome(v, start, "case"),
            control=outcome(v, start, "other") if result["matched"] else None,
        )
        for a, v in rows.items()
    }
    result["firstDifference"] = {}
    result["differenceGaps"] = {}
    for a, b in PAIRS:
        for t in range(start, start + RULES["window"]):
            if t not in rows[a] or t not in rows[b]:
                result["differenceGaps"][a] = t
                break
            if rows[a][t]["physical"]["actual"] != rows[b][t]["physical"]["actual"]:
                result["firstDifference"][a] = t
                break
    result["prefixVerified"] = True
    for t in range(start, start + RULES["window"]):
        if any(
            t not in rows[a] or not rows[a][t]["pursuit"].get(field)
            for a in ("guided", "persistent")
            for field in ("forecastHash", "outcomeHash")
        ):
            result["prefixVerified"] = False
            result["prefixGap"] = t
            break
        g, p = (rows[a][t] for a in ("guided", "persistent"))
        if execution(g) != execution(p):
            raise ValueError("Persistent arms diverged before prediction could separate them")
        event = g["pursuit"]
        if event.get("end") == "prediction" and not p["pursuit"].get("end"):
            result["errorExit"] = dict(
                decision=t, credit=event["check"]["credit"], betterThanExpected=event["check"]["excess"] > 0
            )
            break
    return result


def contrast(pairs, a, b):
    counts = Counter(wins=0, losses=0, both=0, neither=0)
    low = high = 0
    unresolved = []
    for pair in pairs:
        x, y = (pair["arms"][k]["target"]["hit"] for k in (a, b))
        low += int(bool(x)) - int(y is not False)
        high += int(x is not False) - int(bool(y))
        if None in (x, y):
            unresolved.append(pair["sheet"])
        else:
            counts["both" if x and y else "wins" if x else "losses" if y else "neither"] += 1
    n = len(pairs)
    result = dict(
        counts,
        n=n,
        unresolved=unresolved,
        bounds=[low / n, high / n] if n else None,
        difference=low / n if n and low == high else None,
        changed=sum(a in p["firstDifference"] for p in pairs),
        incomplete=[p["sheet"] for p in pairs if a in p.get("differenceGaps", {})],
    )
    if a == "guided":
        result["incompletePrefix"] = [p["sheet"] for p in pairs if "prefixGap" in p]
    return result


def compare(roots):
    from .report34 import read, summary

    pairs, quality = [], []
    calibration = None
    seen = set()
    for root in roots:
        paths = [root / mode for mode in ARMS]
        if any(p.samefile(q) for i, p in enumerate(paths) for q in paths[i + 1 :]) or len(
            {(p / "lifetime.sqlite3").stat().st_ino for p in paths}
        ) != len(paths):
            raise ValueError("Copies share a ledger")
        runs = dict(zip(ARMS, map(read, paths), strict=True))
        for arm, run in runs.items():
            binding = run["binding"]
            calibration = calibration or binding["fingerprint"]
            if binding["mode"] != arm or binding["fingerprint"] != calibration:
                raise ValueError("Wrong arm or mixed calibration")
        result = pair(runs)
        key = result["parent"], result["sheet"]
        if key in seen:
            raise ValueError("Repeated paired sheet")
        seen.add(key)
        pairs.append(result)
        quality.append({a: summary(r) for a, r in runs.items()})
    eligible = [p for p in pairs if p["eligible"]]
    return dict(
        pairs=pairs,
        quality=quality,
        calibration=calibration,
        contrasts={a + "/" + b: contrast(eligible, a, b) for a, b in PAIRS},
    )
