"""Paired 64-choice contrasts. No action after the measurement window can earn a return."""

from collections import Counter

from .pursuit import MODES, RULES
from .thought import digest

ARMS = MODES[1:]
PAIRS = (("guided", "persistent"), ("persistent", "one"), ("one", "ordinary"))


def outcome(rows, start, key):
    hits, missing, reminders, after, values = [], [], [], [], []
    released = None
    for t in range(start, start + RULES["window"]):
        p = rows.get(t, {}).get("pursuit", {})
        entry = next((f for f in p.get("follow", []) if f["start"] == start), None)
        if entry is None:
            missing.append(t)
            continue
        if entry["reminder"]:
            reminders.append(t)
        value = entry[key]
        if value:
            values.append(value)
            if value["realized"]:
                hits.append(t)
                if released is not None or p.get("end") == "reminder":
                    after.append(t)
        if p.get("end") and released is None:
            released = t
    return dict(
        hit=True if hits else None if missing else False,
        missing=missing,
        reminders=reminders,
        release=released,
        first=next(iter(hits), None),
        afterRelease=after,
        bestGain=max((v["gain"] for v in values), default=None),
        full=any(v["full"] for v in values),
        comparable=len(values),
    )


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
    schedules = [[(e["episode"], e["retinalScheduleSeed"]) for e in run["episodes"]] for run in runs.values()]
    if any(s != schedules[0] for s in schedules):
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
    if len(signatures) != 1:
        raise ValueError("Candidate forecasts, RNG, control or target disagree at the shared decision")
    result["matched"] = rows["ordinary"][start]["pursuit"]["matched"]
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
    for a, b in PAIRS:
        for t in range(start, start + RULES["window"]):
            if t not in rows[a] or t not in rows[b]:
                break
            if rows[a][t]["physical"]["actual"] != rows[b][t]["physical"]["actual"]:
                result["firstDifference"][a] = t
                break
    for t in range(start, start + RULES["window"]):
        if any(t not in rows[a] for a in ("guided", "persistent")):
            result["prefixGap"] = t
            break
        g, p = (rows[a][t] for a in ("guided", "persistent"))
        if any(g["pursuit"][k] != p["pursuit"][k] for k in ("forecastHash", "outcomeHash")) or (
            g["physical"]["actual"] != p["physical"]["actual"]
        ):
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
    return dict(
        counts,
        n=n,
        unresolved=unresolved,
        bounds=[low / n, high / n] if n else None,
        difference=low / n if n and low == high else None,
        changed=sum(a in p["firstDifference"] for p in pairs),
    )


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
