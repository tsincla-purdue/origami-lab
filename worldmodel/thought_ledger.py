"""Downstream observer. No scores, learning or policy decisions read these data."""

from collections import Counter
from copy import deepcopy
import random

import numpy as np

from .autobiography import CHANNELS, CONFIG as MEMORY, cue_index, distances, gaps
from .thought import CONFIG


def sensations(cue):
    return {k: cue[k].tolist() if cue[k] is not None else None for k in CHANNELS}


def path_distances(cue, records, cache):
    """Run the ordinary matcher once over a common reference, retaining infinite gaps."""
    ids = tuple(m["id"] for m in records)
    if not ids or (cue["context"] is None and cue["sight"] is None):
        return {}
    if cache.get("ids") != ids:
        starts = np.cumsum([0] + [len(m["path"]) for m in records[:-1]])
        cache.update(ids=ids, starts=starts, index=cue_index([p["cue"] for m in records for p in m["path"]]))
    minima = np.minimum.reduceat(gaps(cue, cache["index"]), cache["starts"])
    return dict(zip(ids, minima.tolist(), strict=True))


def cue_history(decision, sheet, checks):
    """A single positive suffices. A negative requires the entire applicable window."""
    expected = range(max(sheet, decision - MEMORY["duration"]), decision)
    missing = [t for t in expected if checks.get(t) is None]
    matches = [t for t in expected if checks.get(t) is True]
    return dict(
        matched=True if matches else None if missing or not expected else False,
        expected=len(expected),
        checked=len(expected) - len(missing),
        missing=missing,
        matches=matches,
    )


def reference(cue, item):
    target = sensations(item["target"])
    return dict(
        id=item["id"],
        sheet=item["sheet"],
        target=target,
        initial=distances(cue, target),
        comparable=0,
        partial=False,
        complete=False,
    )


def control(cue, item, pool, now):
    base = reference(cue, item)
    tol = MEMORY["comparisonTolerance"]

    scores = path_distances(cue, list(pool.values()), {})
    broad = scores.get(item["id"])
    if broad is None or not np.isfinite(broad) or not base["initial"]:
        return None
    options = []
    for m in pool.values():
        distance = scores[m["id"]]
        if m["sheet"] == item["sheet"] or not np.isfinite(distance) or abs(distance - broad) > tol:
            continue
        if any((m["target"][k] is None) != (item["target"][k] is None) for k in CHANNELS):
            continue
        other = reference(cue, m)
        if other["initial"].keys() == base["initial"].keys() and all(
            abs(v - base["initial"][k]) <= tol for k, v in other["initial"].items()
        ):
            options.append(other)
    return random.Random(CONFIG["controlSeed"] + now).choice(options) if options else None


def observe(case, post):
    actual = distances(post, case["target"])
    near = MEMORY["near"]
    required = {k for k, x in case["target"].items() if x is not None}
    comparable = actual.keys() == required
    case["comparable"] += int(comparable)
    recovered = any(
        case["initial"].get(k, 0) > near
        and v <= near
        and case["initial"][k] - v >= MEMORY["progress"] - 1e-12
        for k, v in actual.items()
    )
    case["partial"] |= recovered
    case["complete"] |= recovered and comparable and max(actual.values()) <= near
    return actual


def outcome(case, reason):
    if not case:
        return "unmatched"
    if case["complete"]:
        return "complete"
    if case["partial"]:
        return "partial"
    if reason != "window":
        return "censored" if reason == "sheet" else "interrupted"
    if not case["comparable"] or len(case["initial"]) != sum(v is not None for v in case["target"].values()):
        return "insufficient"
    return "already-present" if max(case["initial"].values()) <= MEMORY["near"] else "miss"


def sustained(changes):
    return any(
        b["decision"] - a["decision"] > 1 and a["action"] != b["action"]
        for i, a in enumerate(changes)
        for b in changes[i + 1 :]
    )


class Observer:
    def __init__(self, saved=None):
        self.s = deepcopy(saved) if saved else dict(totals={}, thread=None, follow=[], lastAction=None)
        self.s.setdefault("history", [])
        self.matcher = {}
        self.close()

    def close(self):
        self.rows, self.finished, self.delta = [], [], Counter()

    def state(self):
        return deepcopy(self.s)

    def count(self, name, n=1):
        self.delta[name] += n
        self.s["totals"][name] = self.s["totals"].get(name, 0) + n

    def verify(self, logs):
        if len(logs) != len(self.rows):
            raise ValueError("Stage 3.3 capture length mismatch")
        for log, r in zip(logs, self.rows, strict=True):
            p = r["physical"]
            if (
                log.get("stage33") != dict(decision=r["decision"], **p)
                or log["selectedAction"] != p["actual"]
                or log["selectedIndex"] != p["index"]
            ):
                raise ValueError("Stage 3.3 selected action disagrees with verified bridge")

    def prepare(self, row, cue, pool, state):
        row["now"] = sensations(cue)
        t = row["decision"]
        f = row["before"].get("F")
        # Save only match decisions, never the source vectors. This includes future
        # foregrounds even when they are associates or absent from both slots.
        records = [m for m in state["pool"].values() if m["sheet"] < state["sheet"]]
        scores = path_distances(cue, records, self.matcher)
        self.checks = {i: d <= MEMORY["cutoff"] for i, d in scores.items() if np.isfinite(d)}
        # Keep the original strict test separate. With a present cue the
        # ordinary matcher rejects an incompatible hand mode (infinite gap).
        row["compatible"] = scores[f["id"]] <= MEMORY["cutoff"] if f and f["id"] in scores else None
        incoming = (row["incoming"] or {}).get("id")
        row["direct"] = bool(f and ("directAt" in f or f["id"] == incoming))

        # The first eligible baseline is the actual pre-choice cue one tick
        # after promotion. Keep this staged until that choice completes.
        self.baseline = None
        for follow in self.s["follow"]:
            if "initial" in follow["case"]:
                continue
            if follow["decision"] + 1 != t or follow["sheet"] != row["sheet"]:
                raise ValueError("Stage 3.3 baseline crossed a decision or sheet boundary")
            case = follow["case"]
            item = pool.get(case["id"])
            other = control(cue, item, pool, follow["decision"]) if item else None
            initial = distances(cue, case["target"])
            self.baseline = (follow, initial, other)
            row["baseline"] = dict(
                decision=t,
                promotion=follow["decision"],
                root=follow["root"],
                id=case["id"],
                initial=initial,
                other={k: other[k] for k in ("id", "sheet", "initial")} if other else None,
            )

        h = self.s["thread"]
        win = row["choice"]
        self.pending = None
        if (
            h
            and not h["registered"]
            and win
            and win["role"] == "A"
            and h["descent"]
            and incoming in (None, win["cue"])
            and win["cue"] == h["descent"]
        ):
            item = pool[win["cue"]]
            self.pending = dict(
                root=h["root"],
                decision=t,
                sheet=row["sheet"],
                case=dict(
                    id=item["id"],
                    sheet=item["sheet"],
                    target=sensations(item["target"]),
                    comparable=0,
                    partial=False,
                    complete=False,
                ),
                other=None,
                changes=[],
                lost=False,
                direct="directAt" in row["after"]["F"],
            )
            row["registration"] = dict(
                case=dict(id=item["id"], sheet=item["sheet"]),
                root=h["root"],
                direct=self.pending["direct"],
                directAt=row["after"]["F"].get("directAt"),
            )

    def finish_thread(self, reason, now):
        h = self.s["thread"]
        if h:
            self.count("threadsEnded")
            self.count("noPromotion", int(not h["promotions"]))
            self.count("unregistered", int(not h["registered"]))
            self.finished.append(
                dict(
                    root=h["root"],
                    duration=now - h["root"],
                    end=reason,
                    depth=h["depth"],
                    promotions=h["promotions"],
                    sheets=len(h["sheets"]),
                )
            )
            self.s["thread"] = None

    def resolve(self, follow, reason):
        changes = follow["changes"]
        strict = [x for x in changes if x["strict"]]
        result = dict(
            root=follow["root"],
            decision=follow["decision"],
            changes=len(changes),
            late=sum(x["decision"] - follow["root"] > MEMORY["duration"] for x in changes),
            sustained=sustained(changes),
            strict=sustained(strict),
            lost=follow["lost"],
            short=reason != "window",
            direct=follow["direct"],
            outcome=outcome(follow["case"], reason),
            control=outcome(follow["other"], reason),
        )
        for k in ("changes", "late", "sustained", "strict", "lost", "short", "direct"):
            self.count("registered/" + k, int(result[k]))
        for k in ("outcome", "control"):
            self.count(k + "/" + result[k])
        self.s["follow"].remove(follow)
        if self.rows:
            self.rows[-1].setdefault("resolution", []).append(result)

    def boundary(self, reason, now):
        self.pending = None
        self.baseline = None
        self.s["history"].clear()
        self.finish_thread(reason, now)
        self.s["lastAction"] = None
        for follow in list(self.s["follow"]):
            self.resolve(follow, reason)

    def commit(self, row, post):
        t, p, win = row["decision"], row["physical"], row["choice"]
        if self.baseline:
            follow, initial, other = self.baseline
            follow["case"]["initial"] = initial
            follow["other"] = other
            self.baseline = None
        history = self.s["history"]
        if p["changed"]:
            target = row["before"]["F"]["id"]
            row["recentCue"] = cue_history(t, row["sheet"], {i: checks.get(target) for i, checks in history})
            label = {True: "yes", False: "no", None: "unknown"}[row["recentCue"]["matched"]]
            self.count("recentMatch/" + label)
        history.append((t, self.checks))
        del history[: -MEMORY["duration"]]
        self.rows.append(row)
        row["post"] = sensations(post)
        self.count("ticks")
        self.count("quiet", int(not win))
        self.count("inactive", int(not row["before"]))
        self.count("blind", int(row["now"]["vision"] is None))
        self.count("random", int(p["random"]))
        self.count("forced", int(p["forced"]))
        row["repeatMotor"] = p["actual"] == self.s["lastAction"]
        self.s["lastAction"] = p["actual"]
        self.count("repeatMotor", int(row["repeatMotor"]))
        for k in ("cycle", "seed", "reminder", "overlap", "branch", "explore"):
            self.count(k, int(row[k]))
        for role, reason in row["dropped"].items():
            self.count(role + "/" + reason)
        f = row["before"].get("F")
        if f:
            origin = "promoted/" if f["depth"] else "seed/"
            self.count(origin + (p["reason"] or "eligible"))
            self.count(origin + "strength", p["strength"])
            self.count(origin + "age", f["age"])
            if p["changed"]:
                self.count(origin + ("live" if p["live"] else "shadow"))
        for prop in row["proposals"]:
            self.count(prop["question"] + "/proposed")
        if win:
            q = win["question"] + "/"
            self.count(q + ("learned" if row["learned"] else "repeat"))
            self.count(q + "rmsSum", row["rms"])
            self.count("distinctEndpoints", int(row["firstEndpoint"]))
            self.count("promotion" if win["role"] == "A" else "renewal" if win["role"] == "F" else "newLink")
        for follow in list(self.s["follow"]):
            target = follow["case"]["id"]
            same = bool(f and f["id"] == target and row["previousRoot"] == follow["root"])
            follow["lost"] |= not same
            follow["direct"] |= (row["incoming"] or {}).get("id") == target
            if same and p["changed"]:
                self.count("registered/missingCue", int(row["compatible"] is None))
                follow["changes"].append(
                    dict(
                        decision=t,
                        action=p["alternative"],
                        strict=not follow["direct"] and row["compatible"] is False,
                    )
                )
            row.setdefault("follow", []).append(
                dict(
                    root=follow["root"],
                    same=same,
                    direct=follow["direct"],
                    actual=observe(follow["case"], post),
                    control=observe(follow["other"], post) if follow["other"] else None,
                )
            )
            if t - follow["decision"] >= CONFIG["follow"]:
                self.resolve(follow, "window")
        if row["previousRoot"] != row["root"]:
            self.finish_thread("displaced" if row["seed"] else "expired", t)
        if row["seed"]:
            self.s["thread"] = dict(root=t, sheets=[], depth=0, registered=False, promotions=0, descent=None)
        h = self.s["thread"]
        if h:
            if row["incoming"] and row["incoming"]["id"] != h["descent"]:
                h["descent"] = None
            if win:
                h["descent"] = win["id"]
                h["promotions"] += int(win["role"] == "A")
            for v in row["after"].values():
                if v:
                    h["depth"] = max(h["depth"], v["depth"])
                    if v["sheet"] not in h["sheets"]:
                        h["sheets"].append(v["sheet"])
            if self.pending:
                self.count("registered")
                h["registered"] = True
                self.s["follow"].append(self.pending)
            if row["dropped"].get("F") == "evicted after feedback":
                self.finish_thread("evicted", t + 1)
        self.pending = None
