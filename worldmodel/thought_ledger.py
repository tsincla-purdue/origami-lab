"""Downstream observer. No scores, learning or policy decisions read these data."""

from collections import Counter
from copy import deepcopy
import random

import numpy as np

from .autobiography import CHANNELS, CONFIG as MEMORY, cue_index, distances, gaps
from .thought import CONFIG


def sensations(cue):
    return {k: cue[k].tolist() if cue[k] is not None else None for k in CHANNELS}


def cue_matches(cue, state, target, cache):
    records = [m for m in state["pool"].values() if m["sheet"] < state["sheet"]]
    if not records or (cue["context"] is None and cue["sight"] is None):
        return None
    # Ordinary matcher normalizes constant references over the entire prior pool.
    ids = tuple(m["id"] for m in records)
    if cache.get("ids") != ids:
        cache.update(ids=ids, index=cue_index([p["cue"] for m in records for p in m["path"]]))
    delta = gaps(cue, cache["index"])
    offset = 0
    for m in records:
        end = offset + len(m["path"])
        if m["id"] == target:
            return bool(delta[offset:end].min() <= MEMORY["cutoff"])
        offset = end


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

    def context(m):
        return min(1.0, float(gaps(cue, cue_index([p["cue"] for p in m["path"]])).min()))

    broad = context(item)
    options = []
    for m in pool.values():
        if m["sheet"] == item["sheet"] or any(
            (m["target"][k] is None) != (item["target"][k] is None) for k in CHANNELS
        ):
            continue
        other = reference(cue, m)
        if (
            other["initial"]
            and all(abs(v - base["initial"][k]) <= tol for k, v in other["initial"].items())
            and abs(context(m) - broad) <= tol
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
        row["compatible"] = cue_matches(cue, state, f["id"], self.matcher) if f else None
        h = self.s["thread"]
        win = row["choice"]
        self.pending = None
        if (
            h
            and not h["registered"]
            and win
            and win["role"] == "A"
            and h["descent"]
            and not row["incoming"]
            and win["cue"] == h["descent"]
        ):
            item = pool[win["cue"]]
            self.pending = dict(
                root=h["root"],
                decision=t,
                case=reference(cue, item),
                other=control(cue, item, pool, t),
                changes=[],
                lost=False,
                direct=False,
            )
            row["registration"] = {
                k: {a: b for a, b in v.items() if a != "target"} if v else None
                for k, v in self.pending.items()
                if k in ("case", "other")
            }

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
        self.finish_thread(reason, now)
        self.s["lastAction"] = None
        for follow in list(self.s["follow"]):
            self.resolve(follow, reason)

    def commit(self, row, post):
        t, p, win = row["decision"], row["physical"], row["choice"]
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
        for k in ("cycle", "seed", "reminder", "branch", "explore"):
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
            if row["incoming"]:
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
