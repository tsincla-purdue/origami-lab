"""Downstream measurements only. The hand cannot see these windows or controls."""

from collections import Counter
from copy import deepcopy

from .autobiography import CONFIG as MEMORY
from .pursuit import RULES, arrival, distance
from .thought import digest
from .thought_ledger import control, cue_history, sensations


def reference(item, cue, k):
    target = sensations(item["target"])
    return dict(
        id=item["id"], sheet=item["sheet"], target=target, baseline=float(distance(cue[k], target[k], k))
    )


def observe(case, post, k):
    if not case or post[k] is None:
        return None
    distances = {
        key: float(distance(post[key], v, key))
        for key, v in case["target"].items()
        if v is not None and post[key] is not None
    }
    available = sum(v is not None for v in case["target"].values())
    reached = case["baseline"] > RULES["near"] and arrival(case["baseline"], distances[k]) == "realized"
    return dict(
        distance=distances[k],
        gain=case["baseline"] - distances[k],
        realized=reached,
        full=reached and len(distances) == available and max(distances.values()) <= RULES["near"],
    )


class Evidence:
    def __init__(self, saved=None):
        self.s = deepcopy(saved) if saved else dict(windows=[], samples={})
        self.pending = None
        self.totals, self.boundaries = Counter(), []

    def boundary(self, reason, decision, exit_event):
        self.boundaries.append(
            dict(
                reason=reason,
                decision=decision,
                exit=exit_event,
                windows=[w["start"] for w in self.s["windows"]],
                censored=list(self.s["samples"]),
            )
        )
        if exit_event:
            self.totals["end/" + reason] += 1
        self.pending = None
        self.s.update(windows=[], samples={})

    def seal(self, pursuit, row, cue, pool, predictions, observer):
        p, event = pursuit.pending
        t = row["decision"]
        window, samples, detail = None, {}, {}
        if p:
            detail["foreground"] = (row["before"].get("F") or {}).get("id") == p["id"] and (
                row["previousRoot"] == p["root"]
            )
            if event.get("applied"):
                detail["recentCue"] = cue_history(
                    t, row["sheet"], {d: checks.get(p["id"]) for d, checks in observer.s["history"]}
                )
                detail["currentCue"] = observer.checks.get(p["id"])
            k = p["channel"]
            if event.get("opportunity") or event.get("applied"):
                detail.update(target=p["target"], expected=predictions[k])
            elif p.get("forecast") and k in predictions:
                detail["revision"] = float(distance(predictions[k], p["target"], k))
            if event.get("start"):
                item = pool[p["id"]]
                # Keep the legacy hand mode, mask and broad-cue tests. Also
                # require genuinely comparable unclipped distance in the pursued channel.
                candidates = {
                    i: m
                    for i, m in pool.items()
                    if m["target"][k] is not None
                    and (initial := distance(cue[k], m["target"][k], k)) > RULES["near"]
                    and abs(initial - p["baseline"]) <= MEMORY["comparisonTolerance"]
                }
                other = control(cue, item, candidates, t)
                window = dict(
                    start=t,
                    channel=k,
                    case=reference(item, cue, k),
                    other=reference(pool[other["id"]], cue, k) if other else None,
                )
                detail["matched"] = (
                    {a: b for a, b in window["other"].items() if a != "target"} if other else None
                )

        # Only the actually selected free-play action supplies calibration evidence.
        physical = row["physical"]
        if pursuit.mode == "observe" and physical["reason"] not in ("recall", "random", "forced"):
            for k, y in predictions.items():
                if cue[k] is not None and k not in self.s["samples"]:
                    samples[k] = dict(at=t, x=cue[k].tolist(), y=y)
                    if event.get("opportunity") and p["channel"] == k:
                        samples[k]["target"] = p["target"]
        detail["forecastHash"] = digest(predictions)
        self.pending = window, samples, detail

    def commit(self, row, event, post):
        t = row["decision"]
        window, samples, detail = self.pending
        self.pending = None
        detail["outcomeHash"] = digest(sensations(post))
        self.s["samples"].update(samples)
        for k, sample in list(self.s["samples"].items()):
            if post[k] is None:
                continue
            self.s["samples"].pop(k)
            horizon = "touch" if k == "touch" else "direct" if t == sample["at"] else "return"
            result = dict(
                at=sample["at"],
                error=float(distance(sample["y"], post[k], k)),
                persistence=float(distance(sample["x"], post[k], k)),
            )
            if "target" in sample:
                result.update(
                    predicted=float(distance(sample["y"], sample["target"], k)),
                    actual=float(distance(post[k], sample["target"], k)),
                )
            detail.setdefault("samples", {})[horizon] = result
        if window:
            self.s["windows"].append(window)
        incoming = (row["incoming"] or {}).get("id")
        for w in list(self.s["windows"]):
            k = w["channel"]
            detail.setdefault("follow", []).append(
                dict(
                    start=w["start"],
                    reminder=incoming == w["case"]["id"],
                    otherReminder=w["other"] is not None and incoming == w["other"]["id"],
                    case=observe(w["case"], post, k),
                    other=observe(w["other"], post, k),
                )
            )
            if t - w["start"] + 1 >= RULES["window"]:
                self.s["windows"].remove(w)
        if event.get("check") or event.get("opportunity") and event["actual"] is not None:
            detail["observed"] = post[event["channel"]].tolist()
        if "offer" in event:
            self.totals["offer/" + event["offer"]["status"]] += 1
        for key in ("end", "yield"):
            if key in event:
                self.totals[key + "/" + event[key]] += 1
        for key in ("start", "opportunity", "applied", "switch", "changedFull", "check", "failure"):
            if event.get(key):
                self.totals[key] += 1
        row["pursuit"] = dict(event, **detail)
