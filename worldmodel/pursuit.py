"""Stage 3.4. One committed association, no search, motor memory or private draws."""

from copy import deepcopy

import numpy as np

from .thought import CONFIG as THOUGHT
from .thought import channels, endpoint

MODES = ("observe", "ordinary", "one", "persistent", "guided")
RULES = dict(
    schema=1,
    near=0.08,
    progress=0.06,
    wait=8,
    stall=16,
    missing=32,
    errors=2,
    recent=3,
    window=64,
    floor=0.01,
    quantile=0.90,
    scales=THOUGHT["scales"],
)


def distance(a, b, channel):
    """Unclipped, including for batches of candidate forecasts."""
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return np.sqrt(np.mean(delta**2, axis=-1)) / RULES["scales"][channel]


def rank(scores, forecasts, x, target, channel, delta):
    before = float(distance(x, target, channel))
    predicted = distance(forecasts, target, channel)
    gains = before - predicted
    best = float(gains.max())
    preferred = gains >= best - delta
    index = int(np.argmax(np.where(preferred, scores, -np.inf)))
    return index, dict(
        before=before,
        best=best,
        delta=delta,
        flat=bool(preferred.all()),
        setback=best < 0,
        preferred=int(preferred.sum()),
        predicted=float(predicted[index]),
        gain=float(gains[index]),
        baseGain=float(gains[np.argmax(scores)]),
    )


def arrival(baseline, actual):
    if actual is not None and actual <= RULES["near"]:
        return "realized" if baseline - actual >= RULES["progress"] - 1e-12 else "weak"


def empty_thread():
    return dict(root=None, descent=None, registered=False)


def promotion(thread, row):
    """Consume first registration per root, even when disqualified or busy."""
    if thread["root"] != row["root"]:
        thread.update(empty_thread(), root=row["root"])
    incoming = (row["incoming"] or {}).get("id")
    choice = row["choice"]
    if incoming and incoming != thread["descent"]:
        thread["descent"] = None
    if not choice:
        return
    register = not thread["registered"] and choice["role"] == "A" and choice["cue"] == thread["descent"]
    thread["descent"] = choice["id"]
    if register:
        thread["registered"] = True
        q = row["after"]["F"]
        question = q["origin"]  # The earlier P -> Q link, never the promoting Q -> R link.
        return dict(
            root=row["root"],
            at=row["decision"],
            id=q["id"],
            end=q["end"],
            sheet=q["sheet"],
            question=question,
            channel=channels(question)[1],
            directAt=q.get("directAt"),
        )


def check(p, post, t, thresholds):
    """Only the first visible consequence consumes an outstanding expectation."""
    k = p["channel"]
    sealed = p.get("forecast")
    if not sealed or post[k] is None:
        return
    p.pop("forecast")
    y = post[k]
    horizon = "touch" if k == "touch" else "direct" if t == sealed["at"] else "return"
    error = float(distance(sealed["y"], y, k))
    actual = float(distance(y, p["target"], k))
    predicted = float(distance(sealed["y"], p["target"], k))
    large = error > thresholds[horizon]
    p["errors"] = (p["errors"] + [large])[-RULES["recent"] :]
    p["checks"] += 1
    credit = p["record"] - actual >= p["delta"] - 1e-12
    if credit:
        p.update(record=actual, stale=0)
    else:
        p["stale"] += 1
    return dict(
        at=sealed["at"],
        horizon=horizon,
        error=error,
        threshold=thresholds[horizon],
        persistence=float(distance(sealed["x"], y, k)),
        predicted=predicted,
        actual=actual,
        expectedGain=sealed["before"] - predicted,
        gain=sealed["before"] - actual,
        excess=predicted - actual,
        large=large,
        credit=credit,
    )


class Pursuit:
    """Stage selection until physical feedback. No policy reads from the scientific observer."""

    def __init__(self, binding, now, saved=None):
        self.binding = binding
        self.mode = binding["mode"]
        self.cal = binding["calibration"]
        self.s = deepcopy(saved) if saved else dict(now=now, thread=empty_thread(), focus=None, started=False)
        if self.s["now"] != now:
            raise ValueError("Stage 3.4 decision clock mismatch")
        self.pending = None

    def state(self):
        if self.pending is not None:
            raise ValueError("Uncommitted pursuit proposal")
        return deepcopy(self.s)

    def boundary(self, reason):
        self.pending = None
        p = self.s["focus"]
        self.s.update(thread=empty_thread(), focus=None)
        if p:
            return dict(at=p["at"], phase=p["phase"], end=reason, decision=self.s["now"])

    def choose(self, t, incoming, items, current, forecasts, scores, actions, full, override):
        if self.pending is not None or t != self.s["now"]:
            raise ValueError("Duplicate or out-of-order pursuit proposal")
        p = deepcopy(self.s["focus"])
        event = {}
        self.pending = (p, event)
        if p is None:
            return full
        k, source = p["channel"], items.get(p["id"])
        base = int(np.argmax(scores))
        event.update(
            at=p["at"],
            phase=p["phase"],
            channel=k,
            id=p["id"],
            base=actions[base],
            full=actions[full],
            override=override,
            age=t - p["at"],
        )
        if incoming == p["id"]:
            event["end"] = "reminder"
        elif source is None or endpoint(source) != p["end"]:
            event["end"] = "evicted"
        if "end" in event:
            return full

        waiting = p["phase"] == "waiting"
        x = current[k]
        if x is not None:
            event["before"] = float(distance(x, p["target"], k))
            if waiting and event["before"] <= RULES["near"]:
                event["end"] = "present"
                return full
        if override or x is None or k not in forecasts or not np.isfinite(forecasts[k]).all():
            event["yield"] = override or ("blind" if x is None else "unavailable")
            return full if waiting or override else base

        delta = self.cal["delta"].get(k)
        if delta is None and self.mode != "observe":
            event["end"] = "unsupported"
            return full
        chosen, info = rank(scores, forecasts[k], x, p["target"], k, delta or RULES["floor"])
        event.update(info)
        if waiting:
            event["opportunity"] = True
            if self.mode == "observe":
                event["end"] = "observed"
                return full
            if info["best"] <= delta:
                event["end"] = "declined"
                return full
            event["start"] = True
            p.update(
                phase="active",
                baseline=info["before"],
                record=info["before"],
                delta=delta,
                checks=0,
                stale=0,
                missing=0,
                errors=[],
                start=t,
            )
            if self.mode == "ordinary":
                event["end"] = "ordinary"
                return full

        event.update(
            applied=True,
            switch=actions[chosen] != actions[base],
            changedFull=actions[chosen] != actions[full],
        )
        p["forecast"] = dict(at=t, x=x.tolist(), before=info["before"])
        return chosen

    def seal(self, predictions):
        p, event = self.pending
        if event.get("applied") or event.get("opportunity"):
            y = predictions[p["channel"]]
            if event.get("applied"):
                p["forecast"]["y"] = y
            event["predicted"] = float(distance(y, p["target"], p["channel"]))
            event["gain"] = event["before"] - event["predicted"]

    def commit(self, row, post, pool):
        if self.pending is None or row["decision"] != self.s["now"]:
            raise ValueError("Unpaired pursuit feedback")
        p, event = self.pending
        self.pending = None
        t = row["decision"]
        self.s["now"] += 1
        if event.get("start"):
            self.s["started"] = True
        if p:
            k = p["channel"]
            actual = None if post[k] is None else float(distance(post[k], p["target"], k))
            event.update(actual=actual, evicted=p["id"] not in pool)
            ends = []
            if "end" in event:
                ends.append(event["end"])
            elif p["phase"] == "waiting":
                if actual is not None and actual <= RULES["near"]:
                    ends.append("present")
                if t - p["at"] >= RULES["wait"]:
                    ends.append("expired")
            else:
                resolved = check(p, post, t, self.cal["thresholds"])
                p["missing"] = 0 if resolved else p["missing"] + 1
                event.update(
                    check=resolved,
                    checks=p["checks"],
                    record=p["record"],
                    stale=p["stale"],
                    missing=p["missing"],
                    errors=list(p["errors"]),
                    baseline=p["baseline"],
                )
                reached = arrival(p["baseline"], actual)
                if reached:
                    ends.append(reached)
                if resolved and sum(p["errors"]) >= RULES["errors"]:
                    event["failure"] = True
                    if self.mode == "guided":
                        ends.append("prediction")
                if p["stale"] >= RULES["stall"]:
                    ends.append("stalled")
                if p["missing"] >= RULES["missing"]:
                    ends.append("insufficient")
                if self.mode == "one":
                    ends.append("one")
            if event["evicted"] and "evicted" not in ends:
                ends.append("evicted")
            if ends:
                event.update(end=ends[0], conditions=ends)
        busy = p is not None
        if "end" in event:
            p = None
        offer = promotion(self.s["thread"], row)
        if offer:
            source = pool.get(offer["id"])
            trial = self.binding["sheet"]
            if offer["directAt"] is not None:
                status = "collision"
            elif source is None or endpoint(source) != offer["end"]:
                status = "evicted"
            elif busy:
                status = "busy"
            elif trial is not None and (row["sheet"] != trial or self.s["started"]):
                status = "suppressed"
            else:
                status = "waiting"
                k = offer["channel"]
                p = dict(offer, phase=status, target=source["target"][k].tolist())
                if post[k] is not None and distance(post[k], p["target"], k) <= RULES["near"]:
                    status, p = "present", None
            event["offer"] = dict(offer, status=status)
        self.s["focus"] = p
        return event
