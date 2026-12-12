"""One-way observation of recalls. No policy draws, viewer rows or retention dependencies."""

from collections import Counter
from copy import deepcopy

TRIGGERS = ("spontaneous", "associative")
OUTCOMES = ("complete", "partial", "maintenance", "miss", "insufficient")


def summary(counts):
    c = Counter(counts)
    active = c["activations"] - c["ended"]
    if active not in (0, 1) or sum(c["outcome/" + key] for key in OUTCOMES) != c["ended"]:
        raise ValueError("Recall accounting does not reconcile")
    for key in (
        "eligible",
        "activations",
        "ended",
        "matched",
        "unmatched",
        "censored",
        "duration",
        "incompleteBaseline",
        "insufficientObservations",
        "intermediatePartial",
        *("outcome/" + v for v in OUTCOMES),
    ):
        c.setdefault(key, 0)
    return dict(
        **c, active=active, perThousandEligible=1000 * c["activations"] / c["eligible"] if c["eligible"] else None
    )


def measure(c, name, value):
    c[name + "/sum"] += value
    c[name + "/n"] += 1


class Ledger:
    def __init__(self, arm, saved=None):
        self.arm = arm
        self.totals = {k: Counter(saved["totals"][k] if saved else {}) for k in TRIGGERS}
        self.delta = {k: Counter(saved["delta"][k] if saved else {}) for k in TRIGGERS}
        self.other = deepcopy(saved["comparison"]) if saved else None
        self.pending = deepcopy(saved["pending"]) if saved else {}

    def state(self):
        return dict(
            delta={k: dict(v) for k, v in self.delta.items()},
            totals={k: dict(v) for k, v in self.totals.items()},
            comparison=deepcopy(self.other),
            pending=deepcopy(self.pending),
        )

    def close_episode(self):
        """Called once while constructing the verified generation and its ledger row."""
        result = {}
        for kind, delta in self.delta.items():
            self.totals[kind].update(delta)
            summary(self.totals[kind])
            result[kind] = dict(delta)
            delta.clear()
        return result

    def activate(self, a, m):
        c = self.delta[a["kind"]]
        c["activations"] += 1
        c["source/" + m.get("kind", "unknown")] += 1
        c["target/" + a["modality"]] += 1
        flags = [p.get("flags", {}) for p in m["path"]]
        for key in (
            "native",
            "social",
            "personal",
            "personalOnly",
            "shadow",
            "shared",
            "personalSetup",
            "socialSetup",
        ):
            if any(f.get(key) for f in flags):
                c["source/" + key] += 1
        for key in ("priorSocial", "priorPersonal"):
            if flags and flags[0].get(key):
                c["source/" + key] += 1
        if any(not f for f in flags):
            c["source/unknown"] += 1
        for k in a["present"]:
            c[k + "/alreadyPresent"] += 1
        for k in a["missingBaseline"]:
            c[k + "/noBaseline"] += 1
        c["incompleteBaseline"] += int(bool(a["missingBaseline"]))
        for k, v in a["initial"].items():
            measure(c, k + "/initial", v)

    def freeze(self, other):
        if other:
            self.other = deepcopy(other)
            self.other["best"] = other["initial"].copy()

    def comparison(self):
        if self.other:
            return deepcopy({k: v for k, v in self.other.items() if k != "target"})

    def choice(self, a, decision, flags, row):
        c = self.delta[a["kind"]]
        c["decisions"] += 1
        for key, flag in flags.items():
            if flag:
                c["return/" + key] += 1
        c["return/overlap"] += int(flags["personal"] and not flags["personalOnly"])
        c["random"] += int(row["random"])
        first, motor, full = [w["index"] for w in row["winners"]]
        live = {"control": first, "motor": motor, "full": full}[self.arm]
        action = row["actual"]
        if row["random"]:
            c["randomDifferentFromOrdinary"] += int(first != action["index"])
        c["shadowOffers" if self.arm == "control" else "liveOffers"] += len(row["offers"])
        if not row["random"]:
            c["ranked"] += 1
            c["ordinaryToLive"] += int(first != live)
            c["shadowMovement" if self.arm == "control" else "liveMovement"] += int(first != motor)
            c["liveConsequence" if self.arm == "full" else "shadowConsequence"] += int(motor != full)
            c["ordinaryToFull"] += int(first != full)
        for k, pred in action["forecast"].items():
            c[k + "/predictions"] += 1
            before = row["before"][k]
            if k == "vision":
                self.pending[decision] = (a["kind"], pred, before)
            elif k in row["observed"]:
                c[k + "/resolved"] += 1
                c[k + "/directionAgrees"] += int((pred < before) == (row["observed"][k] < before))

    def resolve(self, decision, value=None):
        pending = self.pending.pop(decision, None)
        if pending:
            kind, pred, before = pending
            c = self.delta[kind]
            if value is None:
                c["vision/censored"] += 1
            else:
                c["vision/resolved"] += 1
                c["vision/directionAgrees"] += int((pred < before) == (value < before))

    def end(self, a, reason, duration):
        c = self.delta[a["kind"]]
        c["ended"] += 1
        c["termination/" + reason] += 1
        c["outcome/" + a["outcome"]] += 1
        c[a["modality"] + "/" + a["outcome"]] += 1
        c["duration"] += duration
        c["censored"] += int(reason not in ("return", "stalled", "expired"))
        c["insufficientObservations"] += int(not a["comparable"])
        c["intermediatePartial"] += int(a["hadPartial"])
        c["matched" if self.other else "unmatched"] += 1
        if a["outcome"] == "complete":
            recovered = a["matches"][-1]["channels"]
            c["completedBy/" + ("joint" if len(recovered) == 2 else recovered[0])] += 1
        for k in a["channels"]:
            samples = a["samples"].get(k, 0)
            c[k + "/observations"] += samples
            c[k + "/missing"] += duration - samples
            c[k + "/recovered"] += int(k in a["recovered"])
            if not samples:
                c[k + "/unobserved"] += 1
                continue
            measure(c, k + "/best", a["best"][k])
            measure(c, k + "/final", a["final"][k])
            if k not in a["initial"]:
                continue
            progress = a["initial"][k] - a["best"][k]
            measure(c, k + "/progress", progress)
            if self.other and k in self.other["initial"]:
                measure(c, k + "/pairedProgress", progress)
                measure(c, k + "/comparisonProgress", self.other["initial"][k] - self.other["best"][k])
        self.other = None
