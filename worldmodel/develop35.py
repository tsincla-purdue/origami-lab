"""Checkpointed inspection loop from Clydie-35-Grow, for the verified continuation only."""

import base64
import gzip
import hashlib
from collections import Counter

import torch
from .inspection import Acquisition, InspectionModel, EXTENT, COST, EXPLORE
from .lifetime_store import atomic_bytes, json_bytes

START = 3_000_000
LENGTH = 2500
BINDING = dict(
    version="development35-v1",
    cost=COST,
    explore=EXPLORE,
    weight=0.1,
    warmup=1000,
    seed=350017,
    physicalParent=START,
    length=LENGTH,
)


def check(ok, reason):
    if not ok:
        raise ValueError("Stage 3.5: " + reason)


def digest(frame):
    return hashlib.sha256(base64.b64decode(frame, validate=True)).hexdigest() if frame else None


def path35(root, i):
    return root / "evidence35" / f"{i:08d}.json.gz"


class Eye:
    def __init__(self, runner):
        self.root = runner.store.root
        saved = runner.store.active["stage35"]
        self.binding = saved["binding"]
        self.continuation = runner.continuation35
        check(
            self.binding == dict(BINDING, experiment=self.continuation["experiment"])
            and runner.memory.pursuit.mode == "guided",
            "wrong deployment",
        )
        self.model = InspectionModel(saved["model"])
        self.acq = Acquisition(self.model, BINDING["seed"], "learned", True)
        self.B, self.I, self.local = saved["B"], saved["I"], saved["local"]
        self.total = Counter(saved["total"])
        self.scale = saved["scale"]
        self.acq.rng.setstate(saved["selector"])
        self.acq.shuffle.setstate(saved["shuffle"])
        self.acq.previous = saved["previous"]
        self.acq.error = saved["error"]
        self.acq.entry = saved["entry"]
        check(
            not self.local or saved["motor"] == runner.committed_paper["carry"]["hand"]["checkpoint"]["motor"],
            "wrong retained pose",
        )
        self.validate(runner.agent)

    def validate(self, a):
        m = a.executed - START
        check(
            self.B == m + self.I
            and self.B >= 0
            and all(h.count == m for h in self.model.heads)
            and self.model.value.count == self.total["scored"]
            and self.acq.pending is None,
            "checkpoint clocks or pending forecast",
        )

    @torch.no_grad()
    def begin(self, a):
        self.validate(a)
        self.first = self.B
        self.firstI = self.I
        self.events = []
        self.stats = Counter()
        self.ready = False
        self.waiting = False
        self.current = None
        self.acq.boundary(a, self.local)
        check(self.acq.active == bool(self.local) and (self.acq.entry is None or self.local), "stale entry")

    @torch.no_grad()
    def request(self, a, legal, remaining):
        check(
            not self.ready and not self.waiting and self.current is None and self.acq.pending is None,
            "request out of order",
        )
        check(0 < remaining <= min(250, LENGTH - self.B % LENGTH, self.continuation["until"] - self.B),
              "budget mismatch")
        expected = "endInspect" if self.acq.active else "beginInspect"
        check(legal in (None, expected), "illegal switch")
        # Reserve one physical choice to finish each checkpoint interval.
        if a.bout_left or a.opening_cue or remaining == 1 or a.mode == "dragging":
            legal = None
        had_entry = self.acq.entry is not None
        switch, sel = self.acq.select(a, legal)
        self.current = dict(
            before=self.B,
            physical=a.executed,
            mode=a.mode,
            motor=a.motor,
            local=digest(self.local),
            legal=legal,
            p=sel["probability"],
            draw=sel["draw"],
            estimate=sel["estimate"],
        )
        if switch:
            check(switch == legal, "masked switch")
            self.B += 1
            self.I += 1
            self.current["switch"] = switch
            self.stats[switch] += 1
            if had_entry and switch == "endInspect":
                self.stats["censored"] += 1
            self.waiting = switch == "beginInspect"
            if not self.waiting:
                self.frame(a, None)
        else:
            self.ready = True
        return switch

    def frame(self, a, frame):
        check(bool(frame) == self.waiting and self.current is not None, "unexpected local frame")
        self.local = frame
        with torch.no_grad():
            self.acq.boundary(a, frame)
        self.current.update(after=self.B, afterLocal=digest(frame))
        self.events.append(self.current)
        self.current = None
        self.waiting = False

    @torch.no_grad()
    def adjust(self, a, actions, scores, blocked):
        """Return scores, never a replacement for the final Full/Guided decision."""
        check(self.ready and self.current is not None, "unpaid motor selection")
        field = self.acq.field
        if (
            blocked
            or a.opening_cue
            or field is None
            or a.executed - START < BINDING["warmup"]
            or self.model.value.count < 32
        ):
            return scores
        index = int(scores.argmax())
        # For the same proposed action, compare the paired head with and without
        # observed content. The availability and endpoint masks stay fixed.
        # Only the spatially varying endpoint correction distinguishes movements.
        # A bounded curiosity term rewards an informative change in prediction.
        motor = a.motor
        pts = [action.get("at", motor) for action in actions]
        xy = field.new_tensor([[2 * (p["x"] - motor["x"]) / EXTENT, 2 * (motor["y"] - p["y"]) / EXTENT] for p in pts])
        valid = (xy.abs() <= 1).all(-1)
        head = self.model.heads[1]
        # query(...).flatten() interleaves current and endpoint for each channel.
        beta = (head.M @ head.B)[-16:].reshape(8, 2, 64)[:, 1]

        def correction(image):
            sampled = torch.nn.functional.grid_sample(
                image[None], (xy + 1 / 32).view(1, 1, -1, 2), padding_mode="border", align_corners=False
            )[0, :, 0].T
            y = sampled.double() @ beta
            return y.square().mean(-1) * valid

        energy = correction(field)
        shifted = correction(field.roll(4, dims=-1))
        baseline = scores.double()
        cap = BINDING["weight"] * (baseline.max() - baseline.min())

        def revised(x):
            return baseline + cap * x / (x + max(self.scale, 1e-10))

        updated = revised(energy)
        check(bool(torch.isfinite(updated).all()), "nonfinite visual contribution")
        pick = int(updated.argmax())
        offset = int(revised(shifted).argmax())
        changed = actions[pick] != actions[index]
        self.stats["ranked"] += 1
        self.stats["changed"] += int(changed)
        self.stats["differentFromShifted"] += int(actions[pick] != actions[offset])
        self.current["rank"] = dict(
            ordinary=actions[index],
            shifted=actions[offset],
            proposal=actions[pick],
            ordinaryIndex=index,
            proposalIndex=pick,
            shiftedIndex=offset,
            cap=float(cap),
            scores=baseline.tolist(),
            bonuses=(updated - baseline).tolist(),
            scale=self.scale,
            changed=changed,
        )
        return updated

    @torch.no_grad()
    def seal(self, a, action, log):
        check(
            self.ready and action == log["selectedAction"] == a.selected[0], "missing or inconsistent motor selection"
        )
        self.current["selectedIndex"] = log["selectedIndex"]
        if "rank" in self.current:
            rank = self.current["rank"]
            i = log["selectedIndex"]
            rank.update(selectedBase=rank["scores"][i], selectedScore=log["selectedScore"])
        self.ready = False
        self.current.update(action=action, available=self.acq.field is not None)
        if self.local:
            self.stats["activeMoves"] += 1
        forecast = self.acq.seal(a, action)
        self.current["inFrame"] = forecast["inFrame"]
        self.current["forecast"] = hashlib.sha256(json_bytes(forecast)).hexdigest()

    @torch.no_grad()
    def observe(self, a, action, complete):
        check(self.current["action"] == action and self.acq.pending is not None, "action mismatch")
        if not complete:
            self.acq.pending = None
            self.acq.entry = None
            self.stats["partial"] += 1
            self.current["partial"] = True
            self.frame(a, None)
            return
        scored = self.acq.settle(a.online[-1]["tactile"])
        self.B += 1
        self.current.update(losses=scored["losses"], controls=scored["controls"], credit=scored["credit"])
        if scored["gain"] is not None:
            self.stats["scored"] += 1
            self.stats["gain"] += scored["gain"]
            self.stats["wideLoss"] += scored["losses"][0]
            self.stats["localLoss"] += scored["losses"][1]
            rank = self.current.get("rank")
            if rank and rank["changed"] and action == rank["proposal"]:
                self.stats["changedScored"] += 1
                self.stats["changedGain"] += scored["gain"]
            for k, loss in scored["controls"].items():
                self.stats[k + "MinusLocal"] += loss - scored["losses"][1]
                self.stats[k + "Count"] += 1
            n = self.model.value.count
            self.scale += (scored["losses"][0] - self.scale) / min(1024, n)
        self.waiting = bool(self.local) and action["action"] not in ("beginDrag", "release")
        if not self.waiting:
            self.frame(a, None)

    def publish(self, a, state, record, continuing):
        check(
            self.current is None
            and not self.waiting
            and not self.ready
            and self.B - self.first == record["completed"] + self.I - self.firstI
            and 0 < self.B - self.first <= 250
            and continuing == bool(self.B % LENGTH),
            "boundary mismatch",
        )
        check(self.B <= self.continuation["until"], "paid choice limit exceeded")
        if not continuing:
            self.acq.entry = None
            self.local = None
            self.acq.boundary(a, None)
            self.acq.previous = torch.zeros(64)
            self.acq.error = 0.0
        self.total.update(self.stats)
        self.validate(a)
        for head in (*self.model.heads, self.model.value):
            head.diagnostics()
        data = gzip.compress(json_bytes(self.events), compresslevel=3, mtime=0)
        h = hashlib.sha256(data).hexdigest()
        p = path35(self.root, state["index"])
        p.parent.mkdir(exist_ok=True)
        check(len(data) <= 2**20 and p.parent.resolve() == p.parent, "invalid evidence size or directory")
        atomic_bytes(p, data)
        state["stage35"] = dict(
            binding=self.binding,
            model=self.model.state(),
            selector=self.acq.rng.getstate(),
            shuffle=self.acq.shuffle.getstate(),
            previous=self.acq.previous,
            error=self.acq.error,
            entry=self.acq.entry,
            motor=a.motor,
            local=self.local,
            total=dict(self.total),
            scale=self.scale,
            B=self.B,
            I=self.I,
            evidence=h,
        )
        record["stage35"] = dict(
            B=self.B,
            M=a.executed - START,
            I=self.I,
            sheets=self.B // LENGTH,
            active=bool(self.local),
            hash=digest(self.local),
            episode=dict(self.stats),
            total=dict(self.total),
            evidence=h,
        )
        state["continuation35"] = record["continuation35"] = self.continuation
