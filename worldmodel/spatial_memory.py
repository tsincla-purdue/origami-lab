"""Bounded spatial evidence using only public tactile samples and motor positions."""

from collections import deque
from dataclasses import asdict, dataclass
import math

import numpy as np

from .observation import CONTACTS, LANDMARKS

TYPES = len(CONTACTS)
LANDMARK_INDEX = TYPES
PROXIMITY = TYPES + len(LANDMARKS) - 1
INTENSITY = PROXIMITY + 1
SNAPPED = INTENSITY + 1
SENSE_DIM = SNAPPED + 1
MASK, COVERAGE, FRESHNESS, MEAN = range(4)
READ_DIM = MEAN + 2 * SENSE_DIM
PATH_META = 5


@dataclass(frozen=True)
class SpatialConfig:
    bandwidth: float = .02
    trace_cells: int = 512
    manipulation_cells: int = 192
    bins: int = 8
    step: float = .01

    def __post_init__(self):
        if not .005 <= self.bandwidth <= .25 or not .01 <= self.step <= 1:
            raise ValueError("Invalid spatial bandwidth or path step.")
        if min(self.trace_cells, self.manipulation_cells, self.bins) < 1:
            raise ValueError("Spatial capacities must be positive.")

    @property
    def context_dim(self):
        return READ_DIM + 9  # tracing/grip context, origin, displacement, segment-event flags

    @property
    def query_dim(self):
        return 2 * READ_DIM + self.bins * (READ_DIM + PATH_META) + 2

    def describe(self):
        return asdict(self)


def xy(point):
    return point["x"], point["y"]


def sample_values(sense):
    value = np.zeros(SENSE_DIM, dtype=np.float32)
    value[CONTACTS.index(sense["contact"])] = 1
    if landmark := sense.get("landmark"):
        value[LANDMARK_INDEX + LANDMARKS.index(landmark["kind"]) - 1] = 1
        value[INTENSITY] = landmark["intensity"]
    value[PROXIMITY] = sense["proximity"]
    value[SNAPPED] = sense["snapped"]
    return value


class CellIndex:
    """Sparse sufficient statistics with a bounded grid of slot references."""

    def __init__(self, config, capacity):
        self.bandwidth, self.capacity = config.bandwidth, capacity
        side = math.ceil(3 / self.bandwidth) + 6
        self.grid = np.full((side, side), -1, dtype=np.int32)
        self.keys = np.zeros((capacity, 2), dtype=np.int32)
        self.positions = np.zeros((capacity, 2), dtype=np.float32)
        self.count = np.zeros(capacity, dtype=np.float32)
        self.mean = np.zeros((capacity, SENSE_DIM), dtype=np.float32)
        self.square = np.zeros_like(self.mean)
        self.last = np.zeros(capacity, dtype=np.int32)
        self.size = self.next = 0

    def clear(self):
        self.grid.fill(-1)
        self.size = self.next = 0

    def add(self, position, values, time):
        if min(position) < -1 or max(position) > 2:
            return
        key = tuple(math.floor((axis + 1) / self.bandwidth) + 2 for axis in position)
        slot = self.grid[key]
        if slot < 0:
            slot = self.next
            if self.size == self.capacity:
                self.grid[tuple(self.keys[slot])] = -1
            self.next = (slot + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            self.keys[slot] = key
            self.grid[key] = slot
            self.count[slot] = 0
        count = min(256., self.count[slot] + 1.)
        rate = 1. / count
        self.count[slot] = count
        if count == 1:
            self.positions[slot] = position
            self.mean[slot] = values
            self.square[slot] = values * values
        else:
            self.positions[slot] += (np.asarray(position, dtype=np.float32) - self.positions[slot]) * rate
            self.mean[slot] += (values - self.mean[slot]) * rate
            self.square[slot] += (values * values - self.square[slot]) * rate
        self.last[slot] = time

    def read(self, points, now):
        result = np.zeros((len(points), READ_DIM), dtype=np.float32)
        if not len(points) or not self.size:
            return result
        # Lookup visits at most 25 neighboring cells per query; only occupied cells contribute.
        keys = np.floor((points + 1) / self.bandwidth).astype(np.int32) + 2
        coverage = result[:, COVERAGE]
        freshness = result[:, FRESHNESS]
        means = result[:, MEAN:MEAN + SENSE_DIM]
        squares = result[:, MEAN + SENSE_DIM:]
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                slots = self.grid[keys[:, 0] + dx, keys[:, 1] + dy]
                found = np.flatnonzero(slots >= 0)
                if not len(found):
                    continue
                samples = slots[found]
                offset = (self.positions[samples] - points[found]) / self.bandwidth
                distance = (offset * offset).sum(axis=1)
                weight = self.count[samples] * np.exp(-.5 * distance) * (distance < 4)
                coverage[found] += weight
                freshness[found] += weight / (1. + (now - self.last[samples]) / 256.)
                means[found] += weight[:, None] * self.mean[samples]
                squares[found] += weight[:, None] * self.square[samples]
        known = coverage > 0
        result[known, MASK] = 1
        denom = coverage[known]
        means[known] /= denom[:, None]
        squares[known] = np.sqrt(np.maximum(0, squares[known] / denom[:, None] - means[known] ** 2))
        freshness[known] /= denom
        coverage[known] = np.log1p(denom)
        return result

    def snapshot(self):
        return [{"at": p.tolist(), "count": int(n), "sensation": s.tolist(), "lastSample": int(t)}
                for p, n, s, t in zip(self.positions[:self.size], self.count[:self.size], self.mean[:self.size],
                                      self.last[:self.size], strict=True)]

    @property
    def storage_bytes(self):
        return sum(array.nbytes for array in (self.grid, self.keys, self.positions, self.count,
                                             self.mean, self.square, self.last))


class SpatialMemory:
    # These segment events carry endpoints as an interval, never an exact event coordinate.
    MANIP_EVENTS = ("snap-acquired", "snap-lost", "resistance")

    def __init__(self, config=None, *, intervention="genuine", origin=None):
        self.config = config or SpatialConfig()
        if intervention not in ("genuine", "empty", "misregistered"):
            raise ValueError("Unknown evaluator memory intervention.")
        self.intervention = intervention
        self.trace = CellIndex(self.config, self.config.trace_cells)
        self.manipulation = CellIndex(self.config, self.config.manipulation_cells)
        self.segments = deque(maxlen=256)
        self.position = origin["motor"] if origin else {"x": 0., "y": 0.}
        self.mode = origin["handMode"] if origin else "idle"
        # The episode-local map starts empty at the observed hand pose.
        self.grip = xy(self.position) if self.mode == "dragging" else None
        self.tick = self.epoch = 0
        self.latest_drag_events = np.zeros(3, dtype=np.float32)
        self.peak_cells = 0

    def insert(self, index, point, sense):
        if self.intervention == "empty":
            return
        if self.intervention == "misregistered":
            point = point[0] + .23, point[1] - .19
        index.add(point, sample_values(sense), self.tick)

    def observe(self, action, observation):
        kind = action["action"]
        reading_modes = observation["readings"]
        accepted_change = kind in ("release", "unfold", "flip", "mark") and any(
            row["sense"]["outcome"] == "accepted" for row in reading_modes)
        if kind == "unfold" and not accepted_change and self.mode == observation["handMode"] != "idle":
            # A failed explicit pull can leave the existing contact and grip intact.
            self.tick += len(reading_modes)
            return
        if accepted_change:
            self.trace.clear()
            self.epoch += 1
        if kind in ("beginDrag", "beginTrace", "release", "unfold", "flip"):
            self.manipulation.clear()
            self.segments.clear()
            self.grip = None
        before = xy(self.position)
        self.latest_drag_events.fill(0)
        for row in reading_modes:
            sense, mode = row["sense"], row["handMode"]
            point = xy(sense["motor"])
            self.tick += 1
            if mode == "tracing" and kind in ("beginTrace", "move") and not accepted_change:
                self.insert(self.trace, point, sense)
            if mode == "dragging":
                if any(event["kind"] == "grip-acquired" for event in sense["events"]):
                    self.grip = point
                if self.grip is not None:
                    self.insert(self.manipulation, point, sense)
                    for event in sense["events"]:
                        label = event["kind"]
                        if label in self.MANIP_EVENTS and self.intervention != "empty":
                            self.segments.append((before, point, label, self.tick))
                            self.latest_drag_events[self.MANIP_EVENTS.index(label)] = 1
            before = point
        self.position, self.mode = observation["motor"], observation["handMode"]
        self.peak_cells = max(self.peak_cells, self.trace.size + self.manipulation.size)

    def index(self):
        # Tracing evidence is suspended while the grip can move material.
        return self.manipulation if self.mode == "dragging" else self.trace

    def local(self):
        point = xy(self.position)
        result = np.zeros(self.config.context_dim, dtype=np.float32)
        result[:READ_DIM] = self.index().read(np.asarray([point]), self.tick)[0]
        result[READ_DIM:READ_DIM + 2] = self.mode == "tracing", self.grip is not None
        if self.grip is not None:
            result[READ_DIM + 2:READ_DIM + 6] = (*self.grip, point[0] - self.grip[0], point[1] - self.grip[1])
            result[-3:] = self.latest_drag_events
        return result

    def path(self, action):
        start = xy(self.position)
        end = xy(action["at"]) if "at" in action else None
        samples = (max(1, math.ceil(math.dist(start, end) / self.config.step))
                   if action["action"] == "move" and self.mode != "idle" else 0)
        return {"from": start, "to": end, "samples": samples}

    def query(self, actions):
        result = np.zeros((len(actions), self.config.query_dim), dtype=np.float32)
        if not actions:
            return result
        index = self.index()
        plans = [self.path(action) for action in actions]
        points = [plans[0]["from"]]
        for plan in plans:
            points.append(plan["to"] if plan["to"] is not None else points[0])
        count = np.array([plan["samples"] for plan in plans], dtype=np.int32)
        ends = np.cumsum(count)
        starts = ends - count
        if ends[-1]:
            owner = np.repeat(np.arange(len(actions)), count)
            fraction = (np.arange(ends[-1]) - starts[owner] + 1) / count[owner]
            start = np.asarray(points[0])
            paths = start + (np.asarray(points[1:])[owner] - start) * fraction[:, None]
            points = np.concatenate((points, paths))
        readings = index.read(np.asarray(points), self.tick)
        result[:, :READ_DIM] = readings[0]
        result[:, READ_DIM:2 * READ_DIM] = readings[1:len(actions) + 1]
        positioned = np.array([plan["to"] is not None for plan in plans])
        result[~positioned, READ_DIM:2 * READ_DIM] = 0
        result[:, -2] = positioned
        result[:, -1] = self.mode == "dragging"
        path_offset = len(actions) + 1
        path_readings = readings[path_offset:]
        # Within each ordered bin preserve the strongest local signal and its position.
        # Coverage fraction and its transitions describe gaps independently of the peak.
        width = READ_DIM + PATH_META
        for i in np.flatnonzero(count):
            values = path_readings[starts[i]:ends[i]]
            bin_rows = result[i, 2 * READ_DIM:-2].reshape(self.config.bins, width)
            ids = np.arange(len(values)) * self.config.bins // len(values)
            signals = values[:, MEAN:MEAN + SENSE_DIM]
            strength = signals[:, PROXIMITY] + signals[:, INTENSITY] + signals[:, SNAPPED]
            strength += 1. - signals[:, 0] - .9 * signals[:, 1]
            strength[values[:, MASK] == 0] = -1.
            for bin_id in np.unique(ids):
                assigned = np.flatnonzero(ids == bin_id)
                peak = assigned[np.argmax(strength[assigned])]
                mask = values[assigned, MASK]
                bin_rows[bin_id, :READ_DIM] = values[peak]
                bin_rows[bin_id, READ_DIM:] = (1., mask.mean(), mask[0], mask[-1],
                                               (peak + 1) / len(values) if mask.any() else 0.)
        return result

    def checkpoint(self):
        import torch
        def cells(index):
            names = ("keys", "positions", "count", "mean", "square", "last")
            return {"next": index.next, **{k: torch.from_numpy(getattr(index, k)[:index.size].copy()) for k in names}}
        return {"trace": cells(self.trace), "manipulation": cells(self.manipulation),
                "position": self.position.copy(), "mode": self.mode, "grip": self.grip,
                "tick": self.tick, "epoch": self.epoch, "peak": self.peak_cells,
                "segments": list(self.segments), "dragEvents": self.latest_drag_events.tolist()}

    @classmethod
    def from_checkpoint(cls, config, saved):
        result = cls(config)
        for name in ("trace", "manipulation"):
            index, data = getattr(result, name), saved[name]
            index.size, index.next = len(data["keys"]), data["next"]
            for key in ("keys", "positions", "count", "mean", "square", "last"):
                getattr(index, key)[:index.size] = data[key].numpy()
            keys = index.keys[:index.size]
            index.grid[keys[:, 0], keys[:, 1]] = np.arange(index.size)
        result.position, result.mode, result.grip = saved["position"].copy(), saved["mode"], saved["grip"]
        result.tick, result.epoch, result.peak_cells = saved["tick"], saved["epoch"], saved["peak"]
        result.segments.extend(saved["segments"])
        result.latest_drag_events[:] = saved["dragEvents"]
        return result

    def snapshot(self):
        return {"epoch": self.epoch, "time": self.tick, "mode": self.mode, "grip": self.grip,
                "trace": self.trace.snapshot(), "manipulation": self.manipulation.snapshot(),
                "manipulationSegments": list(self.segments)}
