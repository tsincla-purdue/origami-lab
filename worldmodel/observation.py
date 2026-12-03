"""The version 1 learner input schema and its tensor representation."""

from dataclasses import dataclass
import math

import torch

VERSION = 1
SENSORY_VERSION = 3
ACTIONS = ("beginTrace", "beginDrag", "move", "release", "mark", "flip", "unfold")
CONTACTS = (None, "surface", "edge", "crease", "corner", "intersection", "mark")
LANDMARKS = (None, "corner", "intersection", "mark")
OUTCOMES = (None, "accepted", "rejected", "unverified")
EVENTS = ("contact", "contact-lost", "snap-acquired", "snap-lost", "resistance", "grip-failed", "grip-acquired")
SNAPS = ("point", "line", "axis", "opening")
MODES = ("idle", "tracing", "dragging")
ACTION_DIM = len(ACTIONS) + 2
MOTOR_DIM = 2 + len(MODES)
TOKEN_DIM = 5 + len(CONTACTS) + len(LANDMARKS) + len(OUTCOMES) + len(EVENTS) + len(SNAPS)
PROBE_LABELS = (
    "proximity", "landmark_intensity", "snapped",
    *(f"contact_{c}" for c in CONTACTS[1:]),
    *(f"outcome_{o}" for o in OUTCOMES[1:]),
    *(f"event_{e}" for e in EVENTS),
)


def fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= {*required, *optional}:
        raise ValueError(f"Invalid fields. Expected {required}, optionally {optional}.")


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Expected a finite number in [{low}, {high}].")
    return value


def point(value):
    fields(value, ("x", "y"))
    return [number(value[axis], -1, 2) for axis in ("x", "y")]


def one_hot(value, categories):
    result = [0.] * len(categories)
    result[categories.index(value)] = 1.
    return result


def action_tensor(action):
    fields(action, ("action",), ("at",))
    kind = action["action"]
    positioned = kind in ACTIONS[:3]
    if positioned != ("at" in action):
        raise ValueError("Motor arguments must match the action.")
    coords = [(p - .5) / 1.5 for p in point(action["at"])] if positioned else [0., 0.]
    return torch.tensor(one_hot(kind, ACTIONS) + coords, dtype=torch.float32)


@dataclass
class Encoded:
    tokens: torch.Tensor
    motor: torch.Tensor
    targets: torch.Tensor


def encode(observation):
    fields(observation, ("motor", "handMode", "readings"))
    xy = point(observation["motor"])
    mode = observation["handMode"]
    mode_encoding = one_hot(mode, MODES)
    readings = observation["readings"]
    if not isinstance(readings, list):
        raise ValueError("Readings must be an ordered list.")
    tokens, targets = [], []
    for reading in readings:
        fields(reading, ("sense", "handMode"))
        one_hot(reading["handMode"], MODES)
        sense = reading["sense"]
        fields(sense, ("motor", "contact", "proximity", "snapped", "outcome", "events", "omittedEvents"), ("landmark",))
        last_xy = point(sense["motor"])
        contact = one_hot(sense["contact"], CONTACTS)
        outcome = one_hot(sense["outcome"], OUTCOMES)
        proximity = number(sense["proximity"], 0, 1)
        landmark = sense.get("landmark", {"kind": None, "intensity": 0})
        fields(landmark, ("kind", "intensity"))
        intensity = number(landmark["intensity"], 0, 1)
        snapped = sense["snapped"]
        omissions = sense["omittedEvents"]
        events = sense["events"]
        if not isinstance(snapped, bool) or type(omissions) is not int or omissions < 0:
            raise ValueError("Invalid projected snap or omission count.")
        if not isinstance(events, list) or len(events) > 8:
            raise ValueError("Invalid projected event sequence.")
        tokens.append(
            [1., proximity, intensity, float(snapped), omissions / (1 + omissions)]
            + contact + one_hot(landmark["kind"], LANDMARKS) + outcome
            + [0.] * (len(EVENTS) + len(SNAPS))
        )
        event_presence = [0.] * len(EVENTS)
        for event in events:
            fields(event, ("kind",), ("contact", "constraint", "outcome"))
            kind = event["kind"]
            detail = {"contact": "contact", "snap-acquired": "constraint", "resistance": "outcome"}.get(kind)
            fields(event, ("kind", detail) if detail else ("kind",))
            event_vec = one_hot(kind, EVENTS)
            event_presence[EVENTS.index(kind)] = 1.
            tokens.append(
                [0.] * 5
                + (one_hot(event["contact"], CONTACTS) if kind == "contact" else [0.] * len(CONTACTS))
                + [0.] * len(LANDMARKS)
                + (one_hot(event["outcome"], OUTCOMES) if kind == "resistance" else [0.] * len(OUTCOMES))
                + event_vec
                + (one_hot(event["constraint"], SNAPS) if kind == "snap-acquired" else [0.] * len(SNAPS))
            )
        targets.append([proximity, intensity, float(snapped)] + contact[1:] + outcome[1:] + event_presence)
    if readings and (last_xy != xy or reading["handMode"] != mode):
        raise ValueError("Ending proprioception must match the last reading.")
    return Encoded(
        torch.tensor(tokens, dtype=torch.float32).reshape(-1, TOKEN_DIM),
        torch.tensor([(p - .5) / 1.5 for p in xy] + mode_encoding, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.float32).mean(0) if targets else torch.zeros(len(PROBE_LABELS)),
    )


# Context tokens carry these fields only on actual sensory samples. Event tokens
# remain segment events and intentionally have no point coordinates.
GROUND_DIM = 2 + 2 + len(MODES) + 1


@dataclass
class Grounded:
    tactile: Encoded
    spatial: torch.Tensor


def encode_grounded(observation, previous_motor, action=None, tactile=None):
    """Bind every sample to its experienced pose while preserving the tactile-only target."""
    if tactile is None:
        tactile = encode(observation)
    rows = torch.zeros((len(tactile.tokens), GROUND_DIM))
    positions = []
    prior = point(previous_motor)
    continuous = action is not None and action["action"] == "move"
    for reading in observation["readings"]:
        xy = point(reading["sense"]["motor"])
        positions.append(
            [(coord - .5) / 1.5 for coord in xy]
            + [coord - before for coord, before in zip(xy, prior)]
            + one_hot(reading["handMode"], MODES) + [float(continuous)]
        )
        prior = xy
    if positions:
        rows[tactile.tokens[:, 0] == 1] = torch.tensor(positions, dtype=rows.dtype)
    return Grounded(tactile, rows)
