"""Self-supervised targets from completed public tactile sequences."""

import torch
from torch import nn
from torch.nn import functional as F

from .observation import CONTACTS

CONTACT_TYPES = tuple(f"contact/{kind}" for kind in CONTACTS[1:])
LABELS = (
    "contact", "proximity", "landmarkIntensity", *CONTACT_TYPES, "snapped", "snapAcquired", "snapLost",
)
EVENTS = {
    "snapAcquired": "snap-acquired", "snapLost": "snap-lost", "gripAcquired": "grip-acquired",
    "gripFailed": "grip-failed", "resistance": "resistance",
}
TARGETS = (
    *LABELS, "contactAnywhere", "maxProximity", "maxLandmarkIntensity", "gripAcquired", "gripFailed",
    "resistance", "proximityChange", "proximityIncreased", "proximityDecreased",
)
CONTINUOUS = ("proximity", "landmarkIntensity", "maxProximity", "maxLandmarkIntensity", "proximityChange")
GROUPS = {
    "endpointContact": ("contact", *CONTACT_TYPES),
    "endpointIntensity": ("proximity", "landmarkIntensity"),
    "sequence": ("contactAnywhere", "maxProximity", "maxLandmarkIntensity"),
    "manipulation": ("snapped", *EVENTS),
    "proximityMotion": ("proximityChange", "proximityIncreased", "proximityDecreased"),
}
BINARY = torch.tensor([name not in CONTINUOUS for name in TARGETS])
GROUP_MEMBERSHIP = torch.tensor([[name in names for name in TARGETS] for names in GROUPS.values()],
                                dtype=torch.float32)
SCHEMA = "public-tactile-grounding-v1"


def extract_targets(row):
    readings = row["next"]["readings"]
    samples = [reading["sense"] for reading in readings]
    if not samples:
        return torch.zeros(len(TARGETS)), torch.zeros(len(TARGETS), dtype=torch.bool)
    final = samples[-1]
    events = {event["kind"] for sample in samples for event in sample["events"]}
    omitted = any(sample["omittedEvents"] for sample in samples)
    proximity = [sample["proximity"] for sample in samples]
    intensity = [sample.get("landmark", {}).get("intensity", 0.) for sample in samples]
    contact = any(sample["contact"] is not None for sample in samples) or "contact" in events
    values = {
        "contact": final["contact"] is not None, "proximity": proximity[-1], "landmarkIntensity": intensity[-1],
        **{name: final["contact"] == kind for name, kind in zip(CONTACT_TYPES, CONTACTS[1:], strict=True)},
        "snapped": final["snapped"], "contactAnywhere": contact, "maxProximity": max(proximity),
        "maxLandmarkIntensity": max(intensity),
        **{name: event in events for name, event in EVENTS.items()},
    }
    # A retained positive is certain even if other events were truncated.
    masks = {name: values[name] or not omitted for name in EVENTS}
    masks["contactAnywhere"] = contact or not omitted
    for name in ("gripAcquired", "gripFailed"):
        masks[name] &= values[name] or row["action"]["action"] == "beginDrag"
    mode = readings[0]["handMode"]
    continuous = (row["action"]["action"] == "move" and len(samples) >= 2 and mode in ("tracing", "dragging")
                  and all(reading["handMode"] == mode for reading in readings))
    if continuous:
        changes = [after - before for before, after in zip(proximity, proximity[1:])]
        values.update(proximityChange=proximity[-1] - proximity[0],
                      proximityIncreased=any(step > 0 for step in changes),
                      proximityDecreased=any(step < 0 for step in changes))
    for name in GROUPS["proximityMotion"]:
        masks[name] = continuous
    return (torch.tensor([values.get(name, 0.) for name in TARGETS], dtype=torch.float32),
            torch.tensor([masks.get(name, True) for name in TARGETS], dtype=torch.bool))


class SensoryDecoder(nn.Linear):
    def __init__(self):
        super().__init__(64, len(TARGETS))

    def readout(self, latent):
        outputs = self(latent.to(self.weight.dtype))
        return torch.where(BINARY, outputs.sigmoid(), outputs)


def class_balance(training):
    # Each completed transition contributes once, independent of recurrent window overlap.
    labels = torch.cat([values for values, _ in training])
    applicable = torch.cat([mask for _, mask in training])
    counts = applicable.sum(0)
    positives = ((labels == 1) & applicable).sum(0)
    weights = torch.ones(len(TARGETS))
    weighted = BINARY & (positives > 0)
    weights[weighted] = ((counts[weighted] - positives[weighted]) / positives[weighted]).sqrt().clamp(1., 8.)
    report = {}
    for index, name in enumerate(TARGETS):
        row = {"applicable": counts[index].item()}
        if BINARY[index]:
            row.update(positives=positives[index].item(), positiveWeight=weights[index].item(),
                       prevalence=(positives[index] / counts[index]).item() if counts[index] else None)
        report[name] = row
    return weights, report


def grounding_loss(outputs, target, mask, positive_weights):
    observed = torch.where(mask, target, 0.)
    binary_loss = F.binary_cross_entropy_with_logits(outputs, torch.where(BINARY, observed, 0.), reduction="none")
    error = torch.where(BINARY, binary_loss, (outputs - observed).square())
    weights = torch.where(BINARY & (observed == 1), positive_weights, 1.) * mask
    per_target = (error * weights).sum(0) / weights.sum(0).clamp_min(1.)
    counts = GROUP_MEMBERSHIP @ mask.any(0).float()
    grouped = (GROUP_MEMBERSHIP @ per_target) / counts.clamp_min(1.)
    return grouped.sum() / (counts > 0).sum().clamp_min(1)


def sensory_statistics(target, predicted, mask, names=TARGETS):
    per_target = {}
    errors = (target - predicted).square()
    for index, name in enumerate(names):
        applicable = mask[:, index]
        observed, estimate, error = target[applicable, index], predicted[applicable, index], errors[applicable, index]
        stats = {"examples": len(observed), "mse": error.mean().item() if len(error) else None}
        if name not in CONTINUOUS:
            positive, selected = observed >= .5, estimate >= .5
            hits = (positive & selected).sum().item()
            stats.update(positives=positive.sum().item(), predictedPositives=selected.sum().item(),
                         precision=hits / selected.sum().item() if selected.any() else None,
                         recall=hits / positive.sum().item() if positive.any() else None)
        per_target[name] = stats
    return per_target
