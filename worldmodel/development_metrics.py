"""Offline developmental measurements from ordered public observations."""

from collections import Counter
import math


def magnitude_summary(values):
    return {"count": len(values), "mean": sum(values) / len(values) if values else None,
            "max": max(values) if values else None}


def episode_metrics(rows):
    actions, modes, contacts, landmarks, events, outcomes = (Counter() for _ in range(6))
    proximity = {mode: [] for mode in ("tracing", "dragging")}
    changes = {mode: {"increase": [], "decrease": [], "equal": 0} for mode in proximity}
    grips, gripped_distances, next_after_grip = [], [], Counter()
    contact_decisions = contact_retained = contact_acquired = reversals = revisits = readings = 0
    previous_contact = False
    rising_decisions = Counter()
    movement = relocations = 0.
    active, last_direction, last_feature = None, None, None
    seen = set()
    mode, motor, previous = "idle", {"x": 0., "y": 0.}, None
    for row in rows:
        action, next_ = row["action"]["action"], row["next"]
        sensed = next_["readings"]
        actions[action] += 1
        modes[mode] += 1
        kinds = [event["kind"] for sample in sensed for event in sample["sense"]["events"]]
        if active is not None:
            if active["decisions"] == 0:
                next_after_grip[action] += 1
            active["decisions"] += 1
            if action == "move":
                active["movements"] += 1
                active["snap"] |= "snap-acquired" in kinds
                distance = math.hypot(*(next_["motor"][axis] - motor[axis] for axis in ("x", "y")))
                gripped_distances.append(distance)
                active["distance"] += distance
            if next_["handMode"] != "dragging" or action == "beginDrag":
                active = None
        if "grip-acquired" in kinds:
            active = {"movements": 0, "decisions": 0, "distance": 0., "snap": "snap-acquired" in kinds, "rising": False}
            grips.append(active)
        if action == "move":
            direction = tuple(next_["motor"][axis] - motor[axis] for axis in ("x", "y"))
            if mode != "idle" and last_direction is not None:
                reversals += sum(x*y for x, y in zip(direction, last_direction)) < -.5 * math.hypot(*direction) * math.hypot(*last_direction)
            last_direction = direction if mode != "idle" and any(direction) else None
        else:
            last_direction = None
        contacted = any(sample["sense"]["contact"] is not None for sample in sensed) or "contact" in kinds
        contact_decisions += contacted
        contact_retained += contacted and previous_contact
        contact_acquired += contacted and not previous_contact
        previous_contact = contacted
        rises = set()
        for sample in sensed:
            sample_mode, sense = sample["handMode"], sample["sense"]
            distance = math.hypot(*(sense["motor"][axis] - motor[axis] for axis in ("x", "y")))
            if action == "move":
                movement += distance
            else:
                relocations += distance
            if sense["contact"]:
                contacts[sense["contact"]] += 1
            if sense.get("landmark"):
                landmarks[sense["landmark"]["kind"]] += 1
            if sense["outcome"]:
                outcomes[sense["outcome"]] += 1
            events.update(event["kind"] for event in sense["events"])
            readings += 1
            if sample_mode in proximity:
                proximity[sample_mode].append(sense["proximity"])
                if previous is not None and mode == sample_mode and action == "move":
                    delta = sense["proximity"] - previous["proximity"]
                    if abs(delta) <= 1e-7:
                        changes[sample_mode]["equal"] += 1
                    else:
                        changes[sample_mode]["increase" if delta > 0 else "decrease"].append(abs(delta))
                        if delta > 0:
                            rises.add(sample_mode)
                            if sample_mode == "dragging" and active is not None:
                                active["rising"] = True
            if sense["contact"] not in (None, "surface") or sense.get("landmark") or sense["snapped"]:
                feature = tuple(math.floor(sense["motor"][axis] / .05) for axis in ("x", "y"))
                if feature != last_feature:
                    revisits += feature in seen
                    seen.add(feature)
                last_feature = feature
            else:
                last_feature = None
            previous, mode, motor = sense, sample_mode, sense["motor"]
        rising_decisions.update(rises)
    snap_bouts = sum(grip["snap"] for grip in grips)
    return {
        "decisions": len(rows), "actions": dict(actions), "handModesBeforeDecision": dict(modes),
        "contactDecisions": contact_decisions, "contactAcquisitions": contact_acquired,
        "contactRetainedDecisions": contact_retained, "contactReadings": dict(contacts), "landmarks": dict(landmarks),
        "events": dict(events), "validationReadings": dict(outcomes), "readings": readings,
        "gripAttempts": actions["beginDrag"], "successfulGrips": len(grips),
        "unsuccessfulGrips": actions["beginDrag"] - len(grips), "immediatelyAfterGrip": dict(next_after_grip),
        "gripsWithMovement": sum(grip["movements"] > 0 for grip in grips),
        "sustainedGrips": sum(grip["movements"] >= 3 for grip in grips),
        "gripMovementHistogram": dict(Counter(str(grip["movements"]) for grip in grips)),
        "grippedMovements": sum(grip["movements"] for grip in grips),
        "grippedMoveLength": magnitude_summary(gripped_distances),
        "grippedMoveLengthHistogram": dict(Counter(str(int(distance / .05)) for distance in gripped_distances)),
        "grippedBoutPathLength": magnitude_summary([grip["distance"] for grip in grips if grip["movements"]]),
        "snapBouts": snap_bouts, "snapAcquisitions": events["snap-acquired"], "snapLosses": events["snap-lost"],
        "gripsWithRisingProximity": sum(grip["rising"] for grip in grips),
        "tracingProximityIncreaseDecisions": rising_decisions["tracing"], "draggingProximityIncreaseDecisions": rising_decisions["dragging"],
        "movementPathLength": movement, "relocationDistance": relocations, "totalMotorPathLength": movement + relocations,
        "localReversals": reversals, "featureRevisits": revisits,
        "proximity": {mode: {**magnitude_summary(values), "nonzero": sum(x > 0 for x in values),
                             "histogram": dict(Counter(str(min(9, int(x * 10))) for x in values))}
                      for mode, values in proximity.items()},
        "proximityChanges": {mode: {label: magnitude_summary(value) if isinstance(value, list) else value
                                    for label, value in deltas.items()} for mode, deltas in changes.items()},
    }


def totals_with_rates(rows):
    keys = (
        "decisions", "contactDecisions", "gripAttempts", "successfulGrips", "unsuccessfulGrips", "gripsWithMovement",
        "sustainedGrips", "snapBouts", "snapAcquisitions", "snapLosses", "grippedMovements", "movementPathLength",
        "relocationDistance", "localReversals", "featureRevisits", "foldAttempts", "acceptedFolds", "openings", "marks",
        "freeDecisions", "learnedProposalsOffered", "learnedProposalsSelected", "learnedContinuations", "learnedBouts",
        "motorCommands", "tracingProximityIncreases", "draggingProximityIncreases",
        "contactAcquisitions", "contactRetainedDecisions", "gripsWithRisingProximity",
        "tracingProximityIncreaseDecisions", "draggingProximityIncreaseDecisions", "totalMotorPathLength",
        "intrinsicDecisions", "randomDecisions",
    )
    result = {key: sum(row.get(key, 0) for row in rows) for key in keys}

    def rate(numerator, denominator):
        return result[numerator] / result[denominator] if result[denominator] else None

    result.update(
        contactRate=rate("contactDecisions", "decisions"), gripRate=rate("successfulGrips", "gripAttempts"),
        movementGivenGrip=rate("gripsWithMovement", "successfulGrips"),
        sustainedGivenGrip=rate("sustainedGrips", "successfulGrips"),
        snapGivenManipulation=rate("snapBouts", "gripsWithMovement"),
        contactPerPathUnit=rate("contactDecisions", "movementPathLength"),
        snapsPerPathUnit=rate("snapAcquisitions", "movementPathLength"),
        freeDecisionFraction=rate("freeDecisions", "decisions"),
        learnedSelectionRate=rate("learnedProposalsSelected", "freeDecisions"),
        intrinsicDecisionFraction=rate("intrinsicDecisions", "decisions"),
    )
    return result
