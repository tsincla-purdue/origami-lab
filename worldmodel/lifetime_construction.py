"""Host-only construction measurements and a ledger-owned gallery."""

from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256

from .lifetime_store import atomic_bytes, gallery_entries

MECHANICS_VERSION = "opening-refold-v2"
GALLERY_BYTES = 32 * 1024 ** 2
SLOTS = {"depth": 12, "creases": 4}


def observe_duration(totals, family, status, length):
    if length < 0:
        raise ValueError("Negative construction exposure.")
    row = totals.setdefault(family, {}).setdefault(status, {"count": 0, "sum": 0, "max": 0})
    row["count"] += 1
    row["sum"] += length
    row["max"] = max(row["max"], length)


def begin_sheet(start, active):
    return {"start": start, "last": start, "initialDepth": len(active),
            "active": {index: start + 1 for index in active}, "bout": start + 1 if active else None,
            "histogram": {}, "peak": {"depth": len(active), "decision": start},
            "duration": {}, "durationWithoutOpening": 0, "longestWithoutOpening": 0,
            "counts": {}, "human": {}, "afterOne": bool(len(active) == 1), "pendingPull": None, "lastPull": None,
            "flatGripPull": False, "overlap": {}}


def end_sheet(sheet):
    sheet = deepcopy(sheet)
    censor = sheet["last"] + 1
    depth = len(sheet["active"])
    for start in sheet["active"].values():
        observe_duration(sheet["duration"], "folds", "censored", censor - start)
    if sheet["bout"] is not None:
        observe_duration(sheet["duration"], "bouts", "censored", censor - sheet["bout"])
    counts = Counter(sheet["counts"])
    counts["endsAtDepthOneBeforeChange"] += int(sheet["afterOne"])
    counts["pullsAtSheetEnd"] += int(sheet["pendingPull"] is not None)
    samples = sum(sheet["histogram"].values())
    exposure = sum(d * n for d, n in sheet["histogram"].items())
    duration = sum(row["sum"] for row in sheet["duration"].get("folds", {}).values())
    if (samples != sheet["last"] - sheet["start"] or exposure != duration or
            counts["fold"] + sheet["human"].get("fold", 0) - counts["unfold"] -
            sheet["human"].get("unfold", 0) + sheet["initialDepth"] != depth):
        raise ValueError("Construction depth, exposure or operation counts disagree at sheet end.")
    return {key: sheet[key] for key in ("start", "last", "histogram", "peak", "duration", "human", "overlap",
                                        "longestWithoutOpening")} | {
        "counts": dict(counts), "finalDepth": depth, "reachedTwo": sheet["peak"]["depth"] >= 2,
        "activeFoldsAtReplacement": list(sheet["active"]),
        "foldExposures": exposure, "foldsFromFoldedPer1000": per_thousand(counts),
    }


def per_thousand(counts):
    opportunities = counts.get("decisionsBeginningFolded", 0)
    return 1000 * counts.get("foldsFromFolded", 0) / opportunities if opportunities else None


def accumulate_sheets(total, finished):
    total = deepcopy(total)
    for sheet in finished:
        total["sheets"] = total.get("sheets", 0) + 1
        total["sheetsReachedTwo"] = total.get("sheetsReachedTwo", 0) + int(sheet["reachedTwo"])
        total["foldExposures"] = total.get("foldExposures", 0) + sheet["foldExposures"]
        for target, source in (("histogram", "histogram"), ("counts", "counts"), ("human", "human")):
            total[target] = dict(Counter(total.get(target, {})) + Counter(sheet[source]))
        endings = total.setdefault("depthAtReplacement", {})
        depth = sheet["finalDepth"]
        endings[depth] = endings.get(depth, 0) + 1
        for family, statuses in sheet["duration"].items():
            combined = total.setdefault("duration", {}).setdefault(family, {})
            for status, stats in statuses.items():
                row = combined.setdefault(status, {"count": 0, "sum": 0, "max": 0})
                row["count"] += stats["count"]
                row["sum"] += stats["sum"]
                row["max"] = max(row["max"], stats["max"])
        total["foldsFromFoldedPer1000"] = per_thousand(total["counts"])
    return total


def observe_episode(previous, raw, choices, projected, sources, *, initial_mode, start, start_count,
                    index, continuing):
    sheet = deepcopy(previous) if previous else None
    finished = []
    if sheet and sheet["start"] != start:
        finished.append(end_sheet(sheet))
        sheet = None
    sheet = sheet or begin_sheet(start_count, raw["initialActive"])
    if (sheet["start"] != start or sheet["last"] != start_count or
            list(sheet["active"]) != raw["initialActive"] or len(sheet["active"]) != raw["initialDepth"]):
        raise ValueError("Construction continuity disagrees with the verified paper origin.")
    counts, human = Counter(), Counter()
    operations, pulls = [], []
    prior_mode = initial_mode
    for row, projected_row, choice, source in zip(raw["rows"], projected, choices, sources, strict=True):
        if row["decision"] != projected_row["decision"] or row["decision"] != choice["decision"]:
            raise ValueError("Construction evidence does not match the completed decisions.")
        is_human = source == "human"
        actor = "human" if is_human else "autonomous"
        tally = human if is_human else counts
        at = sheet["last"] + 1
        if not is_human:
            sheet["last"] = at
        before = len(sheet["active"])
        action = projected_row["action"]["action"]
        if not is_human:
            counts["decisionsBeginningFolded"] += int(before > 0)
        if row["actorRelaxation"] and sheet["pendingPull"]:
            counts["actorInvalidations"] += 1
            pulls.append({"event": "actorInvalidation", "first": sheet["pendingPull"], "before": row["decision"]})
            sheet["pendingPull"] = None
        pending = sheet["pendingPull"]
        if pending and not is_human and pending["actor"] == actor:
            counts["secondPullOpportunities"] += 1
            counts["handoffOpportunities"] += int(pending["episode"] != index)
            if choice["unfoldOffered"]:
                counts["unfoldOffered"] += 1
                if action == "unfold":
                    counts["exploratoryFollowThrough" if choice["randomExploration"] else "rankedFollowThrough"] += 1
            pulls.append({"event": "nextChoice", "first": pending, "decision": at, "physicalDecision": row["decision"],
                          "offered": choice["unfoldOffered"], "selected": action == "unfold",
                          "exploratory": choice["randomExploration"]})
        if sheet["flatGripPull"] and not is_human:
            counts["movementAfterFlatGripPull"] += int(action == "move" and prior_mode == "dragging")
            sheet["flatGripPull"] = False
        if action == "unfold" and before == 0 and prior_mode == "dragging":
            tally["flatGripPulls"] += 1
            if not is_human:
                sheet["flatGripPull"] = True
        opening = row["opening"]
        if opening:
            phase = opening["phase"]
            tally[{"pull": "firstPulls", "opened": "completedPairs", "impossible": "impossibleAttempts",
                   "invalidated": "invalidations", "relaxed": "relaxations"}[phase]] += 1
            if opening.get("heldGrip"):
                tally["preservedGrips"] += 1
            if phase == "pull":
                target = next(reversed(sheet["active"]))
                tally["repeatedTensionLoops"] += int(sheet["lastPull"] == target)
                sheet["lastPull"] = target
                sheet["pendingPull"] = {"actor": actor, "episode": index, "decision": at, "physicalDecision": row["decision"]}
                pulls.append({"event": "firstPull", **sheet["pendingPull"]})
            else:
                sheet["pendingPull"] = None
        elif action == "unfold" and not any(op["kind"] == "unfold" for op in row["operations"]):
            tally["impossibleAttempts"] += 1
        tally["snapAcquisitions"] += row["snapAcquisitions"]
        tally["snapLosses"] += row["snapLosses"]
        opened = False
        for op in row["operations"]:
            kind = op["kind"]
            depth_before = len(sheet["active"])
            tally[kind] += 1
            if kind == "fold":
                tally["foldsFromFolded" if depth_before else "foldsFromFlat"] += 1
                sheet["active"][op["index"]] = at
                if not depth_before:
                    sheet["bout"] = at
                fraction = op["overlap"]
                reuse = "freshAxes" if fraction <= 1e-8 else "fullReuse" if fraction >= 1 - 1e-8 else "partialReuse"
                tally[reuse] += 1
                tally["refoldsOnOpenedMaterial"] += int(op["openedOverlap"] > 1e-8)
                overlap = sheet["overlap"].setdefault(actor, {"count": 0, "sum": 0., "partialCount": 0, "partialSum": 0.})
                overlap["count"] += 1
                overlap["sum"] += fraction
                if reuse == "partialReuse":
                    overlap["partialCount"] += 1
                    overlap["partialSum"] += fraction
            elif kind == "unfold":
                if next(reversed(sheet["active"]), None) != op["fold"]:
                    raise ValueError("Reversal did not remove the recorded active fold.")
                observe_duration(sheet["duration"], "folds", "completed", at - sheet["active"].pop(op["fold"]))
                opened = True
                tally["dragOpenings" if action == "release" else "explicitOpenings"] += 1
                if not sheet["active"]:
                    observe_duration(sheet["duration"], "bouts", "completed", at - sheet["bout"])
                    sheet["bout"] = None
            depth = len(sheet["active"])
            if depth != op["depth"]:
                raise ValueError("Recorded operation disagrees with the verified material depth.")
            if sheet["afterOne"] and depth_before == 1 and depth != 1:
                tally["nextAfterOneUp" if depth > 1 else "nextAfterOneDown"] += 1
                sheet["afterOne"] = False
            if depth == 1 and depth_before != 1:
                sheet["afterOne"] = True
            if depth > sheet["peak"]["depth"]:
                sheet["peak"] = {"depth": depth, "decision": at, "episode": index, "operation": op["index"],
                                 "actor": actor}
            operations.append({"decision": at, "physicalDecision": row["decision"], "actor": actor, **op})
        depth = len(sheet["active"])
        if row["depth"] != depth:
            raise ValueError("Decision depth disagrees with the verified material.")
        if not is_human:
            histogram = sheet["histogram"]
            histogram[depth] = histogram.get(depth, 0) + 1
            sheet["durationWithoutOpening"] = sheet["durationWithoutOpening"] + 1 if depth and not opened else 0
            sheet["longestWithoutOpening"] = max(sheet["longestWithoutOpening"], sheet["durationWithoutOpening"])
        elif opened:
            sheet["durationWithoutOpening"] = 0
        prior_mode = projected_row["next"]["handMode"]
    if raw["terminalRelaxation"] and sheet["pendingPull"]:
        counts["terminalInvalidations"] += 1
        pulls.append({"event": "terminalInvalidation", "first": sheet["pendingPull"]})
        sheet["pendingPull"] = None
    if len(sheet["active"]) != raw["finalDepth"]:
        raise ValueError("Final construction depth disagrees with the verified paper.")
    sheet["counts"] = dict(Counter(sheet["counts"]) + counts)
    sheet["human"] = dict(Counter(sheet["human"]) + human)
    snapshot = {key: deepcopy(sheet[key]) for key in ("start", "histogram", "peak", "duration", "counts", "human")}
    if not continuing:
        finished.append(end_sheet(sheet))
        sheet = None
    return sheet, {"operations": operations, "pulls": pulls, "episodeCounts": dict(counts), "episodeHuman": dict(human),
                   "sheet": snapshot, "finishedSheets": finished, "foldsFromFoldedPer1000": per_thousand(counts)}


def gallery_path(store, digest):
    return store.root / "constructions" / f"{digest}.json.gz"


def update_gallery(store, gallery, candidates, directory, start, episode, first, sources):
    """Select deterministic peaks. Files are reachable only through committed generations."""
    pool = list(gallery)
    successes = []
    skipped = []
    variants = {}
    for sample in candidates:
        reason = sample["reason"]
        if reason not in SLOTS:
            raise ValueError("Unknown construction specimen reason.")
        raw = (directory / f"construction-{reason}.json").read_bytes()
        digest = sha256(raw).hexdigest()
        compressed = gzip.compress(raw, mtime=0)
        variants[digest] = compressed
        at = first + sum(source != "human" for source in sources[:sample["decision"] + 1])
        pool.append({**sample, "version": MECHANICS_VERSION, "sheetStart": start, "episode": episode,
                     "lifetimeDecision": at, "digest": digest, "compressedBytes": len(compressed),
                     "compressedSha256": sha256(compressed).hexdigest()})

    def order(row):
        return (-row["score"], row["episode"], row["decision"], row["index"])

    selected, alternates, sheets, slots = [], [], set(), Counter()
    pinned = {row["digest"]: row["compressedBytes"] for state in (store.active, store.previous) if state
              for row in gallery_entries(state)}
    disk_bytes = sum(pinned.values())
    social = store.reported_usage().get("social", {}) if store.lineage else {}
    reserve = max(8 * 1024 ** 2, social.get("reservedWorkingBytes", 0) + social.get("reservedEncounterBytes", 0))

    def retain(row):
        nonlocal disk_bytes
        reason, sheet, digest = row["reason"], row["sheetStart"], row["digest"]
        if digest in pinned:
            return True
        if disk_bytes + row["compressedBytes"] > GALLERY_BYTES:
            skipped.append({"reason": reason, "sheetStart": sheet, "cause": "galleryBudget"})
            return False
        try:
            store.check_budget(reserve + row["compressedBytes"])
            path = gallery_path(store, digest)
            path.parent.mkdir(exist_ok=True)
            atomic_bytes(path, variants[digest])
        except (OSError, RuntimeError) as error:
            skipped.append({"reason": reason, "sheetStart": sheet, "cause": type(error).__name__})
            return False
        disk_bytes += row["compressedBytes"]
        pinned[digest] = row["compressedBytes"]
        successes.append(digest)
        return True

    for reason, limit in SLOTS.items():
        for row in sorted((row for row in pool if row["reason"] == reason), key=order):
            sheet = row["sheetStart"]
            if sheet in sheets or slots[reason] >= limit:
                continue
            if retain(row):
                selected.append(row)
                sheets.add(sheet)
                slots[reason] += 1
    # Remember the best crease specimen for a depth winner in case a later
    # sheet displaces it. These variants share the same byte budget.
    depth_sheets = {row["sheetStart"] for row in selected if row["reason"] == "depth"}
    for row in sorted((row for row in pool if row["reason"] == "creases"), key=order):
        if row["sheetStart"] in depth_sheets and retain(row):
            alternates.append(row)
            depth_sheets.remove(row["sheetStart"])
    return selected, alternates, {"added": successes, "skipped": skipped,
                                  "compressedBytes": sum({r["digest"]: r["compressedBytes"]
                                                          for r in selected + alternates}.values()),
                                  "count": len(selected)}
