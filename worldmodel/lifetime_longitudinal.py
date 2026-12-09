"""Read-only longitudinal analysis of a committed Stage 2.5 or 2.6 lifetime."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
import gzip
from hashlib import sha256
import html
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import quote

from .lifetime_experience import (GAIN_EDGES, MOTOR_OBSERVATIONS, autonomous_contact_categories, behavior,
                                  selected_gain_histogram)
from .lifetime_export import package, source_revision, write_json
from .lifetime_extension import history, recovery_history
from .lifetime_paper import history as paper_history
from .lifetime_social_storage import deployment_history
from .lifetime_social import autonomous_ranges, retrieval_statistics, verification_files
from .lifetime_specimens import PERIODIC, PERIODIC_INTERVAL, PERIODIC_OFFSETS, SPECIMEN_FILES, selection, verify_specimens


MOTOR_GRIDS = (.25, .5)
TRANSFORMATIONS = ("fold", "unfold", "flip")
MEASURES = ("tactileMSE", "sharedDecoderMSE", "visualEmbeddingMSE", "visualFieldMSE", "handModeError",
            "gripAcquiredAccuracy", "gripFailedAccuracy", "snapAcquiredAccuracy", "snapLostAccuracy")


def ratio(a, b):
    return a / b if b else None


def entropy(counter):
    total = sum(counter.values())
    return -sum((n / total) * math.log2(n / total) for n in counter.values() if n) if total else None


class AnalysisFiles:
    """Record the exact bytes used as input when building a research export."""

    def __init__(self, root, track=False):
        self.root, self.track, self.consumed = root, track, {}

    def read(self, path):
        try:
            raw = (self.root / path).read_bytes()
        except FileNotFoundError:
            return None
        parsed = json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)
        if self.track:
            digest = sha256(raw).hexdigest()
            if self.consumed.setdefault(path, digest) != digest:
                raise ValueError(f"Observation changed during analysis: {path}")
        return parsed

    def available(self, paths, name):
        for directory in paths:
            relative = (directory / name).relative_to(self.root).as_posix()
            value = self.read(relative)
            if value is not None:
                return value
        return None


def merge_pairs(into, entries):
    for group, data in entries.items():
        for name, (n, adapt, frozen) in data.items():
            target = into.setdefault(group, {}).setdefault(name, [0, 0., 0.])
            target[0] += n
            target[1] += adapt
            target[2] += frozen


def predictions(pairs):
    return {
        group: {name: {"count": n, "sumAdaptive": a, "sumFrozen": f,
                       "adaptive": ratio(a, n), "frozen": ratio(f, n),
                       "adaptiveAdvantage": ratio((a - f) if name.endswith("Accuracy") else (f - a), n),
                       "relativeImprovement": ratio((a - f) if name.endswith("Accuracy") else (f - a), f)}
                for name, (n, a, f) in scores.items()}
        for group, scores in pairs.items()
    }


def command_token(action, mode, point, cell):
    command = action["action"]
    target = action.get("at", point)
    position = ",".join(str(math.floor(target[axis] / cell)) for axis in ("x", "y"))
    return f"{command}@{position}[{mode}]"


@dataclass
class SequenceCounts:
    grams: dict = field(default_factory=lambda: {n: Counter() for n in (2, 3, 4)})
    episodes: dict = field(default_factory=lambda: {n: Counter() for n in (2, 3, 4)})
    successful: Counter = field(default_factory=Counter)
    successful_episodes: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)

    def observe(self, segments):
        hits = []
        episode_grams = {n: set() for n in self.grams}
        for tokens, outcomes, successes in segments:
            self.outcomes.update(f"{token} → {result}" for token, result in zip(tokens, outcomes, strict=True))
            hits.extend(" → ".join(tokens[i-2:i+1]) for i in range(2, len(tokens)) if successes[i])
            for n, counts in self.grams.items():
                current = Counter(" → ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1))
                counts.update(current)
                episode_grams[n].update(current)
        for n, patterns in episode_grams.items():
            self.episodes[n].update(patterns)
        self.successful.update(hits)
        self.successful_episodes.update(set(hits))

    def result(self):
        return {
            "nGrams": {str(n): {"observations": sum(counts.values()), "distinct": len(counts),
                                "entropyBits": entropy(counts),
                                "repeatFraction": ratio(sum(v for v in counts.values() if v > 1), sum(counts.values())),
                                "seenInMultipleEpisodes": sum(v > 1 for v in self.episodes[n].values()),
                                "top": [{"pattern": key, "count": count, "episodes": self.episodes[n][key]}
                                        for key, count in counts.most_common(20)]} for n, counts in self.grams.items()},
            "topSensorimotorTransitions": self.outcomes.most_common(30),
            "successfulManipulationTriplets": [
                {"pattern": key, "count": count, "episodes": self.successful_episodes[key]}
                for key, count in self.successful.most_common(20)],
        }


def geometry_signature(state):
    """Quarter-unit transformed facet centers, layer order, facet/crease counts, and visible side."""
    facets = []
    for facet in state["facets"]:
        points = facet["poly"]
        matrix = facet["transform"]
        x, y = (sum(point[axis] for point in points) / len(points) for axis in ("x", "y"))
        facets.append((facet["z"], round((matrix["a"] * x + matrix["c"] * y + matrix["e"]) * 4),
                       round((matrix["b"] * x + matrix["d"] * y + matrix["f"]) * 4),
                       matrix["a"] * matrix["d"] < matrix["b"] * matrix["c"]))
    return (bool(state.get("pose", {}).get("reversed")), len(state["creases"]), tuple(sorted(facets)))


class Window:
    def __init__(self, start, size):
        self.start, self.end = start, start + size
        self.completed = self.episodes = self.crossing = self.crossing_decisions = 0
        self.metrics, self.gains, self.coverage, self.material, self.costs = {}, Counter(), Counter(), Counter(), Counter()
        self.categories = defaultdict(Counter)
        self.totals, self.raw_counts, self.gain_bins = Counter(), Counter(), Counter()
        self.configuration_counts = Counter()
        self.sequences = {width: SequenceCounts() for width in MOTOR_GRIDS}
        self.max_decisions = start
        self.source_counts, self.uptake, self.source_pairs = Counter(), Counter(), {}
        self.sources_material = defaultdict(Counter)
        self.sources_motor = defaultdict(Counter)
        self.social_examples = {}
        self.retrieval, self.retrieval_distinct = Counter(), Counter()

    def add(self, row, trajectory, projected):
        n = row["completed"]
        self.add_source(row)
        social = row.get("social", {})
        mixed = bool(social.get("sourceCounts", {}).get("human") or social.get("gestures"))
        sources = projected.get("sources") if mixed and projected else None
        valid_projection = projected and (len(projected["transitions"]) == n if not mixed else
                                          sources is not None and len(sources) == len(projected["transitions"])
                                          and sum(source != "human" for source in sources) == n)
        self.episodes += 1
        self.completed += n
        merge_pairs(self.metrics, row["prospective"])
        observed_behavior = row["behavior"]
        if mixed and social.get("schema") == 1:
            if valid_projection and projected.get("choices"):
                corrected = behavior(projected["transitions"], projected["choices"], sources, projected["initial"])
                corrected["contactCategories"] = autonomous_contact_categories(projected["transitions"], sources)
                observed_behavior = {**observed_behavior, **corrected}
            else:
                excluded = {"traceBoutLengths", "gripContinuationMoves", "consecutiveFailedActions",
                            "actionsFollowingSnap", "contactCategories"}
                observed_behavior = {key: value for key, value in observed_behavior.items() if key not in excluded}
                self.raw_counts["mixedEpisodesWithoutSegmentBehavior"] += 1
        if "consecutiveFailedActions" in observed_behavior:
            self.raw_counts["decisionsWithRepeatedFailureCounts"] += n
        for key in ("actions", "events", "selection", "actionsFollowingSnap", "contactCategories"):
            self.categories[key].update(observed_behavior.get(key, {}))
        for key in ("traceBoutLengths", "gripContinuationMoves"):
            self.categories[key].update(observed_behavior.get(key, []))
        for key in ("contactDecisions", "encounteredLocationRevisits", "failedDecisions", "consecutiveFailedActions"):
            if key in observed_behavior:
                self.totals[key] += observed_behavior[key]
        self.coverage[observed_behavior["workspaceCells"]] += 1
        for key in ("meanSelectedInformationGain", "meanSelectedFamiliarity"):
            if observed_behavior[key] is not None:
                self.gains[key] += observed_behavior[key] * n
                self.gains[key + "Count"] += n
        transforms = observed_behavior["acceptedMaterialTransformations"]
        self.material.update(transforms)
        self.material["episodesWithTransformation"] += bool(sum(transforms.values()))
        self.categories["transformationsPerEpisode"].update([sum(transforms.values())])
        for key in ("captureSeconds", "verificationTrainingSeconds", "checkpointSeconds"):
            if key in row:
                self.costs[key] += row[key]
                self.costs[key + "Episodes"] += 1
        training = row.get("training")
        if training:
            self.costs["optimizerSeconds"] += training["seconds"]
            self.costs["optimizerSteps"] += len(training["steps"])
        observed = row.get("observational", {})
        motor = observed.get("motor")
        if motor is not None or trajectory is not None and not mixed:
            motor = motor if motor is not None else trajectory["worldmodelBehavior"]
            self.totals.update({k: motor[k] for k in MOTOR_OBSERVATIONS if isinstance(motor[k], int)})
            self.categories["motorValidationOutcomes"].update(motor["validationOutcomes"])
            self.categories["actionsFollowingGrip"].update(motor["afterGripActions"])
            self.raw_counts["episodesWithMotorOutcomeCounts"] += 1
        if trajectory and not mixed:
            self.add_motor(trajectory)
        elif mixed:
            if trajectory and trajectory.get("materialAttemptsAfter") and valid_projection:
                segments = [[projected["transitions"][i]["decision"] for i in range(start, end)]
                            for start, end in autonomous_ranges(sources)]
                self.add_motor(trajectory, segments)
            else:
                self.raw_counts["mixedEpisodesWithoutMaterialBoundaries"] += 1
        histogram = observed.get("selectedGainHistogram")
        if valid_projection:
            if histogram is None and not mixed:
                histogram = selected_gain_histogram(projected["choices"])
            self.add_projection(projected, sources)
        elif n:
            self.raw_counts["episodesWithoutProjection"] += 1
        if histogram is not None:
            self.gain_bins.update(dict(enumerate(histogram)))

    def add_source(self, row):
        social = row.get("social")
        if social is None:
            self.source_counts["solitaryUnstratified"] += row["completed"]
            self.uptake["physicalCompleted"] += row["completed"]
            return
        self.source_counts.update(social["sourceCounts"])
        for key in ("physicalCompleted", "physicalExecuted", "gestures"):
            self.uptake[key] += social[key]
        if social["encounters"]:
            self.social_examples.setdefault("firstEncounterEpisode", {"episode": row["episode"],
                                             "evidence": social.get("evidence", {}).get("directory")})
        if "human" not in social["sourceCounts"]:
            self.uptake["humanFreeEpisodes"] += 1
        self.uptake["encounters"] += len(social["encounters"])
        self.uptake["encounterMilliseconds"] += sum(entry["elapsedMs"] for entry in social["encounters"])
        self.uptake["eligibleTrainingSegments"] += len(social["autonomousSegments"])
        for source, pair in social["prospectiveBySource"].items():
            merge_pairs(self.source_pairs.setdefault(source, {}), pair)
        for source, events in social["acceptedTransformations"].items():
            self.sources_material[source].update(events)
        for source, events in social.get("sensorimotorBySource", {}).items():
            self.sources_motor[source].update(events)
        retrieval = social["retrieval"]
        if isinstance(retrieval, list):
            retrieval = retrieval_statistics((decision, decision["randomExploration"], decision.get("outcome") is not None)
                                             for decision in retrieval)
            del retrieval["milliseconds"]
        if "milliseconds" in retrieval:
            self.retrieval["episodesWithQueryTiming"] += 1
            self.retrieval["catalogueReloadMilliseconds"] += social["catalogueReloadMilliseconds"]
        self.retrieval.update({k: v for k, v in retrieval.items() if k != "distinctExclusiveEntries"})
        self.retrieval_distinct[retrieval["distinctExclusiveEntries"]] += 1

    def add_motor(self, host, segments=None):
        self.raw_counts["canonicalMotorEpisodes"] += 1
        initial = len(host["initial"]["attempts"])
        attempts = host["experiment"]["attempts"]
        if segments is None:
            self.raw_counts["canonicalMotorDecisions"] += host["worldmodelBehavior"]["decisions"]
            self.add_material(attempts[initial:])
            return
        self.raw_counts["canonicalMotorDecisions"] += sum(map(len, segments))
        offsets = host["materialAttemptsAfter"]
        before, previous = [], initial
        for end in offsets:
            before.append(previous)
            if end is not None:
                previous = end
        for indices in segments:
            self.add_material(attempt for i in indices for attempt in attempts[before[i]:offsets[i]])

    def add_material(self, attempts):
        accepted = []
        for attempt in attempts:
            operation = attempt.get("operation", "fold")
            if operation in TRANSFORMATIONS:
                self.categories["materialAttemptOutcomes"][operation + "/" + attempt["validation"]["status"]] += 1
                if attempt["validation"]["status"] == "accepted":
                    accepted.append(operation)
                    self.configuration_counts[geometry_signature(attempt["state"])] += 1
        for a, b in zip(accepted, accepted[1:]):
            self.categories["transformationTransitions"][f"{a} → {b}"] += 1
            self.material["successiveTransformations"] += 1
            self.material["repeatedTransformations"] += a == b
            self.material["reversalPairs"] += (a, b) in (("fold", "unfold"), ("unfold", "fold"), ("flip", "flip"))

    def add_projection(self, data, sources=None):
        self.raw_counts["projectedEpisodes"] += 1
        rows = data["transitions"]
        ranges = [(0, len(rows))] if sources is None else autonomous_ranges(sources)
        coverage = set()
        episode = {size: [] for size in self.sequences}
        for start, end in ranges:
            self.raw_counts["projectedDecisions"] += end - start
            previous = rows[start - 1]["next"] if start else data["initial"]
            tokens, outcomes, successes = self.add_projected_segment(previous, rows[start:end], coverage)
            for size in episode:
                episode[size].append((tokens[size], outcomes, successes))
        self.categories["projectedWorkspaceOccupancy"].update(f"{x},{y}" for x, y in coverage)
        for size, counts in self.sequences.items():
            counts.observe(episode[size])

    def add_projected_segment(self, previous, rows, coverage):
        prior_action = None
        prior_events = set()
        tokens = {size: [] for size in self.sequences}
        outcomes, successes, grip_length = [], [], 0
        for row in rows:
            action = row["action"]
            kind = action["action"]
            motor = previous["motor"]
            senses = [r["sense"] for r in row["next"]["readings"]]
            events = {e["kind"] for s in senses for e in s["events"]}
            if "contact" in prior_events:
                self.categories["actionsFollowingNewContact"][kind] += 1
            for sense in senses:
                coverage.add(tuple(math.floor(sense["motor"][axis] * 8) for axis in ("x", "y")))
            if prior_action is not None:
                self.categories["conditionalActionTransitions"][f"{prior_action}/{previous['handMode']} → {kind}"] += 1
            accepted = any(s["outcome"] == "accepted" for s in senses) and kind in ("release", "unfold", "flip")
            failed = any(s["outcome"] in ("rejected", "unverified") for s in senses) or "grip-failed" in events
            if kind in ("release", "unfold", "flip") and (accepted or failed):
                self.categories["projectedManipulationOutcomes"][kind + ("/accepted" if accepted else "/failed")] += 1
            if grip_length and (row["next"]["handMode"] != "dragging" or "grip-acquired" in events):
                self.categories["grippingBoutLengths"][grip_length] += 1
                grip_length = 0
            if row["next"]["handMode"] == "dragging":
                grip_length += 1
            successes.append(accepted or "grip-acquired" in events)
            outcomes.append("acceptedManipulation" if accepted else "gripAcquired" if "grip-acquired" in events
                            else "failed" if failed else f"{row['next']['handMode']}/{'contact' if any(s['contact'] or 'contact' in events for s in senses) else 'noContact'}")
            for size in tokens:
                tokens[size].append(command_token(action, previous["handMode"], motor, size))
            previous, prior_action, prior_events = row["next"], kind, events
        if grip_length:
            self.categories["grippingBoutLengths"][grip_length] += 1
        return tokens, outcomes, successes

    def result(self):
        all_count = self.metrics.get("all", {}).get("tactileMSE", [0])[0]
        mix = {}
        for group in self.metrics.keys() | {"contact", "withoutContact", "manipulation", "resistance",
                                           "withoutVision", "restoredVision", "materialTransformation"}:
            count = self.metrics.get(group, {}).get("tactileMSE", [0])[0]
            mix[group] = {"decisions": count, "fractionOfPairedDecisions": ratio(count, all_count)}
        gain_samples = sum(self.gain_bins.values())
        behaviors = {name: dict(c) for name, c in self.categories.items()}
        conditional = defaultdict(dict)
        for label, n in self.categories["conditionalActionTransitions"].items():
            context, kind = label.split(" → ")
            conditional[context][kind] = n
        return {"range": [self.start + 1, min(self.end, self.max_decisions)], "completeEpisodes": self.episodes,
                "pairedDecisions": self.completed, "omittedBoundaryEpisodes": self.crossing,
                "omittedBoundaryDecisions": self.crossing_decisions,
                "prediction": predictions(self.metrics), "experienceMix": mix, "behaviorCounts": dict(self.totals),
                "behaviorDistributions": behaviors,
                "conditionalActionTransitions": {
                    context: {kind: {"count": n, "probability": n / sum(dist.values())} for kind, n in dist.items()}
                    for context, dist in conditional.items()},
                "behaviorRates": {"actionEntropyBits": entropy(self.categories["actions"]),
                                  "contactFraction": ratio(self.totals["contactDecisions"], self.completed),
                                  "revisitFraction": ratio(self.totals["encounteredLocationRevisits"], self.completed),
                                  "failedFraction": ratio(self.totals["failedDecisions"], self.completed),
                                  "repeatedFailureFraction": ratio(self.totals["consecutiveFailedActions"],
                                                                    self.raw_counts["decisionsWithRepeatedFailureCounts"]),
                                  "meanWorkspaceCellsPerEpisode": ratio(sum(k * v for k, v in self.coverage.items()), self.episodes),
                                  "meanSelectedInformationGain": ratio(self.gains["meanSelectedInformationGain"], self.gains["meanSelectedInformationGainCount"]),
                                  "meanSelectedFamiliarity": ratio(self.gains["meanSelectedFamiliarity"], self.gains["meanSelectedFamiliarityCount"])},
                "workspaceCellsPerEpisode": dict(self.coverage),
                "selectedGainDistribution": {"upperExclusiveEdges": GAIN_EDGES, "samples": gain_samples,
                                             "counts": [self.gain_bins[i] for i in range(len(GAIN_EDGES)+1)]},
                "material": {**{name: self.material[name] for name in TRANSFORMATIONS}, **self.material,
                             "episodesWithTransformation": self.material["episodesWithTransformation"],
                             "episodeTransformationFraction": ratio(self.material["episodesWithTransformation"], self.episodes),
                             "meanTransformationsPerEpisode": ratio(sum(self.material[k] for k in TRANSFORMATIONS), self.episodes),
                             "observedConfigurationDiversity": len(self.configuration_counts) if self.raw_counts["canonicalMotorEpisodes"] else None},
                "retainedCoverage": {"canonicalMotorEpisodes": self.raw_counts["canonicalMotorEpisodes"],
                                     "canonicalMotorDecisions": self.raw_counts["canonicalMotorDecisions"],
                                     "projectedEpisodes": self.raw_counts["projectedEpisodes"],
                                     "projectedDecisions": self.raw_counts["projectedDecisions"],
                                     **self.raw_counts},
                "sequences": {str(size): seq.result() for size, seq in self.sequences.items()},
                "costs": dict(self.costs),
                "sourceStrata": {"completed": dict(self.source_counts),
                    "prospective": {source: predictions(pair) for source, pair in self.source_pairs.items()},
                    "acceptedTransformations": {s: dict(events) for s, events in self.sources_material.items()},
                    "sensorimotor": {s: dict(events) for s, events in self.sources_motor.items()},
                    "observations": dict(self.uptake), "retrieval": dict(self.retrieval),
                    "distinctExclusiveEntriesPerEpisode": dict(self.retrieval_distinct),
                    "prespecifiedExamples": self.social_examples}}


class MatchedBehavior:
    """Use the same scheduled slots and full episode budget in every compared interval."""

    def __init__(self, episode_decisions, interval=PERIODIC_INTERVAL, offsets=PERIODIC_OFFSETS):
        self.episode_decisions, self.interval, self.offsets = episode_decisions, interval, offsets
        self.samples = {}

    def consider(self, mark, row, trajectory, projection):
        start = (mark - 1) // self.interval * self.interval
        entry = self.samples.setdefault(start, {"slots": {}, "sample": Window(start, self.interval)})
        n = row["completed"]
        missing = []
        if n != self.episode_decisions or row.get("ending") != "decision-limit" or row.get("partialDecisions"):
            missing.append("fullDecisionBudget")
        if not trajectory or trajectory["worldmodelBehavior"]["decisions"] != n:
            missing.append("canonicalMotor")
        if not projection or len(projection["transitions"]) != n:
            missing.append("projectedDecisions")
        entry["slots"][mark] = {"decision": mark, "episode": row["episode"],
                                "completedDecisions": n, "unavailable": missing}
        if not missing:
            entry["sample"].add(row, trajectory, projection)

    def result(self, total):
        complete = [entry["sample"] for entry in self.samples.values()
                    if entry["sample"].episodes == len(self.offsets)]
        # Accepted transformations can differ even at equal exposure. Rarefy distinct
        # configurations to the same number of accepted observations without replacement.
        common = min((sum(sample.configuration_counts.values()) for sample in complete), default=0)
        intervals = []
        for start in sorted(self.samples):
            entry = self.samples[start]
            sample = entry["sample"]
            slots = [entry["slots"].get(start + offset, {"decision": start + offset, "episode": None,
                     "unavailable": ["notReached" if start + offset > total else "noEligibleEpisode"]})
                     for offset in self.offsets]
            row = {"range": [start + 1, start + self.interval], "slots": slots, "metrics": None}
            if sample.episodes == len(self.offsets):
                result = sample.result()
                counts = sample.configuration_counts
                observations = sum(counts.values())
                expected = None
                if common:
                    denominator = math.comb(observations, common)
                    expected = sum(1 - math.comb(observations - n, common) / denominator for n in counts.values())
                row["metrics"] = {
                    "decisions": sample.completed, "episodes": sample.episodes,
                    **{key: result[key] for key in ("behaviorRates", "behaviorDistributions",
                                                  "conditionalActionTransitions", "sequences")},
                    "material": {key: value for key, value in result["material"].items()
                                 if key != "observedConfigurationDiversity"},
                    "acceptedConfigurationObservations": observations,
                    "expectedDistinctConfigurationsAtCommonBudget": expected,
                }
            intervals.append(row)
        return {"intervalSize": self.interval, "slotOffsets": self.offsets,
                "decisionsPerEpisode": self.episode_decisions, "intervalsWithFullBudget": len(complete),
                "commonAcceptedConfigurationBudget": common, "intervals": intervals}


def artifact_paths(root, row):
    episode = row["episode"]
    paths = [root / "specimens" / f"{episode:08}"]
    for relative in (row.get("trace"), (row.get("experience") or {}).get("directory")):
        if relative:
            paths.append(root / relative)
    return paths


def inventory(root):
    """Measure logical artifact sizes and byte totals with immutable hard links counted once."""
    areas, seen = Counter(), set()
    used = 0
    for path in root.rglob("*"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        if not path.is_file():
            continue
        areas[path.relative_to(root).parts[0]] += stat.st_size
        identity = stat.st_dev, stat.st_ino
        if identity not in seen:
            seen.add(identity)
            used += stat.st_size
    return {"artifactBytesByAreaIncludingLinks": dict(areas), "uniqueFileBytes": used}


def collect(db, root, size, inputs=None):
    inputs = inputs if inputs is not None else AnalysisFiles(root)
    status = inputs.read("status.json") or {}
    lineage = inputs.read("lineage.json")
    extension_records = history(db)
    config = status.get("configuration") or {}
    if extension_records:
        original = extension_records[0]["originalConfiguration"]
        milestones = extension_records[-1]["next"]["milestones"]
    else:
        original = config
        milestones = config.get("milestones", ())
    diagnostics, specimens, windows, rows, total, index = [], [], [], 0, 0, -1
    current = Window(0, size)
    matched = MatchedBehavior(original.get("episode_decisions"))
    next_periodic = iter(PERIODIC)
    mark = next(next_periodic, None)
    baseline = None
    for index, raw in db.execute("SELECT idx, record FROM ledger ORDER BY idx"):
        row = json.loads(raw)
        rows += 1
        if diagnostic := row.get("diagnostic"):
            relative = diagnostic["directory"]
            files = [f"{relative}/{name}.json" for name in
                     ("horizons", "oneStep", "gaps", "revision", "retention", "transfer", "frozenCorpusComparison")
                     if (root / relative / (name + ".json")).is_file()]
            frozen = {}
            for battery in ("retention", "transfer"):
                archive = inputs.read(f"{relative}/{battery}.json")
                if archive:
                    comparison = archive["results"].get("frozenComparison")
                    if comparison:
                        frozen[battery] = comparison["all"]["4"]["contrast"]["tactileLatent"]
            diagnostics.append({**diagnostic, "files": files, "frozenFourStep": frozen})
        if index == 0:
            baseline = {k: row[k] for k in ("target", "elapsedSeconds") if k in row}
            continue
        total = row["decisions"]
        first = total - row["completed"]
        paths = artifact_paths(root, row)
        marks = set(milestones) | set((row.get("diagnostic") or {}).get("milestones", []))
        reasons = selection(index, first, total, sorted(marks))
        social = row.get("social", {})
        if "specimenSelection" in social:
            reasons = social["specimenSelection"]
        elif social and not social["gestures"] and first % 10_000 == 0:
            reasons.append(f"socialHumanFree:{first}")
        if reasons:
            files = {name: str(path.relative_to(root)) for name in (*SPECIMEN_FILES, "manifest.json")
                     if (path := next((base / name for base in paths if (base / name).is_file()), None))}
            specimens.append({"episode": index, "decisions": total, "selection": reasons,
                              "archived": paths[0].is_dir(), "files": files,
                              "unavailable": [name for name in SPECIMEN_FILES if name not in files]})
        while first >= current.end:
            windows.append(current.result())
            current = Window(current.end, size)
        slots = []
        while mark is not None and mark <= total:
            if first < mark:
                slots.append(mark)
            mark = next(next_periodic, None)
        if slots or total <= current.end:
            trajectory = inputs.available(paths, "episode.json.gz")
            projection = inputs.available(paths, "experience.json.gz")
            if evidence := social.get("evidence"):
                relative = evidence["directory"]
                if trajectory is None:
                    trajectory = inputs.read(f"{relative}/episode.json.gz")
                if projection is None and (social.get("sourceCounts", {}).get("human") or social.get("gestures")):
                    verified = inputs.read(f"{relative}/experience-verified.json.gz")
                    source_log = inputs.read(f"{relative}/sources.json.gz")
                    if verified is not None and source_log is not None:
                        projection = {**verified, "sources": source_log["sources"]}
                if projection is not None and social.get("schema") == 1 and not projection.get("choices"):
                    if choices := inputs.read(f"{relative}/worldmodel.json.gz"):
                        projection["choices"] = choices["decisions"]
            for slot in slots:
                matched.consider(slot, row, trajectory, projection)
        if total <= current.end:
            current.max_decisions = max(total, current.max_decisions)
            current.add(row, trajectory, projection)
        else:
            while current.start < total:
                current.crossing += 1
                current.crossing_decisions += min(total, current.end) - max(first, current.start)
                current.max_decisions = min(total, current.end)
                if current.end >= total:
                    break
                windows.append(current.result())
                current = Window(current.end, size)
    if total:
        windows.append(current.result())
    for past, now in zip(windows, windows[1:]):
        for grid in now["sequences"]:
            for n, stats in now["sequences"][grid]["nGrams"].items():
                earlier = past["sequences"][grid]["nGrams"][n]["top"]
                a, b = {row["pattern"] for row in earlier}, {row["pattern"] for row in stats["top"]}
                stats["topPatternOverlapWithPreviousWindow"] = ratio(len(a & b), len(a | b))
    return {"version": 2, "committedDecisions": total, "committedGeneration": index,
            "journalRows": rows, "windowSize": size,
            "windows": windows, "matchedBehavior": matched.result(total),
            "diagnostics": diagnostics, "specimens": specimens, "baseline": baseline,
            "originalConfiguration": original, "configurationView": config, "inputFingerprints": status.get("inputs"),
            "extensions": extension_records, "anchorRecovery": recovery_history(db),
            "lineage": lineage, "socialStoragePolicies": deployment_history(db), "paperPolicies": paper_history(db),
            "pinnedSocialEvidence": verification_files(db),
            "resources": {**inventory(root),
                "statusGeneration": status.get("checkpointGeneration"),
                "runtimePeakResidentBytes": status.get("workerPeakResidentBytes"), "runtimeDiskView": status.get("disk")},
            "methods": {"periodicSpecimenDecisions": PERIODIC, "motorGridWidths": MOTOR_GRIDS,
                        "motorToken": "Command and floored target cell (current hand position for commands without a target), with pre-action hand mode.",
                        "boundaryEpisodes": "An episode spanning windows is excluded from window estimates and its decisions are counted as omitted in each affected window.",
                        "prediction": "Per-group paired counts and sums. Relative improvement is the signed advantage divided by the frozen mean. Accuracy uses adaptive minus frozen; errors use frozen minus adaptive.",
                        "experienceMix": "Group sizes and prediction counts are reported independently; groups can overlap. Error trends may reflect a changing experience mix.",
                        "retained": "These windows use all available evidence. Diversity, entropy and recurrence from uneven surviving trajectories are descriptive and do not establish developmental change.",
                        "matched": "The passages at 20,000 and 80,000 decisions in every 100,000-decision interval use two complete episodes at the original decision budget. Both canonical motor and projected records must survive in both slots. A missing slot excludes that interval, with no substitutions. Configuration richness uses expected distinct signatures at the minimum accepted-transformation count across eligible intervals. This controls observation count and leaves retention and context differences possible.",
                        "material": "Observable configuration diversity counts coarse transformed facet-centroid, ordering, crease-count and paper-side signatures from accepted transformations in canonical replays.",
                        "socialRetrieval": "Query and offer counters describe choices. Distinct exclusive entries are counted within each episode and reported as a distribution. A native overlap does not identify a retrieval-driven choice.",
                        "patterns": "Autonomous sequences do not span episode boundaries or human interventions. Retained coverage gives the denominators. Zero observed episodes means the trajectory measure is unavailable. Successful triplets end with a verified manipulation or grip event on the projected trajectory. Recurrence measures do not demonstrate reliable control or skill."}}


def links(files, prefix):
    return " · ".join(f'<a href="{html.escape(prefix + quote(path, safe="/"))}">{html.escape(name)}</a>'
                      for name, path in files.items())


def page(report, prefix):
    def render(value):
        return html.escape(json.dumps(value, indent=2, allow_nan=False))

    charts = {}
    for metric in MEASURES:
        for group in ("all", "resistance", "withoutVision", "restoredVision", "materialTransformation"):
            rows = [w["prediction"].get(group, {}).get(metric, {}) for w in report["windows"]]
            if any(rows):
                title = f"{metric} · {group}"
                charts[title] = {k: [row.get(k) for row in rows] for k in ("adaptive", "frozen")}
                charts[title + " · relative"] = {"paired relative improvement": [row.get("relativeImprovement") for row in rows]}
    for name in ("meanSelectedInformationGain", "meanSelectedFamiliarity", "contactFraction", "failedFraction",
                 "revisitFraction", "meanWorkspaceCellsPerEpisode"):
        charts[name] = {name: [w["behaviorRates"][name] for w in report["windows"]]}
    for name in ("fold", "flip", "unfold", "episodeTransformationFraction"):
        charts[name] = {name: [w["material"].get(name) for w in report["windows"]]}
    matched = report["matchedBehavior"]
    matched_rows = []
    for interval in matched["intervals"]:
        start, end = interval["range"]
        metrics = interval["metrics"]
        note = (f"{metrics['episodes']} episodes · {metrics['decisions']:,} decisions" if metrics else
                "Incomplete observation budget")
        matched_rows.append(f"<details><summary>{start:,}–{end:,} decisions · {note}</summary>"
                            f"<pre>{render(interval)}</pre></details>")
    matched_note = (f"{matched['intervalsWithFullBudget']} intervals meet the same observation budget. "
                    f"Configuration estimates use {matched['commonAcceptedConfigurationBudget']} accepted observations.")
    diagnostics = []
    for d in report["diagnostics"]:
        files = {Path(path).stem: path for path in d["files"]}
        diagnostics.append(f"<h3>{d['decisions']:,} decisions</h3><p>{links(files, prefix)}</p>"
                           f"<p>{d['retentionPairs']} retention pairs · {d['transferPairs']} transfer pairs</p><pre>"
                           + render({"adaptiveFourStep": {k: d[k + "FourStep"] for k in ("retention", "transfer")},
                                     "frozenFourStep": d["frozenFourStep"]}) + "</pre>")
    specimens = []
    for s in report["specimens"]:
        missing = ("<br>Unavailable " + html.escape(", ".join(s["unavailable"]))) if s["unavailable"] else ""
        specimens.append(f"<li><strong>Episode {s['episode']:,}</strong> · {s['decisions']:,} decisions · "
                         f"{html.escape(', '.join(s['selection']))}<br>{links(s['files'], prefix)}{missing}</li>")
    windows = []
    encounter_examples = []
    for w in report["windows"]:
        example = w["sourceStrata"]["prespecifiedExamples"].get("firstEncounterEpisode")
        if example and example["evidence"]:
            directory = example["evidence"]
            evidence_links = {label: f"{directory}/{file}" for label, file in (
                ("Canonical motor replay", "episode.json.gz"), ("Sources and forecast hashes", "sources.json.gz"))
                if f"{directory}/{file}" in report["pinnedSocialEvidence"]}
            encounter_examples.append(f"<li>Episode {example['episode']:,} · {links(evidence_links, prefix)}</li>")
        a, b = w["range"]
        windows.append(f"<details><summary>{a:,}–{b:,} decisions · {w['completeEpisodes']} complete episodes</summary>"
                       f"<pre>{render(w)}</pre></details>")
    chart_data = json.dumps({"series": charts, "windows": [w["range"] for w in report["windows"]]},
                            allow_nan=False).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clydie longitudinal lifetime</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:960px;margin:2.5rem auto;padding:0 1.2rem;color:#253530;background:#f8f9f4}}
a{{color:#21644d}} li{{margin-bottom:.65rem}} canvas{{display:block;width:100%;max-width:840px;background:white}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f3ec;padding:.6rem}} summary{{cursor:pointer}}
label,select{{font:inherit}} select{{max-width:100%}} h2{{margin-top:2rem}}
</style>
<main><h1>Clydie longitudinal lifetime</h1>
<p>{report["committedDecisions"]:,} committed decisions · {report["windowSize"]:,} decisions per window</p>
<p><a href="longitudinal.json">Download machine-readable analysis</a></p>
<h2>Developmental curves</h2>
<label for="metric">Measure</label> <select id="metric"></select>
<canvas id="curve" width="840" height="300" aria-label="Selected metric across decision windows"></canvas>
<p id="legend"></p>
<p>Paired outcomes and experience mix share the same window boundaries. Retained-trajectory statistics cover surviving observations. Recurrence alone does not establish reliable control.</p>
<h2>All available evidence</h2>
<p>Coverage varies across windows. Sequence and configuration statistics describe the surviving records.</p>
{"".join(windows)}
<h2>Matched behavioral specimens</h2>
<p>Only intervals with both prespecified episodes and complete records enter the comparison.</p>
<p>{matched_note}</p>{"".join(matched_rows) or "<p>No prespecified observation slot has been reached.</p>"}
<h2>Independent diagnostic batteries</h2>{"".join(diagnostics) or "<p>No committed diagnostic reports are available.</p>"}
<h2>Developmental specimens</h2><ul>{"".join(specimens)}</ul>
{("<h2>Shared-play specimens</h2><ul>" + "".join(encounter_examples) + "</ul>") if encounter_examples else ""}
<h2>Social lineage</h2><pre>{render({"lineage": report["lineage"], "retrievalByWindow": [{"range": w["range"], **w["sourceStrata"].get("retrieval", {})} for w in report["windows"] if w["sourceStrata"].get("retrieval")]})}</pre>
<h2>Configuration and extension history</h2><pre>{render({k: report[k] for k in (
    "originalConfiguration", "configurationView", "inputFingerprints", "extensions", "anchorRecovery", "socialStoragePolicies", "paperPolicies")})}</pre>
<h2>Computational costs and storage</h2><pre>{render(report["resources"])}</pre>
<h2>Methods</h2><pre>{render(report["methods"])}</pre>
</main>
<script type="application/json" id="chart-data">{chart_data}</script>
<script>
const data = JSON.parse(document.querySelector('#chart-data').textContent);
const select = document.querySelector('#metric');
const legend = document.querySelector('#legend');
const context = document.querySelector('#curve').getContext('2d');
const colors = ['#166859', '#a04f32'];
for (const name of Object.keys(data.series)) select.add(new Option(name, name));
function draw() {{
  const series = data.series[select.value];
  context.clearRect(0, 0, 840, 300);
  context.font = '13px system-ui';
  context.fillStyle = '#253530';
  const values = series ? Object.values(series).flat().filter(n => n !== null) : [];
  if (!values.length) {{ context.fillText('No available observations', 70, 40); legend.textContent = ''; return; }}
  const low = Math.min(...values), high = Math.max(...values);
  const pad = (high - low || Math.abs(high) || 1) * .08;
  const x = i => 82 + i * 720 / Math.max(1, data.windows.length - 1);
  const y = n => 252 - 224 * (n - low + pad) / (high - low + 2 * pad);
  for (let i = 0; i <= 4; i++) {{
    const value = low - pad + (high - low + 2 * pad) * i / 4;
    const row = y(value);
    context.fillText(value.toPrecision(3), 8, row + 4);
    context.fillStyle = '#dbe0d7'; context.fillRect(78, row, 732, 1); context.fillStyle = '#253530';
  }}
  for (let i = 0; i < data.windows.length; i += Math.max(1, Math.ceil(data.windows.length / 6))) {{
    context.fillText(data.windows[i][1].toLocaleString(), x(i) - 9, 276);
  }}
  Object.values(series).forEach((points, j) => {{
    context.strokeStyle = colors[j]; context.fillStyle = colors[j]; context.lineWidth = 2;
    points.forEach((v, i) => {{
      if (v === null) return;
      if (i > 0 && points[i-1] !== null) {{
        context.beginPath(); context.moveTo(x(i-1), y(points[i-1])); context.lineTo(x(i), y(v)); context.stroke();
      }}
      context.beginPath(); context.arc(x(i), y(v), 3, 0, 2 * Math.PI); context.fill();
    }});
  }});
  legend.replaceChildren(...Object.keys(series).map((name, i) => {{
    const item = document.createElement('span'); item.style.color = colors[i]; item.textContent = '● ' + name + '  '; return item;
  }}));
}}
select.addEventListener('change', draw);
draw();
</script>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lifetime", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--window", type=int, default=10_000)
    parser.add_argument("--artifact-links", help="Override artifact links relative to the output directory.")
    parser.add_argument("--export", choices=("inspection", "research"),
                        help="Create a verified export in a new directory.")
    args = parser.parse_args()
    if args.window <= 0 or args.output.is_relative_to(args.lifetime):
        parser.error("Use a positive window and an output directory outside the source lifetime.")
    if args.export and (args.output.exists() or args.artifact_links):
        parser.error("An export needs a new output directory and uses its own relative artifact links.")
    revision = source_revision(args.export == "research")
    started = perf_counter()
    inputs = AnalysisFiles(args.lifetime, track=args.export == "research")
    temp_parent = None
    if args.export:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp_parent = args.output.parent
    # Keep the SQLite read transaction short. Export the exact analyzed snapshot.
    with TemporaryDirectory(dir=temp_parent) as scratch:
        snapshot_path = Path(scratch) / "snapshot.sqlite3"
        with closing(sqlite3.connect(snapshot_path)) as snapshot:
            source = (args.lifetime / "lifetime.sqlite3").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(source, uri=True)) as db:
                db.backup(snapshot, pages=64, sleep=.05)
            checks = verify_specimens(args.lifetime, snapshot) if args.export else None
            if checks and not checks["ok"]:
                parser.exit(1, json.dumps(checks, indent=2) + "\n")
            report = collect(snapshot, args.lifetime, args.window, inputs)
        report["analysisSourceRevision"] = revision
        report["analysisConfiguration"] = {"window": args.window, "motorGridWidths": MOTOR_GRIDS,
                                           "specimenInterval": PERIODIC_INTERVAL, "specimenOffsets": PERIODIC_OFFSETS,
                                           "matchedEpisodeDecisionBudget": report["matchedBehavior"]["decisionsPerEpisode"]}
        report["resources"]["analysisSeconds"] = perf_counter() - started
        bundle = Path(scratch) / "bundle"
        output = bundle / "analysis" if args.export else args.output
        output.mkdir(parents=True, exist_ok=True)
        prefix = "../lifetime" if args.export else args.artifact_links or quote(
            os.path.relpath(args.lifetime, args.output), safe="/")
        write_json(output / "longitudinal.json", report)
        (output / "longitudinal.html").write_text(page(report, prefix.rstrip("/") + "/"), encoding="utf-8")
        if args.export:
            package(args.lifetime, bundle, snapshot_path, report, inputs.consumed, checks, args.export)
            bundle.rename(args.output)


if __name__ == "__main__":
    main()
