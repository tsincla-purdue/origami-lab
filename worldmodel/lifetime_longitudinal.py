"""Read-only longitudinal analysis of a committed Stage 2.5 or 2.6 lifetime."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
import gzip
import html
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import quote

from .lifetime_experience import GAIN_EDGES, MOTOR_OBSERVATIONS, selected_gain_histogram
from .lifetime_extension import history


MOTOR_GRIDS = (.25, .5)
TRANSFORMATIONS = ("fold", "unfold", "flip")
MEASURES = ("tactileMSE", "sharedDecoderMSE", "visualEmbeddingMSE", "visualFieldMSE", "handModeError",
            "gripAcquiredAccuracy", "gripFailedAccuracy", "snapAcquiredAccuracy", "snapLostAccuracy")


def ratio(a, b):
    return a / b if b else None


def entropy(counter):
    total = sum(counter.values())
    return -sum((n / total) * math.log2(n / total) for n in counter.values() if n) if total else None


def read_json(path):
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                return json.load(stream)
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def available(paths, name):
    for base in paths:
        value = read_json(base / name)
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

    def observe(self, tokens, outcomes, successes):
        for n, counts in self.grams.items():
            current = Counter(" → ".join(tokens[i:i+n]) for i in range(len(tokens)-n+1))
            counts.update(current)
            self.episodes[n].update(current.keys())
        self.outcomes.update(f"{token} → {result}" for token, result in zip(tokens, outcomes, strict=True))
        hits = [" → ".join(tokens[i-2:i+1]) for i in range(2, len(tokens)) if successes[i]]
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
        self.configuration_counts = set()
        self.sequences = {width: SequenceCounts() for width in MOTOR_GRIDS}
        self.max_decisions = start

    def add(self, row, paths):
        n = row["completed"]
        self.episodes += 1
        self.completed += n
        merge_pairs(self.metrics, row["prospective"])
        behavior = row["behavior"]
        for key in ("actions", "events", "selection", "actionsFollowingSnap", "contactCategories"):
            self.categories[key].update(behavior.get(key, {}))
        for key in ("traceBoutLengths", "gripContinuationMoves"):
            self.categories[key].update(behavior.get(key, []))
        for key in ("contactDecisions", "encounteredLocationRevisits", "failedDecisions", "consecutiveFailedActions"):
            self.totals[key] += behavior.get(key, 0)
        self.coverage[behavior["workspaceCells"]] += 1
        for key in ("meanSelectedInformationGain", "meanSelectedFamiliarity"):
            if behavior[key] is not None:
                self.gains[key] += behavior[key] * n
                self.gains[key + "Count"] += n
        transforms = behavior["acceptedMaterialTransformations"]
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
        trajectory = available(paths, "episode.json.gz")
        motor = observed.get("motor")
        if motor is not None or trajectory is not None:
            motor = motor if motor is not None else trajectory["worldmodelBehavior"]
            self.totals.update({k: motor[k] for k in MOTOR_OBSERVATIONS if isinstance(motor[k], int)})
            self.categories["motorValidationOutcomes"].update(motor["validationOutcomes"])
            self.categories["actionsFollowingGrip"].update(motor["afterGripActions"])
            self.raw_counts["episodesWithMotorOutcomeCounts"] += 1
        if trajectory:
            self.add_motor(trajectory)
        projected = available(paths, "experience.json.gz")
        histogram = observed.get("selectedGainHistogram")
        if projected and len(projected["transitions"]) == n:
            if histogram is None:
                histogram = selected_gain_histogram(projected["choices"])
            self.add_projection(projected)
        elif n:
            self.raw_counts["episodesWithoutProjection"] += 1
        if histogram is not None:
            self.gain_bins.update(dict(enumerate(histogram)))

    def add_motor(self, host):
        self.raw_counts["canonicalMotorEpisodes"] += 1
        self.raw_counts["canonicalMotorDecisions"] += host["worldmodelBehavior"]["decisions"]
        accepted = []
        for attempt in host["experiment"]["attempts"][len(host["initial"]["attempts"]):]:
            operation = attempt.get("operation", "fold")
            if operation in TRANSFORMATIONS:
                self.categories["materialAttemptOutcomes"][operation + "/" + attempt["validation"]["status"]] += 1
                if attempt["validation"]["status"] == "accepted":
                    accepted.append(operation)
                    self.configuration_counts.add(geometry_signature(attempt["state"]))
        for a, b in zip(accepted, accepted[1:]):
            self.categories["transformationTransitions"][f"{a} → {b}"] += 1
            self.material["successiveTransformations"] += 1
            self.material["repeatedTransformations"] += a == b
            self.material["reversalPairs"] += (a, b) in (("fold", "unfold"), ("unfold", "fold"), ("flip", "flip"))

    def add_projection(self, data):
        self.raw_counts["projectedEpisodes"] += 1
        self.raw_counts["projectedDecisions"] += len(data["transitions"])
        previous = data["initial"]
        prior_action = None
        prior_events = set()
        coverage = set()
        tokens = {size: [] for size in self.sequences}
        outcomes, successes, grip_length = [], [], 0
        for row in data["transitions"]:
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
        self.categories["projectedWorkspaceOccupancy"].update(f"{x},{y}" for x, y in coverage)
        for size, counts in self.sequences.items():
            counts.observe(tokens[size], outcomes, successes)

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
                                  "repeatedFailureFraction": ratio(self.totals["consecutiveFailedActions"], self.completed),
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
                                     "projectedEpisodes": self.raw_counts["projectedEpisodes"],
                                     **self.raw_counts},
                "sequences": {str(size): seq.result() for size, seq in self.sequences.items()},
                "costs": dict(self.costs)}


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


def collect(db, root, size):
    from .lifetime_specimens import PERIODIC, SPECIMEN_FILES, selection
    status = read_json(root / "status.json") or {}
    extension_records = history(db)
    config = status.get("configuration") or {}
    if extension_records:
        original = extension_records[0]["originalConfiguration"]
        milestones = extension_records[-1]["next"]["milestones"]
    else:
        original = config
        milestones = config.get("milestones", ())
    diagnostics, specimens, windows, rows, total = [], [], [], 0, 0
    current = Window(0, size)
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
                archive = read_json(root / relative / (battery + ".json"))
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
        if reasons := selection(index, first, total, sorted(marks)):
            files = {name: str(path.relative_to(root)) for name in (*SPECIMEN_FILES, "manifest.json")
                     if (path := next((base / name for base in paths if (base / name).is_file()), None))}
            specimens.append({"episode": index, "decisions": total, "selection": reasons,
                              "archived": paths[0].is_dir(), "files": files,
                              "unavailable": [name for name in SPECIMEN_FILES if name not in files]})
        while first >= current.end:
            windows.append(current.result())
            current = Window(current.end, size)
        if total <= current.end:
            current.max_decisions = max(total, current.max_decisions)
            current.add(row, paths)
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
    return {"version": 1, "committedDecisions": total, "journalRows": rows, "windowSize": size,
            "windows": windows, "diagnostics": diagnostics, "specimens": specimens, "baseline": baseline,
            "originalConfiguration": original, "configurationView": config, "inputFingerprints": status.get("inputs"),
            "extensions": extension_records, "resources": {**inventory(root),
                "statusGeneration": status.get("checkpointGeneration"),
                "runtimePeakResidentBytes": status.get("workerPeakResidentBytes"), "runtimeDiskView": status.get("disk")},
            "methods": {"periodicSpecimenDecisions": PERIODIC, "motorGridWidths": MOTOR_GRIDS,
                        "motorToken": "Command and floored target cell (current hand position for commands without a target), with pre-action hand mode.",
                        "boundaryEpisodes": "An episode spanning windows is excluded from window estimates and its decisions are counted as omitted in each affected window.",
                        "prediction": "Per-group paired counts and sums. Relative improvement is the signed advantage divided by the frozen mean. Accuracy uses adaptive minus frozen; errors use frozen minus adaptive.",
                        "experienceMix": "Group sizes and prediction counts are reported independently; groups can overlap. Error trends may reflect a changing experience mix.",
                        "retained": "Trajectory statistics describe available observations. Pruned records remain unavailable; the sample may differ across windows.",
                        "material": "Observable configuration diversity counts coarse transformed facet-centroid, ordering, crease-count and paper-side signatures from accepted transformations in canonical replays.",
                        "patterns": "Sequences do not span episode boundaries. Successful triplets end with a verified manipulation or grip event on the projected trajectory. Recurrence measures do not demonstrate reliable control or skill."}}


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
                 "revisitFraction", "actionEntropyBits", "meanWorkspaceCellsPerEpisode"):
        charts[name] = {name: [w["behaviorRates"][name] for w in report["windows"]]}
    for name in ("fold", "flip", "unfold", "episodeTransformationFraction", "observedConfigurationDiversity"):
        charts[name] = {name: [w["material"].get(name) for w in report["windows"]]}
    if report["windows"]:
        charts["Observed action 3-gram entropy"] = {
            f"{width} unit grid": [w["sequences"][str(width)]["nGrams"]["3"]["entropyBits"] for w in report["windows"]]
            for width in MOTOR_GRIDS}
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
    for w in report["windows"]:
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
<h2>Window statistics</h2>{"".join(windows)}
<h2>Independent diagnostic batteries</h2>{"".join(diagnostics) or "<p>No committed diagnostic reports are available.</p>"}
<h2>Developmental specimens</h2><ul>{"".join(specimens)}</ul>
<h2>Configuration and extension history</h2><pre>{render({k: report[k] for k in (
    "originalConfiguration", "configurationView", "inputFingerprints", "extensions")})}</pre>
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
    args = parser.parse_args()
    if args.window <= 0 or args.output.is_relative_to(args.lifetime):
        parser.error("Use a positive window and an output directory outside the source lifetime.")
    started = perf_counter()
    # Copy a consistent journal snapshot in batches. Reading retained observations can take longer
    # than SQLite's writer timeout, so do that work after releasing the source connection.
    with TemporaryDirectory() as scratch:
        with closing(sqlite3.connect(Path(scratch) / "snapshot.sqlite3")) as snapshot:
            source = (args.lifetime / "lifetime.sqlite3").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(source, uri=True)) as db:
                db.backup(snapshot, pages=64, sleep=.05)
            report = collect(snapshot, args.lifetime, args.window)
    report["resources"]["analysisSeconds"] = perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.artifact_links or quote(os.path.relpath(args.lifetime, args.output), safe="/")
    (args.output / "longitudinal.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "longitudinal.html").write_text(page(report, prefix.rstrip("/") + "/"), encoding="utf-8")


if __name__ == "__main__":
    main()
