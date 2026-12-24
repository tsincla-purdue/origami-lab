"""Publish atomic read-only lifetime views from the committed ledger."""

import html
import json

from .lifetime_experience import merge_metrics, rates
from .lifetime_store import atomic_bytes, json_bytes
from .temporal_cache import peak_rss
from .recall_ledger import summary


def _json_html(value):
    return html.escape(json.dumps(value, indent=2, allow_nan=False))


def publish(runtime, phase):
    store = runtime.store
    active = store.active or {"index": 0, "decisions": 0, "optimizerSteps": 0, "replay": (),
                              "evaluations": (), "cumulative": {}}
    recent = [json.loads(raw) for _, raw in store.journal(max(1, store.index - 9))]
    rolling = {}
    for row in recent:
        merge_metrics(rolling, row["prospective"])
    current = recent[-1] if recent else {}
    replay = active["replay"]
    status = {
        "version": 1, "phase": phase, "episodes": active["index"], "decisions": active["decisions"],
        "optimizerSteps": active["optimizerSteps"], "posteriorObservations": (
            active["policy"]["posterior"]["count"] if store.active else runtime.agent.bayes.initial_count),
        "checkpointGeneration": store.index, "configuration": runtime.configuration, "inputs": runtime.inputs,
        "replay": {"episodes": len(replay), "decisions": sum(row["count"] for row in replay),
                   "capacity": runtime.args.replay_decisions,
                   "oldest": replay[0]["index"] if replay else None, "newest": replay[-1]["index"] if replay else None},
        "disk": store.reported_usage(), "workerPeakResidentBytes": peak_rss(),
        "lastEpisode": {key: current[key] for key in (
            "ending", "completed", "partialDecisions", "stage28", "stage281", "stage282", "stage31", "stage33", "stage34", "behavior", "captureSeconds",
            "verificationTrainingSeconds",
        ) if key in current},
        "latestTraining": next((r["training"] for r in reversed(recent) if r["training"] is not None), None),
        "rollingProspectiveLastTenEpisodes": rates(rolling), "cumulativeProspective": rates(active["cumulative"]),
        "evaluations": list(active["evaluations"]),
        "target": runtime.args.run_target,
    }
    status["paper"] = runtime.paper.status(current)
    if "stage35" in active:
        status["stage35"] = current["stage35"]
        status["continuation35"] = runtime.continuation35
        status["paper"]["physicalAge"] = status["paper"]["age"]
        status["paper"]["age"] = (current["stage35"]["B"] - 1) % runtime.paper.configured + 1
    if "stage281" in active:
        head = active["stage281"]["head"]
        status["visualPredictor"] = {"version": head["version"], "validation": head["validation"]}
    autobiography = ""
    if "stage31" in active:
        stage = active["stage31"]
        s = stage["memory"]
        totals = s["totals"]
        pool = list(s["pool"].values())
        recalls = sum(m["recalls"] for m in pool)
        status["stage31"] = dict(
            arm=stage["arm"], schema=stage["config"]["schema"], calibration=stage["config"]["calibration"],
            scales=stage["config"]["scales"], counts=totals,
            lifetimeByTrigger={k: summary(v) for k,v in stage["accounting"]["totals"].items()},
            retainedOnly=dict(memories=len(pool),uniqueRecalled=sum(bool(m["recalls"]) for m in pool),
                largestShare=max((m["recalls"] for m in pool),default=0)/max(1,recalls),
                oldestAge=max((s["now"]-m["birth"] for m in pool),default=0)),
            perThousandEligible=(1000*(totals.get("spontaneous",0)+totals.get("associative",0))/totals["eligible"]
                                 if totals.get("eligible") else None))
        snapshot = store.root.with_name(store.root.name+"-autobiography.html")
        link = f'<a href="../{html.escape(snapshot.name)}">Open snapshot</a>' if snapshot.is_file() else ""
        autobiography = (f'<h2>Autobiographical memory</h2>{link}<pre>{_json_html(status["stage31"])}</pre>'
                          '<p>On a stopped copy run node scripts/export-autobiography.mjs --input COPY --output COPY-autobiography.html</p>')
    if "stage33" in active:
        stage = active["stage33"]
        status["stage33"] = dict(binding=stage["binding"], counts=stage["observer"]["totals"],
                                  evidence=stage.get("detail"), active=stage["workspace"]["root"])
        autobiography += f'<h2>Associative thought</h2><pre>{_json_html(status["stage33"])}</pre>'
    if "stage34" in active:
        stage = active["stage34"]
        focus = stage["policy"]["focus"] or {}
        status["stage34"] = dict(mode=stage["binding"]["mode"], fingerprint=stage["binding"]["fingerprint"],
                                 focus={key: focus[key] for key in ("id", "phase", "channel", "checks", "stale",
                                                                   "missing", "errors") if key in focus})
        autobiography += f'<h2>Sustained intention</h2><pre>{_json_html(status["stage34"])}</pre>'
    gallery = []
    if "stage282" in active:
        mechanics = active["stage282"]
        status["paperMechanics"] = {key: mechanics[key] for key in ("version", "mechanics", "gallery", "totals")}
        for row in mechanics["gallery"]:
            label = f"Sheet {row['sheetStart']:,} · depth {row['depth']} · {row['reason']}"
            gallery.append(f'<li><a href="constructions/{row["digest"]}.json.gz">{html.escape(label)}</a></li>')
    if getattr(store, "social_deployment", None):
        status["socialStoragePolicy"] = store.social_deployment
    if store.pending_anchors:
        expected = store.pending_anchors[0]["expectedEpisode"]
        if expected["ending"] == "decision-limit":
            status["recoveryEpisodeDecisions"] = expected["completed"]
    if current.get("captureSeconds"):
        status["explorationDecisionsPerSecond"] = current["completed"] / current["captureSeconds"]
    training = status["latestTraining"]
    if training and training["seconds"]:
        status["optimizerStepsPerSecond"] = len(training["steps"]) / training["seconds"]
    atomic_bytes(store.root / "status.json", json_bytes(status))
    traces = [p for p in sorted((store.root / "traces").iterdir(), reverse=True) if p.is_dir()]
    links = [f'<li><a href="traces/{p.name}/episode.json.gz">Episode {int(p.name)} motor replay</a> '
             f'<a href="traces/{p.name}/experiment.json.gz">Experiment</a></li>' for p in traces]
    history = []
    for row in status["evaluations"]:
        relative = row["directory"]
        title = f"{row['decisions']:,} decisions"
        if (store.root / relative / "horizons.json").exists():
            title = f'<a href="{html.escape(relative)}/horizons.json">{title}</a>'
        history.append(f"<li>{title} · {row['retentionPairs']} sealed retention pairs · {row['transferPairs']} transfer pairs</li>")
    groups = status["rollingProspectiveLastTenEpisodes"]
    table = []
    for group, measures in groups.items():
        for name, metric in measures.items():
            table.append(f"<tr><td>{html.escape(group)}</td><td>{html.escape(name)}</td><td>{metric['count']}</td>"
                         f"<td>{metric['adaptive']:.6g}</td><td>{metric['frozen']:.6g}</td></tr>")
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clydie lifetime</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:1050px;margin:3rem auto;padding:0 1.4rem;color:#24332b;background:#f6f7f2}}
h1,h2{{line-height:1.12}} a{{color:#245b42}} table{{width:100%;border-collapse:collapse}}
th,td{{padding:.45rem;border-bottom:1px solid #d1d7cc;text-align:left}} pre{{white-space:pre-wrap}}
</style>
<main><h1>Clydie lifetime</h1>
<p>{status["decisions"]:,} decisions · {status["episodes"]:,} episodes · {status["optimizerSteps"]:,} optimizer steps · {html.escape(phase)}</p>
<p>Committed sheet age {status["paper"]["age"]:,} of {status["paper"]["lifetimeDecisions"]:,} decisions</p>
<p>Replay usage {status["replay"]["decisions"]:,} of {status["replay"]["capacity"]:,} decisions</p>
<p><a href="status.json">Status JSON</a> · <a href="metrics.jsonl">Committed episode ledger</a></p>
<h2>Prospective predictions over the last ten episodes</h2>
<table><thead><tr><th>Experience</th><th>Metric</th><th>Count</th><th>Adaptive</th><th>Frozen</th></tr></thead>
<tbody>{"".join(table)}</tbody></table>
<h2>Retention and transfer</h2><ul>{"".join(history)}</ul>
{autobiography}
<h2>Recent behavior</h2><pre>{_json_html(status["lastEpisode"])}</pre>
{f'<h2>Selected constructions</h2><ul>{"".join(gallery)}</ul>' if gallery else ''}
<h2>Training and throughput</h2><pre>{_json_html({key: status[key] for key in (
    "explorationDecisionsPerSecond", "optimizerStepsPerSecond", "disk", "workerPeakResidentBytes") if key in status})}</pre>
<h2>Retained replays</h2><ul>{"".join(links)}</ul>
</main></html>
"""
    atomic_bytes(store.root / "report.html", page.encode("utf-8"))
    return status
