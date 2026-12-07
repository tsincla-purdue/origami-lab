"""Read-only retention, transfer, and retrospective lifetime assessments."""

import os
from pathlib import Path
import subprocess
import sys

import torch

from . import checkpoint
from .bayes_init import fingerprint
from .evaluate_temporal import gap_report, horizon_report, revision_report
from .evaluate_temporal_control import evaluate_pairs, legacy_trials
from .lifetime_store import sync_directory, sync_file
from .temporal import KIND
from .temporal_cache import write_json


@torch.no_grad()
def assess(root, model, reference, saved, controller, decisions, fitted):
    """The runtime provides an isolated adaptive copy, with no action selector or replay handle."""
    args = controller.args
    cache = controller.data["splits"]
    root.mkdir()
    model_path = root / "adaptive.pt"
    identity = {"foundation": saved["provenance"]["foundation"]}
    checkpoint.save({"kind": KIND, "version": 1, "dynamics": model.dynamics.state_dict(),
                     "provenance": saved["provenance"], "variance": saved["variance"],
                     "options": saved["options"]}, model_path)
    identity["temporal"] = fingerprint(model_path)
    frozen_identity = {**identity, "temporal": fingerprint(args.temporal)}
    outputs = {
        "horizons": horizon_report(model, cache["train"], cache["test"], fitted=fitted),
        "gaps": gap_report(model, cache["test"]),
        "revision": revision_report(model, cache["validation"], cache["test"]),
        "oneStep": legacy_trials(model, args.stage15_cases),
    }
    project = Path(__file__).resolve().parent.parent
    for name in ("retention", "transfer"):
        directory = root / name
        command = [args.node, str(project / "scripts" / "temporal-diagnostic.mjs"), "--output", str(directory),
                   "--model", str(model_path), "--foundation", str(args.foundation),
                   "--python", sys.executable, "--threads", str(args.threads)]
        if name == "transfer":
            command.append("--transfer")
        if decisions:
            command.extend(("--reference", str(args.temporal)))
        subprocess.run(command, cwd=project, stdout=sys.stderr, check=True, timeout=600)
        outputs[name] = evaluate_pairs(model, directory / "forecast-input.json", directory / "forecasts.json",
                                       directory / "trials.json", identity)
        if name == "retention" and os.getenv("CLYDIE_TEST_INTERRUPT_DIAGNOSTIC") == str(decisions):
            os._exit(90)
        if decisions:
            outputs[name]["frozenComparison"] = evaluate_pairs(reference, directory / "forecast-input.json",
                directory / "reference-forecasts.json", directory / "trials.json",
                frozen_identity, ledger_key="referenceSha256")["byFamilyAndHorizon"]
    if decisions:
        outputs["frozenCorpusComparison"] = {
            "checkpoint": frozen_identity,
            "horizons": horizon_report(reference, cache["train"], cache["test"], fitted=fitted),
            "gaps": gap_report(reference, cache["test"]),
            "revision": revision_report(reference, cache["validation"], cache["test"]),
            "oneStep": legacy_trials(reference, args.stage15_cases),
        }
    for name, report in outputs.items():
        write_json(root / (name + ".json"), {"lifetimeDecisions": decisions, "checkpoint": identity, "results": report})
    files = list(root.rglob("*"))
    for file in files:
        if file.is_file():
            sync_file(file)
    for directory in sorted((p for p in files if p.is_dir()), key=lambda p: -len(p.parts)):
        sync_directory(directory)
    sync_directory(root)
    sync_directory(root.parent)
    return {
        "decisions": decisions, "directory": str(root.relative_to(controller.store.root)).replace("\\", "/"),
        "snapshot": identity["temporal"],
        "untouchedSharedMSE": outputs["horizons"]["horizons"][1]["untouchedWithVision"]["temporal/sharedDecoderMSE"],
        "naturalGap": outputs["gaps"]["natural"]["groups"].get("changed", {}),
        "retentionPairs": len(outputs["retention"]["pairs"]), "transferPairs": len(outputs["transfer"]["pairs"]),
        "retentionFourStep": outputs["retention"]["byFamilyAndHorizon"]["all"][4]["contrast"]["tactileLatent"],
        "transferFourStep": outputs["transfer"]["byFamilyAndHorizon"]["all"][4]["contrast"]["tactileLatent"],
    }
