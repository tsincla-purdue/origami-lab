"""Package a longitudinal report and the observations needed to reproduce it."""

import json
from pathlib import Path
import shutil
import subprocess

from .bayes_init import fingerprint
from .lifetime_specimens import verify_specimens


def source_revision(require_clean):
    repo = Path(__file__).resolve().parent.parent
    git = shutil.which("git")
    revision = (subprocess.run([git, "rev-parse", "HEAD"], cwd=repo, text=True,
                               capture_output=True, check=False) if git else None)
    if revision is not None and not revision.returncode:
        if require_clean and subprocess.run([git, "diff", "--quiet", "HEAD", "--"], cwd=repo).returncode:
            raise ValueError("Commit the analysis source changes before creating a research export.")
        return revision.stdout.strip()
    if require_clean:
        raise ValueError("A research export requires a Git checkout to identify the analysis source revision.")
    return None


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def package(root, bundle, snapshot, report, consumed, checks, mode):
    lifetime = bundle / "lifetime"
    lifetime.mkdir()
    paths = {path for specimen in report["specimens"] for path in specimen["files"].values()}
    paths.update(path for diagnostic in report["diagnostics"] for path in diagnostic["files"])
    for window in report["windows"]:
        example = window["sourceStrata"]["prespecifiedExamples"].get("firstEncounterEpisode")
        if example and example["evidence"]:
            for file in ("episode.json.gz", "sources.json.gz"):
                name = f"{example['evidence']}/{file}"
                if name in report["pinnedSocialEvidence"]:
                    paths.add(name)
    for specimen in checks["specimens"]:
        path = f"specimens/{specimen['episode']:08}"
        paths.add(f"{path}/manifest.json")
        paths.update(f"{path}/{name}" for name in specimen["verified"])
    if mode == "research":
        if not report["inputFingerprints"] or not report["originalConfiguration"]:
            raise ValueError("A research export requires the recorded input fingerprints and configuration.")
        paths.update(consumed)
        paths.update(report["pinnedSocialEvidence"])
        shutil.copyfile(snapshot, lifetime / "lifetime.sqlite3")
    for name in sorted(paths):
        source = (root / name).resolve()
        if Path(name).is_absolute() or ".." in Path(name).parts or not source.is_relative_to(root):
            raise ValueError(f"Export input escapes the lifetime directory: {name}")
        target = lifetime / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        digest = consumed.get(name) or report["pinnedSocialEvidence"].get(name)
        if digest and fingerprint(target) != digest:
            raise ValueError(f"Observation disagrees with its recorded hash: {name}")
    if not verify_specimens(lifetime)["ok"]:
        raise ValueError("Specimen copies disagree with their retained manifests.")
    write_json(bundle / "specimen-check.json", checks)
    manifest = {"mode": mode, "analysis": "analysis/longitudinal.json",
                "analysisSourceRevision": report["analysisSourceRevision"],
                "analysisConfiguration": report["analysisConfiguration"]}
    if mode == "research":
        manifest.update({
            "ledger": "lifetime/lifetime.sqlite3",
            "ledgerSha256": fingerprint(lifetime / "lifetime.sqlite3"),
            "consumedFilesRelativeToLifetime": consumed,
            **{key: report[key] for key in ("committedDecisions", "committedGeneration",
                "originalConfiguration", "configurationView", "inputFingerprints", "extensions", "anchorRecovery", "lineage", "socialStoragePolicies", "paperPolicies")},
        })
    write_json(bundle / "export-manifest.json", manifest)
    with (bundle / "SHA256SUMS").open("w", encoding="utf-8") as stream:
        for path in sorted(bundle.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                stream.write(f"{fingerprint(path)}  {path.relative_to(bundle).as_posix()}\n")
