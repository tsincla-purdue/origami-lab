"""Outcome-independent observation archive. Nothing here is used for learning."""

import json
import os
import shutil

from .bayes_init import fingerprint
from .lifetime_store import atomic_bytes, json_bytes, sync_directory


PERIODIC_INTERVAL = 100_000
PERIODIC_OFFSETS = (20_000, 80_000)
PERIODIC = tuple(start + offset for start in range(0, 1_000_000, PERIODIC_INTERVAL) for offset in PERIODIC_OFFSETS)
EXPERIENCE_FILES = ("experience.json.gz", "retina.bin.gz")
SPECIMEN_FILES = ("episode.json.gz", "worldmodel.json.gz", "experiment.json.gz", "retina.json.gz",
                  *EXPERIENCE_FILES, "predictions.pt", "adaptive-before.pt")


def selection(index, start, end, milestones):
    reasons = ["firstEpisode"] if index == 1 else []
    reasons.extend(f"milestone:{mark}" for mark in milestones if start < mark <= end)
    reasons.extend(f"periodic:{mark}" for mark in PERIODIC if start < mark <= end)
    return reasons


def preserve(store, index, reasons, trace, entry):
    """Link immutable artifacts already written by the canonical capture/verification path."""
    if not reasons:
        return None
    folder = store.root / "specimens" / f"{index:08}"
    if (folder / "manifest.json").is_file():
        return folder.relative_to(store.root).as_posix()
    files = {}
    for name in SPECIMEN_FILES:
        source = store.root / trace / name if trace else None
        if (source is None or not source.is_file()) and entry and name in EXPERIENCE_FILES:
            source = store.root / entry["directory"] / name
        if source is None or not source.is_file():
            continue
        digest = fingerprint(source)
        if entry and name in EXPERIENCE_FILES and digest != entry["fingerprints"][name]:
            raise ValueError(f"Specimen input disagrees with committed experience: {source}")
        files[name] = (source, digest)
    if not files:
        return None
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    for name, (source, _) in files.items():
        os.link(source, folder / name)
    atomic_bytes(folder / "manifest.json", json_bytes({
        "episode": index, "selection": reasons, "sha256": {n: digest for n, (_, digest) in files.items()},
        "unavailable": [n for n in SPECIMEN_FILES if n not in files],
    }))
    sync_directory(folder.parent)
    return folder.relative_to(store.root).as_posix()


def migrate(store):
    """Archive surviving historical specimens before future rolling retention can age them out."""
    for index, raw in store.journal(1):
        record = json.loads(raw)
        end = record["decisions"]
        reasons = selection(index, end - record["completed"], end, store.config["milestones"])
        if reasons:
            preserve(store, index, reasons, record["trace"], record["experience"])


def verify_specimens(root, db=None):
    """Check the archive at a committed boundary. Inspection bundles can supply manifests alone."""
    directory = root / "specimens"
    folders = {path.name for path in directory.glob("*") if path.is_dir() and path.name.isdecimal()}
    if db is not None:
        latest = db.execute("SELECT max(idx) FROM ledger").fetchone()[0]
        folders = {name for name in folders if latest is not None and int(name) <= latest}
        for (raw,) in db.execute("SELECT record FROM ledger WHERE idx > 0"):
            row = json.loads(raw)
            if row.get("specimen"):
                folders.add(f"{row['episode']:08}")
    checks = []
    for name in sorted(folders):
        path = directory / name
        result = {"episode": int(name), "verified": [], "missing": [], "corrupted": [],
                  "unavailableAtArchive": []}
        checks.append(result)
        try:
            manifest_path = path / "manifest.json"
            if path.is_symlink() or manifest_path.is_symlink():
                raise ValueError("Expected a regular specimen manifest.")
            manifest = json.loads(manifest_path.read_bytes())
            expected, unavailable = manifest["sha256"], manifest["unavailable"]
            if (manifest["episode"] != int(name) or not isinstance(expected, dict) or not expected
                    or not isinstance(unavailable, list) or not all(isinstance(n, str) for n in unavailable)
                    or len(set(unavailable)) != len(unavailable) or set(expected).intersection(unavailable)
                    or set(expected).union(unavailable) != set(SPECIMEN_FILES)
                    or any(not isinstance(digest, str) or len(digest) != 64
                           or set(digest).difference("0123456789abcdef") for digest in expected.values())):
                raise ValueError("Invalid specimen manifest.")
        except FileNotFoundError:
            result["missing"].append("manifest.json")
            continue
        except (OSError, UnicodeError, ValueError, KeyError, TypeError):
            result["corrupted"].append("manifest.json")
            continue
        result["unavailableAtArchive"] = unavailable
        for artifact, digest in sorted(expected.items()):
            file = path / artifact
            try:
                if file.is_symlink() or fingerprint(file) != digest:
                    result["corrupted"].append(artifact)
                else:
                    result["verified"].append(artifact)
            except FileNotFoundError:
                result["missing"].append(artifact)
            except OSError:
                result["corrupted"].append(artifact)
    return {"ok": all(not (row["missing"] or row["corrupted"]) for row in checks),
            "checkedSpecimens": len(checks), "ledgerChecked": db is not None, "specimens": checks}


def main():
    import argparse
    from contextlib import closing
    from pathlib import Path
    import sqlite3

    parser = argparse.ArgumentParser(description="Verify retained specimen files against their SHA-256 manifests.")
    parser.add_argument("--lifetime", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--manifests-only", action="store_true", help="Verify an inspection export without a ledger.")
    args = parser.parse_args()
    if args.manifests_only:
        if not args.lifetime.is_dir():
            parser.error("The export directory does not exist.")
        result = verify_specimens(args.lifetime)
    else:
        source = (args.lifetime / "lifetime.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(source, uri=True)) as db:
            db.execute("BEGIN")
            result = verify_specimens(args.lifetime, db)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
