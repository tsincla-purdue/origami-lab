"""Verify, back up and fork a stopped Clydie lifetime without starting it."""

import argparse
import ctypes
import json
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from .bayes_init import fingerprint
from .continual_lifetime import input_identities
from .lifetime_store import Store, atomic_bytes, json_bytes, sync_directory, sync_file, writer_lock


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def parent_environment(python, node):
    result = {"node": subprocess.check_output([node or "node", "--version"], text=True).strip()}
    if python:
        code = """
from importlib.metadata import distributions
import json, platform, torch
print(json.dumps({"python": platform.python_version(), "torch": torch.__version__,
    "pythonPackages": dict(sorted((item.metadata["Name"], item.version) for item in distributions()))}))
"""
        result.update(json.loads(subprocess.check_output([str(python), "-c", code], text=True)))
    return result


def inspect(root, args, inputs):
    store = Store(root, {}, existing=True)
    try:
        if store.db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed.")
        anchor = store.active
        if (store.recovery_required or anchor is None or store.previous is None
                or store.index != args.anchor_generation or anchor["decisions"] != args.anchor_decisions
                or store.previous["index"] != store.index - 1):
            raise ValueError("Both the requested anchor and its immediately preceding generation must verify.")
        if any(s["inputs"] != inputs for s in (anchor, store.previous)):
            raise ValueError("The supplied original inputs do not match both checkpoint manifests.")
        return {"generation": store.index, "decisions": anchor["decisions"],
                "checkpointSha256": fingerprint(store.generation(store.index)),
                "previousCheckpointSha256": fingerprint(store.generation(store.previous["index"])),
                "inputs": inputs, "configuration": anchor["configuration"],
                "optimizerSteps": anchor["optimizerSteps"], "posteriorObservations": anchor["policy"]["posterior"]["count"],
                "replayEpisodes": len(anchor["replay"]), "replayDecisions": sum(row["count"] for row in anchor["replay"])}
    finally:
        store.db.close()


BACKUP_METADATA = {".writer.lock", "backup-manifest.json", "parent.env", "parent-package-lock.json"}


def files(root):
    result = {}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"Fork source contains a symlink: {name}")
        if path.is_file() and name not in BACKUP_METADATA:
            result[name] = {"bytes": path.stat().st_size, "sha256": fingerprint(path)}
    return result


def copy_verified(src, dst, expected):
    for name, identity in expected.items():
        dest = dst / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, dest)
        if fingerprint(dest) != identity["sha256"]:
            raise ValueError(f"Copied artifact disagrees with the manifest: {name}")
        sync_file(dest)
    for path in sorted((p for p in dst.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        sync_directory(path)
    sync_directory(dst)


def publish(source, destination):
    # Linux renameat2 with RENAME_NOREPLACE makes the emptiness check atomic even
    # when a different process does not participate in the destination lock.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)
    sync_directory(destination.parent)


def restore_backup(args):
    if (args.destination.is_relative_to(args.backup) or args.backup.is_relative_to(args.destination)
            or not args.destination.parent.is_dir()):
        raise ValueError("Restore to an unused, independent destination directory.")
    with writer_lock(args.backup.parent / f".{args.backup.name}.backup.lock"), writer_lock(
            args.destination.parent / f".{args.destination.name}.fork.lock"):
        if os.path.lexists(args.destination):
            raise FileExistsError("Use an unused restore destination.")
        manifest = json.loads((args.backup / "backup-manifest.json").read_bytes())
        expected, anchor = manifest["files"], manifest["anchor"]
        if files(args.backup) != expected:
            raise ValueError("Backup content disagrees with its manifest.")
        if fingerprint(args.backup / "parent-package-lock.json") != manifest["environment"]["parentPackageLockSha256"]:
            raise ValueError("Backup package lock disagrees with its manifest.")
        recorded_env = manifest["environment"].get("serviceEnvironmentSha256")
        if recorded_env and fingerprint(args.backup / "parent.env") != recorded_env:
            raise ValueError("Backup systemd environment disagrees with its manifest.")
        args.anchor_generation, args.anchor_decisions = anchor["generation"], anchor["decisions"]
        inputs = input_identities(args)
        with TemporaryDirectory(prefix=".clydie-restore-", dir=args.destination.parent) as scratch:
            staged = Path(scratch) / "restored"
            staged.mkdir()
            copy_verified(args.backup, staged, expected)
            observed = inspect(staged, args, inputs)
            if observed != anchor:
                raise ValueError("Restored backup has a different scientific anchor.")
            (staged / ".writer.lock").touch()
            sync_directory(staged)
            publish(staged, args.destination)
        print(json_bytes({"operation": "restore", "anchor": anchor}).decode(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("dry-run", "execute", "restore"))
    for name in ("source", "destination", "backup", "parent-checkout", "foundation", "bayes", "temporal", "cache"):
        parser.add_argument("--" + name, required=name not in ("source", "parent-checkout"), type=lambda p: Path(p).resolve())
    parser.add_argument("--stage15-cases", type=lambda p: Path(p).resolve())
    parser.add_argument("--parent-environment", type=lambda p: Path(p).resolve(),
                        help="Copy the private parent systemd environment into the backup.")
    parser.add_argument("--parent-python", type=Path, help="Record the parent interpreter and installed package versions.")
    parser.add_argument("--parent-node", help="Record the parent Node version from its configured executable.")
    parser.add_argument("--probe-copy", action="store_true", help="Mark the fork as a disposable human-free diagnostic copy.")
    parser.add_argument("--anchor-generation", type=int, default=4000)
    parser.add_argument("--anchor-decisions", type=int, default=1_000_000)
    parser.add_argument("--min-free-mib", type=int, default=1024)
    args = parser.parse_args()
    if os.name != "posix" or platform.system() != "Linux":
        parser.error("Atomic fork publication requires Linux.")
    os.umask(0o077)
    torch.set_num_threads(2)
    if args.operation == "restore":
        restore_backup(args)
        return
    if args.source is None or args.parent_checkout is None:
        parser.error("Fork operations require --source and --parent-checkout.")
    roots = (args.source, args.destination, args.backup)
    if any(a.is_relative_to(b) for i, a in enumerate(roots) for j, b in enumerate(roots) if i != j):
        parser.error("Use independent, non-overlapping source, backup and destination roots.")
    if (not (args.source / "lifetime.sqlite3").is_file() or not (args.source / ".writer.lock").is_file()
            or not args.destination.parent.is_dir() or not args.backup.parent.is_dir()
            or args.min_free_mib < 0 or args.anchor_generation < 1 or args.anchor_decisions < 1):
        parser.error("Use an existing initialized source and existing backup and destination parents.")
    if subprocess.run(["git", "-C", str(args.parent_checkout), "diff", "--quiet", "HEAD"]).returncode:
        parser.error("The pinned parent checkout must have clean tracked files.")
    with writer_lock(args.source / ".writer.lock"), writer_lock(
            args.destination.parent / f".{args.destination.name}.fork.lock"), writer_lock(
            args.backup.parent / f".{args.backup.name}.backup.lock"):
        if os.path.lexists(args.destination) or os.path.lexists(args.backup):
            raise FileExistsError("Use unused backup and destination paths.")
        inputs = input_identities(args)
        anchor = inspect(args.source, args, inputs)
        expected = files(args.source)
        projected = sum(entry["bytes"] for entry in expected.values())
        reserve = args.min_free_mib * 1024**2
        for parent in (args.destination.parent, args.backup.parent):
            copies = 3 if args.destination.parent.stat().st_dev == args.backup.parent.stat().st_dev else (
                2 if parent == args.backup.parent else 1)
            if shutil.disk_usage(parent).free < copies * projected + reserve:
                raise ValueError("Insufficient disk space for backup, restore test and independent fork.")
        parent = args.source / "lineage.json"
        parent_id = (json.loads(parent.read_bytes())["lineageId"] if parent.is_file()
                     else f"ancestor:{anchor['checkpointSha256']}")
        metadata = {"schema": 1, "parentId": parent_id, "anchor": anchor, "diagnosticCopy": args.probe_copy,
                    "parentCodeRevision": revision(args.parent_checkout),
                    "forkCodeRevision": revision(Path(__file__).resolve().parent.parent),
                    "createdAt": datetime.now(timezone.utc).isoformat(),
                    "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                    "node": subprocess.check_output(["node", "--version"], text=True).strip(),
                                    "parentPackageLockSha256": fingerprint(args.parent_checkout / "package-lock.json"),
                                    "pythonPackages": dict(sorted((item.metadata["Name"], item.version) for item in distributions())),
                                    "platform": platform.platform(),
                                    "parentRuntime": parent_environment(args.parent_python, args.parent_node)}}
        if args.parent_environment:
            metadata["environment"]["serviceEnvironmentSha256"] = fingerprint(args.parent_environment)
        if args.operation == "execute":
            with TemporaryDirectory(prefix=".clydie-backup-", dir=args.backup.parent) as scratch:
                backup = Path(scratch) / "backup"
                restore = Path(scratch) / "restore"
                backup.mkdir()
                restore.mkdir()
                copy_verified(args.source, backup, expected)
                if args.parent_environment:
                    data = args.parent_environment.read_bytes()
                    if sha256(data).hexdigest() != metadata["environment"]["serviceEnvironmentSha256"]:
                        raise ValueError("The parent service environment changed during backup.")
                    atomic_bytes(backup / "parent.env", data)
                atomic_bytes(backup / "parent-package-lock.json", (args.parent_checkout / "package-lock.json").read_bytes())
                atomic_bytes(backup / "backup-manifest.json", json_bytes({**metadata, "files": expected}))
                copy_verified(backup, restore, expected)
                if inspect(restore, args, inputs) != anchor:
                    raise ValueError("Restored backup has a different scientific anchor.")
                publish(backup, args.backup)
            with TemporaryDirectory(prefix=".clydie-fork-", dir=args.destination.parent) as scratch:
                staged = Path(scratch) / "fork"
                staged.mkdir()
                copy_verified(args.backup, staged, expected)
                if inspect(staged, args, inputs) != anchor:
                    raise ValueError("Fork has a different scientific anchor.")
                # A future fork inherits scientific state and prior evidence, but starts its own catalogue.
                metadata["lineageId"] = str(uuid4())
                atomic_bytes(staged / "lineage.json", json_bytes(metadata))
                (staged / ".writer.lock").touch()
                sync_directory(staged)
                publish(staged, args.destination)
        print(json_bytes({"operation": args.operation, "sourceBytes": projected, **metadata}).decode(), end="")


if __name__ == "__main__":
    main()
