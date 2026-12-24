"""A single-writer lifetime journal and two recoverable checkpoint generations."""

from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from . import checkpoint
from .bayes_init import fingerprint
from .lifetime_social import publish_social, reconcile
from .lifetime_social_storage import allowances, files, pages
from .lifetime_extension import append_recovery, pending_anchor_recoveries, record_anchor_fallback

KIND = "clydie-wm-developmental-lifetime"


def gallery_entries(state):
    gallery = state.get("stage282", {})
    return [*gallery.get("gallery", []), *gallery.get("galleryAlternates", [])]


def json_bytes(data):
    return (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def sync_file(path):
    with Path(path).open("rb+") as source:
        os.fsync(source.fileno())


def sync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def atomic_bytes(path, data):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    try:
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        name.unlink(missing_ok=True)


def save_checkpoint(path, value):
    """Save through a stream so ZIP member names do not depend on a temporary filename."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            torch.save(value, temp)
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            temp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        name.unlink(missing_ok=True)

@contextmanager
def writer_lock(path):
    with Path(path).open("a+b") as handle:
        if os.name == "nt":
            from msvcrt import locking, LK_NBLCK, LK_UNLCK
            if not handle.seek(0, os.SEEK_END):
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            lock, unlock = (lambda kind=kind: locking(handle.fileno(), kind, 1) for kind in (LK_NBLCK, LK_UNLCK))
        else:
            from fcntl import flock, LOCK_EX, LOCK_NB, LOCK_UN
            lock = lambda: flock(handle, LOCK_EX | LOCK_NB)
            unlock = lambda: flock(handle, LOCK_UN)
        try:
            lock()
        except OSError as error:
            raise RuntimeError(f"Another process owns the lifetime: {Path(path).parent}") from error
        try:
            yield
        finally:
            unlock()


def retained_episodes(episodes, capacity):
    used = sum(e["count"] for e in episodes)
    first = 0
    while used > capacity:
        used -= episodes[first]["count"]
        first += 1
    return episodes[first:]


class Store:
    def __init__(self, root, config, *, existing=False, social_limit=None, readonly=False):
        self.root, self.config = Path(root), config
        self.social_limit = social_limit
        path = self.root / "lifetime.sqlite3"
        if existing and not path.is_file():
            raise ValueError("An administrative operation requires an existing lifetime ledger.")
        self.db = (sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
                   if readonly else sqlite3.connect(path))
        self.db.execute("PRAGMA synchronous=FULL")
        self.index = -1
        self.active = None
        self.previous = None
        self.recovery_required = False
        self.recovery_errors = []
        self.pending_anchors = []
        self.disk_measurement = None
        self.initialized = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ledger'").fetchone() is not None
        if self.initialized:
            self.scan()
        manifest = self.root / "lineage.json"
        if manifest.is_file():
            self.lineage = json.loads(manifest.read_bytes())
            if self.index < self.lineage["anchor"]["generation"]:
                raise ValueError("Recovery would cross the fork anchor. Restore this lineage from its verified backup.")
        else:
            self.lineage = None

    def prepare(self):
        """Repair mutable views only after the caller validates the inputs and plan."""
        for name in ("generations", "experiences", "traces", "diagnostics", "failures", "_capture", "specimens"):
            (self.root / name).mkdir(exist_ok=True)
        if not self.initialized:
            with self.db:
                self.db.execute("CREATE TABLE ledger (idx INTEGER PRIMARY KEY, state_hash TEXT NOT NULL, record BLOB NOT NULL)")
            self.initialized = True
        if self.recovery_required:
            print("Recovered previous complete generation. " + " ".join(self.recovery_errors), file=sys.stderr)
            with self.db:
                # SQLite does not implicitly open a transaction for CREATE TABLE.
                self.db.execute("BEGIN IMMEDIATE")
                record_anchor_fallback(self.db, self.index, self.recovery_errors)
                self.db.execute("DELETE FROM ledger WHERE idx > ?", (self.index,))
                reconcile(self.db, self.index)
        self.pending_anchors = pending_anchor_recoveries(self.db, self.index + 1)
        self.repair_stream()
        self.collect()

    def journal(self, first=0):
        return self.db.execute("SELECT idx, record FROM ledger WHERE idx >= ? ORDER BY idx", (first,))

    def generation(self, index):
        return self.root / "generations" / f"{index:08}.pt"

    def verify_experience(self, row):
        path = self.root / row["directory"]
        for name, identity in row["fingerprints"].items():
            file = path / name
            if not file.is_file() or fingerprint(file) != identity:
                raise ValueError(f"Changed or missing verified replay artifact {file}.")

    def scan(self):
        rows = list(self.db.execute("SELECT idx, state_hash FROM ledger ORDER BY idx DESC LIMIT 2"))
        valid, errors = [], []
        verified = set()
        for index, digest in rows:
            try:
                path = self.generation(index)
                if fingerprint(path) != digest:
                    raise ValueError("Checkpoint fingerprint disagrees with the committed journal.")
                state = checkpoint.load(path, KIND)
                if state["index"] != index:
                    raise ValueError("Checkpoint generation index disagrees.")
                for row in state["replay"]:
                    identity = (row["directory"], tuple(sorted(row["fingerprints"].items())))
                    if identity not in verified:
                        self.verify_experience(row)
                        verified.add(identity)
                for row in gallery_entries(state):
                    digest = row["digest"]
                    identity = ("construction", digest)
                    if identity not in verified:
                        path = self.root / "constructions" / f"{digest}.json.gz"
                        packed = path.read_bytes()
                        expected = row.get("compressedSha256")
                        actual = sha256(packed if expected else gzip.decompress(packed)).hexdigest()
                        if len(packed) != row["compressedBytes"] or actual != (expected or digest):
                            raise ValueError("Construction specimen fingerprint disagrees.")
                        verified.add(identity)
                valid.append((index, state))
            except (ValueError, OSError, RuntimeError, EOFError) as error:
                errors.append(f"generation {index}: {error}")
        if rows and not valid:
            raise RuntimeError("No complete lifetime generation. " + " ".join(errors))
        if valid:
            self.index, self.active = valid[0]
            self.previous = valid[1][1] if len(valid) > 1 else None
            self.recovery_required = rows[0][0] != self.index
            self.recovery_errors = errors

    def publish(self, state, record):
        started = perf_counter()
        index = state["index"]
        if index != self.index + 1:
            raise ValueError("Lifetime generations must advance one completed episode at a time.")
        if self.active is not None:
            next_ids = {row["index"] for row in state["replay"]}
            for row in self.active["replay"]:
                if row["index"] not in next_ids:
                    self.verify_experience(row)
        for anchor in self.pending_anchors:
            if any(record.get(key) != expected for key, expected in anchor["expectedEpisode"].items()):
                raise ValueError("Regenerated authorization anchor differs from its committed scientific episode.")
        path = self.generation(index)
        save_checkpoint(path, {"kind": KIND, "version": 1, **state})
        digest = fingerprint(path)
        if os.getenv("CLYDIE_TEST_INTERRUPT_GENERATION") == str(index):
            os._exit(86)
        record["checkpointSeconds"] = perf_counter() - started
        raw = json_bytes(record)
        with self.db:
            self.db.execute("INSERT INTO ledger VALUES (?, ?, ?)", (index, digest, raw))
            if "stage33" in state:
                # Keep the activation through rollback even if regeneration itself is interrupted.
                self.db.execute("CREATE TABLE IF NOT EXISTS thought_activation "
                                "(singleton INTEGER PRIMARY KEY CHECK(singleton=1), binding BLOB NOT NULL)")
                self.db.execute("INSERT OR IGNORE INTO thought_activation VALUES(1,?)",
                                (json_bytes(state["stage33"]["binding"]),))
            if "stage34" in state:
                self.db.execute("CREATE TABLE IF NOT EXISTS pursuit_activation "
                                "(singleton INTEGER PRIMARY KEY CHECK(singleton=1), binding BLOB NOT NULL)")
                self.db.execute("INSERT OR IGNORE INTO pursuit_activation VALUES(1,?)",
                                (json_bytes(state["stage34"]["binding"]),))
            publish_social(self.db, index, record)
            for anchor in self.pending_anchors:
                append_recovery(self.db, {
                    "event": "anchorRegenerated", "authorizationSequence": anchor["authorizationSequence"],
                    "fallbackSequence": anchor["sequence"], "generation": index, "decisions": record["decisions"],
                    "originalCheckpointSha256": anchor["originalCheckpointSha256"],
                    "displacedCheckpointSha256": anchor["displacedCheckpointSha256"],
                    "regeneratedCheckpointSha256": digest,
                })
        self.pending_anchors = []
        self.previous, self.active, self.index = self.active, state, index
        with (self.root / "metrics.jsonl").open("ab") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        self.collect()

    def repair_stream(self):
        path = self.root / "metrics.jsonl"
        with path.open("a+b") as stream:
            stream.seek(0)
            for _, expected in self.journal():
                at = stream.tell()
                if stream.readline() != expected:
                    stream.truncate(at)
                    stream.seek(0, os.SEEK_END)
                    stream.write(expected)
            stream.truncate(stream.tell())
            stream.flush()
            os.fsync(stream.fileno())

    def collect(self):
        keep = [state for state in (self.active, self.previous) if state is not None]
        experiences = {self.root / row["directory"] for state in keep for row in state["replay"]}
        generations = {self.generation(state["index"]) for state in keep}
        constructions = self.root / "constructions"
        if constructions.is_dir():
            retained = {f"{row['digest']}.json.gz" for state in keep
                        for row in gallery_entries(state)}
            for path in constructions.glob("*.json.gz"):
                if path.name not in retained:
                    path.unlink()
        assets = {(state.get("stage31", {}).get("evidence") or {}).get("digest") for state in keep}
        for path in (self.root / "autobiography").glob("*.gz"):
            if path.stem not in assets:
                path.unlink()
        details = {(state.get("stage33", {}).get("detail") or {}).get("digest") for state in keep}
        for path in (self.root / "thought").glob("*.gz"):
            if path.stem not in details:
                path.unlink()
        for path in (self.root / "thought-archive").glob("*.gz"):
            if path.stem.isdecimal() and int(path.stem) > self.index:
                path.unlink()
        committed = self.index
        for folder, known in (("experiences", experiences), ("generations", generations)):
            for path in (self.root / folder).iterdir():
                if path.stem.isdecimal() and path not in known:
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
        for folder, limit in (("traces", self.config["retainTraces"]), ("diagnostics", None), ("specimens", None)):
            directory = self.root / folder
            aged = []
            for path in sorted(directory.iterdir()):
                if path.name.isdecimal():
                    if int(path.name) > committed:
                        shutil.rmtree(path)
                    else:
                        aged.append(path)
            if limit is not None:
                for path in aged[:-limit]:
                    shutil.rmtree(path)

    def recover_captures(self):
        # Only the current writer can move abandoned capture directories.
        for path in sorted((self.root / "_capture").glob("curiosity-*")):
            destination = self.root / "failures" / path.name
            if destination.exists():
                shutil.rmtree(path)
            else:
                path.rename(destination)
        for path in sorted((self.root / "failures").iterdir(), key=lambda item: item.stat().st_mtime)[:-3]:
            if path.is_dir():
                shutil.rmtree(path)

    def usage(self):
        used, evidence, detailed, temporary, sizes = files(self.root, bool(self.lineage))
        free = shutil.disk_usage(self.root).free
        limit, minimum = self.config["storageBytes"], self.config["minFreeBytes"]
        self.disk_measurement = {"usedBytes": used, "freeBytes": free, "limitBytes": limit, "minFreeBytes": minimum,
                                 "temporaryAndTransactionalBytes": temporary, "measuredAtGeneration": self.index}
        if self.lineage and self.social_limit is not None:
            db_sizes = pages(self.db)
            journal, catalogue = db_sizes["journalObjects"], db_sizes["catalogueObjects"]
            database = (self.root / "lifetime.sqlite3").stat().st_size
            social = evidence + detailed + journal + catalogue
            compact = []
            encounters = 0
            for nonce, raw in self.db.execute("SELECT nonce, evidence FROM social_episodes WHERE disposition='committed'"):
                retained = json.loads(raw)
                if retained.get("version") == 2 and nonce in sizes:
                    compact.append(sizes[nonce])
                    encounters += retained.get("encounterCount", 1)
            estimate = (sum(compact) // len(compact)) if compact else None
            capacity = allowances(limit, minimum, self.social_limit, used, social, free)
            peak = capacity["reservedEncounterBytes"] + capacity["reservedWorkingBytes"]
            remaining = min(self.social_limit - social - capacity["reservedEncounterBytes"],
                            limit - used - peak, free - minimum - peak)
            # Include measured journal and catalogue pages in a conservative per-episode estimate.
            incremental = sum(compact) + journal + catalogue + detailed
            rate = incremental / encounters if encounters else None
            self.disk_measurement["social"] = {
                "ordinaryDatabaseBytes": max(0, database - journal - catalogue),
                "journalBytes": journal, "catalogueAndProvenanceBytes": catalogue,
                "pinnedEvidenceBytes": evidence, "detailedSpecimenBytes": detailed,
                "retainedEvidenceDirectories": len(sizes), "compactCommittedEpisodes": len(compact),
                "averageEvidenceBytesPerDirectory": evidence // len(sizes) if sizes else None,
                "averageCompactEvidenceBytesPerEpisode": estimate,
                "usedBytes": social, "limitBytes": self.social_limit,
                "estimatedRemainingEncounters": max(0, int(remaining / rate)) if rate else None,
                "observedCompactEncounters": encounters,
                "databaseAndSidecarsBytes": database + sum(
                    path.stat().st_size for path in self.root.glob("lifetime.sqlite3-*") if path.is_file()),
                **capacity,
            }
        return self.disk_measurement

    def reported_usage(self):
        return self.disk_measurement if self.disk_measurement is not None else self.usage()

    def check_budget(self, margin):
        disk = self.usage()
        if disk["usedBytes"] + margin > disk["limitBytes"] or disk["freeBytes"] - margin < disk["minFreeBytes"]:
            raise RuntimeError(f"Lifetime storage budget reached: {disk}, requested headroom {margin} bytes.")
        return disk
