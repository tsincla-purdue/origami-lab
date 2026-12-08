"""Operational storage accounting and deployment provenance for social lifetimes."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

POLICY = json.loads((Path(__file__).resolve().parents[1] / "scripts" / "social-storage.json").read_bytes())
MIB = 1024 ** 2
SOCIAL_FILES = "social-evidence"
TEMPORARY_FOLDERS = {"_capture", "failures"}
DATABASE_FILES = ("lifetime.sqlite3", "lifetime.sqlite3-journal", "lifetime.sqlite3-wal", "lifetime.sqlite3-shm")


def pages(db):
    names = POLICY["journalObjects"] + POLICY["catalogueObjects"]
    allocations = dict(db.execute(
        f"SELECT name,sum(pgsize) FROM dbstat WHERE name IN ({','.join('?' for _ in names)}) GROUP BY name", names))
    return {key: sum(allocations.get(name, 0) for name in POLICY[key]) for key in ("journalObjects", "catalogueObjects")}


def files(root, social):
    detailed = set()
    if social:
        for manifest in (root / "specimens").glob("*/manifest.json"):
            reasons = json.loads(manifest.read_bytes())["selection"]
            if any(reason.startswith(("socialDetailed:", "socialRetrieval:")) for reason in reasons):
                detailed.add(manifest.parent)
    inventory, compact, specimens, temporary, evidence_sizes = {}, set(), set(), set(), {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        inventory[inode] = stat.st_size
        parts = path.relative_to(root).parts
        if social and parts[0] == SOCIAL_FILES and len(parts) >= 3:
            compact.add(inode)
            evidence_sizes.setdefault(parts[1], {})[inode] = stat.st_size
        if path.parent in detailed:
            specimens.add(inode)
        if parts[0] in TEMPORARY_FOLDERS or (len(parts) == 1 and parts[0] in DATABASE_FILES[1:]):
            temporary.add(inode)

    def size(inodes):
        return sum(inventory[inode] for inode in inodes)

    return (sum(inventory.values()), size(compact), size(specimens - compact), size(temporary),
            {name: sum(items.values()) for name, items in evidence_sizes.items()})


def allowances(limit, minimum, social_limit, used, social, free):
    encounter = POLICY["encounterMiB"] * MIB
    working = POLICY["workingMiB"] * MIB
    if social + encounter > social_limit:
        binding = "social"
    elif used + encounter + working > limit:
        binding = "lifetime"
    elif free - encounter < minimum:
        binding = "filesystem"
    elif free - encounter - working < minimum:
        binding = "working-space"
    else:
        binding = None
    return {"bindingConstraint": binding, "reservedEncounterBytes": encounter, "reservedWorkingBytes": working}


def deployment_history(db):
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='social_storage_policies'").fetchone()
    return [json.loads(raw) for raw, in db.execute("SELECT record FROM social_storage_policies ORDER BY seq")] if exists else []


def deployment(store, social_limit, *, authorize=False):
    settings = {"policyRevision": POLICY["version"], "lineageId": store.lineage["lineageId"],
                "socialLimitBytes": social_limit, "lifetimeLimitBytes": store.config["storageBytes"],
                "minimumFreeBytes": store.config["minFreeBytes"],
                "reservedEncounterBytes": POLICY["encounterMiB"] * MIB,
                "reservedWorkingBytes": POLICY["workingMiB"] * MIB}
    records = deployment_history(store.db)
    if records and records[-1]["settings"] == settings:
        return records[-1]
    if not authorize:
        if records:
            raise ValueError("Authorize the new social storage policy at a verified committed checkpoint.")
        return None
    if store.recovery_required:
        raise ValueError("Recover the committed checkpoint before authorizing the storage policy.")
    checkout = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=checkout).returncode:
        raise ValueError("Authorize social storage from the reviewed, committed checkout.")
    record = {"settings": settings, "generation": store.index, "decisions": store.active["decisions"],
              "checkpointSha256": store.db.execute("SELECT state_hash FROM ledger WHERE idx=?", (store.index,)).fetchone()[0],
              "sourceRevision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                       cwd=checkout).strip(),
              "authorizedAt": datetime.now(timezone.utc).isoformat()}
    raw = json.dumps(record, sort_keys=True)
    with store.db:
        store.db.execute("BEGIN IMMEDIATE")
        store.db.execute("CREATE TABLE IF NOT EXISTS social_storage_policies (seq INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        store.db.execute("INSERT INTO social_storage_policies (record) VALUES (?)", (raw,))
    return json.loads(raw)
