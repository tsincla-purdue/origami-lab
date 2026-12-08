import {statfsSync, statSync} from 'node:fs';
import {join} from 'node:path';
import policy from './social-storage.json' with {type: 'json'};

const MIB = 1024 ** 2;
const objects = [...policy.journalObjects, ...policy.catalogueObjects];
const database = 'lifetime.sqlite3';

export const capacityMessages = {
  social: 'Shared play is paused because its encounter archive is full.',
  lifetime: 'Shared play is paused because the lifetime storage limit is near.',
  filesystem: 'Shared play is paused because the host is low on disk space.',
  'working-space': 'Shared play is paused because the host needs more working space.',
};

export function bindingConstraint({used, limit, social, socialLimit, free, minimum}) {
  const encounter = policy.encounterMiB * MIB, working = policy.workingMiB * MIB;
  if (social + encounter > socialLimit) return 'social';
  if (used + encounter + working > limit) return 'lifetime';
  if (free - encounter < minimum) return 'filesystem';
  if (free - encounter - working < minimum) return 'working-space';
  return null;
}

export function currentCapacity(root, db, disk) {
  const databaseSocial = db.prepare(`SELECT coalesce(sum(pgsize),0) AS bytes FROM dbstat
    WHERE name IN (${objects.map(() => '?').join(',')})`).get(...objects).bytes;
  const databaseBytes = ['', '-journal', '-wal', '-shm'].reduce((total, suffix) =>
    total + (statSync(join(root, database + suffix), {throwIfNoEntry:false})?.size ?? 0), 0);
  const fs = statfsSync(root);
  return bindingConstraint({used:disk.usedBytes + databaseBytes - disk.social.databaseAndSidecarsBytes,
    limit:disk.limitBytes, social:disk.social.pinnedEvidenceBytes + disk.social.detailedSpecimenBytes + databaseSocial,
    socialLimit:disk.social.limitBytes, free:fs.bavail * fs.bsize, minimum:disk.minFreeBytes});
}
