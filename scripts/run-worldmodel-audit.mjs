import {spawnSync} from 'node:child_process';

const python = process.env.WORLDMODEL_PYTHON ?? 'python';
const result = spawnSync(python, ['-m', 'worldmodel.audit_corpus', ...process.argv.slice(2)], {stdio: 'inherit'});
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
