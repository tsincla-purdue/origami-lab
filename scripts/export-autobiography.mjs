import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const result = spawnSync(
  process.env.WORLDMODEL_PYTHON ?? 'python',
  ['-m', 'worldmodel.export_autobiography', ...process.argv.slice(2)],
  { stdio: 'inherit', env: { ...process.env, PYTHONPATH: fileURLToPath(new URL('../', import.meta.url)) } },
);
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
