// Check every package in public/packages (npm run check; also before a build).
// A broken package stops the build, so the live site keeps the old one.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkPackage } from '../src/lib/schema.js';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'public', 'packages');
const read = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
let failed = 0;
const fail = (msg) => { failed += 1; console.error(`  ERROR ${msg}`); };

let current;
try { current = read(path.join(root, 'index.json')).current; } catch (e) { fail(`index.json: ${e.message}`); }
const ids = fs.readdirSync(root, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name);
if (current !== undefined && !ids.includes(current)) fail(`index.json points to "${current}", which is not in public/packages`);

for (const id of ids) {
  console.log(`${id}${id === current ? ' (shown on the site)' : ''}`);
  try {
    const manifest = read(path.join(root, id, 'manifest.json'));
    if (manifest.id !== id) fail(`manifest id "${manifest.id}" is not the folder name "${id}"`);
    const days = (manifest.days ?? []).map((d) => read(path.join(root, id, d.file)));
    const bad = checkPackage(manifest, days);
    bad.slice(0, 20).forEach(fail);
    if (bad.length > 20) console.error(`  ... and ${bad.length - 20} more`);
    if (!bad.length) console.log(`  ok: ${days.length} days, ${days.map((d) => d.orders.length).join(' / ')} orders`);
  } catch (e) { fail(e.message); }
}
if (failed) { console.error(`\n${failed} problem(s).`); process.exit(1); }
console.log('All packages are fine.');
