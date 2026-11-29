import { buildModel } from './model.js';
import { checkManifest, checkPackage } from './schema.js';

async function getJson(url, fetcher) {
  const res = await fetcher(url, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`${url} is missing (${res.status})`);
  // A missing file can come back as the home page (200), so the text says both.
  try { return await res.json(); } catch { throw new Error(`${url} is missing or not valid JSON`); }
}

// Loads packages/index.json -> packages/<current>/..., checks it and returns
// the model.  Throws an Error with a readable message when it cannot be shown.
export async function loadPackage({ base = './', id = null, fetcher = fetch } = {}) {
  const root = `${base}packages/`;
  const current = id ?? (await getJson(`${root}index.json`, fetcher)).current;
  if (typeof current !== 'string' || !/^[\w.-]+$/.test(current)) throw new Error('packages/index.json does not name a package');
  const manifest = await getJson(`${root}${current}/manifest.json`, fetcher);
  let bad = checkManifest(manifest);
  if (!bad.length) {
    const days = await Promise.all(manifest.days.map((d) => getJson(`${root}${current}/${d.file}`, fetcher)));
    bad = checkPackage(manifest, days);
    if (!bad.length) return buildModel(manifest, days);
  }
  const err = new Error(`Package "${current}" does not fit the pages`);
  err.details = bad.slice(0, 8);
  throw err;
}
