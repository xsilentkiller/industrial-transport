import { describe, expect, it } from 'vitest';
import { loadPackage } from '../src/lib/loadPackage.js';
import { tinyPackage } from './fixture.js';

function server(change) {
  const p = tinyPackage();
  const files = {
    './packages/index.json': { current: 'tiny' },
    './packages/tiny/manifest.json': p.manifest,
    './packages/tiny/day1.json': p.days[0],
    './packages/tiny/day2.json': p.days[1],
  };
  change?.(files);
  return async (url) => (url in files
    ? { ok: true, json: async () => { if (files[url] === 'broken') throw new SyntaxError('x'); return files[url]; } }
    : { ok: false, status: 404 });
}

describe('loadPackage', () => {
  it('loads the current package', async () => {
    const m = await loadPackage({ fetcher: server() });
    expect(m.days.length).toBe(2);
  });
  it('says which file is missing', () =>
    expect(loadPackage({ fetcher: server((f) => { delete f['./packages/tiny/day2.json']; }) })).rejects.toThrow(/day2\.json is missing/));
  it('says which file is broken', () =>
    expect(loadPackage({ fetcher: server((f) => { f['./packages/tiny/day1.json'] = 'broken'; }) })).rejects.toThrow(/day1\.json is missing or not valid JSON/));
  it('refuses a package that does not fit', async () => {
    const err = await loadPackage({ fetcher: server((f) => { f['./packages/tiny/day1.json'].stops.pop(); }) }).catch((e) => e);
    expect(err.message).toMatch(/does not fit/);
    expect(err.details.join()).toMatch(/order 4/);
  });
  it('refuses a strange package name', () =>
    expect(loadPackage({ id: '../secret', fetcher: server() })).rejects.toThrow(/name a package/));
});
