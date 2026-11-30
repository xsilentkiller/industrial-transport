import { describe, expect, it } from 'vitest';
import { checkManifest, checkPackage } from '../src/lib/schema.js';
import { tinyPackage } from './fixture.js';

const errors = (change) => {
  const p = tinyPackage();
  change?.(p);
  return checkPackage(p.manifest, p.days).join('\n');
};

describe('checkPackage', () => {
  it('accepts a good package', () => expect(errors()).toBe(''));
  it('refuses another schema version', () => expect(errors((p) => { p.manifest.schema = 2; })).toMatch(/schema/));
  it('refuses a missing manifest field', () => expect(errors((p) => { delete p.manifest.depot; })).toMatch(/depot/));
  it('refuses something that is not an object', () => {
    expect(checkPackage(null, []).join()).toMatch(/manifest/);
    expect(checkPackage(tinyPackage().manifest, [null, 5]).join()).toMatch(/day 1/);
  });
  it('refuses a missing day', () => expect(errors((p) => p.days.pop())).toMatch(/day 2/));
  it('refuses an order without a stop', () => expect(errors((p) => p.days[0].stops.pop())).toMatch(/order 4.*no stop/));
  it('refuses a stop of an unknown order', () => expect(errors((p) => { p.days[0].stops[0].order = 99; })).toMatch(/99/));
  it('refuses two stops for one order', () => expect(errors((p) => { p.days[0].stops[1].order = 1; })).toMatch(/two stops/));
  it('refuses an unknown result', () => expect(errors((p) => { p.days[0].stops[0].result = 'lost'; })).toMatch(/lost/));
  it('refuses an unknown van', () => expect(errors((p) => { p.days[0].stops[0].van = 9; })).toMatch(/van 9/));
  it('refuses a trip that is too heavy', () => expect(errors((p) => { p.days[0].trips[0].kg = 101; })).toMatch(/kg/));
  it('refuses a stop before the day start', () => expect(errors((p) => { p.days[0].stops[0].arrive = 10; })).toMatch(/outside the day/));
  it('refuses a trip order that the trip does not stop at', () =>
    expect(errors((p) => { p.days[0].trips[0].orders = [1, 3]; })).toMatch(/trip/));
  it('refuses a leg without points', () => expect(errors((p) => { p.days[0].trips[0].legs[0].points = []; })).toMatch(/leg/));
  it('refuses costs that do not add up', () => expect(errors((p) => { p.days[0].cost.total = 500; })).toMatch(/add up/));
  it('refuses van costs that do not add up', () => expect(errors((p) => { p.days[0].vanCosts[0].total = 51; })).toMatch(/van/));
  it('refuses a missed order that does not come back', () =>
    expect(errors((p) => { p.days[1].orders[2].id = 8; p.days[1].stops[2].order = 8; p.days[1].trips[1].orders[0] = 8; p.days[1].orders[2].attempt = 1; p.days[1].orders[2].place = 'p8'; })).toMatch(/order 2.*come back/));
  it('refuses a second attempt that was never missed', () =>
    expect(errors((p) => { p.days[1].orders[0].attempt = 2; })).toMatch(/order 5/));
  it('refuses a new order at an old place', () => expect(errors((p) => { p.days[1].orders[0].place = 'p1'; })).toMatch(/place/));
});

describe('litresPerKm', () => {
  it('may be missing, but not for some vans only, and must be above 0', () => {
    const { manifest } = tinyPackage();
    expect(checkManifest(manifest)).toEqual([]);
    manifest.vans[0].litresPerKm = 0.05;
    expect(checkManifest(manifest).join()).toContain('all vans or for none');
    manifest.vans[1].litresPerKm = 0;
    expect(checkManifest(manifest).join()).toContain('must be above 0');
    manifest.vans[1].litresPerKm = 0.2;
    expect(checkManifest(manifest)).toEqual([]);
  });
});
