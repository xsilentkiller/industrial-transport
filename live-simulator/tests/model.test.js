import { describe, expect, it } from 'vitest';
import {
  buildModel, clockAt, clockText, curveCost, dayProgress, filterOrders, fiveDayTotals, loadLeft, orderStory, vanPosition,
} from '../src/lib/model.js';
import { tinyPackage } from './fixture.js';

const model = () => { const p = tinyPackage(); return buildModel(p.manifest, p.days); };

describe('buildModel', () => {
  it('puts the events in clock order', () => {
    expect(model().days[0].events.map((e) => e.order.id)).toEqual([1, 3, 2, 4]);
  });
  it('knows the final result of every stop', () => {
    const r = Object.fromEntries(model().days[0].events.map((e) => [e.order.id, e.status]));
    expect(r).toEqual({ 1: 'delivered', 2: 'not_home', 3: 'cancelled', 4: 'delivered' });
  });
  it('cancels after the last attempt', () => {
    const p = tinyPackage();
    p.manifest.maxAttempts = 2;
    const e = buildModel(p.manifest, p.days).days[1].events.find((x) => x.order.id === 2);
    expect([e.status, e.reason]).toEqual(['cancelled', 'Missed 2 times']);
  });
  it('counts attempts and results', () => {
    const [d1, d2] = model().days;
    expect(d1.attempts).toEqual({ 1: 4 });
    expect(d2.attempts).toEqual({ 1: 3, 2: 1 });
    expect(d1.counts).toEqual({ delivered: 2, not_home: 1, cancelled: 1 });
    expect([d1.km, d1.tripCount]).toEqual([20, 2]);
  });
});

describe('time', () => {
  it('formats the clock', () => expect([clockText(480), clockText(1439.6), clockText(1440)]).toEqual(['08:00', '24:00', '24:00']));
  it('moves from event to event', () => {
    const d = model().days[0];
    expect(clockAt(d, 0)).toBe(480);
    expect(clockAt(d, 1)).toBe(490);
    expect(clockAt(d, 2.5)).toBe(500);
    expect(clockAt(d, 4)).toBe(510);
    expect(clockAt(d, 4.5)).toBe(535); // the last vans drive back
    expect(clockAt(d, 5)).toBe(560);
    expect(clockAt(d, 99)).toBe(560);
  });
  it('counts what has happened', () => {
    expect(dayProgress(model().days[0], 3)).toEqual({ done: 3, delivered: 1, not_home: 1, cancelled: 1 });
  });
});

describe('curveCost', () => {
  it('stays inside the curve, also when a frame comes before the start', () => {
    const c = [[0, 120], [10, 110], [20, 100]];
    expect([-0.01, 0, 0.5, 1, 1.5].map((f) => curveCost(c, f))).toEqual([120, 120, 110, 100, 100]);
  });
});

describe('vans', () => {
  it('are at the depot before the first leg', () => expect(vanPosition(model().days[0], 1, 470).at).toEqual([47.4, 19.1]));
  it('are halfway along a leg', () => {
    const p = vanPosition(model().days[0], 1, 485).at;
    expect(p[0]).toBeCloseTo(47.45, 6);
    expect(p[1]).toBeCloseTo(19.15, 6);
  });
  it('wait at a stop between two legs', () => expect(vanPosition(model().days[0], 1, 495).at).toEqual([47.5, 19.2]));
  it('carry less after every delivery, and a refused item stays on board', () => {
    const d = model().days[0];
    expect(loadLeft(d, 1, 481)).toBeCloseTo(1);
    expect(loadLeft(d, 1, 500)).toBeCloseTo(0.5);
    expect(loadLeft(d, 1, 520)).toBeCloseTo(0.5); // not home: rides back
    expect(loadLeft(d, 1, 900)).toBe(0);
  });
});

describe('orderStory', () => {
  it('shows only what has happened so far', () => {
    const m = model();
    expect(orderStory(m, 2, 1).map((e) => [e.day, e.status])).toEqual([[1, 'not_home'], [2, 'next']]);
    expect(orderStory(m, 2, 2).map((e) => [e.day, e.status])).toEqual([[1, 'not_home'], [2, 'not_home'], [3, 'next']]);
    expect(orderStory(m, 1, 1).map((e) => e.status)).toEqual(['delivered']);
  });
});

describe('filterOrders', () => {
  const rows = () => model().days[1].events;
  const base = { attempt: 0, offVans: {}, result: '', find: '' };
  it('by attempt', () => expect(filterOrders(rows(), { ...base, attempt: 2 }).map((e) => e.order.id)).toEqual([2]));
  it('by van', () => expect(filterOrders(rows(), { ...base, offVans: { 1: true } }).every((e) => e.van === 2)).toBe(true));
  it('by result', () => expect(filterOrders(rows(), { ...base, result: 'not_home' }).map((e) => e.order.id)).toEqual([2]));
  it('by address, order number and whole district', () => {
    expect(filterOrders(rows(), { ...base, find: 'street 7' }).map((e) => e.order.id)).toEqual([7]);
    expect(filterOrders(rows(), { ...base, find: 'district 5' }).map((e) => e.order.id)).toEqual([5]);
    expect(filterOrders(rows(), { ...base, find: '#6' }).map((e) => e.order.id)).toEqual([6]);
  });
});

describe('fiveDayTotals', () => {
  it('follows every order to its end', () => {
    expect(fiveDayTotals(model())).toEqual({
      cost: 200, km: 40, litres: null, trips: 4, stops: 8, overtimeMin: 60,
      delivered: 5, late: 0, refused: 1, missed: 0, pending: 1, orders: 7,
    });
  });
});

describe('litres', () => {
  it('follow from the distance and the van', () => {
    const { manifest, days } = tinyPackage();
    manifest.vans[0].litresPerKm = 0.05;
    manifest.vans[1].litresPerKm = 0.2;
    const model = buildModel(manifest, days);
    expect(model.days[0].vans.map((v) => v.litres)).toEqual([0.5, 2]);
    expect(model.days[0].vans[1].trips[0].litres).toBe(2);
    expect(model.days[0].litres).toBeCloseTo(2.5);
    expect(fiveDayTotals(model).litres).toBeCloseTo(5);
  });
  it('are unknown when the package does not give them', () => {
    const { manifest, days } = tinyPackage();
    const model = buildModel(manifest, days);
    expect(model.days[0].litres).toBeNull();
    expect(model.days[0].vans[0].trips[0].litres).toBeNull();
    expect(fiveDayTotals(model).litres).toBeNull();
  });
});
