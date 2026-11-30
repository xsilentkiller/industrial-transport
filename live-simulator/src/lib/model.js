// Everything the pages show is derived here from a checked package.
// Pure functions, no React, no browser: tested in tests/model.test.js.

const sum = (list, f) => list.reduce((a, x) => a + f(x), 0);

export const STATUS_TEXT = { delivered: 'Delivered', not_home: 'Not home', cancelled: 'Cancelled', waiting: 'Waiting' };

function finalResult(stop, order, maxAttempts) {
  if (stop.result === 'refused') return { status: 'cancelled', reason: 'Refused' };
  if (stop.result === 'not_home' && order.attempt >= maxAttempts) return { status: 'cancelled', reason: `Missed ${maxAttempts} times` };
  return { status: stop.result, reason: '' };
}

// Litres of a distance; null when the package does not say how much the van uses.
const litresOf = (van, km) => (van.litresPerKm === undefined ? null : km * van.litresPerKm);

export function buildModel(manifest, rawDays) {
  const days = rawDays.map((d) => {
    const byId = new Map(d.orders.map((o) => [o.id, o]));
    const events = d.stops
      .map((s) => ({ ...s, t: s.arrive, order: byId.get(s.order), ...finalResult(s, byId.get(s.order), manifest.maxAttempts) }))
      .sort((a, b) => a.t - b.t || String(a.van).localeCompare(String(b.van)));
    const attempts = {};
    for (const o of d.orders) attempts[o.attempt] = (attempts[o.attempt] ?? 0) + 1;
    const counts = { delivered: 0, not_home: 0, cancelled: 0 };
    for (const e of events) counts[e.status] += 1;
    const vans = manifest.vans.map((v) => {
      const trips = d.trips.filter((t) => t.van === v.id).sort((a, b) => a.start - b.start).map((t) => ({ ...t, litres: litresOf(v, t.km) }));
      const driven = sum(trips, (t) => t.km);
      return {
        ...v, trips, stops: sum(trips, (t) => t.orders.length), km: driven, litres: litresOf(v, driven),
        back: trips.length ? trips[trips.length - 1].end : null,
        cost: d.vanCosts.find((c) => c.van === v.id) ?? null,
      };
    });
    return {
      day: d.day, events, attempts, counts, vans, cost: d.cost, curve: d.curve, overtimeMin: d.overtimeMin,
      litres: vans.some((v) => v.litres === null) ? null : sum(vans, (v) => v.litres),
      total: d.orders.length, km: sum(d.trips, (t) => t.km), tripCount: d.trips.length,
      start: manifest.dayStart, end: Math.max(...d.trips.map((t) => t.end)),
    };
  });
  return { manifest, days };
}

// --- Time ---------------------------------------------------------------
export function clockText(min) {
  const m = Math.round(min); // rounded, as in the project's own report
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
}

// p = number of orders done (may be fractional).  p = 0 is the day start, and
// after the last order one more step brings the vans back (p = DONE = n + 1).
export const lastStep = (day) => day.events.length + 1;

export function clockAt(day, p) {
  const n = day.events.length;
  if (p <= 0) return day.start;
  if (p >= n + 1) return day.end;
  const i = Math.floor(p);
  const a = i === 0 ? day.start : day.events[i - 1].t;
  const b = i < n ? day.events[i].t : day.end;
  return a + (b - a) * (p - i);
}

export function dayProgress(day, done) {
  const out = { done: Math.min(done, day.events.length), delivered: 0, not_home: 0, cancelled: 0 };
  for (let i = 0; i < out.done; i += 1) out[day.events[i].status] += 1;
  return out;
}

// Cost on the recorded swarm curve at share f of the way (kept within 0-1).
export function curveCost(curve, f) {
  const i = Math.floor(Math.max(0, Math.min(1, f)) * (curve.length - 1));
  return curve[i][1];
}

// --- Vans ---------------------------------------------------------------
export function pointAlong(points, f) {
  if (f <= 0) return { at: points[0], index: 0 };
  if (f >= 1) return { at: points[points.length - 1], index: points.length - 1 };
  const k = Math.cos((points[0][0] * Math.PI) / 180);
  const len = [];
  for (let i = 1; i < points.length; i += 1) len.push(Math.hypot(points[i][0] - points[i - 1][0], (points[i][1] - points[i - 1][1]) * k));
  let left = f * sum(len, (x) => x);
  for (let i = 0; i < len.length; i += 1) {
    if (left <= len[i] && len[i] > 0) {
      const g = left / len[i];
      const [a, b] = [points[i], points[i + 1]];
      return { at: [a[0] + (b[0] - a[0]) * g, a[1] + (b[1] - a[1]) * g], index: i };
    }
    left -= len[i];
  }
  return { at: points[points.length - 1], index: points.length - 1 };
}

// Where a van is, and how far through its legs: {at, trip, leg, f}.
export function vanPosition(day, vanId, t) {
  const trips = day.vans.find((v) => v.id === vanId)?.trips ?? [];
  if (!trips.length) return null;
  let last = { at: trips[0].legs[0].points[0], trip: -1, leg: -1, f: 0 };
  for (let i = 0; i < trips.length; i += 1) {
    for (let j = 0; j < trips[i].legs.length; j += 1) {
      const leg = trips[i].legs[j];
      if (t < leg.start) return last;
      const f = leg.end > leg.start ? (t - leg.start) / (leg.end - leg.start) : 1;
      if (f < 1) return { at: pointAlong(leg.points, f).at, trip: i, leg: j, f };
      last = { at: leg.points[leg.points.length - 1], trip: i, leg: j, f: 1 };
    }
  }
  return last;
}

// Share of the current trip's volume still to be delivered (0 = no trip).
export function loadLeft(day, vanId, t) {
  const trip = day.vans.find((v) => v.id === vanId)?.trips.find((x) => t >= x.start && t < x.end);
  if (!trip || !trip.m3) return 0;
  const gone = sum(day.events.filter((e) => e.van === vanId && e.trip === trip.trip && e.status === 'delivered' && e.leave <= t), (e) => e.order.m3);
  return Math.max(0, 1 - gone / trip.m3);
}

// --- Orders -------------------------------------------------------------
// The visits of one order up to `day`, plus what comes next if it was missed.
export function orderStory(model, id, day) {
  const out = [];
  for (const d of model.days) {
    if (d.day > day) break;
    const e = d.events.find((x) => x.order.id === id);
    if (e) out.push({ day: d.day, status: e.status, reason: e.reason, t: e.t, van: e.van, attempt: e.order.attempt });
  }
  const last = out[out.length - 1];
  if (last?.status === 'not_home') out.push({ day: last.day + 1, status: 'next', attempt: last.attempt + 1 });
  return out;
}

export function filterOrders(events, { attempt, offVans, result, find }) {
  const q = find.trim().toLowerCase();
  const district = /^district\s+(\S+)$/.exec(q)?.[1];
  return events.filter((e) => {
    if (attempt && e.order.attempt !== attempt) return false;
    if (offVans[e.van]) return false;
    if (result && e.status !== result) return false;
    if (!q) return true;
    if (district) return e.order.district.toLowerCase() === district;
    if (q.startsWith('#')) return String(e.order.id) === q.slice(1);
    return e.order.address.toLowerCase().includes(q) || e.order.items.toLowerCase().includes(q);
  });
}

export const ordinal = (n) => `${n}${['th', 'st', 'nd', 'rd'][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] ?? 'th'}`;
export const attemptTag = (n) => (n === 1 ? 'New' : `${ordinal(n)} attempt`);

// --- Whole run ----------------------------------------------------------
export function fiveDayTotals(model) {
  const last = new Map();
  for (const d of model.days) for (const e of d.events) last.set(e.order.id, e);
  const ends = [...last.values()];
  const count = (f) => ends.filter(f).length;
  return {
    cost: sum(model.days, (d) => d.cost.total), km: sum(model.days, (d) => d.km),
    litres: model.days.some((d) => d.litres === null) ? null : sum(model.days, (d) => d.litres),
    trips: sum(model.days, (d) => d.tripCount), stops: sum(model.days, (d) => d.total),
    overtimeMin: sum(model.days, (d) => d.overtimeMin),
    delivered: count((e) => e.status === 'delivered'),
    late: count((e) => e.status === 'delivered' && e.order.attempt > 1),
    refused: count((e) => e.status === 'cancelled' && e.result === 'refused'),
    missed: count((e) => e.status === 'cancelled' && e.result !== 'refused'),
    pending: count((e) => e.status === 'not_home'),
    orders: ends.length,
  };
}
