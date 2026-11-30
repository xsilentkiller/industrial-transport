// Make public/packages/sample: invented data (npm run sample), only for
// building and testing the pages.  It is marked "sample": true, so the pages
// show a "Sample data" badge.  Routes are straight lines and costs are made up.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const out = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'public', 'packages', 'sample');
let seed = 20261129;
const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
const r = (x, d = 2) => Number(x.toFixed(d));
const DAYS = 5, ORDERS = 60, MAX = 3;
const depot = { lat: 47.405, lon: 19.11 };
const vans = [
  { id: 1, model: 'VW Caddy', maxKg: 680, maxM3: 3.1, litresPerKm: 0.0535 }, { id: 2, model: 'VW Caddy', maxKg: 680, maxM3: 3.1, litresPerKm: 0.0535 },
  { id: 3, model: 'Mercedes Sprinter', maxKg: 1231, maxM3: 10.5, litresPerKm: 0.0905 }, { id: 4, model: 'Mercedes Sprinter', maxKg: 1231, maxM3: 10.5, litresPerKm: 0.0905 },
  { id: 5, model: 'MAN TGL', maxKg: 5480, maxM3: 42.7, litresPerKm: 0.21 },
];
const items = ['Dining Chair', 'Bookcase', 'Wall Cabinet', 'Desk', 'Shoe Rack', 'Nightstand', 'Armchair'];
let nextId = 0;
const newOrder = () => {
  nextId += 1;
  return {
    id: nextId, place: `sample-${nextId}`, address: `Sample street ${nextId}`, district: String(1 + Math.floor(rnd() * 23)),
    lat: r(47.43 + rnd() * 0.13, 6), lon: r(18.98 + rnd() * 0.19, 6), items: items[Math.floor(rnd() * items.length)],
    kg: r(5 + rnd() * 20, 1), m3: r(0.05 + rnd() * 0.12, 3), attempt: 1,
  };
};
const km = (a, b) => Math.hypot((a.lat - b.lat) * 111.2, (a.lon - b.lon) * 75.2) * 1.3;

fs.mkdirSync(out, { recursive: true });
let back = [];
for (let day = 1; day <= DAYS; day += 1) {
  const orders = [...back, ...Array.from({ length: ORDERS - back.length }, newOrder)];
  const stops = [], trips = [], vanCosts = [];
  const perVan = Math.ceil(ORDERS / vans.length);
  const byAngle = [...orders].sort((a, b) => Math.atan2(a.lat - 47.5, a.lon - 19.06) - Math.atan2(b.lat - 47.5, b.lon - 19.06));
  vans.forEach((v, k) => {
    const mine = byAngle.slice(k * perVan, (k + 1) * perVan);
    let clock = 480, driven = 0;
    for (let half = 0; half < 2; half += 1) {
      const list = mine.slice(half * Math.ceil(mine.length / 2), (half + 1) * Math.ceil(mine.length / 2));
      if (!list.length) continue;
      const start = clock;
      let here = depot, from = 0, tripKm = 0;
      clock += 4 * list.length;
      const legs = [];
      const drive = (to, id) => {
        const d = km(here, to), end = clock + d * 2;
        legs.push({ from, to: id, start: r(clock), end: r(end), points: [[here.lat, here.lon], [r((here.lat + to.lat) / 2 + 0.002, 6), r((here.lon + to.lon) / 2, 6)], [to.lat, to.lon]] });
        tripKm += d; clock = end; here = to; from = id;
      };
      for (const o of list) {
        drive(o, o.id);
        const arrive = clock; clock += 5;
        const u = rnd(), miss = o.attempt === 1 ? 0.1 : 0.35;
        stops.push({ order: o.id, van: v.id, trip: half + 1, arrive: r(arrive), leave: r(clock), result: u < 0.02 ? 'refused' : u < 0.02 + miss ? 'not_home' : 'delivered' });
      }
      drive(depot, 0);
      driven += tripKm;
      trips.push({ van: v.id, trip: half + 1, start: r(start), end: r(clock), km: r(tripKm), kg: r(list.reduce((a, o) => a + o.kg, 0), 1), m3: r(list.reduce((a, o) => a + o.m3, 0), 3), orders: list.map((o) => o.id), legs });
    }
    const wages = r((clock - 480) / 60 * 13), overtime = r(Math.max(0, clock - 960) / 60 * 13), fuel = r(driven * 0.12), maintenance = r(driven * 0.1);
    vanCosts.push({ van: v.id, total: r(wages + overtime + fuel + maintenance), wages, overtime, fuel, maintenance });
  });
  const add = (key) => r(vanCosts.reduce((a, c) => a + c[key], 0));
  const cost = { total: add('total'), wages: add('wages'), overtime: add('overtime'), fuel: add('fuel'), maintenance: add('maintenance') };
  const curve = Array.from({ length: 21 }, (_, i) => [i * 25, r(cost.total * (1 + 0.06 * Math.exp(-i / 4)) )]);
  curve[20] = [500, cost.total];
  fs.writeFileSync(path.join(out, `day${day}.json`), JSON.stringify({ day, orders, stops, trips, cost, vanCosts, overtimeMin: 0, curve }));
  back = stops.filter((s) => s.result === 'not_home').map((s) => orders.find((o) => o.id === s.order)).filter((o) => o.attempt < MAX).map((o) => ({ ...o, attempt: o.attempt + 1 }));
}
fs.writeFileSync(path.join(out, 'manifest.json'), `${JSON.stringify({
  schema: 1, id: 'sample', title: 'Sample data', sample: true, city: 'Budapest', depot, dayStart: 480, dayEnd: 1440, maxAttempts: MAX,
  assumptions: 'Invented orders, straight-line routes and made-up costs, only for building the pages.', vans,
  days: Array.from({ length: DAYS }, (_, i) => ({ day: i + 1, file: `day${i + 1}.json` })),
}, null, 2)}\n`);
console.log(`wrote ${out}`);
