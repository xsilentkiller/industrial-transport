// The data contract between a package and the pages (see README.md).
// checkPackage returns a list of problems; an empty list means the pages can
// show the package.  It never throws, whatever it is given.

export const SCHEMA = 1;
export const RESULTS = ['delivered', 'not_home', 'refused'];

const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const isText = (x) => typeof x === 'string' && x.length > 0;
const near = (a, b, tol = 0.05) => Math.abs(a - b) <= tol;
const isPoint = (p) => Array.isArray(p) && p.length === 2 && p.every(isNum);

export function checkManifest(m) {
  if (!isObj(m)) return ['manifest: not an object'];
  const bad = [];
  const need = (ok, what) => { if (!ok) bad.push(`manifest: ${what}`); };
  need(m.schema === SCHEMA, `schema must be ${SCHEMA}, found ${m.schema}`);
  need(isText(m.id), 'id is missing');
  need(isText(m.city), 'city is missing');
  need(typeof m.sample === 'boolean', 'sample must be true or false');
  need(isObj(m.depot) && isNum(m.depot.lat) && isNum(m.depot.lon), 'depot needs lat and lon');
  need(isNum(m.dayStart) && isNum(m.dayEnd) && m.dayStart < m.dayEnd, 'dayStart must be before dayEnd (minutes)');
  need(Number.isInteger(m.maxAttempts) && m.maxAttempts >= 1, 'maxAttempts must be 1 or more');
  if (!Array.isArray(m.vans) || !m.vans.length) bad.push('manifest: vans are missing');
  else {
    m.vans.forEach((v, i) => need(isObj(v) && v.id !== undefined && isText(v.model) && v.maxKg > 0 && v.maxM3 > 0,
      `van ${i + 1} needs id, model, maxKg and maxM3`));
    m.vans.forEach((v, i) => need(v?.litresPerKm === undefined || (isNum(v.litresPerKm) && v.litresPerKm > 0), `van ${i + 1}: litresPerKm must be above 0`));
    need(new Set(m.vans.map((v) => v?.litresPerKm === undefined)).size === 1, 'litresPerKm must be given for all vans or for none');
    need(new Set(m.vans.map((v) => v?.id)).size === m.vans.length, 'two vans have the same id');
  }
  if (!Array.isArray(m.days) || !m.days.length) bad.push('manifest: days are missing');
  else m.days.forEach((d, i) => need(isObj(d) && d.day === i + 1 && /^[\w.-]+\.json$/.test(d.file ?? ''),
    `day ${i + 1} needs day: ${i + 1} and a file name`));
  return bad;
}

function checkMoney(c, where, bad) {
  const keys = ['total', 'wages', 'overtime', 'fuel', 'maintenance'];
  if (!isObj(c) || !keys.every((k) => isNum(c[k]))) bad.push(`${where}: needs ${keys.join(', ')}`);
  else if (!near(c.total, c.wages + c.overtime + c.fuel + c.maintenance)) bad.push(`${where}: the parts do not add up to the total`);
  else return true;
  return false;
}

export function checkDay(d, m, n) {
  const w = `day ${n}`;
  if (!isObj(d)) return [`${w}: not an object`];
  const bad = [];
  if (d.day !== n) bad.push(`${w}: says it is day ${d.day}`);
  for (const k of ['orders', 'stops', 'trips', 'vanCosts', 'curve']) if (!Array.isArray(d[k])) bad.push(`${w}: ${k} must be a list`);
  if (bad.length) return bad;

  const vans = new Map(m.vans.map((v) => [v.id, v]));
  const orders = new Map();
  for (const o of d.orders) {
    if (!isObj(o) || o.id === undefined) { bad.push(`${w}: an order has no id`); continue; }
    if (orders.has(o.id)) bad.push(`${w}: order ${o.id} is listed twice`);
    orders.set(o.id, o);
    if (!isText(o.place) || !isText(o.address) || !isText(o.district) || typeof o.items !== 'string') bad.push(`${w}: order ${o.id} needs place, address, district and items`);
    if (![o.lat, o.lon, o.kg, o.m3].every(isNum)) bad.push(`${w}: order ${o.id} needs lat, lon, kg and m3`);
    if (!Number.isInteger(o.attempt) || o.attempt < 1 || o.attempt > m.maxAttempts) bad.push(`${w}: order ${o.id} has attempt ${o.attempt}`);
  }

  const stopped = new Map();
  for (const s of d.stops) {
    if (!isObj(s) || !orders.has(s.order)) { bad.push(`${w}: a stop is for unknown order ${s?.order}`); continue; }
    if (stopped.has(s.order)) bad.push(`${w}: order ${s.order} has two stops`);
    stopped.set(s.order, s);
    if (!vans.has(s.van)) bad.push(`${w}: order ${s.order} is on unknown van ${s.van}`);
    if (!RESULTS.includes(s.result)) bad.push(`${w}: order ${s.order} has result "${s.result}" (use ${RESULTS.join(', ')})`);
    if (!(isNum(s.arrive) && isNum(s.leave) && s.arrive <= s.leave)) bad.push(`${w}: order ${s.order} needs arrive and leave minutes`);
    else if (s.arrive < m.dayStart || s.leave > m.dayEnd) bad.push(`${w}: order ${s.order} is outside the day`);
  }
  for (const id of orders.keys()) if (!stopped.has(id)) bad.push(`${w}: order ${id} has no stop`);

  const key = (van, trip) => `${van}/${trip}`;
  const trips = new Map();
  for (const t of d.trips) {
    if (!isObj(t) || !vans.has(t.van)) { bad.push(`${w}: a trip is on unknown van ${t?.van}`); continue; }
    const at = `${w}, van ${t.van} trip ${t.trip}`;
    if (trips.has(key(t.van, t.trip))) bad.push(`${at}: listed twice`);
    trips.set(key(t.van, t.trip), t);
    if (![t.start, t.end, t.km, t.kg, t.m3].every(isNum)) bad.push(`${at}: trip needs start, end, km, kg and m3`);
    const v = vans.get(t.van);
    if (t.kg > v.maxKg + 1e-6) bad.push(`${at}: ${t.kg} kg is over ${v.maxKg} kg`);
    if (t.m3 > v.maxM3 + 1e-6) bad.push(`${at}: ${t.m3} m3 is over ${v.maxM3} m3`);
    if (!Array.isArray(t.orders) || !Array.isArray(t.legs)) { bad.push(`${at}: trip needs orders and legs`); continue; }
    const mine = d.stops.filter((s) => isObj(s) && s.van === t.van && s.trip === t.trip).map((s) => s.order);
    if ([...mine].sort().join() !== [...t.orders].sort().join()) bad.push(`${at}: trip orders and stops do not match`);
    if (t.legs.length !== t.orders.length + 1) bad.push(`${at}: trip needs one leg more than orders`);
    t.legs.forEach((l, i) => {
      if (!isObj(l) || !isNum(l.start) || !isNum(l.end) || l.start > l.end || !Array.isArray(l.points) || l.points.length < 2 || !l.points.every(isPoint)) {
        bad.push(`${at}: leg ${i + 1} needs start, end and at least two [lat, lon] points`);
      }
    });
  }
  for (const s of stopped.values()) if (!trips.has(key(s.van, s.trip))) bad.push(`${w}: order ${s.order} is on missing trip ${s.trip} of van ${s.van}`);

  let vanSum = 0;
  for (const c of d.vanCosts) {
    if (!isObj(c) || !vans.has(c.van)) bad.push(`${w}: a cost is for unknown van ${c?.van}`);
    else if (checkMoney(c, `${w}, cost of van ${c.van}`, bad)) vanSum += c.total;
  }
  if (checkMoney(d.cost, `${w}, cost`, bad) && !near(vanSum, d.cost.total, 0.05 + 0.01 * d.vanCosts.length)) bad.push(`${w}: the van costs do not add up to the day cost`);
  if (!isNum(d.overtimeMin)) bad.push(`${w}: overtimeMin is missing`);
  if (d.curve.length < 2 || !d.curve.every(isPoint)) bad.push(`${w}: curve needs at least two [iteration, cost] points`);
  return bad;
}

// Orders that came back must fit together across the days.
function checkChain(m, days) {
  const bad = [];
  const places = new Map();
  days.forEach((d, i) => {
    const prev = i ? new Map(days[i - 1].stops.map((s) => [s.order, s])) : new Map();
    const prevOrder = i ? new Map(days[i - 1].orders.map((o) => [o.id, o])) : new Map();
    for (const o of d.orders) {
      if (o.attempt === 1) {
        if (places.has(o.place)) bad.push(`day ${i + 1}: new order ${o.id} is at the old place ${o.place}`);
        places.set(o.place, o.id);
        if (prevOrder.has(o.id)) bad.push(`day ${i + 1}: order ${o.id} is new but was already there the day before`);
      } else if (prev.get(o.id)?.result !== 'not_home' || prevOrder.get(o.id).attempt !== o.attempt - 1) {
        bad.push(`day ${i + 1}: order ${o.id} is attempt ${o.attempt} but was not missed the day before`);
      }
    }
    if (i + 1 < days.length) {
      const next = new Set(days[i + 1].orders.map((o) => o.id));
      const byId = new Map(d.orders.map((o) => [o.id, o]));
      for (const s of d.stops) {
        const again = s.result === 'not_home' && byId.get(s.order).attempt < m.maxAttempts;
        if (again && !next.has(s.order)) bad.push(`day ${i + 1}: order ${s.order} was not home but does not come back on day ${i + 2}`);
      }
    }
  });
  return bad;
}

export function checkPackage(manifest, days) {
  try {
    const bad = checkManifest(manifest);
    if (bad.length) return bad;
    manifest.days.forEach((_, i) => bad.push(...checkDay(days?.[i], manifest, i + 1)));
    return bad.length ? bad : checkChain(manifest, days);
  } catch (e) {
    return [`the package could not be read: ${e.message}`];
  }
}
