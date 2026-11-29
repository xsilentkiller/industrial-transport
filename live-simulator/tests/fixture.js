// A tiny two-day package: 2 vans, 4 orders a day, hand-checkable numbers.
export function tinyPackage() {
  const stop = (order, van, trip, arrive, leave, result) => ({ order, van, trip, arrive, leave, result });
  const order = (id, attempt = 1) => ({
    id, place: `p${id}`, address: `Street ${id}`, district: String(id), lat: 47.5 + id / 1000, lon: 19 + id / 1000,
    items: 'Chair', kg: 10, m3: 0.5, attempt,
  });
  const trip = (van, no, start, end, orders) => ({
    van, trip: no, start, end, km: 10, kg: orders.length * 10, m3: orders.length * 0.5, orders,
    legs: [...orders, 0].map((to, i) => ({
      from: i ? orders[i - 1] : 0, to, start: start + i * 20, end: start + i * 20 + 10,
      points: [[47.4, 19.1], [47.5, 19.2]],
    })),
  });
  const cost = (total) => ({ total, wages: total - 30, overtime: 10, fuel: 10, maintenance: 10 });
  const vanCost = (van, total) => ({ van, ...cost(total) });
  const day = (n, orders, stops) => ({
    day: n, orders, stops,
    trips: [trip(1, 1, 480, 560, [orders[0].id, orders[1].id]), trip(2, 1, 480, 560, [orders[2].id, orders[3].id])],
    cost: cost(100), vanCosts: [vanCost(1, 50), vanCost(2, 50)],
    overtimeMin: 30, curve: [[0, 120], [10, 100]],
  });
  const manifest = {
    schema: 1, id: 'tiny', title: 'Tiny', sample: true, city: 'Budapest',
    depot: { lat: 47.405, lon: 19.11 }, dayStart: 480, dayEnd: 1440, maxAttempts: 3,
    vans: [{ id: 1, model: 'A', maxKg: 100, maxM3: 2 }, { id: 2, model: 'B', maxKg: 100, maxM3: 2 }],
    days: [{ day: 1, file: 'day1.json' }, { day: 2, file: 'day2.json' }],
  };
  const d1 = day(1, [1, 2, 3, 4].map((i) => order(i)), [
    stop(1, 1, 1, 490, 495, 'delivered'), stop(2, 1, 1, 510, 515, 'not_home'),
    stop(3, 2, 1, 490, 495, 'refused'), stop(4, 2, 1, 510, 515, 'delivered'),
  ]);
  const d2 = day(2, [order(5), order(6), order(2, 2), order(7)], [
    stop(5, 1, 1, 490, 495, 'delivered'), stop(6, 1, 1, 510, 515, 'delivered'),
    stop(2, 2, 1, 490, 495, 'not_home'), stop(7, 2, 1, 510, 515, 'delivered'),
  ]);
  return { manifest, days: [d1, d2] };
}
