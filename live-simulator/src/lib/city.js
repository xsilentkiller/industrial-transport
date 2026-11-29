// The drawn city on the start page: public/city/budapest.svg (OSM roads and the
// Danube).  These are the corners it was drawn for.
export const CITY = { file: 'city/budapest.svg', width: 1086, height: 900, north: 47.592, south: 47.392, west: 18.905, east: 19.262 };

export function project([lat, lon]) {
  return [
    ((lon - CITY.west) / (CITY.east - CITY.west)) * CITY.width,
    ((CITY.north - lat) / (CITY.north - CITY.south)) * CITY.height,
  ];
}

// One SVG path through all legs of a van's day (points closer than 1 px dropped).
export function dayPath(trips) {
  let d = '';
  for (const t of trips) {
    for (const leg of t.legs) {
      let last = null;
      leg.points.forEach((p, i) => {
        const [x, y] = project(p);
        if (last && i < leg.points.length - 1 && Math.hypot(x - last[0], y - last[1]) < 1) return;
        d += `${last ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`;
        last = [x, y];
      });
    }
  }
  return d;
}
