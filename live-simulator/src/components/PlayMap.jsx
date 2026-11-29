import { useEffect, useRef } from 'react';
import L from 'leaflet';
import { vanPosition, pointAlong } from '../lib/model.js';
import { vanColour } from '../lib/format.js';
import { dayBounds, useCityMap } from './useCityMap.js';
import { Icon } from './Icons.jsx';

const SYMBOL = {
  not_home: '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><circle cx="8" cy="8" r="6"/><path d="M8 4.5V8l2.5 1.5"/></svg>',
  cancelled: '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.8"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
};

// Every state has its own shape: ring = waiting, number = 2nd/3rd attempt,
// dot = delivered, clock = not home, cross = cancelled.
function marker(e, status) {
  const at = [e.order.lat, e.order.lon];
  if (status === 'not_home' || status === 'cancelled') {
    return L.marker(at, { icon: L.divIcon({ className: `pin ${status}`, iconSize: [20, 20], html: SYMBOL[status] }) });
  }
  if (e.order.attempt > 1) {
    return L.marker(at, { icon: L.divIcon({ className: `pin again a${Math.min(e.order.attempt, 3)} ${status}`, iconSize: [20, 20], html: String(e.order.attempt) }), zIndexOffset: 200 });
  }
  return L.circleMarker(at, status === 'delivered'
    ? { radius: 4.5, weight: 1.5, color: '#fff', fillColor: '#12805c', fillOpacity: 1 }
    : { radius: 4, weight: 1.5, color: '#12304a', fillColor: '#fff', fillOpacity: 1 });
}

export default function PlayMap({ model, day, done, visible, offVans, onFrame, openId, onPick }) {
  const { manifest } = model;
  const [box, map] = useCityMap(manifest.depot);
  const pins = useRef(new Map());
  const pick = useRef(onPick);
  pick.current = onPick;

  const fit = () => {
    const wide = window.innerWidth > 860;
    map?.fitBounds(dayBounds(day, manifest.depot), { paddingTopLeft: [24, wide ? 80 : 62], paddingBottomRight: [wide ? 84 : 24, wide ? 110 : 34] });
  };
  useEffect(() => { fit(); }, [map, day]);

  // Orders
  useEffect(() => {
    if (!map) return undefined;
    const all = pins.current;
    return () => { all.forEach((x) => x.layer.remove()); all.clear(); };
  }, [map, day]);
  useEffect(() => {
    if (!map) return;
    day.events.forEach((e, i) => {
      const status = i < done ? e.status : 'waiting';
      const want = visible(e, status) ? status : '';
      const have = pins.current.get(e.order.id);
      if ((have?.kind ?? '') === want) return;
      have?.layer.remove();
      pins.current.delete(e.order.id);
      if (want) pins.current.set(e.order.id, { kind: want, layer: marker(e, want).on('click', () => pick.current(e.order.id)).addTo(map) });
    });
  }, [map, day, done, visible]);

  // Vans and their routes
  useEffect(() => {
    if (!map) return undefined;
    const layers = L.layerGroup().addTo(map);
    const cars = day.vans.filter((v) => v.trips.length && !offVans[v.id]).map((v) => {
      const { bg, fg } = vanColour(manifest, v.id);
      L.polyline(v.trips.flatMap((t) => t.legs.map((l) => l.points)), { color: bg, weight: 2, opacity: 0.2, interactive: false }).addTo(layers);
      return {
        v, shown: '',
        driven: L.polyline([], { color: bg, weight: 3.5, interactive: false }).addTo(layers),
        now: L.polyline([], { color: bg, weight: 3.5, interactive: false }).addTo(layers),
        pin: L.marker(v.trips[0].legs[0].points[0], {
          icon: L.divIcon({ className: '', iconSize: [0, 0], html: `<div class="car" style="background:${bg};color:${fg}">${v.id}</div>` }), zIndexOffset: 800, interactive: false,
        }).addTo(layers),
      };
    });
    const off = onFrame((t) => {
      for (const c of cars) {
        const pos = vanPosition(day, c.v.id, t);
        c.pin.setLatLng(pos.at);
        const key = `${pos.trip}/${pos.leg}/${pos.f >= 1}`;
        if (key !== c.shown) {
          c.shown = key;
          const legs = [];
          c.v.trips.forEach((trip, i) => trip.legs.forEach((l, j) => {
            if (i < pos.trip || (i === pos.trip && (j < pos.leg || (j === pos.leg && pos.f >= 1)))) legs.push(l.points);
          }));
          c.driven.setLatLngs(legs);
        }
        if (pos.f > 0 && pos.f < 1) {
          const pts = c.v.trips[pos.trip].legs[pos.leg].points;
          const { at, index } = pointAlong(pts, pos.f);
          c.now.setLatLngs([...pts.slice(0, index + 1), at]);
        } else c.now.setLatLngs([]);
      }
    });
    return () => { off(); layers.remove(); };
  }, [map, day, offVans, onFrame, manifest]);

  // The opened order
  useEffect(() => {
    const e = openId !== null && day.events.find((x) => x.order.id === openId);
    if (!map || !e) return undefined;
    const at = [e.order.lat, e.order.lon];
    map.flyTo(at, Math.max(map.getZoom(), 14.5), { duration: 0.8 });
    const ring = L.marker(at, { icon: L.divIcon({ className: 'spot', iconSize: [38, 38] }), interactive: false, zIndexOffset: 900 }).addTo(map);
    return () => ring.remove();
  }, [map, day, openId]);

  return (
    <>
      <div ref={box} className="map-fill" role="application" aria-label={`Map of ${manifest.city}`} />
      <div className="tools" role="group" aria-label="Map controls">
        <button type="button" className="zoombtn" aria-label="Zoom in" onClick={() => map?.zoomIn()}>+</button>
        <button type="button" className="zoombtn" aria-label="Zoom out" onClick={() => map?.zoomOut()}>−</button>
        <button type="button" aria-label="Show the depot" onClick={() => map?.flyTo([manifest.depot.lat, manifest.depot.lon], 14, { duration: 0.8 })}><Icon name="depot" size={22} /></button>
        <button type="button" aria-label="Show the whole day" onClick={fit}><Icon name="fit" size={20} /></button>
      </div>
    </>
  );
}
