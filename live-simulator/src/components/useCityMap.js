import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

const TILES = {
  map: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19, className: 'soft-tiles', attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }],
  satellite: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 19, attribution: 'Imagery &copy; Esri, Maxar, Earthstar Geographics; routes &copy; OpenStreetMap contributors',
  }],
};

const HOUSE = '<svg width="22" height="22" viewBox="0 0 22 22" fill="none" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"><path d="M2 9l9-6 9 6v10H2z"/><path d="M7 19v-7h8v7"/></svg>';

export function dayBounds(day, depot) {
  const b = L.latLngBounds([[depot.lat, depot.lon]]);
  for (const e of day.events) b.extend([e.order.lat, e.order.lon]);
  return b;
}

// A Leaflet map with OSM (or satellite) tiles and the depot.  Without internet
// the tiles stay empty and everything drawn on top still shows.
export function useCityMap(depot, view = 'map') {
  const box = useRef(null);
  const [map, setMap] = useState(null);

  useEffect(() => {
    const m = L.map(box.current, { preferCanvas: true, zoomControl: false, zoomSnap: 0.25 }).setView([depot.lat, depot.lon], 11);
    m.attributionControl.setPrefix(false);
    L.marker([depot.lat, depot.lon], {
      icon: L.divIcon({ className: '', iconSize: [0, 0], html: `<div class="depot"><i></i><b>${HOUSE}</b><span>Depot</span></div>` }),
      interactive: false, zIndexOffset: 500,
    }).addTo(m);
    const ro = new ResizeObserver(() => m.invalidateSize({ pan: false }));
    ro.observe(box.current);
    setMap(m);
    return () => { ro.disconnect(); m.remove(); };
  }, [depot.lat, depot.lon]);

  useEffect(() => {
    if (!map) return undefined;
    const [url, opts] = TILES[view];
    const layer = L.tileLayer(url, opts).addTo(map);
    return () => layer.remove();
  }, [map, view]);

  return [box, map];
}
