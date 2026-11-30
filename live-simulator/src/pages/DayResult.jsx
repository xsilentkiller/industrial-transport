import { useEffect, useState } from 'react';
import L from 'leaflet';
import { clockText, STATUS_TEXT } from '../lib/model.js';
import { eur, eur0, int, km, litres, pct, vanColour } from '../lib/format.js';
import { dayBounds, useCityMap } from '../components/useCityMap.js';
import { curvePath } from '../components/SwarmIntro.jsx';
import { Icon, StatusBar } from '../components/Icons.jsx';

function RoutesMap({ model, day, view, off }) {
  const { manifest } = model;
  const [box, map] = useCityMap(manifest.depot, view);
  useEffect(() => { map?.fitBounds(dayBounds(day, manifest.depot), { padding: [24, 24] }); }, [map, day, manifest]);
  useEffect(() => {
    if (!map) return undefined;
    const g = L.layerGroup().addTo(map);
    for (const v of day.vans) {
      if (off[v.id]) continue;
      const { bg } = vanColour(manifest, v.id);
      const legs = v.trips.flatMap((t) => t.legs.map((l) => l.points));
      L.polyline(legs, { color: '#fff', weight: 6, opacity: 0.9, interactive: false }).addTo(g);
      L.polyline(legs, { color: bg, weight: 3, interactive: false }).addTo(g);
    }
    for (const e of day.events) {
      if (off[e.van]) continue;
      L.circleMarker([e.order.lat, e.order.lon], { radius: 4, weight: 2, color: vanColour(manifest, e.van).bg, fillColor: '#fff', fillOpacity: 1 })
        .bindTooltip(`Van ${e.van}, ${clockText(e.t)}<br>${e.order.address.replace(/[<>&]/g, '')}`).addTo(g);
    }
    return () => g.remove();
  }, [map, day, off, manifest]);
  return (
    <div className="resultmap">
      <div ref={box} className="map-fill" role="application" aria-label={`Routes of day ${day.day}`} />
      <div className="tools" role="group" aria-label="Zoom">
        <button type="button" aria-label="Zoom in" onClick={() => map?.zoomIn()}>+</button>
        <button type="button" aria-label="Zoom out" onClick={() => map?.zoomOut()}>−</button>
      </div>
    </div>
  );
}

export default function DayResult({ model, day }) {
  const { manifest } = model;
  const [view, setView] = useState('map');
  const [off, setOff] = useState({});
  const c = day.cost;
  const parts = [['Wages', c.wages], ['Overtime', c.overtime], ['Fuel', c.fuel], ['Maintenance', c.maintenance]];
  const top = Math.max(...parts.map((p) => p[1]), 1e-9);
  const topVan = Math.max(...day.vans.map((v) => v.cost?.total ?? 0), 1e-9);
  const [from, to] = [day.curve[0], day.curve[day.curve.length - 1]];

  return (
    <div className="page">
      <header className="pagehead">
        <h1>Day {day.day} result</h1>
        <div className="side">
          <nav className="daynav" aria-label="Days">{model.days.map((d) => <a key={d.day} href={`#/day/${d.day}`} aria-current={d === day ? 'page' : undefined}>Day {d.day}</a>)}</nav>
        </div>
      </header>

      <div className="columns">
        <section className="col-map">
          <div className="sectionhead">
            <h2>Routes of the day</h2>
            <div className="mapswitches">
              <div className="tabs" role="group" aria-label="Map style">
                {['map', 'satellite'].map((x) => <button key={x} type="button" aria-pressed={view === x} onClick={() => setView(x)}>{x === 'map' ? 'Map' : 'Satellite'}</button>)}
              </div>
              <div className="vanrow small" role="group" aria-label="Vans">
                {day.vans.map((v) => {
                  const { bg, fg } = vanColour(manifest, v.id);
                  return <button key={v.id} type="button" aria-label={`Van ${v.id}`} aria-pressed={!off[v.id]} style={off[v.id] ? { borderColor: bg } : { borderColor: bg, background: bg, color: fg }} onClick={() => setOff({ ...off, [v.id]: !off[v.id] })}>{v.id}</button>;
                })}
              </div>
            </div>
          </div>
          <RoutesMap model={model} day={day} view={view} off={off} />
        </section>

        <div className="col-cost">
          <section>
            <h2>Total cost</h2>
            <div className="bignum">{eur(c.total)}</div>
            <p className="facts"><span>Total trips <b>{int(day.tripCount)}</b></span><span>Total distance <b>{km(day.km)}</b></span>{day.litres !== null && <span>Fuel used <b>{litres(day.litres)}</b></span>}</p>
            <ul className="bars">
              {parts.map(([name, x]) => (
                <li key={name}><div><span>{name}</span><span><b>{eur(x)}</b> <small>{(c.total ? (x / c.total) * 100 : 0).toFixed(1)} %</small></span></div><div className="bar"><i style={{ width: `${(x / top) * 100}%` }} /></div></li>
              ))}
            </ul>
          </section>
          <section>
            <h2>How the {int(day.total)} orders ended</h2>
            <StatusBar counts={day.counts} />
            <ul className="endings">
              {['delivered', 'not_home', 'cancelled'].map((k) => <li key={k}><span className={k}><Icon name={k} />{STATUS_TEXT[k]}</span><b>{int(day.counts[k])}</b></li>)}
            </ul>
          </section>
        </div>
      </div>

      <section>
        <h2>Cost of each van</h2>
        <table className="wide">
          <thead><tr><th className="l">Van</th><th>Trips</th><th>Stops</th><th>Distance</th>{day.litres !== null && <th>Litres</th>}<th>Back</th><th>Wages</th><th>Overtime</th><th>Fuel</th><th>Maintenance</th><th className="l total">Total</th></tr></thead>
          <tbody>
            {day.vans.map((v) => {
              const { bg, fg } = vanColour(manifest, v.id);
              const x = v.cost;
              return (
                <tr key={v.id}>
                  <td className="l full"><span className="vanno" style={{ background: bg, color: fg }}>{v.id}</span> <b>{v.model}</b></td>
                  <td data-l="Trips">{v.trips.length}</td><td data-l="Stops">{v.stops}</td><td data-l="Distance">{km(v.km)}</td>{day.litres !== null && <td data-l="Litres">{litres(v.litres)}</td>}<td data-l="Back at depot">{v.back === null ? '-' : clockText(v.back)}</td>
                  <td data-l="Wages">{x ? eur(x.wages) : '-'}</td><td data-l="Overtime">{x ? eur(x.overtime) : '-'}</td><td data-l="Fuel">{x ? eur(x.fuel) : '-'}</td><td data-l="Maintenance">{x ? eur(x.maintenance) : '-'}</td>
                  <td className="l full total" data-l="Total"><span className="vantotal"><i style={{ width: `${((x?.total ?? 0) / topVan) * 60}%`, background: bg }} /><b>{x ? eur(x.total) : '-'}</b></span></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      <section>
        <h2>Customers, weight and volume of each trip</h2>
        {day.vans.filter((v) => !off[v.id] && v.trips.length).map((v) => {
          const { bg, fg } = vanColour(manifest, v.id);
          return (
            <details key={v.id} className="vantrips" open={window.innerWidth > 860}>
              <summary><span className="vanno" style={{ background: bg, color: fg }}>{v.id}</span><b>{v.model}</b><span>{v.trips.length} trips, {v.stops} customers</span></summary>
              <table className="wide trips">
                <thead><tr><th className="l">Trip</th><th className="l">Time</th><th>Customers</th><th>Distance</th>{day.litres !== null && <th>Litres</th>}<th className="l load">Weight</th><th className="l load">Volume</th></tr></thead>
                <tbody>
                  {v.trips.map((t, i) => (
                    <tr key={t.trip}>
                      <td className="l"><b>Trip {i + 1}</b></td><td className="l right-s">{clockText(t.start)} to {clockText(t.end)}</td>
                      <td data-l="Customers" className="inline"><b>{t.orders.length}</b></td><td data-l="Distance" className="inline right-s">{km(t.km)}</td>
                      {day.litres !== null && <td data-l="Litres" className="inline">{litres(t.litres)}</td>}
                      <td className="l full load" data-l="Weight"><span className="fill"><span className="bar"><i style={{ width: pct(t.kg / v.maxKg) }} /></span><span><b>{t.kg.toFixed(1)} kg</b> <small>{pct(t.kg / v.maxKg)}</small></span></span></td>
                      <td className="l full load" data-l="Volume"><span className="fill"><span className="bar"><i style={{ width: pct(t.m3 / v.maxM3) }} /><u /></span><span><b>{t.m3.toFixed(2)} m³</b> <small>{pct(t.m3 / v.maxM3)}</small></span></span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          );
        })}
      </section>

      <section>
        <h2>How the plan got cheaper: {eur0(from[1])} to {eur0(to[1])}</h2>
        <div className="curve">
          <svg viewBox="0 0 1140 220" preserveAspectRatio="none" role="img" aria-label={`Cost of the best plan falling from ${eur0(from[1])} to ${eur0(to[1])}`}>
            <path className="grid" d="M0 4H1140M0 75H1140M0 146H1140M0 216H1140" vectorEffect="non-scaling-stroke" />
            <path className="line" d={curvePath(day.curve, 1140, 220)} vectorEffect="non-scaling-stroke" />
          </svg>
          <div><span>Start <b>{eur0(from[1])}</b></span><span>Final plan <b>{eur0(to[1])}</b></span></div>
        </div>
      </section>
    </div>
  );
}
