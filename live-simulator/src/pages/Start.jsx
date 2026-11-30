import { useMemo, useState } from 'react';
import { CITY, dayPath, project } from '../lib/city.js';
import { int, vanColour } from '../lib/format.js';
import { Icon, PlayIcon } from '../components/Icons.jsx';

const WORDS = { 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven' };

export default function Start({ model }) {
  const { manifest, days } = model;
  const [only, setOnly] = useState(null);
  const day = days[0];
  const routes = useMemo(() => day.vans.map((v) => ({ id: v.id, d: dayPath(v.trips) })), [day]);
  const [dx, dy] = project([manifest.depot.lat, manifest.depot.lon]);
  const same = days.every((d) => d.total === day.total);

  return (
    <div className="hero">
      <div className="words">
        <h1 className="lockup">
          <span className="tiles"><span className="tile p" aria-hidden="true">P</span><span className="tile s" aria-hidden="true">S</span><span className="tile o" aria-hidden="true">O</span></span>
          <span className="full">Particle Swarm Optimization</span>
          <span className="name">Delivery Simulator</span>
        </h1>
        <div className="story">
          <p className="lead">Every day, {int(manifest.vans.length)} vans visit {same ? '' : 'about '}{int(day.total)} customers.</p>
          <p className="body">But who goes first? Our swarm finds out. Many plans search at the same time, like a flock of birds looking for food. When one finds a cheaper way, the others learn from it. Together they keep improving until the best plan is ready for the road.</p>
        </div>
      </div>

      <section className="city" aria-label="Routes of day 1">
        <div className="layer">
          <img src={`./${CITY.file}`} alt="" width={CITY.width} height={CITY.height} />
          <svg viewBox={`0 0 ${CITY.width} ${CITY.height}`} width={CITY.width} height={CITY.height} aria-hidden="true">
            {routes.map(({ id, d }, i) => (
              <g key={id} className="burst" style={{ animationDelay: `${0.3 + i * 0.45}s`, opacity: only === null || only === id ? 1 : 0.08, '--ox': `${dx}px`, '--oy': `${dy}px` }}>
                <path d={d} stroke="#fff" strokeWidth="5" />
                <path d={d} stroke={vanColour(manifest, id).bg} strokeWidth="2.6" />
              </g>
            ))}
          </svg>
          <div className="depot" style={{ position: 'absolute', left: dx, top: dy }}><i /><b><Icon name="depot" size={22} /></b><span>Depot</span></div>
        </div>
      </section>

      <div className="vans" role="group" aria-label="Pick a van to see its route">
        {day.vans.map((v) => {
          const { bg, fg } = vanColour(manifest, v.id);
          return (
            <button key={v.id} type="button" aria-pressed={only === v.id} aria-label={`Van ${v.id}, ${v.model}`}
              className={only !== null && only !== v.id ? 'dim' : ''} style={{ background: bg, color: fg }} onClick={() => setOnly(only === v.id ? null : v.id)}>
              <span className="num">{v.id}</span><span className="more">{v.model}</span>
            </button>
          );
        })}
      </div>

      <div className="go">
        <div className="starts"><a className="yellow big" href="#/play/1"><PlayIcon />Start day 1</a><a className="outline" href="./reports/index.html">Read the reports</a></div>
        <p className="notice">* For illustration only. All {WORDS[days.length] ?? days.length} days are computed in advance by our particle swarm optimizer (PSO), so every day starts without waiting.</p>
      </div>
    </div>
  );
}
