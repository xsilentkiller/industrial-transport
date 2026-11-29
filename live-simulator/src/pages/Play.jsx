import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  attemptTag, clockText, dayProgress, filterOrders, loadLeft, orderStory, ordinal, STATUS_TEXT,
} from '../lib/model.js';
import { int, vanColour } from '../lib/format.js';
import { usePlayback } from '../lib/usePlayback.js';
import { go } from '../lib/useRoute.js';
import PlayMap from '../components/PlayMap.jsx';
import SwarmIntro from '../components/SwarmIntro.jsx';
import { Icon, PauseIcon, PlayIcon } from '../components/Icons.jsx';

const SPEEDS = [1, 5, 20];
const NO_FILTER = { attempt: 0, offVans: {}, result: '', find: '' };

function storyText(e, max) {
  if (e.status === 'next') return `${ordinal(e.attempt)} attempt${e.attempt === max ? ', the last one' : ''}`;
  return `${STATUS_TEXT[e.status]}${e.reason ? ` (${e.reason.toLowerCase()})` : ''} ${clockText(e.t)}, van ${e.van}`;
}

const Row = memo(function Row({ model, day, e, fresh, open, onOpen }) {
  const { bg, fg } = vanColour(model.manifest, e.van);
  const story = open || e.order.attempt > 1 ? orderStory(model, e.order.id, day.day) : [];
  const before = story.filter((x) => x.day < day.day).pop();
  const { items, district, attempt } = e.order;
  return (
    <li className={`row${attempt > 1 ? ' again' : ''}${fresh ? ' fresh' : ''}`}>
      <button type="button" aria-expanded={open} onClick={() => onOpen(e.order.id)}>
        <span className="time">{clockText(e.t)}</span>
        <span className="vanno" style={{ background: bg, color: fg }}>{e.van}</span>
        <span className="what">
          <b>{e.order.address}</b>
          <small><span className={`tag a${Math.min(attempt, 3)}`}>{attemptTag(attempt)}</span>{before ? `Day ${before.day}: not home ${clockText(before.t)}` : `${items}, district ${district}`}</small>
        </span>
        <span className={`result ${e.status}`}><Icon name={e.status} size={15} />{STATUS_TEXT[e.status]}</span>
      </button>
      {open && (
        <ol className="order-story">
          <li><b>Order</b><span>#{e.order.id}, {items}, {e.order.kg.toFixed(1)} kg</span></li>
          {story.map((x) => <li key={x.day}><b>Day {x.day}</b><span className={x.status}><Icon name={x.status} size={15} />{storyText(x, model.manifest.maxAttempts)}</span></li>)}
        </ol>
      )}
    </li>
  );
});

export default function Play({ model, day, saved, onFinishAll }) {
  const { manifest } = model;
  const pb = usePlayback(day, saved);
  const [intro, setIntro] = useState(pb.fresh);
  const [filter, setFilter] = useState(NO_FILTER);
  const [more, setMore] = useState(false);
  const [openId, setOpenId] = useState(null);
  const clock = useRef(null);
  const head = useRef(null);
  const loads = useRef(new Map());
  const lastDay = day.day === model.days.length;

  const onOpen = useCallback((id) => setOpenId((x) => (x === id ? null : id)), []);
  const set = (change) => setFilter((f) => ({ ...f, ...change }));

  // Clock, playhead and load bars follow every frame without re-rendering.
  const { onFrame } = pb;
  useEffect(() => onFrame((t) => {
    if (clock.current) clock.current.textContent = clockText(t);
    if (head.current) head.current.style.left = `${((t - manifest.dayStart) / (manifest.dayEnd - manifest.dayStart)) * 100}%`;
    loads.current.forEach((el, id) => { el.style.width = `${loadLeft(day, id, t) * 100}%`; });
  }), [onFrame, day, manifest]);

  const startDay = useCallback(() => { setIntro(false); pb.play(); }, [pb.play]); // eslint-disable-line
  const finishDay = () => { setIntro(false); pb.finish(); };
  const restart = () => { pb.restart(); setOpenId(null); setIntro(true); };

  const keys = useRef(null);
  keys.current = (ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.target.closest?.('input, select, textarea, .leaflet-container')) return;
    if (ev.key === ' ' && !ev.target.closest?.('button, a')) { ev.preventDefault(); if (intro) startDay(); else pb.toggle(); }
    if (ev.key === 'ArrowRight') finishDay();
    if (ev.key === 'r' || ev.key === 'R') restart();
  };
  useEffect(() => {
    const f = (ev) => keys.current(ev);
    window.addEventListener('keydown', f);
    return () => window.removeEventListener('keydown', f);
  }, []);

  const progress = useMemo(() => dayProgress(day, pb.done), [day, pb.done]);
  const rows = useMemo(() => filterOrders(day.events.slice(0, pb.done), filter).reverse(), [day, pb.done, filter]);
  const visible = useCallback((e, status) => filterOrders([{ ...e, status }], filter).length > 0, [filter]);
  const newest = pb.done ? day.events[pb.done - 1].order.id : null;
  const filtered = filter.attempt || filter.result || filter.find || Object.values(filter.offVans).some(Boolean);
  const tabs = [[0, `All ${int(day.total)}`, `All orders, ${day.total}`],
    ...Array.from({ length: manifest.maxAttempts }, (_, i) => i + 1).map((n) => {
      const c = day.attempts[n] ?? 0;
      return [n, `${n === 1 ? 'New' : ordinal(n)} ${int(c)}`, `${n === 1 ? 'New orders' : `${ordinal(n)} attempts`}, ${c}`];
    })];
  const hours = [0, 1, 2, 3, 4].map((i) => manifest.dayStart + ((manifest.dayEnd - manifest.dayStart) * i) / 4);

  return (
    <div className="shell">
      <div className="top">
        <section className="mapbox" aria-label="Map">
          <PlayMap model={model} day={day} done={pb.done} visible={visible} offVans={filter.offVans} onFrame={pb.onFrame} openId={openId} onPick={onOpen} />
          <nav className="days" aria-label="Days">
            {model.days.map((d) => (
              <a key={d.day} href={`#/play/${d.day}`} aria-label={`Day ${d.day}`} aria-current={d === day ? 'page' : undefined}>{d === day ? `Day ${d.day}` : d.day}</a>
            ))}
          </nav>
          <div className="legend">
            <span><Icon name="waiting" size={16} />New</span>
            {manifest.maxAttempts > 1 && <span><i className="tag a2">2</i>2nd attempt</span>}
            {manifest.maxAttempts > 2 && <span><i className="tag a3">3</i>3rd attempt</span>}
            <span className="delivered"><Icon name="delivered" size={16} />Delivered</span>
            <span className="not_home"><Icon name="not_home" size={16} />Not home</span>
            <span className="cancelled"><Icon name="cancelled" size={16} />Cancelled</span>
          </div>
          {intro && <SwarmIntro day={day} onDone={startDay} />}
        </section>

        <aside className="panel" aria-label="Order deliveries">
          <div className="clockbar">
            <div className="clock" ref={clock}>{clockText(day.start)}</div>
            <div className="tally">
              <div className="count">{int(progress.done)} of {int(day.total)} orders</div>
              <div>{int(progress.delivered)} delivered, {int(progress.not_home)} not home{progress.cancelled ? `, ${int(progress.cancelled)} cancelled` : ''}</div>
            </div>
          </div>
          {pb.finished && (
            <div className="finished">
              <b>Day {day.day} is done</b>
              <a className="yellow" href={`#/day/${day.day}`}>See the result</a>
              <a className="outline" href={lastDay ? '#/result' : `#/play/${day.day + 1}`}>{lastDay ? 'All days' : `Start day ${day.day + 1}`}</a>
            </div>
          )}
          <div className="filters">
            <div className="tabs" role="group" aria-label="Attempt">
              {tabs.map(([n, label, full]) => <button key={n} type="button" aria-label={full} aria-pressed={filter.attempt === n} onClick={() => set({ attempt: n })}>{label}</button>)}
            </div>
            <div className="vanrow" role="group" aria-label="Vans">
              {day.vans.map((v) => {
                const { bg, fg } = vanColour(manifest, v.id);
                const off = !!filter.offVans[v.id];
                return (
                  <button key={v.id} type="button" aria-label={`Van ${v.id}, ${v.model}`} aria-pressed={!off} style={off ? { borderColor: bg } : { borderColor: bg, background: bg, color: fg }}
                    onClick={() => set({ offVans: { ...filter.offVans, [v.id]: !off } })}>
                    {v.id}<span className="load"><i ref={(el) => { if (el) loads.current.set(v.id, el); else loads.current.delete(v.id); }} /></span>
                  </button>
                );
              })}
              <button type="button" className="filterbtn" aria-label="More filters" aria-expanded={more} onClick={() => setMore(!more)}><Icon name="filter" size={22} /></button>
            </div>
            <div className={`more-filters${more ? ' open' : ''}`}>
              <label>Result<select value={filter.result} onChange={(ev) => set({ result: ev.target.value })}><option value="">All</option>{['delivered', 'not_home', 'cancelled'].map((k) => <option key={k} value={k}>{STATUS_TEXT[k]}</option>)}</select></label>
              <label>Find address, #order or district 5<input type="search" value={filter.find} onChange={(ev) => set({ find: ev.target.value })} /></label>
            </div>
          </div>
          <div className="list" tabIndex={0} role="region" aria-label="Order list">
            {rows.length > 0 && <div className="listhead" aria-hidden="true"><span>Time</span><span>Van</span><span>Order</span><span>Result</span></div>}
            <ul>{rows.map((e) => <Row key={e.order.id} model={model} day={day} e={e} fresh={e.order.id === newest && !pb.finished} open={openId === e.order.id} onOpen={onOpen} />)}</ul>
            {rows.length === 0 && (
              <div className="empty">
                <p>{filtered && pb.done ? 'No orders match these filters.' : 'The first delivery appears here when the day starts.'}</p>
                {filtered && <button type="button" className="outline" onClick={() => setFilter(NO_FILTER)}>Clear filters</button>}
              </div>
            )}
          </div>
        </aside>
      </div>

      <footer className="foot">
        <div className="controls" role="group" aria-label="Playback">
          <button type="button" className="playbtn" aria-label={pb.finished ? 'Play the day again' : pb.playing ? 'Pause' : 'Play'}
            onClick={() => { if (pb.finished) restart(); else if (intro) startDay(); else pb.toggle(); }}>
            {pb.finished ? <Icon name="restart" size={30} /> : pb.playing ? <PauseIcon /> : <PlayIcon />}
          </button>
          <button type="button" className="ghost" onClick={pb.finished ? () => go(`#/day/${day.day}`) : finishDay}>{pb.finished ? 'Day result' : 'Finish day'}</button>
          <button type="button" className="ghost" onClick={() => { pb.finish(); onFinishAll(); }}>Finish all days</button>
        </div>
        <button type="button" className="speedone" aria-label={`Speed ${pb.speed}x, tap to change`} onClick={() => pb.setSpeed(SPEEDS[(SPEEDS.indexOf(pb.speed) + 1) % SPEEDS.length])}>{pb.speed}x</button>
        <div className="speed" role="group" aria-label="Speed">
          {SPEEDS.map((s) => <button key={s} type="button" aria-pressed={pb.speed === s} onClick={() => pb.setSpeed(s)}>{s}x</button>)}
        </div>
        <div className="timeline" aria-hidden="true">
          <div className="lanes">
            {day.vans.map((v) => (
              <div key={v.id} className="lane"><b>{v.id}</b>
                {v.trips.map((t) => {
                  const w = manifest.dayEnd - manifest.dayStart;
                  return <span key={t.trip} style={{ left: `${((t.start - manifest.dayStart) / w) * 100}%`, width: `${((t.end - t.start) / w) * 100}%`, background: vanColour(manifest, v.id).bg }} />;
                })}
              </div>
            ))}
            <div className="headtrack"><i ref={head} /></div>
          </div>
          <div className="hours">{hours.map((h) => <span key={h}>{clockText(h)}</span>)}</div>
        </div>
      </footer>
    </div>
  );
}
