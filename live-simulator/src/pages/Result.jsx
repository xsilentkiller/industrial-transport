import { fiveDayTotals, ordinal } from '../lib/model.js';
import { eur, hours, int, km, litres } from '../lib/format.js';
import { Icon, StatusBar } from '../components/Icons.jsx';

const WORDS = { 1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven' };

export default function Result({ model, onAgain }) {
  const t = fiveDayTotals(model);
  const n = model.days.length;
  const max = model.manifest.maxAttempts;
  return (
    <div className="page">
      <header className="pagehead">
        <h1>{WORDS[n] ?? n}-day result</h1>
        <div className="side"><button type="button" className="yellow" onClick={onAgain}>Play again</button></div>
      </header>

      <div className="columns">
        <section className="col-cost">
          <h2>Total cost of {(WORDS[n] ?? String(n)).toLowerCase()} days</h2>
          <div className="bignum">{eur(t.cost)}</div>
          <ul className="endings">
            <li><span>Total trips</span><b>{int(t.trips)}</b></li>
            <li><span>Total distance</span><b>{km(t.km)}</b></li>
            {t.litres !== null && <li><span>Fuel used</span><b>{litres(t.litres)}</b></li>}
            <li><span>Overtime</span><b>{hours(t.overtimeMin)}</b></li>
            <li><span>Stops driven</span><b>{int(t.stops)}</b></li>
          </ul>
        </section>
        <section className="col-map">
          <h2>Where all {int(t.orders)} orders went</h2>
          <StatusBar counts={{ delivered: t.delivered, not_home: t.pending, cancelled: t.refused + t.missed }} />
          <ul className="endings">
            <li><span className="delivered"><Icon name="delivered" />Delivered, {int(t.late)} of them on a later attempt</span><b>{int(t.delivered)}</b></li>
            <li><span className="cancelled"><Icon name="cancelled" />Refused, cancelled</span><b>{int(t.refused)}</b></li>
            <li><span className="cancelled"><Icon name="cancelled" />Missed {max} times, cancelled</span><b>{int(t.missed)}</b></li>
            <li><span className="not_home"><Icon name="not_home" />Waiting for day {n + 1}</span><b>{int(t.pending)}</b></li>
          </ul>
        </section>
      </div>

      <section>
        <h2>What happened each day</h2>
        {model.days.map((d) => {
          const again = Object.entries(d.attempts).filter(([k]) => Number(k) > 1).map(([k, x]) => `${int(x)} ${ordinal(Number(k))} attempt${x === 1 ? '' : 's'}`);
          return (
            <article key={d.day} className="day">
              <h3>Day {d.day}</h3>
              <div><strong>{eur(d.cost.total)}</strong><small>{int(d.tripCount)} trips, {km(d.km)}, {d.litres !== null && `${litres(d.litres)} fuel, `}{hours(d.overtimeMin)} overtime</small></div>
              <div><b>{int(d.attempts[1] ?? 0)} new</b><small>{again.length ? again.join(', ') : 'No returns on this day'}</small></div>
              <div className="dayend"><StatusBar counts={d.counts} /><span>{int(d.counts.delivered)} delivered, {int(d.counts.not_home)} not home, {int(d.counts.cancelled)} cancelled</span></div>
              <a className="outline" href={`#/day/${d.day}`}>Open day {d.day}</a>
            </article>
          );
        })}
      </section>
    </div>
  );
}
