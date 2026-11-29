import { Component, useCallback, useEffect, useRef, useState } from 'react';
import { loadPackage } from './lib/loadPackage.js';
import { lastStep } from './lib/model.js';
import { go, useRoute } from './lib/useRoute.js';
import TopNav from './components/TopNav.jsx';
import Start from './pages/Start.jsx';
import Play from './pages/Play.jsx';
import DayResult from './pages/DayResult.jsx';
import Result from './pages/Result.jsx';

function Problem({ error }) {
  return (
    <main className="problem" role="alert">
      <h1>The simulator cannot show this data</h1>
      <p>{error.message}</p>
      {error.details && <ul>{error.details.map((d) => <li key={d}>{d}</li>)}</ul>}
      <button type="button" className="yellow" onClick={() => { window.location.hash = '#/'; window.location.reload(); }}>Try again</button>
    </main>
  );
}

class Guard extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) { return { error }; }

  render() { return this.state.error ? <Problem error={this.state.error} /> : this.props.children; }
}

function Pages({ model }) {
  const { page, day } = useRoute(model.days.length);
  const lastDay = useRef(1); // the day to go back to from the page of all days
  if (page === 'play' || page === 'day') lastDay.current = day;
  const saved = useRef(new Map()).current; // day -> progress, kept while changing pages
  const finishAll = useCallback(() => {
    model.days.forEach((d) => saved.set(d.day, lastStep(d)));
    go('#/result');
  }, [model, saved]);
  const playAgain = useCallback(() => { saved.clear(); lastDay.current = 1; go('#/'); }, [saved]);

  let body;
  if (page === 'play') body = <Play key={day} model={model} day={model.days[day - 1]} saved={saved} onFinishAll={finishAll} />;
  else if (page === 'day') body = <DayResult model={model} day={model.days[day - 1]} />;
  else if (page === 'result') body = <Result model={model} onAgain={playAgain} />;
  else body = <Start model={model} />;
  return (
    <>
      {page !== 'start' && <TopNav page={page} day={lastDay.current} />}
      {body}
      {model.manifest.sample && <div className="sample-badge">Sample data</div>}
    </>
  );
}

export default function App() {
  const [state, setState] = useState({});
  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get('package');
    loadPackage({ id }).then((model) => setState({ model }), (error) => setState({ error }));
  }, []);
  if (state.error) return <Problem error={state.error} />;
  if (!state.model) return <div className="loading" role="status">Loading the days</div>;
  return <Guard><Pages model={state.model} /></Guard>;
}
