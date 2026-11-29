import { useEffect, useRef, useState } from 'react';
import { eur0 } from '../lib/format.js';
import { curveCost } from '../lib/model.js';

export function curvePath(curve, w, h) {
  const xs = curve.map((c) => c[0]);
  const ys = curve.map((c) => c[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  return curve.map(([x, y], i) => `${i ? 'L' : 'M'}${(((x - x0) / (x1 - x0 || 1)) * w).toFixed(1)} ${((1 - (y - y0) / (y1 - y0 || 1)) * (h - 8) + 4).toFixed(1)}`).join('');
}

// Three seconds before a day: the recorded cost curve of the swarm.
export default function SwarmIntro({ day, onDone }) {
  const [f, setF] = useState(0);
  const finish = useRef(onDone);
  finish.current = onDone;
  useEffect(() => {
    const ms = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 600 : 3000;
    const t0 = performance.now();
    let raf = 0;
    const step = (now) => {
      const x = Math.max(0, Math.min(1, (now - t0) / ms));
      setF(x);
      if (x < 1) raf = requestAnimationFrame(step); else finish.current();
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, []);
  const c = day.curve;
  const cost = curveCost(c, f);
  return (
    <div className="intro" role="status">
      <p>The swarm plans day {day.day}</p>
      <strong>{eur0(cost)}</strong>
      <svg viewBox="0 0 300 90" preserveAspectRatio="none" aria-hidden="true" style={{ clipPath: `inset(0 ${(1 - f) * 100}% 0 0)` }}>
        <path d={curvePath(c, 300, 90)} vectorEffect="non-scaling-stroke" />
      </svg>
      <button type="button" onClick={() => finish.current()}>Skip</button>
    </div>
  );
}
