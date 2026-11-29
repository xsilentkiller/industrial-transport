import { useCallback, useEffect, useRef, useState } from 'react';
import { clockAt, lastStep } from './model.js';

// Plays one day.  `saved` (a Map, day -> progress) survives changing pages.
// React re-renders only when an order is done; the map and the timeline follow
// every frame through onFrame.
export function usePlayback(day, saved) {
  const end = lastStep(day);
  const p = useRef(saved.get(day.day) ?? 0);
  const listeners = useRef(new Set());
  const speedRef = useRef(1);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeedState] = useState(1);
  const [done, setDone] = useState(Math.min(Math.floor(p.current), day.events.length));
  const [finished, setFinished] = useState(p.current >= end);

  const move = useCallback((value) => {
    p.current = Math.max(0, Math.min(end, value));
    saved.set(day.day, p.current);
    setDone(Math.min(Math.floor(p.current), day.events.length));
    setFinished(p.current >= end);
    const t = clockAt(day, p.current);
    listeners.current.forEach((f) => f(t));
  }, [day, end, saved]);

  useEffect(() => {
    if (!playing) return undefined;
    let raf = 0;
    let last = performance.now();
    const step = (now) => {
      const dt = Math.min(0.25, (now - last) / 1000); // a hidden tab does not jump ahead
      if (now - last >= 30) {
        last = now;
        move(p.current + dt * speedRef.current);
        if (p.current >= end) { setPlaying(false); return; }
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing, move, end]);

  const onFrame = useCallback((f) => {
    listeners.current.add(f);
    f(clockAt(day, p.current));
    return () => listeners.current.delete(f);
  }, [day]);

  return {
    playing, speed, done, finished, onFrame,
    fresh: p.current === 0,
    setSpeed: (s) => { speedRef.current = s; setSpeedState(s); },
    play: () => setPlaying(true),
    pause: () => setPlaying(false),
    toggle: () => { if (p.current < end) setPlaying((x) => !x); },
    finish: () => { setPlaying(false); move(end); },
    restart: () => { setPlaying(false); move(0); },
  };
}
