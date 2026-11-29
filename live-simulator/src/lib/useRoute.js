import { useEffect, useState } from 'react';

// #/            start
// #/play/2      play day 2
// #/day/2       result of day 2
// #/result      result of all days
// Anything else falls back to the start page, and a day that the package does
// not have falls back to the nearest one.
export function parseRoute(hash, dayCount) {
  const [, page = '', arg] = /^#\/?(\w*)(?:\/(\d+))?/.exec(hash) ?? [];
  const day = Math.max(1, Math.min(dayCount, Number(arg ?? 1) || 1));
  if (page === 'play' || page === 'day') return { page, day };
  return { page: page === 'result' ? 'result' : 'start', day: 1 };
}

export function useRoute(dayCount) {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const f = () => { setHash(window.location.hash); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', f);
    return () => window.removeEventListener('hashchange', f);
  }, []);
  return parseRoute(hash, dayCount);
}

export const go = (to) => { window.location.hash = to; };
