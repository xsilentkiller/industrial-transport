const paths = {
  delivered: <path d="M3 8.5l3.5 3.5L13 4.5" />,
  not_home: <><circle cx="8" cy="8" r="6" /><path d="M8 4.5V8l2.5 1.5" /></>,
  cancelled: <path d="M4 4l8 8M12 4l-8 8" />,
  waiting: <circle cx="8" cy="8" r="5" />,
  next: <path d="M3 8h9M9 4.5L12.5 8 9 11.5" />,
  depot: <><path d="M1.5 6.5L8 2l6.5 4.5V14h-13z" /><path d="M5.5 14V9h5v5" /></>,
  fit: <path d="M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4" />,
  filter: <path d="M2 4h12M4.5 8h7M7 12h2" />,
  restart: <path d="M3 8a5 5 0 1 0 1.6-3.7M3 2v3.5h3.5" />,
};

export function Icon({ name, size = 18, className = '' }) {
  return (
    <svg className={`icon i-${name} ${className}`} width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth={name === 'delivered' || name === 'cancelled' ? 2.5 : 2} strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
  );
}

export const PlayIcon = () => <svg width="24" height="28" viewBox="0 0 28 32" fill="currentColor" aria-hidden="true"><path d="M0 0l28 16L0 32z" /></svg>;
export const PauseIcon = () => <svg width="26" height="26" viewBox="0 0 26 26" fill="currentColor" aria-hidden="true"><rect x="5" y="3" width="6" height="20" /><rect x="15" y="3" width="6" height="20" /></svg>;

export function StatusBar({ counts }) {
  const parts = ['delivered', 'not_home', 'cancelled'].filter((k) => counts[k] > 0);
  return (
    <div className="statusbar" aria-hidden="true">
      {parts.map((k) => <span key={k} className={k} style={{ flex: counts[k] }} />)}
    </div>
  );
}
