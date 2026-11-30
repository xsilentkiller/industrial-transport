export const eur = (x) => `${x.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} €`;
export const eur0 = (x) => `${Math.round(x).toLocaleString('en-US')} €`;
export const km = (x) => `${x.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} km`;
export const litres = (x) => (x === null ? '-' : `${x.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} L`);
export const hours = (min) => `${(min / 60).toFixed(1)} h`;
export const int = (x) => x.toLocaleString('en-US');
export const pct = (x) => `${Math.round(x * 100)}%`;

// Van colours: told apart with all common kinds of colour blindness; the van
// number is always shown too.  Vans after the fifth share a neutral colour.
const COLOURS = ['#e2348d', '#1a61eb', '#99085a', '#5fa5de', '#623e96'];
export function vanColour(manifest, id) {
  const i = manifest.vans.findIndex((v) => v.id === id);
  const bg = COLOURS[i] ?? '#47606f';
  return { bg, fg: bg === '#5fa5de' ? '#0b2236' : '#ffffff' };
}
