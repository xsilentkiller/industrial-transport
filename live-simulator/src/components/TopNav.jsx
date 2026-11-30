// The bar on top of every page after the start page.
export default function TopNav({ page, day }) {
  const links = [['play', `#/play/${day}`, 'Play'], ['day', `#/day/${day}`, 'Day result'], ['result', '#/result', 'All days']];
  return (
    <header className="topnav">
      <a className="logo" href="#/" aria-label="PSO Delivery Simulator, start page"><i>P</i><i>S</i><i>O</i><span>Delivery Simulator</span></a>
      <nav aria-label="Pages">
        {links.map(([id, href, text]) => <a key={id} href={href} aria-current={page === id ? 'page' : undefined}>{text}</a>)}
        <a href="./reports/index.html">Reports</a>
      </nav>
    </header>
  );
}
