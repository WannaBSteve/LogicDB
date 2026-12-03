// Line icons share the diagram's ink color and are embedded in the HTML build.
const paths = {
  request: '<path d="M4 4h16v12H9l-5 4z"/><path d="M8 8h8M8 12h5"/>',
  sketch: '<path d="M5 3h11l3 3v15H5z"/><path d="M8 9h8M8 13h8M8 17h5"/><path d="m16 3 0 4h3"/>',
  solve: '<circle cx="12" cy="12" r="8"/><path d="M12 7v5l4 2M4 12h3M17 12h3"/>',
  answer: '<path d="M4 12 9 17 20 6"/><circle cx="12" cy="12" r="10"/>',
  workload: '<path d="M3 18V6M8 18v-7M13 18V4M18 18V9M22 19H2"/>',
  openops: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="8.5" y="14" width="7" height="7" rx="1"/><path d="M6.5 10v2h5.5v2M17.5 10v2H12"/>',
  state: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  advise: '<path d="M3 20V4h18v16zM7 8h10M7 12h7M7 16h4"/><path d="m15 16 2 2 3-4"/>',
  select: '<circle cx="12" cy="12" r="9"/><path d="M12 3v18M3 12h18M8 8l4 4 5-5"/>',
  build: '<path d="m4 8 8-5 8 5v9l-8 5-8-5zM4 8l8 5 8-5M12 13v9"/>',
  replay: '<path d="M20 11a8 8 0 0 0-14-5L3 9M4 13a8 8 0 0 0 14 5l3-3M3 4v5h5M16 15h5v5"/>',
  publish: '<path d="M12 3v12M8 7l4-4 4 4M4 15v5h16v-5"/><path d="M8 17h8"/>',
};
export function iconCss() {
  return Object.entries(paths).map(([id, path]) => {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#4b5962" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">${path}</svg>`;
    return `#${id}.box::before{background-image:url("data:image/svg+xml,${encodeURIComponent(svg)}")}`;
  }).join('\n');
}
