"use strict";
/* Drawn here, so nothing is downloaded. All use a 24 by 24 grid and the text colour. */
const ICONS = {
  results: '<path d="M4 20V11M10 20V4M16 20v-6M22 20H2"/>',
  models: '<path d="M4 7h9M19 7h1M4 17h1M11 17h9"/><circle cx="16" cy="7" r="3"/><circle cx="8" cy="17" r="3"/>',
  meaning: '<path d="M9 18h6M10 21.500h4M8.500 15c-2-1.300-3-3.300-3-5.500a6.500 6.500 0 0 1 13 0c0 2.200-1 4.200-3 5.500z"/>',
  photo: '<path d="M3 8h4l2-3h6l2 3h4v11H3z"/><circle cx="12" cy="13" r="3.500"/>',
  dataset: '<path d="M7 3h14v14H7zM3 7v14h14"/><path d="M8 15l4-5 3 3 2-2 3 4"/>',
  you: '<circle cx="12" cy="8" r="4"/><path d="M4 21c.500-5 3.500-7 8-7s7.500 2 8 7"/>',
  model: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  check: '<circle cx="12" cy="12" r="9.500"/><path d="M7.500 12.500l3 3 6-6.500"/>',
  cross: '<circle cx="12" cy="12" r="9.500"/><path d="M8.500 8.500l7 7M15.500 8.500l-7 7"/>',
  care: '<path d="M12 3L2 20.500h20zM12 10v5M12 17.900v.1"/>',
  face: '<circle cx="12" cy="12" r="9.500"/><path d="M8.500 9.500v.1M15.500 9.500v.1M8.500 15.500h7"/>',
  four: '<rect x="3" y="3" width="7" height="7" rx="1.500"/><rect x="14" y="3" width="7" height="7" rx="1.500"/><rect x="3" y="14" width="7" height="7" rx="1.500"/><rect x="14" y="14" width="7" height="7" rx="1.500"/>',
  unsure: '<circle cx="12" cy="12" r="9.500"/><path d="M9.200 9.500a2.900 2.900 0 1 1 4.200 2.600c-1 .500-1.400 1-1.400 2M12 17v.1"/>',
  safe: '<path d="M12 2.500l8 3v6c0 5-3.500 8.500-8 10-4.500-1.500-8-5-8-10v-6zM8.500 12l2.500 2.500 4.500-5"/>',
  stop: '<circle cx="12" cy="12" r="9.500"/><path d="M5.500 5.500l13 13"/>',
  label: '<path d="M3 3h9l9 9-9 9-9-9zM7.500 7.500v.1"/>',
  more: '<path d="M7 3h14v14H7zM3 7v14h14M14 7v6M11 10h6"/>',
  time: '<circle cx="12" cy="12" r="9.500"/><path d="M12 6.500V12l4 2.500"/>',
  people: '<circle cx="9" cy="8" r="3.500"/><path d="M2 20c.500-4.500 3-6 7-6s6.500 1.500 7 6M15.500 4.800a3.500 3.500 0 0 1 0 6.400M18.500 14.500c2.200.800 3.300 2.600 3.500 5.500"/>',
};
const icon = (name, size = 20) => `<svg class="icon" viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;

const FACES = {
  happy: ["M28 32q7 -5 14 0M58 32q7 -5 14 0", "M30 60q20 24 40 0", 3.5],
  sad: ["M27 34l13 -5M73 34l-13 -5", "M34 72q16 -15 32 0", 3.5],
  surprise: ["M27 27q8 -8 16 0M57 27q8 -8 16 0", "M50 58a9 11 0 1 0 0.1 0", 5],
  neutral: ["M28 31h14M58 31h14", "M35 68h30", 3.5],
  unsure: ["M28 33l13 -2M72 33l-13 -2", "M36 70q14 -5 28 0", 3.5],
};
function drawn(name, { size = "", fill = "#fff", brows = true, cls = "", width = 5 } = {}) {
  const [brow, mouth, eye] = FACES[name];
  return `<svg viewBox="0 0 100 100" ${size && `width="${size}" height="${size}"`} class="${cls}" fill="none" stroke="#2e1437"
    stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="50" cy="50" r="45" fill="${fill}"/>
    <path d="${brows ? brow : ""}${mouth}"/><g fill="#2e1437"><circle cx="35" cy="45" r="${eye}"/><circle cx="65" cy="45" r="${eye}"/></g></svg>`;
}
