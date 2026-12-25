// Draw pokes (normalized yx in [-1, 1] on the 576x320 frame: [y0, x0, y1, x1]) into an <svg>, in the project
// page's style: green ring = start (the point on the object), red ring = where that point must end up, a white
// line between them, and numbers when there are several pokes. A poke without motion = both rings on one spot.
const POKE_W = 576, POKE_H = 320;
const RING_R = 11, START = "#22c55e", END = "#ef4444";

function drawPokes(svg, pokes) {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs) => {
    const e = document.createElementNS(NS, tag);
    for (const [a, v] of Object.entries(attrs)) e.setAttribute(a, v);
    return e;
  };
  svg.replaceChildren();
  const many = pokes.length > 1;
  pokes.forEach((p, k) => {
    const sx = (p[1] + 1) / 2 * (POKE_W - 1), sy = (p[0] + 1) / 2 * (POKE_H - 1);
    const ex = (p[3] + 1) / 2 * (POKE_W - 1), ey = (p[2] + 1) / 2 * (POKE_H - 1);
    const d = Math.hypot(ex - sx, ey - sy);
    const g = el("g", {});
    if (d > 2 * RING_R + 2) {  // line from ring edge to ring edge
      const ux = (ex - sx) / d, uy = (ey - sy) / d;
      const a = {x1: sx + ux * RING_R, y1: sy + uy * RING_R, x2: ex - ux * RING_R, y2: ey - uy * RING_R,
                 "stroke-linecap": "round"};
      g.appendChild(el("line", {...a, stroke: "#000", "stroke-opacity": ".55", "stroke-width": 6}));
      g.appendChild(el("line", {...a, stroke: "#fff", "stroke-width": 2.5}));
    }
    for (const [x, y, c] of [[sx, sy, START], [ex, ey, END]]) {
      g.appendChild(el("circle", {cx: x, cy: y, r: RING_R, fill: "none", stroke: "#000", "stroke-opacity": ".55",
                                  "stroke-width": 6}));
      g.appendChild(el("circle", {cx: x, cy: y, r: RING_R, fill: "none", stroke: c, "stroke-width": 3}));
    }
    if (many) {
      const t = el("text", {x: sx + RING_R + 3, y: sy - RING_R - 1, "font-size": 15, "font-weight": 700, fill: "#fff",
                            stroke: "#000", "stroke-width": 3, "paint-order": "stroke", "font-family": "sans-serif"});
      t.textContent = String(k + 1);
      g.appendChild(t);
    }
    svg.appendChild(g);
  });
}
