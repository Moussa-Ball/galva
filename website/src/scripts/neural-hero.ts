// Hero motion: a small network learns, then generates text, an image, sound
// and video in turn. Pure canvas, no dependencies; paused off-screen and
// frozen on one frame under prefers-reduced-motion.

type Mode = 'text' | 'image' | 'audio' | 'video';
const MODES: Mode[] = ['text', 'image', 'audio', 'video'];
const VOLT = '212,255,63';
const INK = '244,244,245';
const CYCLE = 5.2;
const LEARN = 1.5;

interface Pulse { l: number; i: number; j: number; t: number; v: number }

export interface HeroHost {
  reduced: boolean;
  // CSS-pixel size of the canvas, kept current by the host.
  width: number;
  height: number;
  // Pointer position in canvas CSS pixels; negative when absent.
  pointerX: number;
  pointerY: number;
  onResize(cb: () => void): void;
  schedule(cb: (now: number) => void): void;
}

export const heroControl = { pause: (_paused: boolean) => {} };

export function startNeuralHero(
  canvas: HTMLCanvasElement | OffscreenCanvas,
  host: HeroHost,
  labels: Record<Mode, string>,
  words: string[],
) {
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D | null;
  if (!ctx) return;
  const reduced = host.reduced;
  const layers = [6, 9, 9, 4];
  let W = 0, H = 0, dpr = 1;
  const rnd = mulberry(7);

  // weights[l][i][j]: current, and one learned target per output mode.
  const weights = layers.slice(0, -1).map((n, l) => grid(n, layers[l + 1], () => rnd() * 2 - 1));
  const targets = MODES.map((_, m) =>
    layers.slice(0, -1).map((n, l) =>
      grid(n, layers[l + 1], (i, j) => {
        const base = rnd() * 2 - 1;
        if (l === layers.length - 2) return j === m ? 0.9 + rnd() * 0.1 : base * 0.08;
        return base;
      }),
    ),
  );
  const act = layers.map((n) => new Array(n).fill(0));
  const pulses: Pulse[] = [];
  const noise = Array.from({ length: 16 * 12 }, () => rnd());

  // The network notices the visitor: nodes near the pointer wake up.
  // The host keeps the coordinates current — DOM events on the main thread,
  // messages in the worker.
  let smx = -9999, smy = -9999;

  const pos = (l: number, i: number) => {
    const x0 = W * 0.06, x1 = W * 0.47;
    const x = x0 + ((x1 - x0) * l) / (layers.length - 1);
    const n = layers[l];
    const span = Math.min(H * 0.72, n * 44);
    const y = H / 2 - span / 2 + (n === 1 ? span / 2 : (span * i) / (n - 1));
    return [x, y] as const;
  };

  function resize() {
    // Ambient glow line-art does not need retina pixels; capping at 1 quarters
    // the raster cost of every frame on high-dpi screens.
    dpr = 1;
    W = host.width; H = host.height;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!running || reduced) draw((performance.now() - start) / 1000, 0.016);
  }

  let start = performance.now();
  let last = start;
  let running = true;

  function frame(now: number) {
    // Throttled to ~30fps: ambient motion reads exactly the same and the
    // producing thread keeps the other half of every second. The threshold
    // sits a hair under the worker's 33ms timer so no frame is skipped
    // to scheduling jitter.
    if (running && !reduced) host.schedule(frame);
    if (now - last < 31) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const time = (now - start) / 1000;
    try {
      draw(time, dt);
    } catch {
      // A transient zero-size layout must never kill the loop.
    }
  }

  function draw(time: number, dt: number) {
    const c = ctx!;
    if (W < 120 || H < 120) return;
    const cycle = Math.floor(time / CYCLE);
    const m = cycle % MODES.length;
    const local = time % CYCLE;
    const learning = local < LEARN;
    const learnP = Math.min(1, local / LEARN);
    const genP = Math.max(0, Math.min(1, (local - LEARN) / (CYCLE - LEARN - 0.5)));

    // Learning: weights glide toward the active mode's solution.
    const k = learning ? 1 - Math.pow(0.02, dt) : 1 - Math.pow(0.3, dt);
    weights.forEach((wl, l) => wl.forEach((row, i) => row.forEach((w, j) => {
      row[j] = w + (targets[m][l][i][j] - w) * k;
    })));

    // Spawn signals at the input layer.
    const rate = learning ? 13 : 6.5;
    if (Math.random() < rate * dt) {
      const i = Math.floor(Math.random() * layers[0]);
      act[0][i] = 1;
      fire(0, i);
    }

    c.clearRect(0, 0, W, H);

    // Edges
    for (let l = 0; l < layers.length - 1; l++) {
      for (let i = 0; i < layers[l]; i++) {
        const [x1, y1] = pos(l, i);
        for (let j = 0; j < layers[l + 1]; j++) {
          const w = weights[l][i][j];
          const [x2, y2] = pos(l + 1, j);
          const a = Math.min(0.5, Math.abs(w) * 0.32) * (l === layers.length - 2 && j !== m ? 0.35 : 1);
          c.strokeStyle = w > 0 ? `rgba(${VOLT},${a * 0.55})` : `rgba(${INK},${a * 0.35})`;
          c.lineWidth = 0.6 + Math.abs(w) * 0.9;
          c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
        }
      }
    }

    // Pulses travel along edges; arriving pulses excite the next node.
    for (let p = pulses.length - 1; p >= 0; p--) {
      const s = pulses[p];
      s.t += dt * (learning ? 2.6 : 1.9);
      const [x1, y1] = pos(s.l, s.i);
      const [x2, y2] = pos(s.l + 1, s.j);
      if (s.t >= 1) {
        pulses.splice(p, 1);
        act[s.l + 1][s.j] = Math.min(1, act[s.l + 1][s.j] + 0.45 * s.v);
        if (s.l + 1 < layers.length - 1 && Math.random() < 0.42) fire(s.l + 1, s.j);
        continue;
      }
      const e = s.t;
      const x = x1 + (x2 - x1) * e, y = y1 + (y2 - y1) * e;
      const g = c.createRadialGradient(x, y, 0, x, y, 6);
      g.addColorStop(0, `rgba(${VOLT},${0.7 * s.v})`);
      g.addColorStop(1, `rgba(${VOLT},0)`);
      c.fillStyle = g; c.beginPath(); c.arc(x, y, 6, 0, Math.PI * 2); c.fill();
      c.fillStyle = `rgba(255,255,255,${s.v})`; c.beginPath(); c.arc(x, y, 1.3, 0, Math.PI * 2); c.fill();
    }

    smx += (host.pointerX - smx) * Math.min(1, dt * 7);
    smy += (host.pointerY - smy) * Math.min(1, dt * 7);

    // Nodes
    for (let l = 0; l < layers.length; l++) {
      for (let i = 0; i < layers[l]; i++) {
        const [x, y] = pos(l, i);
        const isOut = l === layers.length - 1;
        const on = isOut && i === m;
        let a = act[l][i];
        if (on) a = Math.max(a, 0.55 + 0.45 * Math.sin(time * 4) ** 2);
        const near = Math.max(0, 1 - Math.hypot(x - smx, y - smy) / 110);
        if (near > 0) a = Math.max(a, near * 0.85);
        act[l][i] = Math.max(0, act[l][i] - dt * 2.4);
        const r = (isOut ? 7 : 4.6) * (W < 560 ? 0.75 : 1);
        if (a > 0.05) {
          const g = c.createRadialGradient(x, y, 0, x, y, r * 3.6);
          g.addColorStop(0, `rgba(${VOLT},${(on ? 0.4 : 0.22) * a})`);
          g.addColorStop(1, `rgba(${VOLT},0)`);
          c.fillStyle = g; c.beginPath(); c.arc(x, y, r * 3.6, 0, Math.PI * 2); c.fill();
        }
        c.fillStyle = '#0a0a0c';
        c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2); c.fill();
        c.lineWidth = 1.2;
        c.strokeStyle = a > 0.1 ? `rgba(${VOLT},${0.4 + 0.6 * a})` : `rgba(${INK},0.28)`;
        c.stroke();
        if (a > 0.1) { c.fillStyle = `rgba(${VOLT},${a})`; c.beginPath(); c.arc(x, y, r * 0.45, 0, Math.PI * 2); c.fill(); }
        if (isOut && W >= 560) {
          c.font = `500 10px 'Geist Mono Variable', ui-monospace, monospace`;
          c.textAlign = 'right'; c.textBaseline = 'middle';
          c.fillStyle = on ? `rgba(${VOLT},0.95)` : `rgba(${INK},0.32)`;
          c.fillText(labels[MODES[i]], x - 16, y);
        }
      }
    }

    // Panel
    const px = W * 0.565, pw = W * 0.425, ph = Math.min(H * 0.7, pw * 1.02), py = H / 2 - ph / 2;
    const [ox, oy] = pos(layers.length - 1, m);
    beam(c, ox + 8, oy, px, py + ph / 2, time, learning ? learnP * 0.5 : 1);
    panel(c, px, py, pw, ph, MODES[m], learning ? 0 : genP, learnP, time, cycle);

    // HUD
    c.font = `500 10.5px 'Geist Mono Variable', ui-monospace, monospace`;
    c.textAlign = 'left'; c.textBaseline = 'alphabetic';
    const step = String(cycle * 400 + Math.floor((learning ? learnP : 1) * 400)).padStart(5, '0');
    c.fillStyle = `rgba(${INK},0.4)`;
    c.fillText(learning ? 'training' : 'generating', W * 0.06, H * 0.06);
    c.fillStyle = learning ? `rgba(${VOLT},0.9)` : `rgba(${INK},0.55)`;
    if (W >= 420) c.fillText(`step ${step}`, W * 0.06 + 82, H * 0.06);
    // loss sparkline
    const sx = W * 0.06, sy = H * 0.94, sw = W * 0.41, sh = 22;
    c.strokeStyle = `rgba(${INK},0.1)`; c.lineWidth = 1;
    c.beginPath(); c.moveTo(sx, sy); c.lineTo(sx + sw, sy); c.stroke();
    c.strokeStyle = `rgba(${VOLT},0.75)`; c.lineWidth = 1.4; c.beginPath();
    const n = 60, shown = Math.floor(n * (learning ? learnP : 1));
    for (let q = 0; q <= shown; q++) {
      const u = q / n;
      const loss = Math.exp(-u * 4.2) + 0.04 * Math.sin(q * 1.7 + cycle) * (1 - u * 0.7);
      const xx = sx + sw * u, yy = sy - sh * Math.max(0, Math.min(1, loss));
      q ? c.lineTo(xx, yy) : c.moveTo(xx, yy);
    }
    c.stroke();
    c.fillStyle = `rgba(${INK},0.4)`;
    c.fillText('loss', sx + sw + 8, sy - 2);
  }

  function fire(l: number, i: number) {
    const row = weights[l][i];
    for (let j = 0; j < row.length; j++) {
      const w = Math.abs(row[j]);
      if (Math.random() < w * 0.4) pulses.push({ l, i, j, t: 0, v: Math.min(1, 0.35 + w * 0.7) });
    }
    if (pulses.length > 150) pulses.splice(0, pulses.length - 150);
  }

  function beam(c: CanvasRenderingContext2D, x1: number, y1: number, x2: number, y2: number, t: number, a: number) {
    const cx = (x1 + x2) / 2;
    c.strokeStyle = `rgba(${VOLT},${0.35 * a})`; c.lineWidth = 1.2;
    c.beginPath(); c.moveTo(x1, y1); c.bezierCurveTo(cx, y1, cx, y2, x2, y2); c.stroke();
    for (let q = 0; q < 3; q++) {
      const u = (t * 0.9 + q / 3) % 1;
      const bx = bez(x1, cx, cx, x2, u), by = bez(y1, y1, y2, y2, u);
      c.fillStyle = `rgba(${VOLT},${a})`; c.beginPath(); c.arc(bx, by, 1.8, 0, Math.PI * 2); c.fill();
    }
  }

  function panel(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, mode: Mode, p: number, lp: number, t: number, cycle: number) {
    roundRect(c, x, y, w, h, 14);
    c.fillStyle = 'rgba(10,10,12,0.92)'; c.fill();
    c.strokeStyle = `rgba(${INK},0.12)`; c.lineWidth = 1; c.stroke();
    // header
    c.font = `500 10px 'Geist Mono Variable', ui-monospace, monospace`;
    c.textBaseline = 'middle'; c.textAlign = 'left';
    c.fillStyle = `rgba(${VOLT},0.95)`; c.beginPath(); c.arc(x + 16, y + 18, 3, 0, Math.PI * 2); c.fill();
    c.fillStyle = `rgba(${INK},0.7)`; c.fillText(`output · ${labels[mode]}`, x + 26, y + 18.5);
    c.textAlign = 'right'; c.fillStyle = `rgba(${INK},0.35)`;
    if (w > 220) c.fillText(p > 0 ? `${Math.round(p * 100)}%` : `${Math.round(lp * 100)}%`, x + w - 14, y + 18.5);
    c.fillStyle = `rgba(${INK},0.08)`; c.fillRect(x, y + 34, w, 1);
    c.fillStyle = `rgba(${VOLT},0.8)`; c.fillRect(x, y + 34, w * (p > 0 ? p : 0), 1);
    const ix = x + 16, iy = y + 48, iw = w - 32, ih = h - 64;
    if (p <= 0) {
      // waiting: shimmering noise
      for (let q = 0; q < 40; q++) {
        const a = 0.04 + 0.06 * Math.abs(Math.sin(t * 3 + q));
        c.fillStyle = `rgba(${INK},${a})`;
        c.fillRect(ix + ((q * 37) % iw), iy + ((q * 53) % ih), 2, 2);
      }
      return;
    }
    if (mode === 'text') drawText(c, ix, iy, iw, p, t);
    if (mode === 'image') drawImage(c, ix, iy, iw, ih, p, t);
    if (mode === 'audio') drawAudio(c, ix, iy, iw, ih, p, t);
    if (mode === 'video') drawVideo(c, ix, iy, iw, ih, p, t, cycle);
  }

  function drawText(c: CanvasRenderingContext2D, x: number, y: number, w: number, p: number, t: number) {
    const shown = Math.min(words.length, Math.floor(p * (words.length + 2)));
    c.font = `500 12px 'Geist Mono Variable', ui-monospace, monospace`;
    c.textAlign = 'left'; c.textBaseline = 'middle';
    let cx = x, cy = y + 12;
    for (let q = 0; q < shown; q++) {
      const word = words[q];
      const tw = c.measureText(word).width + 14;
      if (cx + tw > x + w) { cx = x; cy += 30; }
      const latest = q === shown - 1;
      roundRect(c, cx, cy - 11, tw, 22, 6);
      c.fillStyle = latest ? `rgba(${VOLT},0.14)` : `rgba(${INK},0.05)`; c.fill();
      c.strokeStyle = latest ? `rgba(${VOLT},0.6)` : `rgba(${INK},0.1)`; c.stroke();
      c.fillStyle = latest ? `rgba(${VOLT},1)` : `rgba(${INK},0.85)`;
      c.fillText(word, cx + 7, cy + 0.5);
      cx += tw + 6;
    }
    if (Math.sin(t * 8) > 0) { c.fillStyle = `rgba(${VOLT},0.9)`; c.fillRect(cx + 2, cy - 8, 2, 16); }
  }

  function drawImage(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, p: number, t: number) {
    const cols = 16, rows = 12;
    const cell = Math.min(w / cols, h / rows);
    const ox = x + (w - cell * cols) / 2, oy = y + (h - cell * rows) / 2;
    const e = ease(p);
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) {
      const target = scene(q / (cols - 1), r / (rows - 1));
      const n = noise[r * cols + q];
      const jitter = (1 - e) * (0.5 + 0.5 * Math.sin(t * 12 + n * 40));
      const v = target.v * e + n * jitter * (1 - e) + n * (1 - e) * 0.3;
      const col = target.sun && e > 0.4 ? VOLT : INK;
      c.fillStyle = `rgba(${col},${Math.max(0.03, Math.min(1, v))})`;
      c.fillRect(ox + q * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
    }
  }

  function scene(u: number, v: number) {
    const sunD = Math.hypot(u - 0.7, v - 0.32);
    if (sunD < 0.13) return { v: 0.95, sun: true };
    const ridge = 0.62 + 0.12 * Math.sin(u * 7) + 0.06 * Math.sin(u * 17);
    if (v > ridge) return { v: 0.55 - (v - ridge) * 0.6, sun: false };
    return { v: 0.06 + v * 0.12, sun: false };
  }

  function drawAudio(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, p: number, t: number) {
    const bars = 36, bw = w / bars;
    const mid = y + h / 2;
    for (let q = 0; q < bars; q++) {
      const u = q / bars;
      const on = u <= p;
      const env = Math.sin(Math.PI * u) * (0.35 + 0.65 * Math.abs(Math.sin(u * 9 + 1)));
      const amp = (h * 0.42) * env * (on ? 0.75 + 0.25 * Math.sin(t * 10 + q) : 0.15);
      roundRect(c, x + q * bw + 1, mid - amp, bw - 2.5, amp * 2 + 1, 2);
      c.fillStyle = on ? (Math.abs(u - p) < 0.04 ? `rgba(255,255,255,0.95)` : `rgba(${VOLT},0.85)`) : `rgba(${INK},0.12)`;
      c.fill();
    }
    c.fillStyle = `rgba(${INK},0.5)`; c.fillRect(x + w * p, y + 6, 1, h - 12);
  }

  function drawVideo(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, p: number, t: number, cycle: number) {
    const mh = h * 0.7;
    const e = ease(p);
    const sceneAt = (fx: number, fy: number, fw: number, fh: number, phase: number, alpha: number) => {
      c.save();
      roundRect(c, fx, fy, fw, fh, 6); c.clip();
      const g = c.createLinearGradient(0, fy, 0, fy + fh);
      g.addColorStop(0, `rgba(${INK},${0.02 * alpha})`); g.addColorStop(1, `rgba(${INK},${0.09 * alpha})`);
      c.fillStyle = g; c.fillRect(fx, fy, fw, fh);
      const sunX = fx + fw * (0.15 + 0.7 * phase), sunY = fy + fh * (0.62 - 0.38 * Math.sin(Math.PI * phase));
      const sg = c.createRadialGradient(sunX, sunY, 0, sunX, sunY, Math.max(1, fh * 0.32));
      sg.addColorStop(0, `rgba(${VOLT},${0.35 * alpha})`); sg.addColorStop(1, `rgba(${VOLT},0)`);
      c.fillStyle = sg; c.fillRect(fx, fy, fw, fh);
      c.fillStyle = `rgba(${VOLT},${0.95 * alpha})`;
      c.beginPath(); c.arc(sunX, sunY, Math.max(2, fh * 0.07), 0, Math.PI * 2); c.fill();
      c.fillStyle = `rgba(10,10,12,0.95)`;
      c.beginPath(); c.moveTo(fx, fy + fh);
      for (let q = 0; q <= 24; q++) {
        const u = q / 24;
        c.lineTo(fx + fw * u, fy + fh * (0.72 + 0.1 * Math.sin(u * 9 + 1) + 0.05 * Math.sin(u * 23)));
      }
      c.lineTo(fx + fw, fy + fh); c.closePath(); c.fill();
      c.strokeStyle = `rgba(${INK},${0.35 * alpha})`; c.lineWidth = 1; c.stroke();
      c.restore();
    };
    const phase = (t * 0.18 + cycle * 0.13) % 1;
    sceneAt(x, y, w, mh, phase, 0.25 + 0.75 * e);
    roundRect(c, x, y, w, mh, 6); c.strokeStyle = `rgba(${INK},0.12)`; c.stroke();
    c.font = `500 9.5px 'Geist Mono Variable', ui-monospace, monospace`;
    c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillStyle = `rgba(${INK},0.55)`;
    c.fillText(`00:0${Math.floor(phase * 8)}`, x + 8, y + 12);
    c.fillStyle = `rgba(255,100,100,${0.5 + 0.5 * Math.sin(t * 5)})`;
    c.beginPath(); c.arc(x + w - 12, y + 12, 3, 0, Math.PI * 2); c.fill();
    const frames = 5, gap = 5, fw = (w - gap * (frames - 1)) / frames, fy = y + mh + 10, fh = h - mh - 10;
    const active = Math.floor(phase * frames);
    for (let f = 0; f < frames; f++) {
      const fx = x + f * (fw + gap);
      const shown = f / frames <= p;
      sceneAt(fx, fy, fw, fh, (f + 0.5) / frames, shown ? 0.85 : 0.12);
      roundRect(c, fx, fy, fw, fh, 6);
      c.strokeStyle = f === active && shown ? `rgba(${VOLT},0.9)` : `rgba(${INK},0.1)`;
      c.lineWidth = f === active && shown ? 1.4 : 1; c.stroke(); c.lineWidth = 1;
    }
  }

  resize();
  host.onResize(resize);
  if (reduced) {
    start = performance.now() - (CYCLE + LEARN + 2.6) * 1000;
    draw((performance.now() - start) / 1000, 0.016);
    return;
  }
  heroControl.pause = (paused) => {
    const was = running;
    running = !paused;
    if (running && !was) { last = performance.now(); host.schedule(frame); }
  };
  // Motion is decorative: it starts when the browser is idle, never in the
  // loading window where it would tax the main thread the content needs.
  draw(0, 0.016);
  // Frames are produced wherever the host lives — in the worker they never
  // touch the reader's main thread, so the motion starts right away.
  host.schedule(frame);
}

function grid(n: number, m: number, f: (i: number, j: number) => number) {
  return Array.from({ length: n }, (_, i) => Array.from({ length: m }, (_, j) => f(i, j)));
}
function mulberry(a: number) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function ease(p: number) { return p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; }
function bez(a: number, b: number, c: number, d: number, u: number) {
  const v = 1 - u; return v * v * v * a + 3 * v * v * u * b + 3 * v * u * u * c + u * u * u * d;
}
function roundRect(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
}
