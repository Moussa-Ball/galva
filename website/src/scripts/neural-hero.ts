// Hero motion: a deep network, training in the open. Forward waves of
// activation sweep left to right in volt; the backward wave — backpropagation
// itself — returns in white, and the edges that carry signal thicken as the
// loss falls. Depth, parallax and bloom do the rest. Pure canvas, no
// dependencies; paused off-screen, frozen on one frame under
// prefers-reduced-motion.

const VOLT = '212,255,63';
const INK = '244,244,245';
const SWEEP = 5.6; // one full forward+backward breath, seconds

export interface HeroHost {
  reduced: boolean;
  width: number;
  height: number;
  pointerX: number;
  pointerY: number;
  onResize(cb: () => void): void;
  schedule(cb: (now: number) => void): void;
}

export const heroControl = { pause: (_paused: boolean) => {} };

interface Pulse {
  l: number; i: number; j: number; // edge endpoints (layer, from, to)
  t: number; // 0..1 along the edge
  dir: 1 | -1; // forward or backward
  v: number; // strength
}

export function startNeuralHero(
  canvas: HTMLCanvasElement | OffscreenCanvas,
  host: HeroHost,
  _labels: Record<string, string>,
  _words: string[],
) {
  const ctx = canvas.getContext('2d') as CanvasRenderingContext2D | null;
  if (!ctx) return;
  const reduced = host.reduced;

  const layers = [8, 12, 14, 12, 8, 5];
  const L = layers.length;
  let W = 0, H = 0;
  const rnd = mulberry(11);

  // Responsive weights — they strengthen where the signal actually flows.
  const weights = layers.slice(0, -1).map((n, l) =>
    Array.from({ length: n }, () => Array.from({ length: layers[l + 1] }, () => 0.25 + rnd() * 0.5)),
  );
  // Per-node temperament: some neurons answer the wave strongly, some barely.
  const temper = layers.map((n) => Array.from({ length: n }, () => 0.45 + rnd() * 0.55));
  // every neuron sits slightly off its layer plane — this small depth jitter
  // is what makes the slow rotation read as true three-dimensionality.
  const zjit = layers.map((n) => Array.from({ length: n }, () => (rnd() * 2 - 1) * 55));
  const act = layers.map((n) => new Array<number>(n).fill(0));
  const pulses: Pulse[] = [];

  // ---- glow sprite, pre-rendered once: bloom is a stamp, not a gradient -----
  // In the worker there is no document — OffscreenCanvas is the same thing.
  const makeCanvas = (w: number, h: number) =>
    typeof document !== 'undefined'
      ? (() => { const cv = document.createElement('canvas'); cv.width = w; cv.height = h; return cv; })()
      : new OffscreenCanvas(w, h);
  const sprite = makeCanvas(64, 64);
  {
    const sc = sprite.getContext('2d')! as CanvasRenderingContext2D;
    const g = sc.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.25, 'rgba(255,255,255,0.32)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    sc.fillStyle = g;
    sc.fillRect(0, 0, 64, 64);
  }
  const voltSprite = tintSprite(sprite, [212, 255, 63]);
  const whiteSprite = tintSprite(sprite, [244, 244, 245]);

  function tintSprite(src: HTMLCanvasElement | OffscreenCanvas, rgb: [number, number, number]) {
    const t = makeCanvas(64, 64);
    const tc = t.getContext('2d')! as CanvasRenderingContext2D;
    tc.drawImage(src, 0, 0);
    tc.globalCompositeOperation = 'multiply';
    tc.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
    tc.fillRect(0, 0, 64, 64);
    tc.globalCompositeOperation = 'destination-in';
    tc.drawImage(src, 0, 0);
    return t;
  }

  // ---- geometry --------------------------------------------------------------
  // The network fills the stage; depth comes from a slow breathing rotation
  // and pointer parallax, applied per layer — near layers move more.
  function nodePos(l: number, i: number, time: number) {
    const n = layers[l];
    const depth = l / (L - 1); // 0 input .. 1 output
    const cx = W / 2, cy = H / 2;
    // The network rotates slowly around its vertical axis — a breathing
    // swing of ±28° plus whatever the pointer asks. Neurons carry a small
    // fixed depth jitter, so the swing genuinely rearranges them in space;
    // whatever rotates farther from the eye dims and shrinks a little.
    const spread = Math.min(W * 0.88, 720);
    const lean = leanS;
    const cosr = Math.cos(lean), sinr = Math.sin(lean);
    const bx = (depth - 0.5) * spread;
    const z = zjit[l][i];
    const xr = bx * cosr + z * sinr;
    const zr = -bx * sinr + z * cosr;
    const vspan = Math.min(H * 0.86, n * 60);
    const yy = n === 1 ? 0 : (vspan * (i / (n - 1) - 0.5));
    const persp = 1 + zr / 1400;
    const x = cx + xr;
    const y = cy + yy * persp + Math.sin(time * 0.4 + i * 1.3 + l) * 2.2;
    const scale = Math.max(0.5, (1.05 - depth * 0.08) * persp);
    return [x, y, scale] as const;
  }

  let start = performance.now();
  let last = start;
  let running = true;
  let smx = -9999, smy = -9999;
  let leanS = 0;
  let step = 0;
  let loss0 = 2.6;
  const lossHist: number[] = [];

  function resize() {
    W = host.width; H = host.height;
    canvas.width = Math.round(W);
    canvas.height = Math.round(H);
    ctx!.setTransform(1, 0, 0, 1, 0, 0);
    if (!running || reduced) draw((performance.now() - start) / 1000, 0.016);
  }

  function frame(now: number) {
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
    if (W < 150 || H < 150) return;
    const phase = (time % SWEEP) / SWEEP; // 0..1 over one breath
    // forward wave occupies the first 45%, backward the next 45%, rest settles
    const fwd = phase < 0.45;
    const wpos = fwd
      ? (phase / 0.45) * (L + 0.6) - 0.3
      : (L - 1) + 0.3 - ((phase - 0.45) / 0.45) * (L + 0.6);
    const active = phase < 0.9;
    const dir: 1 | -1 = fwd ? 1 : -1;

    if (phase < 0.02 && (time % SWEEP) < dt * 2) {
      step += 1;
      const loss = loss0 * Math.exp(-step * 0.11) + 0.02;
      lossHist.push(loss);
      if (lossHist.length > 90) lossHist.shift();
      if (loss < 0.09) { step = 0; loss0 = 2.2 + Math.random() * 0.8; lossHist.length = 0; }
    }

    smx += (host.pointerX - smx) * Math.min(1, dt * 6);
    smy += (host.pointerY - smy) * Math.min(1, dt * 6);
    // The pointer term is zero when the pointer is absent — the sentinel is
    // -9999, and treating it as a coordinate would spin the network radians
    // away from itself.
    const ptrLean = host.pointerX < -1000 ? 0 : (host.pointerX - W / 2) / Math.max(1, W) * 0.35;
    const leanTarget = Math.sin(time * 0.22) * 0.5 + ptrLean;
    leanS += (leanTarget - leanS) * Math.min(1, dt * 3);

    c.clearRect(0, 0, W, H);

    // ambient depth haze behind the network core
    const hz = c.createRadialGradient(W * 0.5, H * 0.48, 0, W * 0.5, H * 0.48, Math.max(W, H) * 0.52);
    hz.addColorStop(0, `rgba(${VOLT},0.035)`);
    hz.addColorStop(1, `rgba(${VOLT},0)`);
    c.fillStyle = hz;
    c.fillRect(0, 0, W, H);

    // ---- activation: the wavefront excites nodes as it passes ----------------
    for (let l = 0; l < L; l++) {
      for (let i = 0; i < layers[l]; i++) {
        const near0 = Math.max(0, 1 - Math.abs(l - wpos) * 1.5);
        const wave = active ? near0 * temper[l][i] : 0;
        const [, ,] = nodePos(l, i, time);
        const [x, y] = nodePos(l, i, time);
        const near = Math.max(0, 1 - Math.hypot(x - smx, y - smy) / 130);
        const target = Math.min(1, wave + near * 0.7);
        act[l][i] = Math.max(target, act[l][i] - dt * 1.9);
        // strong forward nodes sometimes fire pulses onward; backward likewise
        if (active && act[l][i] > 0.5 && Math.random() < dt * 15 && Math.abs(l - wpos) < 0.6) {
          const nl = fwd ? l + 1 : l - 1;
          if (nl >= 0 && nl < L) {
            if (fwd) {
              const j = Math.floor(Math.random() * layers[nl]);
              pulses.push({ l, i, j, t: 0, dir, v: act[l][i] });
              weights[l][i][j] = Math.min(1, weights[l][i][j] + 0.012 * act[l][i]);
            } else {
              const j = Math.floor(Math.random() * layers[nl]);
              pulses.push({ l: nl, i: j, j: i, t: 0, dir, v: act[l][i] });
              weights[nl][j][i] = Math.min(1, weights[nl][j][i] + 0.012 * act[l][i]);
            }
          }
        }
      }
    }
    if (pulses.length > 110) pulses.splice(0, pulses.length - 110);

    // ---- edges: dense, weight-shaped, flashing where signal travels ----------
    c.lineCap = 'round';
    for (let l = 0; l < L - 1; l++) {
      for (let i = 0; i < layers[l]; i++) {
        const [x1, y1] = nodePos(l, i, time);
        for (let j = 0; j < layers[l + 1]; j++) {
          const w = weights[l][i][j];
          const [x2, y2] = nodePos(l + 1, j, time);
          const flow = act[l][i] * act[l + 1][j];
          const a = 0.045 + w * 0.13 + flow * 0.4;
          c.strokeStyle = `rgba(${VOLT},${Math.min(0.75, a)})`;
          c.lineWidth = 0.5 + w * 1.1 + flow * 1.4;
          c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
        }
      }
    }

    // ---- pulses: the signal itself, volt forward, white backward -------------
    for (let p = pulses.length - 1; p >= 0; p--) {
      const s = pulses[p];
      s.t += dt * 2.6;
      if (s.t >= 1) { pulses.splice(p, 1); continue; }
      const [x1, y1] = nodePos(s.l, s.i, time);
      const [x2, y2] = nodePos(s.l + 1, s.j, time);
      const u = s.dir === 1 ? s.t : 1 - s.t;
      const x = x1 + (x2 - x1) * u, y = y1 + (y2 - y1) * u;
      const sp = s.dir === 1 ? voltSprite : whiteSprite;
      const sz = 14 + s.v * 12;
      c.globalAlpha = 0.55 * s.v;
      c.drawImage(sp, x - sz / 2, y - sz / 2, sz, sz);
      c.globalAlpha = 1;
      c.fillStyle = s.dir === 1 ? `rgba(${VOLT},${s.v})` : `rgba(255,255,255,${s.v})`;
      c.beginPath(); c.arc(x, y, 1.5, 0, Math.PI * 2); c.fill();
    }

    // ---- nodes ----------------------------------------------------------------
    for (let l = 0; l < L; l++) {
      for (let i = 0; i < layers[l]; i++) {
        const [x, y, scale] = nodePos(l, i, time);
        const a = act[l][i];
        const r = (l === 0 || l === L - 1 ? 6.4 : 5.2) * scale;
        if (a > 0.04) {
          const sz = (r * 8 + a * 34) * scale;
          c.globalAlpha = Math.min(1, a) * 0.75;
          c.drawImage(voltSprite, x - sz / 2, y - sz / 2, sz, sz);
          c.globalAlpha = 1;
        }
        c.fillStyle = '#070708';
        c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2); c.fill();
        c.lineWidth = 1.1;
        c.strokeStyle = a > 0.08 ? `rgba(${VOLT},${0.35 + 0.65 * a})` : `rgba(${INK},0.22)`;
        c.stroke();
        if (a > 0.08) {
          c.fillStyle = `rgba(${VOLT},${Math.min(1, a)})`;
          c.beginPath(); c.arc(x, y, r * 0.5, 0, Math.PI * 2); c.fill();
        }
      }
    }

    // ---- HUD: training state, honestly small -----------------------------------
    c.font = `500 10.5px 'Geist Mono Variable', ui-monospace, monospace`;
    c.textAlign = 'left'; c.textBaseline = 'alphabetic';
    // a soft plate keeps the readout legible where the lattice passes behind
    c.fillStyle = 'rgba(5,5,6,0.55)';
    roundRect(c, W * 0.055 - 10, H * 0.07 - 15, W >= 420 ? 152 : 74, 24, 7);
    c.fill();
    c.fillStyle = `rgba(${INK},0.42)`;
    c.fillText(fwd ? 'forward' : phase < 0.9 ? 'backward' : 'forward', W * 0.055, H * 0.07);
    c.fillStyle = `rgba(${VOLT},0.9)`;
    if (W >= 420) c.fillText(`step ${String(step).padStart(4, '0')}`, W * 0.055 + 66, H * 0.07);

    // loss: the long descent, drawn small in the corner
    if (W >= 460 && lossHist.length > 1) {
      const lw = 104, lh = 20, lx = W - lw - W * 0.05, ly = H * 0.085;
      c.fillStyle = 'rgba(5,5,6,0.55)';
      roundRect(c, lx - 36, ly - 14, lw + 48, lh + 22, 7);
      c.fill();
      c.fillStyle = `rgba(${INK},0.4)`;
      c.fillText('loss', lx - 30, ly + 4);
      c.strokeStyle = `rgba(${VOLT},0.8)`;
      c.lineWidth = 1.4;
      c.beginPath();
      const top = loss0;
      lossHist.forEach((lv, q) => {
        const xx = lx + (lw * q) / 89;
        const yy = ly - (lh * Math.min(1, lv / top)) + lh * 0.1;
        q ? c.lineTo(xx, yy) : c.moveTo(xx, yy);
      });
      c.stroke();
    }
  }

  resize();
  host.onResize(resize);
  if (reduced) {
    start = performance.now() - SWEEP * 0.3 * 1000;
    draw((performance.now() - start) / 1000, 0.016);
    return;
  }
  heroControl.pause = (paused) => {
    const was = running;
    running = !paused;
    if (running && !was) { last = performance.now(); host.schedule(frame); }
  };
  draw(0, 0.016);
  host.schedule(frame);
}

function mulberry(a: number) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function roundRect(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
}
