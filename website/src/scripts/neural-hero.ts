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
  labels: Record<string, string>,
  words: string[],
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
    const tapeRoom = H >= 380 && W >= 400 ? 108 : 0;
    const cx = W / 2, cy = (H - tapeRoom) / 2 + 6;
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
    const vspan = Math.min((H - tapeRoom) * 0.9, n * 60);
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

  // ---- token-by-token generation ---------------------------------------------
  // The network breathes forward/backward in training rhythm; meanwhile the
  // output tape below writes itself one token at a time — words, image
  // patches, audio bars, video frames — each landing with a visible flash
  // from the output layer. That is what generation is.
  const MODES = ['text', 'image', 'audio', 'video'] as const;
  type Mode = (typeof MODES)[number];
  const TICK = 0.55;
  const PER_MODE = 12;
  let tickAcc = 0;
  let tickCount = 0;
  let emitFlash = 0;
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

    tickAcc += dt;
    while (tickAcc >= TICK) { tickAcc -= TICK; tickCount++; emitFlash = 1; }
    emitFlash = Math.max(0, emitFlash - dt * 2.6);
    const mode = MODES[Math.floor(tickCount / PER_MODE) % MODES.length];
    const written = (tickCount % PER_MODE) + 1; // tokens visible in this modality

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

    // ---- the output tape: token by token, in whatever modality ---------------
    if (H >= 380 && W >= 400) {
      const tw = Math.min(W * 0.8, 640);
      const th = 92;
      const tx = W / 2 - tw / 2;
      const ty = H - th - 12;

      // the emission flash: a bright thread from the output layer down to the
      // newest token — cause and effect, visible.
      if (emitFlash > 0.02) {
        const [oxx, oyy] = nodePos(L - 1, Math.floor(layers[L - 1] / 2), time);
        const exx = tx + tw * 0.5 + (written / PER_MODE - 0.5) * tw * 0.6;
        const bx = (oxx + exx) / 2;
        c.strokeStyle = `rgba(${VOLT},${0.55 * emitFlash})`;
        c.lineWidth = 1.4;
        c.beginPath();
        c.moveTo(oxx, oyy);
        c.bezierCurveTo(bx, oyy + 30, bx, ty - 20, exx, ty - 4);
        c.stroke();
        c.fillStyle = `rgba(${VOLT},${emitFlash})`;
        c.beginPath(); c.arc(exx, ty - 4, 2.2, 0, Math.PI * 2); c.fill();
      }

      c.fillStyle = 'rgba(7,7,9,0.78)';
      roundRect(c, tx, ty, tw, th, 12);
      c.fill();
      c.strokeStyle = `rgba(${INK},0.1)`;
      c.lineWidth = 1;
      c.stroke();

      c.font = `500 9.5px 'Geist Mono Variable', ui-monospace, monospace`;
      c.textAlign = 'left'; c.textBaseline = 'middle';
      c.fillStyle = `rgba(${VOLT},0.95)`;
      c.beginPath(); c.arc(tx + 12, ty + 13, 2.5, 0, Math.PI * 2); c.fill();
      c.fillStyle = `rgba(${INK},0.6)`;
      c.fillText(`${labels.output ?? 'output'} · ${labels[mode] ?? mode}`, tx + 20, ty + 13.5);
      c.textAlign = 'right';
      c.fillStyle = `rgba(${INK},0.35)`;
      c.fillText(`${written}/${PER_MODE}`, tx + tw - 10, ty + 13.5);
      c.textAlign = 'left';

      const ix = tx + 14, iy = ty + 28, iw = tw - 28, ih = th - 40;

      if (mode === 'text') {
        c.font = `500 11.5px 'Geist Mono Variable', ui-monospace, monospace`;
        let cx2 = ix, cy2 = iy + 13;
        for (let q = 0; q < Math.min(written, words.length); q++) {
          const word = words[q];
          const ww = c.measureText(word).width + 12;
          if (cx2 + ww > ix + iw) { cx2 = ix; cy2 += 23; }
          if (cy2 > iy + ih + 8) break;
          const latest = q === written - 1;
          const a = latest ? 0.35 + 0.65 * (1 - emitFlash) : 1;
          roundRect(c, cx2, cy2 - 10, ww, 20, 5);
          c.fillStyle = latest ? `rgba(${VOLT},${0.14 * a})` : 'rgba(244,244,245,0.05)';
          c.fill();
          c.strokeStyle = latest ? `rgba(${VOLT},${0.55 * a})` : 'rgba(244,244,245,0.08)';
          c.stroke();
          c.fillStyle = latest ? `rgba(${VOLT},${a})` : 'rgba(244,244,245,0.78)';
          c.fillText(word, cx2 + 6, cy2 + 0.5);
          cx2 += ww + 4;
        }
      }

      if (mode === 'image') {
        // patch tokens in scan order, the way a vision transformer reads.
        // The frame is centered at a cinematic ratio — a strip the full width
        // of the tape would be too thin for anything round to survive in it.
        const fw2 = Math.min(iw, ih * 4.5);
        const fx0 = ix + (iw - fw2) / 2;
        const cols = 8, rows = 4;
        const total = cols * rows;
        const perTick = Math.ceil(total / PER_MODE);
        const shown = Math.min(total, written * perTick);
        const pw = fw2 / cols, phh = ih / rows;
        const aspect = fw2 / Math.max(1, ih);
        for (let q = 0; q < total; q++) {
          const col = q % cols, row = Math.floor(q / cols);
          const on = q < shown;
          const latest = q >= shown - perTick && q < shown;
          const alpha = on ? (latest ? 0.45 + 0.55 * (1 - emitFlash) : 1) : 1;
          // sub-sample the patch: the sun's disc is smaller than a patch, so
          // point sampling would miss it — coverage makes the edges volt-soft
          let volt = 0, dark = 0, skyV = 0;
          for (let sy = 0; sy < 3; sy++) {
            for (let sx = 0; sx < 3; sx++) {
              const uu = (col + (sx + 0.5) / 3) / cols, vv = (row + (sy + 0.5) / 3) / rows;
              const sc = sceneAt(uu, vv, 0.66, 0.3, aspect);
              if (sc.c === '212,255,63') volt += sc.v >= 1 ? 1 : 0.4;
              else if (sc.v > 0.8) dark += 1;
              else skyV += sc.v;
            }
          }
          let fill: string;
          if (!on) fill = 'rgba(244,244,245,0.04)';
          else if (volt >= 2) fill = `rgba(212,255,63,${Math.min(1, 0.3 + volt / 9) * alpha})`;
          else if (dark >= 5) fill = `rgba(10,10,12,${0.92 * alpha})`;
          else fill = `rgba(244,244,245,${(skyV / Math.max(1, 9 - volt - dark)) * alpha})`;
          c.fillStyle = fill;
          c.fillRect(fx0 + col * pw + 0.5, iy + row * phh + 0.5, pw - 1, phh - 1);
        }
        // volt frame while the last patch of this token lands
        if (shown < total && emitFlash > 0.3) {
          c.strokeStyle = `rgba(${VOLT},${0.35 * emitFlash})`;
          c.strokeRect(fx0, iy, fw2, ih);
        }
      }

      if (mode === 'audio') {
        const bars = PER_MODE;
        const bw = iw / bars;
        const mid = iy + ih / 2;
        for (let q = 0; q < bars; q++) {
          const u = q / bars;
          const env = Math.sin(Math.PI * u) * (0.35 + 0.65 * Math.abs(Math.sin(u * 9 + 1)));
          const on = q < written;
          const latest = q === written - 1;
          const amp = (ih * 0.46) * env * (on ? 1 : 0.12);
          roundRect(c, ix + q * bw + 2, mid - amp, bw - 4, amp * 2 + 1, 2);
          c.fillStyle = on
            ? latest ? `rgba(255,255,255,${0.5 + 0.5 * (1 - emitFlash)})` : `rgba(${VOLT},0.85)`
            : 'rgba(244,244,245,0.1)';
          c.fill();
        }
      }

      if (mode === 'video') {
        const frames = PER_MODE;
        const gap = 4;
        const fw = (iw - gap * (frames - 1)) / frames;
        const fh = ih;
        const gc = 5, gr = 4; // mini-grid sampling inside each frame
        for (let q = 0; q < frames; q++) {
          const fx = ix + q * (fw + gap);
          const on = q < written;
          const latest = q === written - 1;
          const fa = on ? (latest ? 0.45 + 0.55 * (1 - emitFlash) : 1) : 1;
          const ph = q / (frames - 1);
          // the sun arcs over the ridge as frames advance — motion, tokenized
          const sunU = 0.18 + 0.64 * ph;
          const sunV = 0.52 - 0.34 * Math.sin(Math.PI * ph);
          c.save();
          roundRect(c, fx, iy, fw, fh, 3);
          c.clip();
          if (on) {
            for (let gy = 0; gy < gr; gy++) {
              for (let gx = 0; gx < gc; gx++) {
                const sc = sceneAt((gx + 0.5) / gc, (gy + 0.5) / gr, sunU, sunV, fw / Math.max(1, fh));
                c.fillStyle = `rgba(${sc.c},${sc.v * fa})`;
                c.fillRect(fx + (gx * fw) / gc, iy + (gy * fh) / gr, fw / gc + 0.5, fh / gr + 0.5);
              }
            }
          } else {
            c.fillStyle = 'rgba(244,244,245,0.03)';
            c.fillRect(fx, iy, fw, fh);
          }
          c.restore();
          roundRect(c, fx, iy, fw, fh, 3);
          c.strokeStyle = latest && on ? `rgba(${VOLT},${0.5 + 0.5 * (1 - emitFlash)})` : 'rgba(244,244,245,0.09)';
          c.lineWidth = latest && on ? 1.2 : 1;
          c.stroke();
        }
      }
    }

    // ---- HUD: training state, honestly small -----------------------------------
    // forward/backward is one control with two states — so it is drawn as what
    // it is: a segmented pair of tabs, each exactly half the width, the live
    // one carrying the indicator bar underneath. The step counter sits right.
    c.font = `500 10.5px 'Geist Mono Variable', ui-monospace, monospace`;
    c.textBaseline = 'alphabetic';
    const back = !fwd && phase < 0.9;
    const segW = 78, tabH = 26;
    const ctlW = segW * 2;
    const ctlX = W * 0.055 - 10, ctlY = H * 0.07 - 17;
    c.fillStyle = 'rgba(5,5,6,0.82)';
    roundRect(c, ctlX, ctlY, ctlW + (W >= 420 ? 86 : 0), tabH, 7);
    c.fill();
    c.strokeStyle = `rgba(${INK},0.12)`;
    c.lineWidth = 1;
    c.stroke();
    // the two halves
    c.textAlign = 'center';
    const tabs: [string, boolean][] = [['forward', !back], ['backward', back]];
    tabs.forEach(([label, live], ti) => {
      const cxT = ctlX + segW * ti + segW / 2;
      c.fillStyle = live ? 'rgba(244,244,245,0.92)' : `rgba(${INK},0.34)`;
      c.fillText(label, cxT, ctlY + 17);
      if (live) {
        c.fillStyle = `rgba(${VOLT},1)`;
        roundRect(c, ctlX + segW * ti + 6, ctlY + tabH - 4.5, segW - 12, 2.5, 1.2);
        c.fill();
      }
    });
    // the divider between the halves
    c.fillStyle = `rgba(${INK},0.1)`;
    c.fillRect(ctlX + segW - 0.5, ctlY + 6, 1, tabH - 12);
    c.textAlign = 'left';
    if (W >= 420) {
      c.fillStyle = `rgba(${VOLT},0.9)`;
      c.fillText(`step ${String(step).padStart(4, '0')}`, ctlX + ctlW + 14, ctlY + 17);
    }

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

// The little world the image and video tokens paint: a low sun over a dark
// ridge. Contrast is everything — the ridge must read darker than the sky,
// and the sun is the one volt thing in the frame.
function sceneAt(u: number, v: number, sunU = 0.66, sunV = 0.3, aspect = 3) {
  const ridge = 0.58 + 0.12 * Math.sin(u * 5.2 + 0.8) + 0.05 * Math.sin(u * 13 + 2);
  if (v > ridge) return { c: '10,10,12', v: 0.92 }; // the ridge silhouette — near black
  // the sun is a disc in the *visual* frame — patches are wider than tall,
  // so distance is measured with the frame's aspect ratio, or the sun squashes
  const sunD = Math.hypot((u - sunU) * aspect * 0.68, v - sunV);
  if (sunD < 0.2) return { c: '212,255,63', v: 1 }; // the sun itself
  if (sunD < 0.42) return { c: '212,255,63', v: 0.5 * (1 - sunD / 0.42) + 0.12 + v * 0.25 };
  // sky: brighter toward the horizon
  const horizon = Math.max(0, 1 - Math.abs(v - ridge) / ridge);
  return { c: '244,244,245', v: 0.1 + horizon * 0.34 };
}
