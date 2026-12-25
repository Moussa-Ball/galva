/// <reference lib="webworker" />
// Worker side of the neural hero: every frame of the animation is produced
// here, off the main thread, so the motion never competes with the reader.
import { startNeuralHero, heroControl, type HeroHost } from './neural-hero';

const ctx2d = self as unknown as DedicatedWorkerGlobalScope;

const host: HeroHost = {
  reduced: false,
  width: 0,
  height: 0,
  pointerX: -9999,
  pointerY: -9999,
  onResize(cb) {
    // Resize arrives as messages; no observer exists in workers.
    resizeCb = cb;
  },
  schedule(cb) {
    // Workers have no requestAnimationFrame; the animation is throttled to
    // ~30fps anyway, so a timer is exact for this use.
    setTimeout(() => cb(performance.now()), 33);
  },
};

let resizeCb: (() => void) | null = null;

ctx2d.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    host.width = m.width;
    host.height = m.height;
    host.reduced = m.reduced;
    startNeuralHero(m.canvas as OffscreenCanvas, host, m.labels, m.words);
  } else if (m.type === 'resize') {
    host.width = m.width;
    host.height = m.height;
    resizeCb?.();
  } else if (m.type === 'pointer') {
    host.pointerX = m.x;
    host.pointerY = m.y;
  } else if (m.type === 'pause') {
    heroControl.pause(m.paused);
  }
};
