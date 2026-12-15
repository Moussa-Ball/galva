// Main-thread host for the neural hero: reports DOM size and pointer into
// the shared core. Used directly when OffscreenCanvas is unavailable, and
// mirrored by the worker host otherwise.
import { startNeuralHero, heroControl, type HeroHost } from './neural-hero';

type Mode = 'text' | 'image' | 'audio' | 'video';

export function mountNeuralHero(canvas: HTMLCanvasElement, labels: Record<Mode, string>, words: string[]) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const host: HeroHost = {
    reduced,
    width: 0,
    height: 0,
    pointerX: -9999,
    pointerY: -9999,
    onResize(cb) {
      new ResizeObserver(() => {
        const r = canvas.getBoundingClientRect();
        host.width = r.width;
        host.height = r.height;
        cb();
      }).observe(canvas);
    },
    schedule(cb) {
      requestAnimationFrame(cb);
    },
  };
  const measure = () => {
    const r = canvas.getBoundingClientRect();
    host.width = r.width;
    host.height = r.height;
  };
  measure();
  canvas.addEventListener('pointermove', (e) => {
    const r = canvas.getBoundingClientRect();
    host.pointerX = e.clientX - r.left;
    host.pointerY = e.clientY - r.top;
  });
  canvas.addEventListener('pointerleave', () => {
    host.pointerX = -9999;
    host.pointerY = -9999;
  });
  new IntersectionObserver(([e]) => heroControl.pause(!e.isIntersecting)).observe(canvas);
  startNeuralHero(canvas, host, labels, words);
}
