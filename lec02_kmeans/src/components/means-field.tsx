import { useEffect, useRef } from "react";
import type { Point } from "@/lib/kmeans";
import { mu } from "@/lib/kmeans";

type Motion = "snap" | "glide";

type FieldProps = {
  points: Point[];
  centroids: Point[];
  assignment: number[] | null;
  switched: boolean[] | null;
  targets: Point[] | null;
  showRegions: boolean;
  showLinks: boolean;
  motion: Motion;
  glideMs: number;
  placeMode: boolean;
  sketchMode: boolean;
  onAddPoint: (p: Point) => void;
  onPlaceCentroid: (p: Point) => void;
  onMoveCentroid: (index: number, p: Point) => void;
  onHoverIndex: (index: number | null) => void;
  onPinIndex: (index: number | null) => void;
};

type Theme = {
  clusters: string[];
  field: string;
  grid: string;
  neutral: string;
  label: string;
  ring: string;
  hole: string;
};

const FALLBACK = ["#7eafd4", "#d3926e", "#6fbfa3", "#d4c48a", "#d4899c", "#8aa0b8", "#a3c48a", "#c4a08a"];

function readTheme(): Theme {
  const cs = getComputedStyle(document.documentElement);
  const clusters = FALLBACK.map((fb, i) => cs.getPropertyValue(`--color-c${i}`).trim() || fb);
  return {
    clusters,
    field: cs.getPropertyValue("--color-field").trim() || "#12141a",
    grid: cs.getPropertyValue("--color-line").trim() || "#2c3038",
    neutral: cs.getPropertyValue("--color-muted").trim() || "#a39e93",
    label: cs.getPropertyValue("--color-fg").trim() || "#eceae4",
    ring: cs.getPropertyValue("--color-fg").trim() || "#eceae4",
    hole: cs.getPropertyValue("--color-field").trim() || "#12141a",
  };
}

function parseHex(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  if (h.length < 6) return [180, 180, 180];
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

type Plot = { l: number; t: number; w: number; h: number };

function makePlot(width: number, height: number): Plot {
  const pad = 18;
  return { l: pad, t: pad, w: Math.max(1, width - pad * 2), h: Math.max(1, height - pad * 2) };
}

function toScreen(p: Point, plot: Plot): { x: number; y: number } {
  return {
    x: plot.l + (p.x / 100) * plot.w,
    y: plot.t + ((100 - p.y) / 100) * plot.h,
  };
}

function toWorld(x: number, y: number, plot: Plot): Point {
  const wx = ((x - plot.l) / plot.w) * 100;
  const wy = 100 - ((y - plot.t) / plot.h) * 100;
  return {
    x: Math.max(1.5, Math.min(98.5, wx)),
    y: Math.max(1.5, Math.min(98.5, wy)),
  };
}

function near(a: { x: number; y: number }, b: { x: number; y: number }, r: number): boolean {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy <= r * r;
}

export function MeansField(props: FieldProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let theme = readTheme();
    let width = 0;
    let height = 0;
    let display: Point[] = propsRef.current.centroids.map((c) => ({ ...c }));
    let lastKey = "";
    let holdKey = "";
    let anim: { from: Point[]; to: Point[]; start: number; dur: number } | null = null;
    const region = document.createElement("canvas");
    let regionKey = "";
    let hover = -1;
    let drag: { index: number; moved: boolean } | null = null;
    let raf = 0;

    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      regionKey = "";
    };

    const ro = new ResizeObserver(resize);
    ro.observe(wrap);
    resize();

    const paintRegions = (plot: Plot, centroids: Point[]) => {
      const key = centroids.map((c) => `${c.x.toFixed(2)},${c.y.toFixed(2)}`).join("|");
      const gw = 110;
      const gh = 110;
      if (region.width !== gw) {
        region.width = gw;
        region.height = gh;
        regionKey = "";
      }
      if (key !== regionKey) {
        const octx = region.getContext("2d");
        if (!octx) return;
        const img = octx.createImageData(gw, gh);
        const data = img.data;
        const parsed = theme.clusters.map(parseHex);
        for (let j = 0; j < gh; j++) {
          const wy = 100 - ((j + 0.5) / gh) * 100;
          for (let i = 0; i < gw; i++) {
            const wx = ((i + 0.5) / gw) * 100;
            let best = 0;
            let bestD = Infinity;
            for (let c = 0; c < centroids.length; c++) {
              const dx = wx - centroids[c]!.x;
              const dy = wy - centroids[c]!.y;
              const d = dx * dx + dy * dy;
              if (d < bestD) {
                bestD = d;
                best = c;
              }
            }
            const rgb = parsed[best % parsed.length] ?? [160, 160, 160];
            const idx = (j * gw + i) * 4;
            data[idx] = rgb[0];
            data[idx + 1] = rgb[1];
            data[idx + 2] = rgb[2];
            data[idx + 3] = 108;
          }
        }
        octx.putImageData(img, 0, 0);
        regionKey = key;
      }
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.l, plot.t, plot.w, plot.h);
      ctx.clip();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(region, plot.l, plot.t, plot.w, plot.h);
      ctx.restore();
    };

    const draw = (now: number) => {
      const p = propsRef.current;
      const plot = makePlot(width, height);
      const key = p.centroids.map((c) => `${c.x.toFixed(3)},${c.y.toFixed(3)}`).join(";");
      const dragging = Boolean(drag?.moved);

      if (holdKey && key === holdKey) holdKey = "";

      if (!dragging && !holdKey && key !== lastKey) {
        const canGlide =
          p.motion === "glide" &&
          !reduced &&
          p.glideMs > 0 &&
          display.length === p.centroids.length &&
          lastKey !== "";
        if (canGlide) {
          anim = {
            from: display.map((c) => ({ ...c })),
            to: p.centroids.map((c) => ({ ...c })),
            start: now,
            dur: p.glideMs,
          };
        } else {
          anim = null;
          display = p.centroids.map((c) => ({ ...c }));
        }
        lastKey = key;
      }

      if (!dragging && anim) {
        const u = Math.min(1, (now - anim.start) / anim.dur);
        const e = 1 - (1 - u) ** 3;
        display = anim.to.map((t, i) => {
          const f = anim!.from[i] ?? t;
          return { x: f.x + (t.x - f.x) * e, y: f.y + (t.y - f.y) * e };
        });
        if (u >= 1) anim = null;
      }

      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = theme.field;
      ctx.fillRect(0, 0, width, height);

      if (p.showRegions && display.length > 0) paintRegions(plot, display);

      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.l, plot.t, plot.w, plot.h);
      ctx.clip();

      ctx.strokeStyle = theme.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const g of [20, 40, 60, 80]) {
        const x = plot.l + (g / 100) * plot.w;
        const y = plot.t + ((100 - g) / 100) * plot.h;
        ctx.moveTo(x, plot.t);
        ctx.lineTo(x, plot.t + plot.h);
        ctx.moveTo(plot.l, y);
        ctx.lineTo(plot.l + plot.w, y);
      }
      ctx.stroke();

      if (p.showLinks && p.assignment && display.length) {
        ctx.lineWidth = 1;
        for (let i = 0; i < p.points.length; i++) {
          const a = p.assignment[i] ?? 0;
          const c = display[a];
          const pt = p.points[i];
          if (!c || !pt) continue;
          const ps = toScreen(pt, plot);
          const cs = toScreen(c, plot);
          ctx.strokeStyle = theme.clusters[a % theme.clusters.length] ?? theme.neutral;
          ctx.globalAlpha = 0.28;
          ctx.beginPath();
          ctx.moveTo(ps.x, ps.y);
          ctx.lineTo(cs.x, cs.y);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }

      for (let i = 0; i < p.points.length; i++) {
        const pt = p.points[i];
        if (!pt) continue;
        const s = toScreen(pt, plot);
        const a = p.assignment ? p.assignment[i] : null;
        const color = a == null ? theme.neutral : (theme.clusters[a % theme.clusters.length] ?? theme.neutral);
        const grown = p.switched?.[i] ? 1.6 : 0;
        const r = (hover === i ? 5.2 : 3.5) + grown;
        ctx.beginPath();
        ctx.arc(s.x, s.y, r, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = a == null ? 0.8 : 0.95;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.lineWidth = 1;
        ctx.strokeStyle = theme.hole;
        ctx.stroke();
      }

      if (p.targets) {
        for (let j = 0; j < p.targets.length; j++) {
          const target = p.targets[j];
          const from = display[j];
          if (!target || !from) continue;
          const dx = target.x - from.x;
          const dy = target.y - from.y;
          if (dx * dx + dy * dy < 0.35) continue;
          const a = toScreen(from, plot);
          const b = toScreen(target, plot);
          const color = theme.clusters[j % theme.clusters.length] ?? theme.label;
          ctx.save();
          ctx.setLineDash([3, 4]);
          ctx.strokeStyle = color;
          ctx.globalAlpha = 0.85;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(b.x, b.y, 7, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
      }

      ctx.font = "500 12px 'IBM Plex Mono', ui-monospace, monospace";
      ctx.textBaseline = "middle";
      for (let j = 0; j < display.length; j++) {
        const c = display[j];
        if (!c) continue;
        const s = toScreen(c, plot);
        const color = theme.clusters[j % theme.clusters.length] ?? theme.label;
        const pulling = drag?.index === j;
        ctx.beginPath();
        ctx.arc(s.x, s.y, pulling ? 13 : 11, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = theme.ring;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(s.x, s.y, 3.4, 0, Math.PI * 2);
        ctx.fillStyle = theme.hole;
        ctx.fill();
        ctx.fillStyle = theme.label;
        ctx.fillText(mu(j), s.x + 14, s.y - 12);
      }

      ctx.restore();

      ctx.strokeStyle = theme.grid;
      ctx.lineWidth = 1;
      ctx.strokeRect(plot.l + 0.5, plot.t + 0.5, plot.w - 1, plot.h - 1);
    };

    const loop = (now: number) => {
      draw(now);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);

    const localPoint = (ev: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
    };

    const hitCentroid = (pt: { x: number; y: number }) => {
      const plot = makePlot(width, height);
      for (let j = display.length - 1; j >= 0; j--) {
        const c = display[j];
        if (!c) continue;
        if (near(pt, toScreen(c, plot), 20)) return j;
      }
      return -1;
    };

    const hitPoint = (pt: { x: number; y: number }) => {
      const plot = makePlot(width, height);
      const pts = propsRef.current.points;
      let best = -1;
      let bestD = 14 * 14;
      for (let i = 0; i < pts.length; i++) {
        const s = toScreen(pts[i]!, plot);
        const dx = s.x - pt.x;
        const dy = s.y - pt.y;
        const d = dx * dx + dy * dy;
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
      return best;
    };

    const onMove = (ev: PointerEvent) => {
      const pt = localPoint(ev);
      if (drag) {
        const plot = makePlot(width, height);
        const world = toWorld(pt.x, pt.y, plot);
        const current = display[drag.index];
        if (!drag.moved) {
          if (!current || Math.hypot(current.x - world.x, current.y - world.y) < 0.7) return;
          drag.moved = true;
          anim = null;
        }
        display[drag.index] = world;
        if (hover !== -1) {
          hover = -1;
          propsRef.current.onHoverIndex(null);
        }
        return;
      }
      const next = hitPoint(pt);
      if (next !== hover) {
        hover = next;
        propsRef.current.onHoverIndex(next >= 0 ? next : null);
      }
      const overCentroid = hitCentroid(pt) >= 0;
      canvas.style.cursor = overCentroid ? "grab" : propsRef.current.placeMode || propsRef.current.sketchMode ? "crosshair" : "default";
    };

    const onDown = (ev: PointerEvent) => {
      canvas.setPointerCapture(ev.pointerId);
      const pt = localPoint(ev);
      const cidx = hitCentroid(pt);
      if (cidx >= 0) {
        drag = { index: cidx, moved: false };
        canvas.style.cursor = "grabbing";
      }
    };

    const onUp = (ev: PointerEvent) => {
      const pt = localPoint(ev);
      const plot = makePlot(width, height);
      if (drag) {
        const world = display[drag.index] ?? toWorld(pt.x, pt.y, plot);
        const moved = drag.moved;
        const index = drag.index;
        drag = null;
        canvas.style.cursor = "grab";
        if (moved) {
          holdKey = display.map((c) => `${c.x.toFixed(3)},${c.y.toFixed(3)}`).join(";");
          lastKey = holdKey;
          propsRef.current.onMoveCentroid(index, world);
        }
        return;
      }
      const cidx = hitCentroid(pt);
      if (cidx >= 0) return;
      const pidx = hitPoint(pt);
      if (pidx >= 0) {
        propsRef.current.onPinIndex(pidx);
        return;
      }
      const world = toWorld(pt.x, pt.y, plot);
      const live = propsRef.current;
      if (live.placeMode) {
        live.onPlaceCentroid(world);
        return;
      }
      if (live.sketchMode) live.onAddPoint(world);
      else live.onPinIndex(null);
    };

    const onLeave = () => {
      if (hover !== -1) {
        hover = -1;
        propsRef.current.onHoverIndex(null);
      }
    };

    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointerleave", onLeave);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointerleave", onLeave);
    };
  }, []);

  return (
    <div ref={wrapRef} className="absolute inset-0">
      <canvas ref={canvasRef} className="touch-none" aria-label="Plane of points and centroids" />
    </div>
  );
}
