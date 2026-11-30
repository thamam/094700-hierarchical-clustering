export type Point = { x: number; y: number };

export type DatasetId =
  | "separated"
  | "uneven"
  | "elongated"
  | "rings"
  | "uniform"
  | "sketch";

export type InitId = "forgy" | "plusplus" | "manual";

export type Phase = "need-points" | "place" | "ready" | "assigned" | "converged";

export const DATASETS: { id: DatasetId; label: string; lesson: string; k: number }[] = [
  {
    id: "separated",
    label: "Blobs",
    k: 3,
    lesson: "Three round clouds of similar size — the case this algorithm is built for.",
  },
  {
    id: "uneven",
    label: "Uneven",
    k: 3,
    lesson: "Every point weighs the same in J, so a large cloud is easy to split in two.",
  },
  {
    id: "elongated",
    label: "Stretched",
    k: 3,
    lesson: "These clouds are long, not round. Cuts stay on perpendicular bisectors.",
  },
  {
    id: "rings",
    label: "Rings",
    k: 2,
    lesson: "Boundaries between centroids are straight. A ring is not a blob, so the cut cannot curl.",
  },
  {
    id: "uniform",
    label: "Noise",
    k: 4,
    lesson: "Nothing is clustered here. The algorithm still returns k groups.",
  },
  {
    id: "sketch",
    label: "Sketch",
    k: 3,
    lesson: "Click the plane to add points. Drag a centroid anytime to change the start.",
  },
];

export const INITS: { id: InitId; label: string; hint: string }[] = [
  {
    id: "forgy",
    label: "Forgy",
    hint: "k data points, chosen at random, become the first centroids.",
  },
  {
    id: "plusplus",
    label: "k-means++",
    hint: "Each new centroid is more likely where the current ones are far.",
  },
  {
    id: "manual",
    label: "By hand",
    hint: "You place the start. A poor guess can settle in a worse minimum of J.",
  },
];

const SUB = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];

export function mu(index: number): string {
  const n = String(index + 1);
  return "μ" + [...n].map((d) => SUB[Number(d)] ?? d).join("");
}

export function dist2(a: Point, b: Point): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u = Math.max(rng(), 1e-9);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

type Group = { x: number; y: number; sx: number; sy: number; rot: number; n: number };

function mixture(rng: () => number, groups: Group[]): Point[] {
  const pts: Point[] = [];
  for (const g of groups) {
    const c = Math.cos(g.rot);
    const s = Math.sin(g.rot);
    for (let i = 0; i < g.n; i++) {
      const z1 = gauss(rng) * g.sx;
      const z2 = gauss(rng) * g.sy;
      pts.push({
        x: clamp(g.x + c * z1 - s * z2, 2, 98),
        y: clamp(g.y + s * z1 + c * z2, 2, 98),
      });
    }
  }
  return pts;
}

function rings(rng: () => number): Point[] {
  const pts: Point[] = [];
  const specs = [
    { cx: 40, cy: 50, r: 11, noise: 1.45, n: 72 },
    { cx: 58, cy: 50, r: 28, noise: 1.6, n: 120 },
  ];
  for (const spec of specs) {
    for (let i = 0; i < spec.n; i++) {
      const angle = rng() * Math.PI * 2;
      const radius = spec.r + gauss(rng) * spec.noise;
      pts.push({
        x: clamp(spec.cx + Math.cos(angle) * radius, 2, 98),
        y: clamp(spec.cy + Math.sin(angle) * radius, 2, 98),
      });
    }
  }
  return pts;
}

export function makePoints(dataset: DatasetId, seed: number): Point[] {
  const rng = mulberry32(seed >>> 0);
  switch (dataset) {
    case "sketch":
      return [];
    case "separated":
      return mixture(rng, [
        { x: 28, y: 70, sx: 5.8, sy: 5.4, rot: 0.15, n: 52 },
        { x: 73, y: 64, sx: 6, sy: 5.6, rot: -0.2, n: 52 },
        { x: 48, y: 30, sx: 5.6, sy: 6, rot: 0.05, n: 52 },
      ]);
    case "uneven":
      return mixture(rng, [
        { x: 38, y: 50, sx: 13, sy: 11, rot: 0.25, n: 120 },
        { x: 80, y: 76, sx: 3.2, sy: 3.2, rot: 0, n: 20 },
        { x: 78, y: 22, sx: 3.2, sy: 3.2, rot: 0, n: 20 },
      ]);
    case "elongated":
      return mixture(rng, [
        { x: 34, y: 64, sx: 18, sy: 3, rot: 0.75, n: 56 },
        { x: 70, y: 60, sx: 17, sy: 3, rot: -0.5, n: 56 },
        { x: 50, y: 28, sx: 16, sy: 2.8, rot: 0.12, n: 48 },
      ]);
    case "rings":
      return rings(rng);
    case "uniform":
      return Array.from({ length: 160 }, () => ({
        x: 6 + rng() * 88,
        y: 6 + rng() * 88,
      }));
    default: {
      const _exhaustive: never = dataset;
      return _exhaustive;
    }
  }
}

export function initForgy(points: Point[], k: number, rng: () => number): Point[] {
  const idx = points.map((_, i) => i);
  const n = Math.min(k, idx.length);
  for (let i = 0; i < n; i++) {
    const j = i + Math.floor(rng() * (idx.length - i));
    const swap = idx[i];
    idx[i] = idx[j] ?? i;
    idx[j] = swap ?? j;
  }
  return idx.slice(0, n).map((i) => ({ ...points[i]! }));
}

export function initPlusPlus(points: Point[], k: number, rng: () => number): Point[] {
  if (points.length === 0 || k <= 0) return [];
  const chosen: Point[] = [];
  chosen.push({ ...points[Math.floor(rng() * points.length)]! });
  while (chosen.length < k && chosen.length < points.length) {
    const d2 = points.map((p) => {
      let best = Infinity;
      for (const c of chosen) best = Math.min(best, dist2(p, c));
      return best;
    });
    const sum = d2.reduce((a, b) => a + b, 0);
    let pick = 0;
    if (sum <= 1e-9) {
      pick = Math.floor(rng() * points.length);
    } else {
      let r = rng() * sum;
      for (let i = 0; i < d2.length; i++) {
        r -= d2[i] ?? 0;
        if (r <= 0) {
          pick = i;
          break;
        }
      }
    }
    const source = points[pick]!;
    const duplicate = chosen.some((c) => dist2(c, source) < 1e-6);
    chosen.push(
      duplicate
        ? { x: clamp(source.x + 2.2, 2, 98), y: clamp(source.y - 2.2, 2, 98) }
        : { ...source },
    );
  }
  return chosen;
}

export function assignClusters(points: Point[], centroids: Point[]): number[] {
  return points.map((p) => {
    let best = 0;
    let bestD = Infinity;
    for (let j = 0; j < centroids.length; j++) {
      const d = dist2(p, centroids[j]!);
      if (d < bestD) {
        bestD = d;
        best = j;
      }
    }
    return best;
  });
}

export function clusterMeans(
  points: Point[],
  assignment: number[],
  centroids: Point[],
): { means: Point[]; empty: boolean[] } {
  const acc = centroids.map(() => ({ x: 0, y: 0, n: 0 }));
  for (let i = 0; i < points.length; i++) {
    const a = assignment[i] ?? 0;
    const bucket = acc[a];
    const p = points[i];
    if (!bucket || !p) continue;
    bucket.x += p.x;
    bucket.y += p.y;
    bucket.n += 1;
  }
  const empty = acc.map((b) => b.n === 0);
  const means = acc.map((b, j) => {
    if (b.n === 0) return { ...centroids[j]! };
    return { x: b.x / b.n, y: b.y / b.n };
  });
  return { means, empty };
}

export function inertia(points: Point[], assignment: number[], centroids: Point[]): number {
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    const c = centroids[assignment[i] ?? 0];
    const p = points[i];
    if (!c || !p) continue;
    sum += dist2(p, c);
  }
  return sum;
}

export function sameAssignment(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export function switchCount(prev: number[] | null, next: number[]): number {
  if (!prev || prev.length !== next.length) return next.length;
  let n = 0;
  for (let i = 0; i < next.length; i++) if (prev[i] !== next[i]) n += 1;
  return n;
}

export function switchedMask(prev: number[] | null, next: number[]): boolean[] {
  return next.map((a, i) => (prev ? prev[i] !== a : true));
}

export function countsOf(assignment: number[] | null, k: number): number[] {
  const counts = Array.from({ length: k }, () => 0);
  if (!assignment) return counts;
  for (const a of assignment) {
    if (a >= 0 && a < k) counts[a] = (counts[a] ?? 0) + 1;
  }
  return counts;
}

export function formatJ(n: number): string {
  const abs = Math.abs(n);
  if (abs >= 100) return Math.round(n).toLocaleString("en-US");
  if (abs >= 10) return n.toFixed(1);
  return n.toFixed(2);
}

export function centroidSeed(seed: number, salt: number): number {
  return (Math.imul(seed >>> 0, 10007) + Math.imul(salt >>> 0, 97)) >>> 0;
}
