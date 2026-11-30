import { useEffect, useMemo, useReducer, useState } from "react";
import { Pause, Play, RotateCcw, Shuffle } from "lucide-react";
import { MeansField } from "@/components/means-field";
import {
  DATASETS,
  INITS,
  assignClusters,
  centroidSeed,
  clusterMeans,
  countsOf,
  dist2,
  formatJ,
  inertia,
  initForgy,
  initPlusPlus,
  makePoints,
  mu,
  mulberry32,
  sameAssignment,
  switchCount,
  switchedMask,
  type DatasetId,
  type InitId,
  type Phase,
  type Point,
} from "@/lib/kmeans";

type Motion = "snap" | "glide";

type LabState = {
  dataset: DatasetId;
  init: InitId;
  seed: number;
  initSalt: number;
  k: number;
  points: Point[];
  centroids: Point[];
  initialCentroids: Point[];
  assignment: number[] | null;
  switched: boolean[] | null;
  iteration: number;
  inertia: number | null;
  prevInertia: number | null;
  history: number[];
  phase: Phase;
  empty: boolean[];
  switches: number | null;
  showRegions: boolean;
  showLinks: boolean;
  motion: Motion;
};

type Action =
  | { type: "dataset"; id: DatasetId }
  | { type: "init"; id: InitId }
  | { type: "k"; k: number }
  | { type: "step" }
  | { type: "replay" }
  | { type: "new-start" }
  | { type: "new-sample" }
  | { type: "add-point"; point: Point }
  | { type: "place"; point: Point }
  | { type: "move"; index: number; point: Point }
  | { type: "clear-points" }
  | { type: "regions"; on: boolean }
  | { type: "links"; on: boolean };

const CAP = 40;
const K_OPTIONS = [2, 3, 4, 5, 6, 7];

function cn(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

function clone(pts: Point[]): Point[] {
  return pts.map((p) => ({ x: p.x, y: p.y }));
}

function rollCentroids(points: Point[], k: number, init: InitId, seed: number, salt: number): Point[] {
  if (init === "manual" || points.length < k) return [];
  const rng = mulberry32(centroidSeed(seed, salt));
  return init === "forgy" ? initForgy(points, k, rng) : initPlusPlus(points, k, rng);
}

function phaseFor(points: Point[], centroids: Point[], k: number, init: InitId): Phase {
  if (points.length < k) return "need-points";
  if (centroids.length < k || (init === "manual" && centroids.length < k)) return init === "manual" ? "place" : "need-points";
  return "ready";
}

function blankRun() {
  return {
    assignment: null as number[] | null,
    switched: null as boolean[] | null,
    iteration: 0,
    inertia: null as number | null,
    prevInertia: null as number | null,
    history: [] as number[],
    empty: [] as boolean[],
    switches: null as number | null,
  };
}

function createState(
  partial: Pick<LabState, "dataset" | "init" | "seed" | "initSalt" | "k" | "showRegions" | "showLinks"> & {
    points?: Point[];
  },
): LabState {
  const points = partial.points ?? makePoints(partial.dataset, partial.seed);
  const centroids = rollCentroids(points, partial.k, partial.init, partial.seed, partial.initSalt);
  return {
    dataset: partial.dataset,
    init: partial.init,
    seed: partial.seed,
    initSalt: partial.initSalt,
    k: partial.k,
    points,
    centroids,
    initialCentroids: clone(centroids),
    ...blankRun(),
    phase: phaseFor(points, centroids, partial.k, partial.init),
    showRegions: partial.showRegions,
    showLinks: partial.showLinks,
    motion: "snap",
  };
}

function initialState(): LabState {
  const dataset = DATASETS[0]!;
  return createState({
    dataset: dataset.id,
    init: "forgy",
    seed: 7,
    initSalt: 1,
    k: dataset.k,
    showRegions: true,
    showLinks: false,
  });
}

function reinitKeepingPoints(state: LabState, next: Partial<Pick<LabState, "init" | "k" | "initSalt">>): LabState {
  const init = next.init ?? state.init;
  const k = next.k ?? state.k;
  const initSalt = next.initSalt ?? state.initSalt;
  const centroids = rollCentroids(state.points, k, init, state.seed, initSalt);
  return {
    ...state,
    init,
    k,
    initSalt,
    centroids,
    initialCentroids: clone(centroids),
    ...blankRun(),
    phase: phaseFor(state.points, centroids, k, init),
    motion: "snap",
  };
}

function reducer(state: LabState, action: Action): LabState {
  switch (action.type) {
    case "dataset": {
      const meta = DATASETS.find((d) => d.id === action.id) ?? DATASETS[0]!;
      return createState({
        dataset: meta.id,
        init: state.init,
        seed: state.seed + 1,
        initSalt: 1,
        k: meta.k,
        showRegions: state.showRegions,
        showLinks: state.showLinks,
      });
    }
    case "init":
      return reinitKeepingPoints(state, { init: action.id, initSalt: state.initSalt + 1 });
    case "k":
      return reinitKeepingPoints(state, { k: action.k, initSalt: state.initSalt + 1 });
    case "new-sample":
      return createState({
        dataset: state.dataset,
        init: state.init,
        seed: state.seed + 1,
        initSalt: 1,
        k: state.k,
        showRegions: state.showRegions,
        showLinks: state.showLinks,
        points: state.dataset === "sketch" ? [] : undefined,
      });
    case "new-start":
      return reinitKeepingPoints(state, { initSalt: state.initSalt + 1 });
    case "replay":
      return {
        ...state,
        centroids: clone(state.initialCentroids),
        ...blankRun(),
        phase: phaseFor(state.points, state.initialCentroids, state.k, state.init),
        motion: "snap",
      };
    case "regions":
      return { ...state, showRegions: action.on };
    case "links":
      return { ...state, showLinks: action.on };
    case "clear-points":
      return {
        ...state,
        points: [],
        centroids: [],
        initialCentroids: [],
        ...blankRun(),
        phase: "need-points",
        motion: "snap",
      };
    case "add-point": {
      if (state.dataset !== "sketch") return state;
      const points = [...state.points, action.point];
      let centroids = state.centroids;
      let initial = state.initialCentroids;
      if (points.length < state.k) {
        centroids = [];
        initial = [];
      } else if (state.init !== "manual" && centroids.length !== state.k) {
        centroids = rollCentroids(points, state.k, state.init, state.seed, state.initSalt);
        initial = clone(centroids);
      }
      return {
        ...state,
        points,
        centroids,
        initialCentroids: initial,
        ...blankRun(),
        phase: phaseFor(points, centroids, state.k, state.init),
        motion: "snap",
      };
    }
    case "place": {
      if (state.phase !== "place") return state;
      const centroids = [...state.centroids, action.point];
      const done = centroids.length >= state.k;
      return {
        ...state,
        centroids,
        initialCentroids: done ? clone(centroids) : [],
        ...blankRun(),
        phase: done ? "ready" : "place",
        motion: "snap",
      };
    }
    case "move": {
      if (action.index < 0 || action.index >= state.centroids.length) return state;
      const centroids = state.centroids.map((c, i) => (i === action.index ? action.point : c));
      return {
        ...state,
        centroids,
        inertia: state.assignment ? inertia(state.points, state.assignment, centroids) : null,
        prevInertia: null,
        history: [],
        iteration: 0,
        switches: null,
        empty: [],
        phase: "ready",
        motion: "snap",
      };
    }
    case "step": {
      if (state.phase === "need-points" || state.phase === "place" || state.phase === "converged") return state;
      if (state.centroids.length !== state.k || state.points.length < state.k) return state;
      if (state.phase === "ready") {
        const next = assignClusters(state.points, state.centroids);
        if (state.assignment && sameAssignment(state.assignment, next)) {
          return {
            ...state,
            phase: "converged",
            switches: 0,
            switched: next.map(() => false),
            motion: "snap",
          };
        }
        const J = inertia(state.points, next, state.centroids);
        const empty = clusterMeans(state.points, next, state.centroids).empty;
        return {
          ...state,
          assignment: next,
          switched: state.assignment ? switchedMask(state.assignment, next) : null,
          switches: state.assignment ? switchCount(state.assignment, next) : state.points.length,
          inertia: J,
          prevInertia: state.inertia,
          phase: "assigned",
          empty,
          motion: "snap",
        };
      }
      if (state.phase === "assigned" && state.assignment) {
        const { means, empty } = clusterMeans(state.points, state.assignment, state.centroids);
        const J = inertia(state.points, state.assignment, means);
        return {
          ...state,
          centroids: means,
          empty,
          inertia: J,
          prevInertia: state.inertia,
          history: [...state.history, J],
          iteration: state.iteration + 1,
          switched: null,
          phase: "ready",
          motion: "glide",
        };
      }
      return state;
    }
    default:
      return state;
  }
}

function narration(s: LabState): string {
  if (s.phase === "need-points") {
    const missing = Math.max(0, s.k - s.points.length);
    return `Add ${missing} more point${missing === 1 ? "" : "s"}. K-means needs at least as many points as centroids.`;
  }
  if (s.phase === "place") {
    const left = s.k - s.centroids.length;
    return left === s.k
      ? "Click the plane to drop each centroid. Lloyd’s algorithm only refines the start you give it."
      : `${left} centroid${left === 1 ? "" : "s"} left. The first assignment waits until all ${s.k} are placed.`;
  }
  if (s.phase === "converged") {
    if (s.iteration === 0) return "No point wants to switch. These centroids already match a fixed assignment.";
    return `No point switched. After ${s.iteration} update${s.iteration === 1 ? "" : "s"}, J is a local minimum — a different start can do better.`;
  }
  if (s.phase === "assigned") {
    const emptyN = s.empty.filter(Boolean).length;
    const lead =
      s.switches === s.points.length && s.iteration === 0
        ? `All ${s.points.length} points took the color of the nearest centroid.`
        : `${s.switches ?? 0} point${s.switches === 1 ? "" : "s"} changed cluster.`;
    const emptyNote =
      emptyN === 0
        ? " Dashed rings mark the means they will move to."
        : emptyN === 1
          ? " One cluster is empty, so that centroid has no mean and stays."
          : ` ${emptyN} clusters are empty, so those centroids stay.`;
    return `${lead} Next, each centroid moves to the average of its points.${emptyNote}`;
  }
  if (!s.assignment) {
    const hint = INITS.find((item) => item.id === s.init)?.hint ?? "";
    return `Centroids are set. ${hint} The next step assigns every point by squared distance.`;
  }
  const drop = s.prevInertia != null && s.inertia != null ? s.prevInertia - s.inertia : null;
  const moved = drop != null && drop > 0.5 ? ` J fell by ${formatJ(drop)}.` : " The means barely moved.";
  return `Centroids now sit on the cluster means.${moved} Assign again. If nobody switches, the run has converged.`;
}

function Sparkline({ values }: { values: number[] }) {
  if (values.length < 2) {
    return <p className="text-sm text-faint">J is recorded after each update.</p>;
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const w = 240;
  const h = 48;
  const span = Math.max(max - min, 1e-6);
  const points = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - 4 - ((v - min) / span) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="h-12 w-full text-fg" role="img" aria-label="Objective over updates">
      <polyline fill="none" stroke="currentColor" strokeWidth="2" points={points} />
    </svg>
  );
}

export function MeansLab() {
  const [state, dispatch] = useReducer(reducer, undefined, initialState);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [pinIndex, setPinIndex] = useState<number | null>(null);

  const send = (action: Action) => {
    if (action.type !== "step" && action.type !== "regions" && action.type !== "links") setPlaying(false);
    if (action.type === "dataset" || action.type === "new-sample" || action.type === "clear-points" || action.type === "k") {
      setPinIndex(null);
      setHoverIndex(null);
    }
    dispatch(action);
  };

  useEffect(() => {
    if (!playing) return;
    if (state.phase === "converged" || state.phase === "place" || state.phase === "need-points") {
      setPlaying(false);
      return;
    }
    if (state.iteration >= CAP && state.phase === "ready") {
      setPlaying(false);
      return;
    }
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const glide = reduced ? 0 : Math.round(440 / speed);
    const wait = state.phase === "assigned" ? Math.round(620 / speed) : glide + Math.round(420 / speed);
    const timer = window.setTimeout(() => dispatch({ type: "step" }), wait);
    return () => window.clearTimeout(timer);
  }, [playing, speed, state.phase, state.iteration, state.centroids]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest("button, input, textarea, a")) return;
      if (event.key !== " " && event.code !== "Space") return;
      event.preventDefault();
      if (playing) setPlaying(false);
      else dispatch({ type: "step" });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [playing]);

  const counts = countsOf(state.assignment, state.k);
  const lesson = DATASETS.find((d) => d.id === state.dataset)?.lesson ?? "";
  const inspectIndex = pinIndex ?? hoverIndex;
  const inspectPoint = inspectIndex != null ? state.points[inspectIndex] : undefined;

  const targets = useMemo(() => {
    if (state.phase !== "assigned" || !state.assignment) return null;
    return clusterMeans(state.points, state.assignment, state.centroids).means;
  }, [state.phase, state.assignment, state.points, state.centroids]);

  const glideMs = Math.round(440 / speed);
  const canStep = state.phase === "ready" || state.phase === "assigned";
  const stepLabel = state.phase === "assigned" ? "Update means" : state.phase === "converged" ? "Converged" : "Assign";
  const drop = state.prevInertia != null && state.inertia != null ? state.prevInertia - state.inertia : null;
  const activeFormula = state.phase === "assigned" ? "update" : state.phase === "converged" ? "objective" : "assign";

  const formulas = [
    { id: "assign", kicker: "Assign", expr: "c(x) = arg minⱼ ‖x − μⱼ‖²" },
    { id: "update", kicker: "Update", expr: "μⱼ ← average of its points" },
    { id: "objective", kicker: "Objective", expr: "J = Σ ‖x − μc(x)‖²" },
  ];

  return (
    <div className="lab-shell bg-bg text-fg">
      <section className="flex min-h-0 flex-col lg:h-full lg:overflow-hidden">
        <header className="flex items-end justify-between gap-4 px-4 pt-5 pb-4 lg:px-6">
          <div>
            <p className="font-mono text-xs tracking-widest text-faint uppercase">Lloyd’s algorithm</p>
            <h1 className="font-display text-4xl leading-none tracking-tight">Means</h1>
          </div>
          <p className="max-w-56 text-right text-sm leading-snug text-muted sm:max-w-xs">
            Partition a plane by repeating two steps: assign, then average.
          </p>
        </header>

        <div className="relative mx-4 mb-4 aspect-square overflow-hidden rounded-3xl border border-line bg-field lg:mx-6 lg:mb-4 lg:aspect-auto lg:min-h-0 lg:flex-1">
          <MeansField
            points={state.points}
            centroids={state.centroids}
            assignment={state.assignment}
            switched={state.switched}
            targets={targets}
            showRegions={state.showRegions}
            showLinks={state.showLinks}
            motion={state.motion}
            glideMs={glideMs}
            placeMode={state.phase === "place"}
            sketchMode={state.dataset === "sketch"}
            onAddPoint={(point) => send({ type: "add-point", point })}
            onPlaceCentroid={(point) => send({ type: "place", point })}
            onMoveCentroid={(index, point) => send({ type: "move", index, point })}
            onHoverIndex={setHoverIndex}
            onPinIndex={(index) => setPinIndex((current) => (current === index ? null : index))}
          />
          {state.points.length === 0 && (
            <p className="pointer-events-none absolute inset-0 grid place-items-center px-8 text-center text-sm text-muted">
              Tap the plane to add points
            </p>
          )}
          {state.phase === "place" && (
            <p className="pointer-events-none absolute top-3 left-4 font-mono text-xs text-muted">
              Place {mu(state.centroids.length)} · {state.centroids.length + 1} of {state.k}
            </p>
          )}
        </div>

        <div className="grid gap-2 px-4 pb-5 sm:grid-cols-3 lg:px-6">
          {formulas.map((formula) => {
            const on = formula.id === activeFormula && (state.phase === "ready" || state.phase === "assigned" || state.phase === "converged");
            return (
              <div
                key={formula.id}
                className={cn("rounded-2xl border px-3 py-3", on ? "border-line-strong bg-elevated" : "border-line")}
              >
                <p className="font-mono text-xs text-faint">{formula.kicker}</p>
                <p className={cn("mt-1 font-mono text-sm leading-snug", on ? "text-fg" : "text-muted")}>{formula.expr}</p>
              </div>
            );
          })}
        </div>
      </section>

      <aside className="flex min-h-0 flex-col gap-5 border-t border-line px-4 py-5 lg:overflow-y-auto lg:border-t-0 lg:border-l lg:px-5">
        <div>
          <p className="font-mono text-xs tracking-widest text-faint uppercase">Now</p>
          <p className="mt-2[+10331 bytes at .content[1].resource.text]