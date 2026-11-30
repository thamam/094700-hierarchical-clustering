# Lecture 2 — K-Means

Course: **094700 Introduction to Data Science and Engineering**, Technion  
Lecturer: Dr. Tomer Harari Hamam · Winter 2026  
Based on: *Introduction to Data Mining*, Tan, Steinbach and Kumar

An interactive browser lab for K-Means. You pick a 2-D dataset (or sketch your own points), choose how the first centroids are placed, and step through the assign / update loop. The lab is meant for a projector: it shows the current assignment, the centroids μ, the objective J (inertia), and optional Voronoi regions.

This folder is a copy of the app from the private repository [thamam/intro-to-ds-kmeans](https://github.com/thamam/intro-to-ds-kmeans) (that repo was left unchanged). It is a JavaScript / TypeScript Vite app, not a Python Makefile project, so the commands differ from Lecture 3.

## What the lab demonstrates

Prepared datasets:

| Name | Lesson |
|------|--------|
| Blobs | Three round clouds of similar size — the case this algorithm is built for. |
| Uneven | Every point weighs the same in J, so a large cloud is easy to split in two. |
| Stretched | Long, not round clouds. The cuts stay on perpendicular bisectors. |
| Rings | Boundaries between centroids are straight, so a ring cannot be recovered. |
| Noise | Nothing is clustered here; the algorithm still returns k groups. |
| Sketch | Click the plane to add points. Drag a centroid to change the start. |

Centroid initialisation:

- **Forgy** — k data points, chosen at random, become the first centroids.
- **k-means++** — each new centroid is more likely where the current ones are far.
- **By hand** — you place the start; a poor guess can settle in a worse minimum of J.

You can play the iterations, pause, step, shuffle the start, and reset. Auth is switched off in this copy (`VITE_AUTH_ENABLED=false`).

## How to run it

Node.js is assumed (Homebrew's `node` is fine). From this folder (`lec02_kmeans`):

```bash
npm install
npm run dev
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080) in Chrome or Safari. Press **Ctrl+C** in the terminal to stop the dev server.

This is not a static `index.html` page — Vite has to compile the TypeScript. Other useful scripts from `package.json`:

```bash
npm test         # unit tests
npm run build    # production build
npm run preview  # serve the production build
```

## License

This project is released under the [MIT License](../LICENSE). Copyright (c) 2026 Tomer Harari Hamam.
