# Nonogram solver

Exact line solving (forward/backward DP) to a fixed point, probing, then
depth-first search branching on whole lines. Deterministic; budgets work by
a line-solve count, never the clock.

Run: `node main.ts` (reads `MAKEFUN_INPUT_DIR`, default `/input`;
writes `MAKEFUN_OUTPUT_DIR`, default `/output`).
