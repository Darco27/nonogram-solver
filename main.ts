// Nonogram solver v4: exact line solving (forward/backward DP) to a fixed
// point, probing (each unknown cell tried both ways; a value that
// contradicts is ruled out, cells both trials agree on are set), then
// depth-first search branching on whole lines (fewest placements first).
// Deterministic: no clock, no randomness; work is bounded by a line-solve
// count, so two runs write the same bytes.
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR, default /input;
// writes MAKEFUN_OUTPUT_DIR, default /output)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

// Work accounting: one unit per line solve, one per placement generated.
// The budget is a count, never the clock, so two runs write the same bytes.
let work = 0;
let workLimit = Infinity;

// Scratch reused by solveLine (it is never re-entered).
const MAXL = 128, MAXK = 64;
const _eb = new Int32Array(MAXL + 2);
const _fb = new Int32Array(MAXL + 2);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _canE = new Uint8Array(MAXL);
const _canF = new Uint8Array(MAXL);

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Exact solve of one line: cells (U/F/E) against clue.
// Writes every cell all consistent placements agree on into out.
// Returns false when no placement fits (contradiction).
function solveLine(line, clue, out) {
  work++;
  const L = line.length, k = clue.length;
  const W = L + 1;
  const eb = _eb, fb = _fb, fwd = _fwd, bwd = _bwd;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === E ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === F ? 1 : 0);
  }
  eb[0] = 0; fb[0] = 0;
  const noE = (a, b) => eb[b] - eb[a] === 0;
  const noF = (a, b) => fb[b] - fb[a] === 0;
  // fwd[j*W+i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0; // no blocks fit in an empty prefix
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W, prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== F && fwd[base + i - 1]) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) { if (fwd[s]) ok = 1; }
          else if (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;
  // bwd[j*W+i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noF(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0; // no blocks fit in an empty suffix
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W, next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== F && bwd[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) { if (bwd[k * W + e]) ok = 1; }
          else if (e < L && line[e] !== F && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  const canE = _canE, canF = _canF;
  for (let c = 0; c < L; c++) {
    canE[c] = 0; canF[c] = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W + c + 1]) { canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W, next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] ? 1 : 0;
      else left = (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1]) ? 1 : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W + e] ? 1 : 0;
      else right = (e < L && line[e] !== F && bwd[next + e + 1]) ? 1 : 0;
      if (!right) continue;
      for (let c = s; c < e; c++) canF[c] = 1;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === F) { out[c] = F; continue; }
    if (line[c] === E) { out[c] = E; continue; }
    const f = canF[c], e = canE[c];
    if (!f && !e) return false;
    out[c] = f && e ? U : (f ? F : E);
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === F) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function verify(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!sameClue(lineClue(col), cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point on grid (in place). dirtyRow/dirtyCol, when
// given, are the only lines dirty at the start (for cheap trial propagation);
// otherwise every line starts dirty. Returns 'solved' | 'stuck' |
// 'contradiction'. 'stuck' also when the work budget runs out.
function propagate(p, grid, dirtyRow = -1, dirtyCol = -1) {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (dirtyRow < 0) { rowDirty.fill(1); colDirty.fill(1); }
  else { rowDirty[dirtyRow] = 1; colDirty[dirtyCol] = 1; }
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === U) unk++; }
      if (!unk) continue;
      if (work > workLimit) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === U) unk++; }
      if (!unk) continue;
      if (work > workLimit) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// Probing on grid (in place): line solving, then each unknown cell tried
// filled and empty on a copy; a value that contradicts is ruled out, and the
// cells both trials agree on are set. Repeats until a full pass moves
// nothing. Returns 'solved' | 'stuck' | 'contradiction'.
function probe(p, grid) {
  const { width: W } = p;
  let r = propagate(p, grid);
  if (r !== 'stuck') return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      if (work > workLimit) return 'stuck';
      const y = (cell / W) | 0, x = cell % W;
      const gF = grid.slice();
      gF[cell] = F;
      const rF = propagate(p, gF, y, x);
      if (rF === 'solved') { grid.set(gF); return 'solved'; }
      const gE = grid.slice();
      gE[cell] = E;
      const rE = propagate(p, gE, y, x);
      if (rE === 'solved') { grid.set(gE); return 'solved'; }
      if (work > workLimit) return 'stuck';
      if (rF === 'contradiction' && rE === 'contradiction') return 'contradiction';
      let changed = false;
      if (rF === 'contradiction') { grid.set(gE); changed = true; }
      else if (rE === 'contradiction') { grid.set(gF); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && gF[i] !== U && gF[i] === gE[i]) { grid[i] = gF[i]; changed = true; }
        }
        if (changed) {
          r = propagate(p, grid);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// All full assignments of one line consistent with its partial cells and clue.
// Returns an array of Int8Array (F/E), or null when more than cap exist.
function linePlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const fb = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) fb[i + 1] = fb[i] + (line[i] === F ? 1 : 0);
  const hasF = (a, b) => fb[b] - fb[a] > 0;
  const out = [];
  const cur = new Int8Array(L).fill(E);
  let count = 0;
  function rec(j, pos) {
    if (count > cap) return;
    if (j === k) {
      if (hasF(pos, L)) return;
      count++;
      work++;
      if (count <= cap) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    const maxS = L - len - rem;
    for (let s = pos; s <= maxS; s++) {
      if (hasF(pos, s)) break; // a filled cell before s stays uncovered
      let ok = true;
      for (let c = s; c < s + len; c++) {
        if (line[c] === E) { ok = false; break; }
      }
      if (!ok) continue;
      if (j < k - 1) {
        const sep = s + len;
        if (sep < L && line[sep] === F) continue; // separator must stay empty
      }
      for (let c = s; c < s + len; c++) cur[c] = F;
      rec(j + 1, s + len + (j < k - 1 ? 1 : 0));
      for (let c = s; c < s + len; c++) cur[c] = E;
      if (count > cap) return;
    }
  }
  rec(0, 0);
  return count > cap ? null : out;
}

// Pick the branch: the row/column with the fewest placements (>= 2),
// enumerating each line's placements (cap 48). Falls back to a single cell.
function chooseBranch(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  const CAP = 48;
  let best = null;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]; if (line[x] === U) unk++; }
    if (!unk) continue;
    const pls = linePlacements(line.subarray(0, W), rows[y], CAP);
    if (pls && (!best || pls.length < best.placements.length)) {
      best = { isRow: true, idx: y, placements: pls };
      if (pls.length <= 2) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]; if (line[y] === U) unk++; }
    if (!unk) continue;
    const pls = linePlacements(line.subarray(0, H), cols[x], CAP);
    if (pls && (!best || pls.length < best.placements.length)) {
      best = { isRow: false, idx: x, placements: pls };
      if (pls.length <= 2) return best;
    }
  }
  if (best) return best;
  // Fallback: first unknown cell of the row with fewest unknowns.
  let cell = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestN) { bestN = n; cell = first; }
  }
  return cell >= 0 ? { cell } : null;
}

function applyPlacement(grid, p, branch, pl) {
  const { width: W } = p;
  if (branch.isRow) {
    const y = branch.idx;
    for (let x = 0; x < W; x++) grid[y * W + x] = pl[x];
  } else {
    const x = branch.idx;
    for (let y = 0; y < p.height; y++) grid[y * W + x] = pl[y];
  }
}

// Settle a node: propagate, then probe when stuck. Depth 0 probes fully;
// deeper nodes probe only while the grid is still small (few unknowns),
// otherwise plain propagation keeps the cost down.
function settle(p, grid, depth) {
  const st = propagate(p, grid);
  if (st !== 'stuck') return st;
  if (work > workLimit) return 'stuck';
  return probe(p, grid);
}

function dfs(p, grid, depth) {
  if (work > workLimit) return null;
  const st = settle(p, grid, depth);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  if (work > workLimit) return null;
  const branch = chooseBranch(p, grid);
  if (!branch) return null;
  if (branch.placements) {
    for (const pl of branch.placements) {
      const g = grid.slice();
      applyPlacement(g, p, branch, pl);
      const r = dfs(p, g, depth + 1);
      if (r) return r;
      if (work > workLimit) return null;
    }
    return null;
  }
  for (const v of [F, E]) {
    const g = grid.slice();
    g[branch.cell] = v;
    const r = dfs(p, g, depth + 1);
    if (r) return r;
    if (work > workLimit) return null;
  }
  return null;
}

function gridText(p, grid) {
  const { width: W, height: H } = p;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === F ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// Per-puzzle work budget, scaled by cells. Big puzzles (which no
// propagation search finishes) get a small budget so they cannot eat the
// wall; the solvable sizes get most of the pool.
function puzzleBudget(p) {
  const cells = p.width * p.height;
  if (cells > 2500) return 60000;
  return 20000 + cells * 400;
}

function solveOne(p) {
  const startWork = work;
  workLimit = startWork + puzzleBudget(p);
  const grid = new Int8Array(p.width * p.height);
  const solved = dfs(p, grid, 0);
  if (solved) return { grid: solved, solved: true, work: work - startWork };
  // Fallback: line-solve only, unknowns as empty (valid format, 0 points).
  const g2 = new Int8Array(p.width * p.height);
  workLimit = Infinity;
  propagate(p, g2);
  return { grid: g2, solved: false, work: work - startWork };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved } = solveOne(p);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  if (process.env.MAKEFUN_DEBUG) {
    console.error(id, p.width + 'x' + p.height, solved ? 'SOLVED' : 'unsolved', 'work=' + work);
  }
}
