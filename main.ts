// Nonogram solver — own implementation, written from scratch for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Method: exact line solving by dynamic programming (forward/backward tables
// over a line's blocks, giving the forced cells of every row and column),
// propagated incrementally to a fixed point over a single grid with a
// backtracking trail (no grid copies), strengthened by probing — trying an
// unknown cell both ways, a contradiction forcing the opposite value — and
// finished by depth-first search branching on a cell of the most
// constrained row. All choices are deterministic (fixed orders, no clock,
// no randomness) and the search is bounded by a counted work budget, so
// two runs write byte-identical output. A puzzle whose budget runs out is
// still answered with its partial grid (unknowns as '.'), keeping the
// format gate.
//
// Node 22, erasable TypeScript only, Node built-ins only. One run answers
// a whole set of 10 puzzles read from MAKEFUN_INPUT_DIR (default /input),
// writing /output/<id>/solution.txt per instance.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

/** Work budget per puzzle, counted in line solves. */
const WORK_BUDGET_PER_PUZZLE = 200_000;
/** Work budget for large puzzles (cells > 2500): they score 0 either way
    (line solving fixes ~35 of ~4,000 cells, probing forces nothing), so a
    small cap buys wall time without changing the score. */
const WORK_BUDGET_LARGE_PUZZLE = 20_000;
const LARGE_PUZZLE_CELLS = 2500;
/** Probing passes per search node before falling back to branching. */
const MAX_PROBE_PASSES = 4;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clues = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clues(lines[1 + r]!));
  for (let c = 0; c < width!; c++) cols.push(clues(lines[1 + height! + c]!));
  return { width: width!, height: height!, rows, cols };
}

/** Reusable scratch buffers for the line solver, sized to the largest line. */
interface Scratch {
  f: Uint8Array;
  b: Uint8Array;
  canEmpty: Uint8Array;
  canFill: Uint8Array;
  blocked: Uint16Array;
  out: Uint8Array;
  fillable: Int16Array;
  line: Uint8Array;
}

function makeScratch(maxN: number, maxK: number): Scratch {
  const cells = (maxN + 1) * (maxK + 1);
  return {
    f: new Uint8Array(cells),
    b: new Uint8Array(cells),
    canEmpty: new Uint8Array(maxN),
    canFill: new Uint8Array(maxN),
    blocked: new Uint16Array(maxN + 1),
    out: new Uint8Array(maxN),
    fillable: new Int16Array(maxN + 1),
    line: new Uint8Array(maxN),
  };
}

/**
 * Exact line solver. `known` holds UNKNOWN/EMPTY/FILLED per cell, `clues`
 * the block lengths. Writes the forced value of every cell into
 * `scratch.out` (UNKNOWN where the line does not decide it) and returns it,
 * or null when no placement is consistent with the known cells.
 *
 * Forward table F[i][b]: the first b blocks fit inside the first i cells.
 * Backward table B[i][b]: blocks b..k-1 fit inside cells i..n-1. A cell can
 * be empty when some split of the blocks fits around it; it can be filled
 * when some block has a feasible start covering it (feasible starts are
 * found with the tables plus a prefix sum over cells that cannot be filled).
 */
function solveLine(scratch: Scratch, known: Uint8Array, clues: number[]): Uint8Array | null {
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  const { f: F, b: B, canEmpty, canFill, blocked, out, fillable } = scratch;
  for (let i = 0; i < n; i++) {
    canEmpty[i] = known[i] === FILLED ? 0 : 1;
    canFill[i] = known[i] === EMPTY ? 0 : 1;
  }
  blocked[0] = 0;
  for (let i = 0; i < n; i++) blocked[i + 1] = blocked[i] + (canFill[i] ? 0 : 1);

  F.fill(0, 0, (n + 1) * stride);
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * stride] = F[(i - 1) * stride] && canEmpty[i - 1] ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    for (let bIdx = 1; bIdx <= k; bIdx++) {
      let ok = canEmpty[i - 1] && F[(i - 1) * stride + bIdx] ? 1 : 0;
      if (!ok) {
        const len = clues[bIdx - 1]!;
        const s = i - len;
        if (s >= 0 && blocked[i] - blocked[s] === 0) {
          if (s === 0) {
            if (bIdx === 1) ok = 1;
          } else if (canEmpty[s - 1] && F[(s - 1) * stride + bIdx - 1]) {
            ok = 1;
          }
        }
      }
      F[i * stride + bIdx] = ok;
    }
  }
  if (!F[n * stride + k]) return null;

  B.fill(0, 0, (n + 1) * stride);
  B[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * stride + k] = B[(i + 1) * stride + k] && canEmpty[i] ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let bIdx = k - 1; bIdx >= 0; bIdx--) {
      let ok = canEmpty[i] && B[(i + 1) * stride + bIdx] ? 1 : 0;
      if (!ok) {
        const len = clues[bIdx]!;
        const e = i + len - 1;
        if (e < n && blocked[e + 1] - blocked[i] === 0) {
          if (e === n - 1) {
            if (bIdx === k - 1) ok = 1;
          } else if (canEmpty[e + 1] && B[(e + 2) * stride + bIdx + 1]) {
            ok = 1;
          }
        }
      }
      B[i * stride + bIdx] = ok;
    }
  }

  fillable.fill(0, 0, n + 1);
  for (let bIdx = 0; bIdx < k; bIdx++) {
    const len = clues[bIdx]!;
    for (let s = 0; s + len <= n; s++) {
      if (blocked[s + len] - blocked[s] !== 0) continue;
      const prefixOk = s === 0 ? bIdx === 0 : F[(s - 1) * stride + bIdx] === 1 && canEmpty[s - 1] === 1;
      if (!prefixOk) continue;
      const e = s + len - 1;
      const suffixOk = e === n - 1 ? bIdx === k - 1 : canEmpty[e + 1] === 1 && B[(e + 2) * stride + bIdx + 1] === 1;
      if (!suffixOk) continue;
      fillable[s]++;
      fillable[e + 1]--;
    }
  }
  let running = 0;
  for (let p = 0; p < n; p++) {
    running += fillable[p];
    const canBeFilled = running > 0;
    let canBeEmpty = false;
    if (canEmpty[p] === 1) {
      for (let bIdx = 0; bIdx <= k; bIdx++) {
        if (F[p * stride + bIdx] && B[(p + 1) * stride + bIdx]) {
          canBeEmpty = true;
          break;
        }
      }
    }
    if (!canBeFilled && !canBeEmpty) return null;
    if (canBeFilled && !canBeEmpty) out[p] = FILLED;
    else if (canBeEmpty && !canBeFilled) out[p] = EMPTY;
    else out[p] = UNKNOWN;
  }
  return out.subarray(0, n);
}

/** Per-puzzle solver state: one grid, one assignment trail, dirty flags. */
interface Solver {
  puzzle: Puzzle;
  w: number;
  h: number;
  grid: Uint8Array;
  /** Cell indices in assignment order; undo truncates this. */
  trail: number[];
  unknownCount: number;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  scratch: Scratch;
  budgetUsed: number;
  budgetExhausted: boolean;
  /** Work budget for this puzzle (size-gated: large puzzles get the small cap). */
  budget: number;
}

type PropStatus = 'ok' | 'solved' | 'contradiction';

function makeSolver(puzzle: Puzzle): Solver {
  const { width: w, height: h } = puzzle;
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
  return {
    puzzle,
    w,
    h,
    grid: new Uint8Array(w * h).fill(UNKNOWN),
    trail: [],
    unknownCount: w * h,
    rowDirty: new Uint8Array(h).fill(1),
    colDirty: new Uint8Array(w).fill(1),
    scratch: makeScratch(Math.max(w, h), maxK),
    budgetUsed: 0,
    budgetExhausted: false,
    budget: w * h > LARGE_PUZZLE_CELLS ? WORK_BUDGET_LARGE_PUZZLE : WORK_BUDGET_PER_PUZZLE,
  };
}

/** Record an assignment on the trail and dirty its row and column. */
function assign(s: Solver, cell: number, value: number): void {
  s.grid[cell] = value;
  s.trail.push(cell);
  s.unknownCount--;
  s.rowDirty[Math.floor(cell / s.w)] = 1;
  s.colDirty[cell % s.w] = 1;
}

/** Undo every assignment back to `mark` (a trail length). */
function undoTo(s: Solver, mark: number): void {
  for (let i = s.trail.length - 1; i >= mark; i--) {
    const cell = s.trail[i]!;
    s.grid[cell] = UNKNOWN;
    s.unknownCount++;
    s.rowDirty[Math.floor(cell / s.w)] = 1;
    s.colDirty[cell % s.w] = 1;
  }
  s.trail.length = mark;
}

/**
 * Propagate line solving over dirty lines to a fixed point. Each line
 * solve counts one unit of the work budget; hitting the budget stops
 * propagation and flags exhaustion (the caller then keeps the partial grid).
 */
function propagate(s: Solver): PropStatus {
  const { w, h, puzzle, scratch } = s;
  for (;;) {
    let changed = false;
    for (let r = 0; r < h; r++) {
      if (!s.rowDirty[r]) continue;
      s.rowDirty[r] = 0;
      if (s.budgetUsed >= s.budget) {
        s.budgetExhausted = true;
        return 'ok';
      }
      s.budgetUsed++;
      for (let c = 0; c < w; c++) scratch.line[c] = s.grid[r * w + c]!;
      const forced = solveLine(scratch, scratch.line.subarray(0, w), puzzle.rows[r]!);
      if (forced === null) return 'contradiction';
      for (let c = 0; c < w; c++) {
        const cell = r * w + c;
        if (forced[c] === UNKNOWN) continue;
        if (s.grid[cell] === UNKNOWN) {
          assign(s, cell, forced[c]!);
          changed = true;
        } else if (s.grid[cell] !== forced[c]) {
          return 'contradiction';
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!s.colDirty[c]) continue;
      s.colDirty[c] = 0;
      if (s.budgetUsed >= s.budget) {
        s.budgetExhausted = true;
        return 'ok';
      }
      s.budgetUsed++;
      for (let r = 0; r < h; r++) scratch.line[r] = s.grid[r * w + c]!;
      const forced = solveLine(scratch, scratch.line.subarray(0, h), puzzle.cols[c]!);
      if (forced === null) return 'contradiction';
      for (let r = 0; r < h; r++) {
        const cell = r * w + c;
        if (forced[r] === UNKNOWN) continue;
        if (s.grid[cell] === UNKNOWN) {
          assign(s, cell, forced[r]!);
          changed = true;
        } else if (s.grid[cell] !== forced[r]) {
          return 'contradiction';
        }
      }
    }
    if (!changed) break;
  }
  return s.unknownCount === 0 ? 'solved' : 'ok';
}

/**
 * Depth-first search with probing. Returns 'solved', 'contradiction', or
 * 'exhausted' (work budget ran out — the partial grid is kept as the answer).
 */
function dfs(s: Solver): 'solved' | 'contradiction' | 'exhausted' {
  const st = propagate(s);
  if (st === 'solved') return 'solved';
  if (st === 'contradiction') return 'contradiction';
  if (s.budgetExhausted) return 'exhausted';

  // Probing: try each unknown cell both ways. A contradiction on one value
  // proves the other, which is then assigned for real. Repeat passes until
  // a full pass forces nothing.
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    let progress = false;
    const cells: number[] = [];
    for (let i = 0; i < s.w * s.h; i++) if (s.grid[i] === UNKNOWN) cells.push(i);
    for (const cell of cells) {
      if (s.grid[cell] !== UNKNOWN) continue;
      if (s.budgetExhausted) return 'exhausted';
      let forced: number | null = null;
      for (const value of [FILLED, EMPTY]) {
        const mark = s.trail.length;
        assign(s, cell, value);
        const r = propagate(s);
        if (r === 'solved') return 'solved';
        if (r === 'contradiction') {
          forced = value === FILLED ? EMPTY : FILLED;
          undoTo(s, mark);
          break;
        }
        undoTo(s, mark);
      }
      if (forced !== null) {
        assign(s, cell, forced);
        const r = propagate(s);
        if (r === 'solved') return 'solved';
        if (r === 'contradiction') return 'contradiction';
        if (s.budgetExhausted) return 'exhausted';
        progress = true;
      }
    }
    if (!progress) break;
  }

  // Branch on the first unknown cell of the row with the fewest unknowns.
  let bestRow = -1;
  let bestCount = Infinity;
  for (let r = 0; r < s.h; r++) {
    let count = 0;
    for (let c = 0; c < s.w; c++) if (s.grid[r * s.w + c] === UNKNOWN) count++;
    if (count > 0 && count < bestCount) {
      bestCount = count;
      bestRow = r;
    }
  }
  if (bestRow === -1) return 'solved';
  let cell = -1;
  for (let c = 0; c < s.w; c++) {
    if (s.grid[bestRow * s.w + c] === UNKNOWN) {
      cell = bestRow * s.w + c;
      break;
    }
  }
  for (const value of [FILLED, EMPTY]) {
    const mark = s.trail.length;
    assign(s, cell, value);
    const r = dfs(s);
    if (r === 'solved') return 'solved';
    if (r === 'exhausted') return 'exhausted';
    undoTo(s, mark);
  }
  return 'contradiction';
}

function solvePuzzle(puzzle: Puzzle): Uint8Array {
  const s = makeSolver(puzzle);
  dfs(s);
  // Solved or not, `s.grid` holds the answer: a full solution when the
  // search succeeded, else the partial grid (unknowns written as '.').
  return s.grid;
}

function gridText(puzzle: Puzzle, grid: Uint8Array): string {
  const { width: w, height: h } = puzzle;
  const out: string[] = [];
  for (let r = 0; r < h; r++) {
    let line = '';
    for (let c = 0; c < w; c++) line += grid[r * w + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
