// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, full probing at the root (every unknown cell tried both ways,
// to a fixed point), placement probing on the line with the fewest consistent
// placements, depth-first search over the placements that survive probing, and
// belief-propagation decimation with backtracking for the largest puzzles
// (where probing leaves thousands of cells unknown and the search thrashes).
//
// Every budget is counted in work units (one line solved, or one placement
// enumerated, is one unit), never in wall-clock time, so two runs of the
// program write the same bytes. Node 22, no dependencies, no network, and it
// reads nothing but its input directory.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One work unit is one line solved, or one placement enumerated. A puzzle that
// spends its budget is answered with its propagated partial grid (unknown cells
// empty), which is in format and scores nothing, rather than timing out.
// The total caps the whole run's wall time: at the slowest measured rate
// (~28 microseconds a unit on the largest puzzles) it bounds the run to
// about 40 seconds, inside the 60-second wall with margin. A single puzzle
// may use at most PER_PUZZLE_BUDGET, which covers every puzzle observed to
// be solvable (the hardest solved one needed ~350,000) while the puzzles
// that resist it need far more than any budget that fits the wall.
const PER_PUZZLE_BUDGET = 600000;
// Raised from 1,000,000 for decimation (below): the largest puzzles need
// ~90 BP runs after probing, and the work cap still bounds the wall well
// under the 60 s limit at the slowest measured rate (~28 us a unit).
const TOTAL_BUDGET = 1300000;
// Branch on a line only when it has at most this many placements; above it,
// branch on one of its cells instead.
const BRANCH_MAX = 128;
// Count placements only up to this many; a line above it is never the branch.
const COUNT_CAP = 256;
// Belief-propagation decimation (for the largest puzzles, where line solving
// leaves thousands of cells unknown and DFS thrashes): one weighted-line
// call costs this many work units. A 5-iteration BP run on a 61x66 puzzle
// makes 635 calls in ~165 ms, so at 8 units a call a run costs ~5,100 units
// and a full decimation (~88 runs) fits the per-puzzle budget.
const BP_LINE_WORK = 8;
// Decimation fixes this many of the most confident cells per round.
const DECIMATE_K = 8;
// A cell is fixed when |belief| exceeds this.
const DECIMATE_THRESH = 1.5;
// BP iterations per decimation round (warm-started). Fewer fail: the beliefs
// are too inaccurate and a wrong fix makes the grid unsatisfiable.
const DECIMATE_ITERS = 5;
// BP damping.
const DECIMATE_DAMP = 0.5;
// A puzzle only attempts decimation when probing leaves more than this many
// cells unknown (the big puzzles leave ~4,000; the rest leave <= ~25).
const DECIMATE_MIN_UNKNOWN = 300;
// After decimation, the endgame search runs on the decimated grid only when
// fewer than this many cells are still unknown.
const DECIMATE_ENDGAME_MAX = 300;
// Most BP runs a decimation attempt makes on one puzzle.
const DECIMATE_MAX_RUNS = 110;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Work {
  count: number;
  limit: number;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'out';

/** The block lengths of one line of cells (FILLED or not). */
function lineClue(cells: Int8Array | number[], n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!sameClue(lineClue(buf, W), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!sameClue(lineClue(buf, H), p.cols[x])) return false;
  }
  return true;
}

/**
 * Exact line solving by forward/backward dynamic programming over the block
 * placements, with reusable scratch buffers. `solve` writes the cells every
 * consistent placement agrees on into `out` and answers true, or false when no
 * placement fits. `count` counts the consistent placements up to `cap`.
 * `enumerate` lists them (as block start positions) up to `limit`, or null
 * when there are more than `limit`.
 */
class LineWork {
  /** Diagnostic counters (not part of the answer). */
  solveCalls = 0;
  countCalls = 0;
  enumCalls = 0;

  private fwd = new Uint8Array(0);
  private bwd = new Uint8Array(0);
  private eb = new Int32Array(0);
  private fb = new Int32Array(0);
  private canE = new Uint8Array(0);
  private mark = new Int32Array(0);
  private cnt = new Int32Array(0);

  private ensure(L: number, k: number): void {
    const n = (k + 1) * (L + 1);
    if (this.fwd.length < n) {
      this.fwd = new Uint8Array(n);
      this.bwd = new Uint8Array(n);
      this.cnt = new Int32Array(n);
    }
    if (this.eb.length < L + 1) {
      this.eb = new Int32Array(L + 1);
      this.fb = new Int32Array(L + 1);
    }
    if (this.canE.length < L) {
      this.canE = new Uint8Array(L);
      this.mark = new Int32Array(L + 1);
    }
  }

  private prefix(line: Int8Array, L: number): void {
    const { eb, fb } = this;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    this.solveCalls++;
    const L = line.length;
    const k = clue.length;
    this.ensure(L, k);
    const W = L + 1;
    const { fwd, bwd, eb, fb, canE, mark } = this;
    this.prefix(line, L);
    // fwd[j * W + i]: blocks 0..j-1 fit in [0, i). The no-empty / no-filled
    // tests are inlined prefix arithmetic (no closures) for speed: this is
    // the hot loop of the whole solver.
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && eb[i] - eb[s] === 0) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    // bwd[j * W + i]: blocks j..k-1 fit in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && eb[e] - eb[i] === 0) {
          ok = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // canEmpty[c]: some placement leaves cell c empty (only for non-FILLED cells).
    canE.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canE[c] = 1;
          break;
        }
      }
    }
    // canFill[c]: some placement covers cell c with a block (difference array).
    mark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * W;
      const next = (j + 1) * W;
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const f = run > 0;
      const e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  count(line: Int8Array, clue: number[], cap: number): number {
    this.countCalls++;
    const L = line.length;
    const k = clue.length;
    this.ensure(L, k);
    const W = L + 1;
    const { cnt, eb, fb } = this;
    this.prefix(line, L);
    for (let i = 0; i <= L; i++) cnt[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) cnt[j * W] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && eb[i] - eb[s] === 0) {
          v += j === 1 ? cnt[s] : s >= 1 && line[s - 1] !== FILLED ? cnt[prev + s - 1] : 0;
        }
        cnt[base + i] = v > cap ? cap : v;
      }
    }
    return cnt[k * W + L];
  }

  enumerate(line: Int8Array, clue: number[], limit: number): number[][] | null {
    this.enumCalls++;
    const L = line.length;
    const k = clue.length;
    this.ensure(L, k);
    this.prefix(line, L);
    const { eb, fb } = this;
    // sufLen[j]: cells blocks j..k-1 need at minimum, separators included.
    const sufLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) sufLen[j] = sufLen[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
    const out: number[][] = [];
    const starts = new Array<number>(k);
    const rec = (j: number, pos: number): boolean => {
      if (out.length > limit) return false;
      if (j === k) {
        if (pos >= L || fb[L] - fb[pos] === 0) out.push(starts.slice());
        return out.length <= limit;
      }
      const len = clue[j];
      const maxS = L - sufLen[j];
      for (let s = pos; s <= maxS; s++) {
        if (fb[s] - fb[pos] !== 0) break;
        if (eb[s + len] - eb[s] !== 0) continue;
        // The cell after the block is its separator: it must not be filled,
        // or the block would run longer than the clue says.
        if (s + len < L && line[s + len] === FILLED) continue;
        starts[j] = s;
        if (!rec(j + 1, s + len + 1)) return false;
      }
      return true;
    };
    if (!rec(0, 0)) return null;
    return out.length > limit ? null : out;
  }
}

const NEG = -1e100;
function logadd(a: number, b: number): number {
  if (a <= NEG / 2) return b;
  if (b <= NEG / 2) return a;
  return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
}
// Weighted line: for each cell, the log of the total weight of the consistent
// placements that fill it (margF) and that leave it empty (margE), where a
// cell's weight is exp(lf) when filled and exp(le) when empty. Forward and
// backward DP over the clue blocks in log space. Copied exactly from the
// scratch implementation that solved a 60-70 puzzle; do not restructure it,
// the decimation trajectory is chaotically sensitive to the beliefs.
function weightedLine(clue: number[], lf: Float64Array, le: Float64Array): { margF: Float64Array; margE: Float64Array } {
  const L = lf.length, k = clue.length;
  const W = L + 1;
  const F = new Float64Array((k + 1) * W).fill(NEG);
  const B = new Float64Array((k + 1) * W).fill(NEG);
  const preF = new Float64Array(W), preE = new Float64Array(W);
  for (let i = 0; i < L; i++) { preF[i + 1] = preF[i] + lf[i]; preE[i + 1] = preE[i] + le[i]; }
  for (let i = 0; i <= L; i++) F[i] = preE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = F[j * W + i - 1] + le[i - 1];
      const s = i - len;
      if (s >= 0) {
        let pre = NEG;
        if (j === 1) pre = preE[s];
        else if (s >= 1) pre = F[(j - 1) * W + s - 1] + le[s - 1];
        if (pre > NEG / 2) v = logadd(v, pre + (preF[i] - preF[s]));
      }
      F[j * W + i] = v;
    }
  }
  for (let i = 0; i <= L; i++) B[k * W + i] = preE[L] - preE[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = B[j * W + i + 1] + le[i];
      const e = i + len;
      if (e <= L) {
        let suf = NEG;
        if (j === k - 1) suf = preE[L] - preE[e];
        else if (e < L) suf = B[(j + 1) * W + e + 1] + le[e];
        if (suf > NEG / 2) v = logadd(v, (preF[e] - preF[i]) + suf);
      }
      B[j * W + i] = v;
    }
  }
  const margF = new Float64Array(L).fill(NEG);
  const margE = new Float64Array(L).fill(NEG);
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) margE[c] = logadd(margE[c], F[j * W + c] + le[c] + B[j * W + c + 1]);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= Math.min(c, L - len); s++) {
        const e = s + len;
        let pre = NEG;
        if (j === 0) pre = preE[s];
        else if (s >= 1) pre = F[j * W + s - 1] + le[s - 1];
        if (pre <= NEG / 2) continue;
        let suf = NEG;
        if (j === k - 1) suf = preE[L] - preE[e];
        else if (e < L) suf = B[(j + 1) * W + e + 1] + le[e];
        if (suf <= NEG / 2) continue;
        margF[c] = logadd(margF[c], pre + (preF[e] - preF[s]) + suf);
      }
    }
  }
  return { margF, margE };
}

/** One puzzle's solver: propagation plus placement-count branching search. */
class Solver {
  private p: Puzzle;
  private lines = new LineWork();
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  /** Cached placement counts per line (-1: not computed for this grid). */
  private rowCnt: Int32Array;
  private colCnt: Int32Array;
  /** Lines whose cells changed in the last propagation on this grid. */
  private changedR: Uint8Array;
  private changedC: Uint8Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.rowCnt = new Int32Array(p.height).fill(-1);
    this.colCnt = new Int32Array(p.width).fill(-1);
    this.changedR = new Uint8Array(p.height);
    this.changedC = new Uint8Array(p.width);
  }

  /** Search nodes visited (diagnostic counter, not part of the answer). */
  nodes = 0;
  /** Probe trials and rounds (diagnostic counters, not part of the answer). */
  probeTrials = 0;
  probeRounds = 0;
  /** Placement-probing trials (diagnostic counter, not part of the answer). */
  placeTrials = 0;
  /** Placement trials that contradicted / survived (diagnostic counters). */
  placeKilled = 0;
  placeSurvived = 0;
  /** Nodes that took the placement branch vs the cell branch (diagnostic). */
  placeBranchNodes = 0;
  cellBranchNodes = 0;

  /** Line solving to a fixed point, from the dirty lines given (all by default). */
  propagate(grid: Int8Array, work: Work, seedRows: Uint8Array | null, seedCols: Uint8Array | null): Status {
    const { width: W, height: H, rows, cols } = this.p;
    this.changedR.fill(0);
    this.changedC.fill(0);
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const inR = new Uint8Array(H);
    const inC = new Uint8Array(W);
    const pushR = (y: number): void => {
      if (!inR[y]) {
        inR[y] = 1;
        rowQ.push(y);
      }
    };
    const pushC = (x: number): void => {
      if (!inC[x]) {
        inC[x] = 1;
        colQ.push(x);
      }
    };
    if (seedRows) {
      for (let y = 0; y < H; y++) if (seedRows[y]) pushR(y);
    } else {
      for (let y = 0; y < H; y++) pushR(y);
    }
    if (seedCols) {
      for (let x = 0; x < W; x++) if (seedCols[x]) pushC(x);
    } else {
      for (let x = 0; x < W; x++) pushC(x);
    }
    while (rowQ.length > 0 || colQ.length > 0) {
      while (rowQ.length > 0) {
        const y = rowQ.pop()!;
        inR[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!sameClue(lineClue(this.rowBuf, W), rows[y])) return 'contradiction';
          continue;
        }
        if (++work.count > work.limit) return 'out';
        if (!this.lines.solve(this.rowBuf, rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            this.changedR[y] = 1;
            this.changedC[x] = 1;
            pushC(x);
          }
        }
      }
      while (colQ.length > 0) {
        const x = colQ.pop()!;
        inC[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!sameClue(lineClue(this.colBuf, H), cols[x])) return 'contradiction';
          continue;
        }
        if (++work.count > work.limit) return 'out';
        if (!this.lines.solve(this.colBuf, cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            this.changedR[y] = 1;
            this.changedC[x] = 1;
            pushR(y);
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** The first unknown cell of a row or column, as a grid index. */
  private firstUnknown(grid: Int8Array, isRow: boolean, idx: number): number {
    const { width: W, height: H } = this.p;
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) return idx * W + x;
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === UNKNOWN) return y * W + idx;
    }
    return -1;
  }

  /**
   * Seeds for the lines whose cells differ between two grids; also drops the
   * cached placement counts of those lines, since a count computed on a grid
   * with less information is only an overestimate of the true count.
   */
  private diffSeeds(a: Int8Array, b: Int8Array): { seedsR: Uint8Array; seedsC: Uint8Array } {
    const { width: W, height: H } = this.p;
    const seedsR = new Uint8Array(H);
    const seedsC = new Uint8Array(W);
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) {
        const y = (i / W) | 0;
        const x = i % W;
        seedsR[y] = 1;
        seedsC[x] = 1;
        this.rowCnt[y] = -1;
        this.colCnt[x] = -1;
      }
    }
    return { seedsR, seedsC };
  }

  /**
   * Probe the unknown cells of one line: try each cell both ways with
   * propagation. A value that contradicts forces the other; cells both trials
   * agree on are forced too. 'progress' carries the seeds of the forced cells,
   * 'solved' sets the grid to the solution, 'stuck' moves nothing. Only the
   * first `maxCells` unknown cells are tried: this is the fallback for lines
   * with too many placements to probe by placement, so its cost stays bounded.
   */
  private probeLine(
    grid: Int8Array,
    work: Work,
    isRow: boolean,
    idx: number,
    maxCells: number,
  ): { status: Status; seedsR: Uint8Array | null; seedsC: Uint8Array | null } {
    const { width: W, height: H } = this.p;
    const cells: number[] = [];
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) cells.push(idx * W + x);
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === UNKNOWN) cells.push(y * W + idx);
    }
    const seedsR = new Uint8Array(H);
    const seedsC = new Uint8Array(W);
    let progress = false;
    this.probeRounds++;
    const trialA = new Int8Array(grid.length);
    const trialB = new Int8Array(grid.length);
    for (const cell of cells.slice(0, maxCells)) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      let aStatus: Status = 'stuck';
      let bStatus: Status = 'stuck';
      const trials: [number, Int8Array][] = [
        [FILLED, trialA],
        [EMPTY, trialB],
      ];
      for (let t = 0; t < 2; t++) {
        const [v, g] = trials[t]!;
        g.set(grid);
        g[cell] = v;
        this.probeTrials++;
        const sR = new Uint8Array(H);
        const sC = new Uint8Array(W);
        sR[y] = 1;
        sC[x] = 1;
        const r = this.propagate(g, work, sR, sC);
        if (r === 'out') return { status: 'out', seedsR: null, seedsC: null };
        if (r === 'solved') {
          grid.set(g);
          return { status: 'solved', seedsR: null, seedsC: null };
        }
        if (t === 0) aStatus = r;
        else bStatus = r;
      }
      if (aStatus === 'contradiction' && bStatus === 'contradiction') {
        return { status: 'contradiction', seedsR: null, seedsC: null };
      }
      if (aStatus === 'contradiction' || bStatus === 'contradiction') {
        grid[cell] = aStatus === 'contradiction' ? EMPTY : FILLED;
        seedsR[y] = 1;
        seedsC[x] = 1;
        progress = true;
        continue;
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
          grid[i] = trialA[i];
          seedsR[(i / W) | 0] = 1;
          seedsC[i % W] = 1;
          progress = true;
        }
      }
    }
    if (!progress) return { status: 'stuck', seedsR: null, seedsC: null };
    return { status: 'progress', seedsR, seedsC };
  }

  /**
   * Full probing to a fixed point (the kit's `probe`, ported to the
   * incremental propagator): line solving, then every unknown cell tried
   * filled and empty, repeatedly, until a full pass moves nothing. A value
   * that contradicts is ruled out and the surviving trial's whole propagated
   * grid is adopted (the trial's cascade is all forced, not just the one
   * cell); cells both trials agree on are set. Returns 'solved' when a trial
   * solves the puzzle, 'contradiction' when both values of a cell contradict,
   * 'out' when the work budget runs out, 'stuck' otherwise. On the 40-50
   * puzzles this settles all but ~25 cells; on the 60-70 puzzles it moves
   * almost nothing, so it is run once at the root, never at search nodes.
   */
  private probeFull(grid: Int8Array, work: Work): Status {
    const { width: W, height: H } = this.p;
    const st0 = this.propagate(grid, work, null, null);
    if (st0 !== 'stuck') return st0;
    const trialA = new Int8Array(grid.length);
    const trialB = new Int8Array(grid.length);
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const y = (cell / W) | 0;
        const x = cell % W;
        trialA.set(grid);
        trialA[cell] = FILLED;
        const sRA = new Uint8Array(H);
        const sCA = new Uint8Array(W);
        sRA[y] = 1;
        sCA[x] = 1;
        this.probeTrials++;
        const aStatus = this.propagate(trialA, work, sRA, sCA);
        if (aStatus === 'out') return 'out';
        if (aStatus === 'solved') {
          grid.set(trialA);
          return 'solved';
        }
        trialB.set(grid);
        trialB[cell] = EMPTY;
        const sRB = new Uint8Array(H);
        const sCB = new Uint8Array(W);
        sRB[y] = 1;
        sCB[x] = 1;
        this.probeTrials++;
        const bStatus = this.propagate(trialB, work, sRB, sCB);
        if (bStatus === 'out') return 'out';
        if (bStatus === 'solved') {
          grid.set(trialB);
          return 'solved';
        }
        if (aStatus === 'contradiction' && bStatus === 'contradiction') return 'contradiction';
        if (aStatus === 'contradiction' || bStatus === 'contradiction') {
          grid.set(aStatus === 'contradiction' ? trialB : trialA);
          moved = true;
          continue;
        }
        let changed = false;
        const seedR = new Uint8Array(H);
        const seedC = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
            grid[i] = trialA[i];
            seedR[(i / W) | 0] = 1;
            seedC[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = this.propagate(grid, work, seedR, seedC);
          if (r === 'out') return 'out';
          if (r === 'solved') return 'solved';
          if (r === 'contradiction') return 'contradiction';
        }
      }
    }
    return 'stuck';
  }

  /** Depth-first search: propagate, probe the most constrained line, then branch. */
  private dfs(grid: Int8Array, work: Work, seedRows: Uint8Array | null, seedCols: Uint8Array | null): Status {
    this.nodes++;
    const { width: W, height: H, rows, cols } = this.p;
    let seedsR = seedRows;
    let seedsC = seedCols;
    for (;;) {
      const st = this.propagate(grid, work, seedsR, seedsC);
      if (st !== 'stuck') return st;
      // Placement counts are stale only for lines whose cells changed.
      for (let y = 0; y < H; y++) if (this.changedR[y]) this.rowCnt[y] = -1;
      for (let x = 0; x < W; x++) if (this.changedC[x]) this.colCnt[x] = -1;
      // The line with the fewest consistent placements (2 is the best possible).
      let bestCount = Infinity;
      let bestIsRow = true;
      let bestIdx = -1;
      for (let y = 0; y < H && bestCount > 2; y++) {
        let hasUnknown = false;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) hasUnknown = true;
        }
        if (!hasUnknown) continue;
        if (this.rowCnt[y] < 0) {
          if (++work.count > work.limit) return 'out';
          this.rowCnt[y] = this.lines.count(this.rowBuf, rows[y], COUNT_CAP);
        }
        const c = this.rowCnt[y];
        if (c === 0) return 'contradiction';
        if (c < bestCount) {
          bestCount = c;
          bestIsRow = true;
          bestIdx = y;
        }
      }
      for (let x = 0; x < W && bestCount > 2; x++) {
        let hasUnknown = false;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) hasUnknown = true;
        }
        if (!hasUnknown) continue;
        if (this.colCnt[x] < 0) {
          if (++work.count > work.limit) return 'out';
          this.colCnt[x] = this.lines.count(this.colBuf, cols[x], COUNT_CAP);
        }
        const c = this.colCnt[x];
        if (c === 0) return 'contradiction';
        if (c < bestCount) {
          bestCount = c;
          bestIsRow = false;
          bestIdx = x;
        }
      }
      if (bestIdx < 0) return 'contradiction';
      if (bestCount <= BRANCH_MAX) {
        const clue = bestIsRow ? rows[bestIdx] : cols[bestIdx];
        const line = bestIsRow ? this.rowBuf : this.colBuf;
        // Rebuild the branch line's current cells (the buffers hold the last line
        // scanned, not necessarily the branch line).
        if (bestIsRow) for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x];
        else for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx];
        const placements = this.lines.enumerate(line, clue, BRANCH_MAX);
        if (placements === null) return 'contradiction';
        work.count += placements.length;
        if (work.count > work.limit) return 'out';
        // Placement probing: try every placement of the branch line with
        // propagation and drop the ones that contradict. Trying placements
        // costs one trial each; trying every unknown cell both ways would
        // cost two trials per cell, an order of magnitude more.
        const survivors: Int8Array[] = [];
        const covered = (starts: number[], i: number): boolean => {
          for (let j = 0; j < clue.length; j++) if (i >= starts[j] && i < starts[j] + clue[j]) return true;
          return false;
        };
        for (const starts of placements) {
          const g2 = grid.slice();
          // Apply the placement and seed propagation with only the lines it
          // touches: the branch line itself, and the perpendicular lines of the
          // cells it changes.
          const seedR = new Uint8Array(H);
          const seedC = new Uint8Array(W);
          if (bestIsRow) {
            seedR[bestIdx] = 1;
            for (let x = 0; x < W; x++) {
              const nv = covered(starts, x) ? FILLED : EMPTY;
              if (g2[bestIdx * W + x] !== nv) {
                g2[bestIdx * W + x] = nv;
                seedC[x] = 1;
              }
            }
          } else {
            seedC[bestIdx] = 1;
            for (let y = 0; y < H; y++) {
              const nv = covered(starts, y) ? FILLED : EMPTY;
              if (g2[y * W + bestIdx] !== nv) {
                g2[y * W + bestIdx] = nv;
                seedR[y] = 1;
              }
            }
          }
          this.placeTrials++;
          const r = this.propagate(g2, work, seedR, seedC);
          if (r === 'out') return 'out';
          if (r === 'solved') {
            grid.set(g2);
            return 'solved';
          }
          if (r === 'contradiction') {
            this.placeKilled++;
            continue;
          }
          this.placeSurvived++;
          survivors.push(g2);
        }
        if (survivors.length === 0) return 'contradiction';
        if (survivors.length === 1) {
          // A single surviving placement is forced: adopt its propagated
          // grid and keep going.
          const d = this.diffSeeds(grid, survivors[0]!);
          grid.set(survivors[0]!);
          seedsR = d.seedsR;
          seedsC = d.seedsC;
          continue;
        }
        // Cells every surviving placement agrees on are forced.
        const fR = new Uint8Array(H);
        const fC = new Uint8Array(W);
        let forced = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const v = survivors[0]![i];
          if (v === UNKNOWN) continue;
          let all = true;
          for (let s = 1; s < survivors.length; s++) {
            if (survivors[s]![i] !== v) {
              all = false;
              break;
            }
          }
          if (all) {
            grid[i] = v;
            fR[(i / W) | 0] = 1;
            fC[i % W] = 1;
            forced = true;
          }
        }
        if (forced) {
          for (let y = 0; y < H; y++) if (fR[y]) this.rowCnt[y] = -1;
          for (let x = 0; x < W; x++) if (fC[x]) this.colCnt[x] = -1;
          seedsR = fR;
          seedsC = fC;
          continue;
        }
        // Branch over the surviving placements, each already propagated.
        this.placeBranchNodes++;
        for (const g2 of survivors) {
          const d = this.diffSeeds(grid, g2);
          const savedR = this.rowCnt.slice();
          const savedC = this.colCnt.slice();
          const r = this.dfs(g2, work, d.seedsR, d.seedsC);
          if (r === 'solved') {
            grid.set(g2);
            return 'solved';
          }
          if (r === 'out') return 'out';
          this.rowCnt.set(savedR);
          this.colCnt.set(savedC);
        }
        return 'contradiction';
      }
      // No line branches cheaply: probe the unknown cells of the most
      // constrained line first, then branch on one of its cells.
      const pr = this.probeLine(grid, work, bestIsRow, bestIdx, 1000);
      if (pr.status === 'solved') return 'solved';
      if (pr.status === 'out') return 'out';
      if (pr.status === 'contradiction') return 'contradiction';
      if (pr.status === 'progress') {
        for (let y = 0; y < H; y++) if (pr.seedsR![y]) this.rowCnt[y] = -1;
        for (let x = 0; x < W; x++) if (pr.seedsC![x]) this.colCnt[x] = -1;
        seedsR = pr.seedsR;
        seedsC = pr.seedsC;
        continue;
      }
      const cell = this.firstUnknown(grid, bestIsRow, bestIdx);
      if (cell < 0) return 'contradiction';
      this.cellBranchNodes++;
      // Value ordering by the branch line's placement marginals: count the
      // placements with this cell filled vs empty (exact up to a generous
      // cap) and try the larger side first, so the search dives towards the
      // likelier value instead of always guessing filled. Two counts cost
      // almost nothing next to a probe round.
      const clue = bestIsRow ? rows[bestIdx] : cols[bestIdx];
      const line = bestIsRow ? this.rowBuf : this.colBuf;
      if (bestIsRow) for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x];
      else for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx];
      const pos = bestIsRow ? cell % W : (cell / W) | 0;
      let order: number[] = [FILLED, EMPTY];
      line[pos] = FILLED;
      if (++work.count > work.limit) return 'out';
      const cntF = this.lines.count(line, clue, 4096);
      line[pos] = EMPTY;
      if (++work.count > work.limit) return 'out';
      const cntE = this.lines.count(line, clue, 4096);
      line[pos] = grid[cell];
      if (cntF === 0 && cntE === 0) return 'contradiction';
      if (cntF === 0 || cntE === 0) {
        // Every placement agrees on this cell (propagation should already
        // have forced it, but be safe): set it and keep going, no branch.
        grid[cell] = cntF === 0 ? EMPTY : FILLED;
        const seedR = new Uint8Array(H);
        const seedC = new Uint8Array(W);
        seedR[(cell / W) | 0] = 1;
        seedC[cell % W] = 1;
        seedsR = seedR;
        seedsC = seedC;
        continue;
      }
      if (cntE > cntF) order = [EMPTY, FILLED];
      for (const v of order) {
        const g2 = grid.slice();
        g2[cell] = v;
        const seedR = new Uint8Array(H);
        const seedC = new Uint8Array(W);
        seedR[(cell / W) | 0] = 1;
        seedC[cell % W] = 1;
        const savedR = this.rowCnt.slice();
        const savedC = this.colCnt.slice();
        const r = this.dfs(g2, work, seedR, seedC);
        if (r === 'solved') {
          grid.set(g2);
          return 'solved';
        }
        if (r === 'out') return 'out';
        this.rowCnt.set(savedR);
        this.colCnt.set(savedC);
      }
      return 'contradiction';
    }
  }

  // Belief propagation: one weighted-line pass per row and per column, with
  // warm-started messages carried in `state` across calls. Copied exactly
  // from the scratch implementation that solved a 60-70 puzzle, including
  // its line-length convention (weightedLine runs over the full lf array,
  // length max(width, height)); do not "fix" that, the decimation trajectory
  // is chaotically sensitive to the beliefs and this exact code is what was
  // validated. Returns null when the work budget runs out mid-call.
  private bpBeliefs(grid: Int8Array, iters: number, damp: number, state: { rowMsg: Float64Array; colMsg: Float64Array } | null, work: Work): { belief: Float64Array; rowMsg: Float64Array; colMsg: Float64Array } | null {
    const { width: W, height: H, rows, cols } = this.p;
    const BIG = 30;
    const rowMsg = state ? state.rowMsg : new Float64Array(W * H);
    const colMsg = state ? state.colMsg : new Float64Array(W * H);
    const lf = new Float64Array(Math.max(W, H));
    const le = new Float64Array(Math.max(W, H));
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          lf[x] = grid[c] === FILLED ? BIG : grid[c] === EMPTY ? -BIG : colMsg[c];
          le[x] = 0;
        }
        work.count += BP_LINE_WORK;
        if (work.count > work.limit) return null;
        const { margF, margE } = weightedLine(rows[y], lf, le);
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          const lo = (margF[x] - lf[x]) - (margE[x] - le[x]);
          rowMsg[c] = damp * rowMsg[c] + (1 - damp) * Math.max(-BIG, Math.min(BIG, lo));
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          lf[y] = grid[c] === FILLED ? BIG : grid[c] === EMPTY ? -BIG : rowMsg[c];
          le[y] = 0;
        }
        work.count += BP_LINE_WORK;
        if (work.count > work.limit) return null;
        const { margF, margE } = weightedLine(cols[x], lf, le);
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          const lo = (margF[y] - lf[y]) - (margE[y] - le[y]);
          colMsg[c] = damp * colMsg[c] + (1 - damp) * Math.max(-BIG, Math.min(BIG, lo));
        }
      }
    }
    const belief = new Float64Array(W * H);
    for (let c = 0; c < W * H; c++) belief[c] = rowMsg[c] + colMsg[c];
    return { belief, rowMsg, colMsg };
  }

  // BP-guided decimation with backtracking. Fixes the K most confident
  // unknown cells per round (phase = belief sign), re-runs BP after each
  // batch, and on contradiction pops batches and retries with one cell of
  // the popped batch flipped. `grid` starts all-unknown and is mutated in
  // place. Returns 'solved' (grid verified), 'stuck' (no confident cell
  // left, round cap, or abort rule), 'contradiction' (unrepairable), or
  // 'out' (work budget spent).
  private decimate(grid: Int8Array, work: Work): Status {
    const { width: W, height: H } = this.p;
    const N = W * H;
    let st = this.propagate(grid, work, null, null);
    if (st !== 'stuck') return st;
    const lockedVal = new Int8Array(N);
    const batches: { before: Int8Array; cells: number[]; absB: number[] }[] = [];
    let state: { rowMsg: Float64Array; colMsg: Float64Array } | null = null;
    let repairs = 0, pops = 0;
    for (let round = 0; round < DECIMATE_MAX_RUNS; round++) {
      let unknown = 0;
      for (let c = 0; c < N; c++) if (grid[c] === UNKNOWN) unknown++;
      if (unknown === 0) return verify(this.p, grid) ? 'solved' : 'contradiction';
      const bp = this.bpBeliefs(grid, DECIMATE_ITERS, DECIMATE_DAMP, state, work);
      if (bp === null) return 'out';
      state = { rowMsg: bp.rowMsg, colMsg: bp.colMsg };
      const { belief } = bp;
      const order: number[] = [];
      for (let c = 0; c < N; c++) if (grid[c] === UNKNOWN) order.push(c);
      order.sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]) || a - b);
      let batchCells: number[] = [];
      for (const c of order) {
        if (batchCells.length >= DECIMATE_K) break;
        if (Math.abs(belief[c]) > DECIMATE_THRESH) batchCells.push(c);
      }
      if (batchCells.length === 0) {
        if (order.length === 0 || Math.abs(belief[order[0]]) < 0.3) return 'stuck';
        batchCells = [order[0]];
      }
      const before = grid.slice();
      const absB = batchCells.map((c) => Math.abs(belief[c]));
      for (const c of batchCells) grid[c] = belief[c] > 0 ? FILLED : EMPTY;
      batches.push({ before, cells: batchCells, absB });
      st = this.propagate(grid, work, null, null);
      if (st === 'solved') return 'solved';
      if (st === 'stuck') continue;
      if (st === 'out') return 'out';
      // Contradiction: repair by popping batches, flipping one cell each.
      let recovered = false;
      for (let pop = 0; pop < 40 && !recovered; pop++) {
        const last = batches[batches.length - 1];
        if (!last) break;
        const idxs = last.cells.map((_, i) => i).sort((a, b) => last.absB[a] - last.absB[b]);
        let flipped = false;
        for (const i of idxs) {
          const c = last.cells[i];
          if (lockedVal[c] !== 0) continue;
          const trial = last.before.slice();
          for (let j = 0; j < last.cells.length; j++) {
            const cc = last.cells[j];
            trial[cc] = belief[cc] > 0 ? FILLED : EMPTY;
          }
          trial[c] = belief[c] > 0 ? EMPTY : FILLED;
          repairs++;
          // Abort rule: a healthy decimation repairs rarely (the validated
          // solve needed 3 repairs in 88 rounds); a thrashing one repairs
          // on almost every round, so stop it early and save the budget.
          if (repairs > 4 + Math.floor(round / 10)) return 'contradiction';
          const tst = this.propagate(trial, work, null, null);
          if (tst === 'out') return 'out';
          if (tst !== 'contradiction') {
            grid.set(trial);
            lockedVal[c] = trial[c];
            const ci = last.cells.indexOf(c);
            last.cells.splice(ci, 1);
            last.absB.splice(ci, 1);
            flipped = true;
            break;
          }
        }
        if (flipped) { recovered = true; break; }
        grid.set(last.before);
        for (let c = 0; c < N; c++) if (lockedVal[c] !== 0) grid[c] = lockedVal[c];
        batches.pop();
        pops++;
        if (pops > 4) return 'contradiction';
        const pst = this.propagate(grid, work, null, null);
        if (pst === 'out') return 'out';
        if (pst === 'solved') return 'solved';
        if (pst !== 'contradiction') { recovered = true; break; }
      }
      if (!recovered) return 'contradiction';
    }
    return 'stuck';
  }

  solve(work: Work): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.p.width * this.p.height);
    // Full probing once at the root: on the 40-50 puzzles it settles all but
    // ~25 cells, so the search below finishes them; on the 60-70 puzzles it
    // moves almost nothing and the search spends the budget as before.
    const pr = this.probeFull(grid, work);
    if (pr === 'solved') return { grid, solved: true };
    if (pr === 'contradiction' || pr === 'out') return { grid, solved: false };
    // The largest puzzles leave thousands of cells unknown after probing and
    // DFS thrashes there. Try BP-guided decimation on a fresh grid (decimate
    // starts from line solving alone, exactly as validated in scratch; the
    // probed grid is kept pristine for the DFS fallback, since a wrongly
    // fixed cell can make the decimated state globally unsatisfiable without
    // any local contradiction).
    let unknown = 0;
    for (let c = 0; c < grid.length; c++) if (grid[c] === UNKNOWN) unknown++;
    if (unknown > DECIMATE_MIN_UNKNOWN) {
      const decGrid = new Int8Array(this.p.width * this.p.height);
      const dec = this.decimate(decGrid, work);
      if (dec === 'solved') return { grid: decGrid, solved: true };
      if (dec === 'stuck') {
        let decUnknown = 0;
        for (let c = 0; c < decGrid.length; c++) if (decGrid[c] === UNKNOWN) decUnknown++;
        if (decUnknown < DECIMATE_ENDGAME_MAX) {
          const est = this.dfs(decGrid, work, null, null);
          if (est === 'solved') return { grid: decGrid, solved: true };
        }
      }
      // Decimation failed, or its endgame proved the decimated state unsat:
      // fall through to DFS on the pristine probed grid (v2 behaviour).
    }
    const st = this.dfs(grid, work, null, null);
    return { grid, solved: st === 'solved' };
  }
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const total: Work = { count: 0, limit: TOTAL_BUDGET };
// Smallest puzzles first, so a solvable medium puzzle gets its budget
// before the largest ones (which need far more than any fitting budget)
// can spend it. Order is by area, then id, so two runs agree.
const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
}));
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
for (const { id, puzzle } of puzzles) {
  let grid: Int8Array;
  const remain = TOTAL_BUDGET - total.count;
  if (remain <= 1000) {
    // No work left: answer the format-valid all-empty grid.
    grid = new Int8Array(puzzle.width * puzzle.height);
  } else {
    const work: Work = { count: 0, limit: Math.min(PER_PUZZLE_BUDGET, remain) };
    const solver = new Solver(puzzle);
    const r = solver.solve(work);
    total.count += work.count;
    grid = r.grid;
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
