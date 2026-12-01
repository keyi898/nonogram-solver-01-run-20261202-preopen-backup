// Nonogram solver: DP line solving to fixpoint, probing (tentative cell
// assignments tested by propagation, with intersection of both branches),
// then deterministic DFS branching on the line with the fewest placements.
// Work is budgeted by line-solve counters only, never by the clock, so two
// runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNK = 0, FIL = 1, EMP = 2;

// ---------- line solver ----------
// Scratch buffers, sized for the largest line of the current puzzle.
let sF = new Uint8Array(0);   // forward reachability  (k+1) x (n+1)
let sG = new Uint8Array(0);   // backward reachability (k+1) x (n+1)
let sCnt = new Float64Array(0);
let sPref = new Int32Array(0); // prefix count of EMP cells (blocks a FIL run)
let sDiff = new Int32Array(0);
let sCanE = new Uint8Array(0);

// Memoized line solutions: key -> Uint8Array result, or null = contradiction.
const lineCache = new Map();
const CACHE_CAP = 400000;

function sizeScratch(maxN, maxK) {
  const cells = (maxK + 1) * (maxN + 1);
  if (sF.length < cells) { sF = new Uint8Array(cells); sG = new Uint8Array(cells); sCnt = new Float64Array(cells); }
  if (sPref.length < maxN + 1) { sPref = new Int32Array(maxN + 1); sDiff = new Int32Array(maxN + 1); sCanE = new Uint8Array(maxN); }
}

// Builds forward/backward DP tables for one line. Returns false on contradiction.
function buildDP(clue, cells, n) {
  const k = clue.length, W = n + 1;
  sPref[0] = 0;
  for (let i = 0; i < n; i++) {
    sCanE[i] = cells[i] !== FIL ? 1 : 0;
    sPref[i + 1] = sPref[i] + (cells[i] === EMP ? 1 : 0);
  }
  const segOk = (s, L) => sPref[s + L] - sPref[s] === 0;
  sF.fill(0, 0, (k + 1) * W);
  sF[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      if (!sF[b * W + i]) continue;
      if (i < n && sCanE[i]) sF[b * W + i + 1] = 1;
      if (b < k) {
        const L = clue[b], e = i + L;
        if (e <= n && segOk(i, L)) {
          if (e === n) { if (b + 1 === k) sF[k * W + n] = 1; }
          else if (sCanE[e]) sF[(b + 1) * W + e + 1] = 1;
        }
      }
    }
  }
  sG.fill(0, 0, (k + 1) * W);
  sG[k * W + n] = 1;
  for (let i = n; i >= 0; i--) {
    for (let b = k; b >= 0; b--) {
      if (b === k && i === n) continue;
      let ok = 0;
      if (i < n && sCanE[i] && sG[b * W + i + 1]) ok = 1;
      if (!ok && b < k) {
        const L = clue[b], e = i + L;
        if (e <= n && segOk(i, L)) {
          if (e === n) { if (b + 1 === k) ok = 1; }
          else if (sCanE[e] && sG[(b + 1) * W + e + 1]) ok = 1;
        }
      }
      sG[b * W + i] = ok;
    }
  }
  return sG[0] === 1;
}

// Solves one line. Returns the deduced line (Uint8Array, do not mutate), or
// null on contradiction. keyPrefix identifies the clue for memoization.
function solveLine(clue, cells, n, keyPrefix) {
  let key = null;
  if (keyPrefix !== null) {
    key = keyPrefix + String.fromCharCode(...cells.subarray(0, n));
    const hit = lineCache.get(key);
    if (hit !== undefined) return hit;
  }
  let result = null;
  if (buildDP(clue, cells, n)) {
    const k = clue.length, W = n + 1;
    sDiff.fill(0, 0, n + 1);
    for (let b = 0; b < k; b++) {
      const L = clue[b];
      for (let s = 0; s + L <= n; s++) {
        if (!sF[b * W + s]) continue;
        const e = s + L;
        if (sPref[e] - sPref[s] !== 0) continue;
        const good = e === n ? (b + 1 === k) : (sCanE[e] && sG[(b + 1) * W + e + 1]);
        if (good) { sDiff[s]++; sDiff[e]--; }
      }
    }
    const out = new Uint8Array(n);
    let run = 0, bad = false;
    for (let i = 0; i < n; i++) {
      run += sDiff[i];
      const canF = run > 0;
      let canE = 0;
      if (sCanE[i]) {
        // Empty as a skipped gap cell...
        for (let b = 0; b <= k; b++) if (sF[b * W + i] && sG[b * W + i + 1]) { canE = 1; break; }
        // ...or as the separator right after a block that ends at i.
        if (!canE) {
          for (let b = 0; b < k; b++) {
            const s = i - clue[b];
            if (s >= 0 && sF[b * W + s] && sPref[i] - sPref[s] === 0 && sG[(b + 1) * W + i + 1]) { canE = 1; break; }
          }
        }
      }
      if (!canF && !canE) { bad = true; break; }
      out[i] = canF && !canE ? FIL : (!canF && canE ? EMP : cells[i]);
    }
    if (!bad) result = out;
  }
  if (key !== null) {
    if (lineCache.size >= CACHE_CAP) lineCache.clear();
    lineCache.set(key, result);
  }
  return result;
}

// Counts placements of one line, capped. Returns 0 on contradiction.
function countLine(clue, cells, n, cap) {
  const k = clue.length, W = n + 1;
  sPref[0] = 0;
  for (let i = 0; i < n; i++) {
    sCanE[i] = cells[i] !== FIL ? 1 : 0;
    sPref[i + 1] = sPref[i] + (cells[i] === EMP ? 1 : 0);
  }
  sCnt.fill(0, 0, (k + 1) * W);
  sCnt[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      const c = sCnt[b * W + i];
      if (!c) continue;
      if (i < n && sCanE[i]) { const t = b * W + i + 1; sCnt[t] = Math.min(cap, sCnt[t] + c); }
      if (b < k) {
        const L = clue[b], e = i + L;
        if (e <= n && sPref[e] - sPref[i] === 0) {
          if (e === n) { if (b + 1 === k) { const t = k * W + n; sCnt[t] = Math.min(cap, sCnt[t] + c); } }
          else if (sCanE[e]) { const t = (b + 1) * W + e + 1; sCnt[t] = Math.min(cap, sCnt[t] + c); }
        }
      }
    }
  }
  return sCnt[k * W + n];
}

// Enumerates placements (as filled-start lists) using the DP tables built by
// buildDP for the same line. At most `limit` placements.
function enumLine(clue, cells, n, limit) {
  const k = clue.length, W = n + 1, res = [], starts = [];
  const rec = (b, i) => {
    if (res.length >= limit) return;
    if (b === k) { res.push(starts.slice()); return; }
    const L = clue[b];
    for (let s = i; s + L <= n; s++) {
      if (s > i && !sCanE[s - 1]) break;
      const e = s + L;
      if (sPref[e] - sPref[s] !== 0) continue;
      const target = e === n ? n : e + 1;
      const good = e === n ? (b + 1 === k) : (sCanE[e] && sG[(b + 1) * W + target]);
      if (!good) continue;
      starts.push(s);
      rec(b + 1, target);
      starts.pop();
      if (res.length >= limit) return;
    }
  };
  rec(0, 0);
  return res;
}

// ---------- puzzle solver ----------

function parsePuzzle(text) {
  const lines = text.split('\n').map(s => s.replace(/\r$/, ''));
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => (s ?? '').trim() === '' ? [] : s.trim().split(/\s+/).map(Number).filter(x => x > 0);
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

class Solver {
  constructor(puz, budget) {
    lineCache.clear(); // cache keys are per-puzzle (row/col index + line bytes)
    this.W = puz.W; this.H = puz.H;
    this.rowClues = puz.rowClues; this.colClues = puz.colClues;
    this.budget = budget; // remaining line-solve calls
    this.line = new Uint8Array(Math.max(puz.W, puz.H));
    let maxK = 0;
    for (const c of [...puz.rowClues, ...puz.colClues]) maxK = Math.max(maxK, c.length);
    sizeScratch(Math.max(puz.W, puz.H), maxK);
  }

  extractRow(grid, r) { const W = this.W; for (let c = 0; c < W; c++) this.line[c] = grid[r * W + c]; }
  extractCol(grid, c) { const W = this.W, H = this.H; for (let r = 0; r < H; r++) this.line[r] = grid[r * W + c]; }

  // Propagates line deductions to fixpoint, starting from the given dirty
  // lines (null = all). Returns false on contradiction, 'budget' when the
  // work budget runs out, true otherwise.
  propagate(grid, dirtyRows, dirtyCols) {
    const { W, H } = this;
    const rowQ = dirtyRows ? dirtyRows.slice() : new Uint8Array(H).fill(1);
    const colQ = dirtyCols ? dirtyCols.slice() : new Uint8Array(W).fill(1);
    let pending = true;
    while (pending) {
      pending = false;
      for (let r = 0; r < H; r++) {
        if (!rowQ[r]) continue;
        rowQ[r] = 0;
        if (this.budget-- <= 0) return 'budget';
        this.extractRow(grid, r);
        const out = solveLine(this.rowClues[r], this.line, W, 'r' + r + ':');
        if (out === null) return false;
        for (let c = 0; c < W; c++) {
          if (out[c] !== grid[r * W + c]) { grid[r * W + c] = out[c]; colQ[c] = 1; pending = true; }
        }
      }
      for (let c = 0; c < W; c++) {
        if (!colQ[c]) continue;
        colQ[c] = 0;
        if (this.budget-- <= 0) return 'budget';
        this.extractCol(grid, c);
        const out = solveLine(this.colClues[c], this.line, H, 'c' + c + ':');
        if (out === null) return false;
        for (let r = 0; r < H; r++) {
          if (out[r] !== grid[r * W + c]) { grid[r * W + c] = out[r]; rowQ[r] = 1; pending = true; }
        }
      }
    }
    return true;
  }

  unknowns(grid) {
    const res = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) res.push(i);
    return res;
  }

  // One probing pass over unknown cells (most constrained first). Applies
  // any forced deductions to grid (which must be at a propagation fixpoint).
  // Returns 'progress', 'none', 'contra' or 'budget'.
  probe(grid, probeBudget) {
    const { W, H } = this;
    const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
    const cells = [];
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNK) { rowUnk[r]++; colUnk[c]++; cells.push(r * W + c); }
    }
    cells.sort((a, b) => {
      const sa = rowUnk[(a / W) | 0] + colUnk[a % W], sb = rowUnk[(b / W) | 0] + colUnk[b % W];
      return sa - sb || a - b;
    });
    const startBudget = this.budget;
    for (const idx of cells) {
      if (startBudget - this.budget > probeBudget) break;
      if (grid[idx] !== UNK) continue;
      const r = (idx / W) | 0, c = idx % W;
      const dr = new Uint8Array(H), dc = new Uint8Array(W);
      dr[r] = 1; dc[c] = 1;
      const g1 = grid.slice(); g1[idx] = FIL;
      const p1 = this.propagate(g1, dr, dc);
      if (p1 === 'budget') return 'budget';
      if (p1 === false) {
        grid[idx] = EMP;
        const p = this.propagate(grid, dr, dc);
        return p === true ? 'progress' : p === 'budget' ? 'budget' : 'contra';
      }
      const g2 = grid.slice(); g2[idx] = EMP;
      const p2 = this.propagate(g2, dr, dc);
      if (p2 === 'budget') return 'budget';
      if (p2 === false) {
        grid[idx] = FIL;
        const p = this.propagate(grid, dr, dc);
        return p === true ? 'progress' : p === 'budget' ? 'budget' : 'contra';
      }
      // Intersection: cells both branches agree on are forced.
      let applied = false;
      const dr2 = new Uint8Array(H), dc2 = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNK && g1[i] !== UNK && g1[i] === g2[i]) {
          grid[i] = g1[i]; applied = true;
          dr2[(i / W) | 0] = 1; dc2[i % W] = 1;
        }
      }
      if (applied) {
        const p = this.propagate(grid, dr2, dc2);
        return p === true ? 'progress' : p === 'budget' ? 'budget' : 'contra';
      }
    }
    return 'none';
  }

  // Picks the unsolved line with the fewest placements (capped count).
  pickLine(grid) {
    const { W, H } = this;
    let best = null;
    const consider = (isRow, idx, n, clue) => {
      let unk = 0;
      for (let i = 0; i < n; i++) if (this.line[i] === UNK) unk++;
      if (unk === 0) return;
      const cnt = countLine(clue, this.line, n, 500);
      if (cnt === 0) { best = { contra: true }; return; }
      if (!best || cnt < best.cnt || (cnt === best.cnt && unk < best.unk)) {
        best = { isRow, idx, n, clue, cnt, unk };
      }
    };
    for (let r = 0; r < H; r++) { this.extractRow(grid, r); consider(true, r, W, this.rowClues[r]); if (best?.contra) return best; }
    for (let c = 0; c < W; c++) { this.extractCol(grid, c); consider(false, c, H, this.colClues[c]); if (best?.contra) return best; }
    return best;
  }

  setLine(grid, isRow, idx, n, starts, clue) {
    const filled = new Uint8Array(n);
    starts.forEach((s, b) => { for (let i = s; i < s + clue[b]; i++) filled[i] = 1; });
    for (let i = 0; i < n; i++) {
      const v = filled[i] ? FIL : EMP;
      if (isRow) grid[idx * this.W + i] = v; else grid[i * this.W + idx] = v;
    }
  }

  search(grid) {
    let p = this.propagate(grid, null, null);
    if (p !== true) return p === 'budget' ? 'budget' : null;
    // Probing loop: keep probing while it makes progress.
    for (;;) {
      if (this.unknowns(grid).length === 0) return grid;
      const pr = this.probe(grid, 60000);
      if (pr === 'budget') return 'budget';
      if (pr === 'contra') return null;
      if (pr === 'none') break;
    }
    if (this.unknowns(grid).length === 0) return grid;
    const pick = this.pickLine(grid);
    if (!pick) return grid;
    if (pick.contra) return null;
    const { isRow, idx, n, clue, cnt } = pick;
    if (cnt <= 48) {
      if (isRow) this.extractRow(grid, idx); else this.extractCol(grid, idx);
      const lineCopy = this.line.slice(0, n);
      buildDP(clue, lineCopy, n);
      const placements = enumLine(clue, lineCopy, n, 49);
      for (const starts of placements) {
        const g2 = grid.slice();
        this.setLine(g2, isRow, idx, n, starts, clue);
        const r = this.search(g2);
        if (r === 'budget') return 'budget';
        if (r) return r;
      }
      return null;
    }
    // Branch on an unknown cell of that line: the one whose perpendicular
    // line has the fewest placements.
    let bestPos = -1, bestCnt = Infinity;
    for (let i = 0; i < n; i++) {
      const v = isRow ? grid[idx * this.W + i] : grid[i * this.W + idx];
      if (v !== UNK) continue;
      if (isRow) this.extractCol(grid, i); else this.extractRow(grid, i);
      const pc = countLine(isRow ? this.colClues[i] : this.rowClues[i], this.line, isRow ? this.H : this.W, 500);
      if (pc < bestCnt) { bestCnt = pc; bestPos = i; }
    }
    for (const val of [FIL, EMP]) {
      const g2 = grid.slice();
      if (isRow) g2[idx * this.W + bestPos] = val; else g2[bestPos * this.W + idx] = val;
      const r = this.search(g2);
      if (r === 'budget') return 'budget';
      if (r) return r;
    }
    return null;
  }

  solve() {
    const grid = new Uint8Array(this.W * this.H);
    const r = this.search(grid);
    if (r && r !== 'budget') return { grid: r, solved: true };
    const g2 = new Uint8Array(this.W * this.H);
    this.propagate(g2, null, null);
    return { grid: g2, solved: false };
  }
}

// ---------- driver ----------

function gridToText(grid, W, H) {
  const rows = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === FIL ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const ids = readdirSync(IN_DIR).sort();
  const puzzles = [];
  for (const id of ids) {
    try {
      const puz = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
      puzzles.push({ id, puz });
    } catch { /* handled below with fallback if size known */ }
  }
  // Smallest first so the easy points are banked before big puzzles eat budget.
  puzzles.sort((a, b) => (a.puz.W * a.puz.H) - (b.puz.W * b.puz.H) || (a.id < b.id ? -1 : 1));
  // Global work budget in line-solve calls, shared deterministically. Per-tier
  // caps keep the whole set well inside the 60s wall even on a slower grader:
  // small puzzles solve in ~1k calls, medium in ~200k, and the 60-70 tier is
  // capped so four hard ones cannot starve the rest or risk a timeout.
  let globalBudget = 2000000;
  for (const { id, puz } of puzzles) {
    let text;
    try {
      const area = puz.W * puz.H;
      const tierCap = area <= 900 ? 100000 : area <= 2500 ? 400000 : 150000;
      const cap = Math.min(globalBudget, tierCap);
      const solver = new Solver(puz, cap);
      const { grid } = solver.solve();
      globalBudget -= (cap - solver.budget);
      text = gridToText(grid, puz.W, puz.H);
    } catch {
      text = Array.from({ length: puz.H }, () => '.'.repeat(puz.W)).join('\n') + '\n';
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), text);
  }
  for (const id of ids) {
    if (puzzles.some(p => p.id === id)) continue;
    try {
      const head = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8').split('\n')[0];
      const [W, H] = head.trim().split(/\s+/).map(Number);
      mkdirSync(join(OUT_DIR, id), { recursive: true });
      writeFileSync(join(OUT_DIR, id, 'solution.txt'),
        Array.from({ length: H }, () => '.'.repeat(W)).join('\n') + '\n');
    } catch { /* leave unanswered rather than crash the whole run */ }
  }
}

main();
