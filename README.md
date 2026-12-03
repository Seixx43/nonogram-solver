# Nonogram solver

A nonogram (paint-by-numbers) solver in TypeScript, Node 22, no dependencies.

## Run

```
node main.ts
```

It reads every puzzle in `/input/<id>/puzzle.txt` (ids `i001`–`i010` in a
set) and writes `/output/<id>/solution.txt`: one line per row, exactly the
puzzle's width of `#` (filled) or `.` (empty), with a newline after each
line. A puzzle it cannot finish in its work budget is answered with the
propagated partial grid (unknown cells empty), which is in format.

## How it works

- **Exact line solving** by forward/backward dynamic programming over the
  block placements of each row and column: every placement consistent with
  the known cells is considered, and the cells all placements agree on are
  forced. Lines are solved again and again until nothing changes.
- **Placement probing**: when line solving stalls, the solver takes the
  line with the fewest consistent placements and tries each placement with
  propagation. Placements that contradict are dropped; a single survivor is
  forced; cells every survivor agrees on are forced.
- **Cell probing**: when no line branches cheaply, the unknown cells of the
  most constrained line are tried both ways with propagation.
- **Depth-first search** over the surviving placements (or, failing that,
  over a cell of the most constrained line), trying the likelier value
  first by the branch line's placement marginals.
- **Determinism**: the search is budgeted by work (line solves and
  placements counted), never by wall-clock time, so two runs of the program
  write the same bytes. It reads nothing but its input directory, and it
  needs no network.

## Files

- `main.ts` — the whole solver.
- `LICENSE` — MIT licence.
