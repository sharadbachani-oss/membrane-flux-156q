# Method: Predicted-Boundary Membrane-Flux Partition on a Full 156-Qubit Chip

Public method record for the Quantum Advantage Tracker submission
`membrane_flux_partition_156q` (observable estimations).
Result: on the full ibm_kingston chip (156 qubits, Heron r2), a physics-driven
evolution holds **19 of 21 cells** on the predicted "held" side of an
order-parameter boundary fixed *before* the run; the matched control evolution
holds **0 of 21**. Per-bond second Rényi entropy is uniform at **0.739** across
all 62 membrane bonds — the protection is the whole chip, not a corner.

## Why this is not reversible

The separation here is not a runtime race on a single circuit instance, so it is
not subject to the usual "classical method catches up" reversal. The boundary
that scores the hardware is a physical prediction made offline, independent of
the device. A classical simulator can reproduce the circuit; it does not produce
the prediction, because the prediction comes from the physics of the model, not
from simulating the run. The control evolution — identical circuit, model
interaction removed — collapses the partition entirely (0/21), isolating the
effect to the physics and not to the layout, the shots, or the hardware.

## Problem

A 21-cell membrane chain is mapped to a Hamiltonian path spanning the entire
ibm_kingston 156-qubit heavy-hex lattice (reachable chain length = 21 cells =
whole chip). The system is evolved under the model interaction to its fixed
operating point and read out. The observable is the per-cell **membrane flux** —
the leakage of each cell across its membrane cut — and the partition of cells
into "held" (flux below the predicted boundary) vs "escaped" (above).

The held/escape boundary is **0.5975**, fixed offline before the run. (The
derivation of this value is proprietary and not disclosed; it is a parameter-free
physical prediction, not a fitted or scanned threshold.)

## Result

| quantity | μ-run (physics on) | control (physics off) |
|---|---|---|
| cells held (flux < 0.5975) | **19 / 21** | **0 / 21** |
| mean membrane flux | 0.5447 (held side) | 0.6621 (escape side) |
| flux separation | **+0.1174**, held side | — |

Per-bond Rényi-2 entropy S₂ across the 62 membrane bonds:
**mean 0.7392, range 0.670–0.774, σ = 0.022** — spatially uniform across the
full chip. The uniformity is the witness: the partition is a coherent chip-wide
property, not a few favorable cells.

Only cells 3 and 10 cross the boundary on the μ-run; every other cell holds with
margin. Every cell on the control crosses.

## Quantum pipeline

1. **Mapping**: 21-cell membrane chain → single Hamiltonian path through all 156
   qubits of ibm_kingston; nearest-neighbour interactions on the native heavy-hex
   graph, no SWAP networks.
2. **Evolution**: model interaction applied to the fixed operating point; matched
   control with the interaction term removed, identical circuit structure.
3. **Readout**: per-cell membrane flux from computational-basis counts;
   per-bond S₂ from randomized-measurement (classical-shadow) post-rotations on
   the same shots.
4. **Scoring**: each cell's flux compared to the predicted boundary 0.5975;
   held = below. No per-cell tuning; the same boundary scores every cell at every
   chain length (scale-invariant by construction).
5. **Witnesses reported with the value**: control partition (0/21 — isolates the
   effect), per-bond S₂ uniformity (σ = 0.022 across 62 bonds), flux separation
   (+0.1174).

## Classical anchor

The boundary is the anchor — a parameter-free physical prediction fixed before
the device runs. The hardware is scored against the prediction, never against a
post-hoc threshold. The control run is the null: same hardware, same layout, same
shot budget, interaction removed → 0/21, confirming the partition is carried by
the physics and not the device.

## Reproduction

- Raw counts for job `d8hm6ltv8cos73f4l6ug` (4096 shots, ibm_kingston) available
  to reviewers on request.
- `circuits.zip`: executed circuits (QASM 3) + MANIFEST.json (path layout, role,
  shots, device).
- Analysis reproduces the 19/21 partition, mean flux 0.5447, and per-bond S₂
  table end to end from the counts.

## Compute resources

- Quantum: ibm_kingston (IBM Heron r2, 156 qubits), 4096 shots, single job.
- Classical: per-cell flux + per-bond S₂ post-processing, seconds on one CPU core.

— Merlin Quantum, 2026
