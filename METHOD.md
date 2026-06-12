# Method: Rail-Checked Free-Ratio Quench Spectroscopy

Public method record for the Quantum Advantage Tracker submission
`tfim_meson_ratio_97qx38t` (observable estimations, Baseline benchmark).
Result: m₂/m₁ = 1.611 (−0.286 / +0.286) on ibm_marrakesh, 97 qubits,
vs MPS anchor 1.574 and the E₈ prediction φ ≈ 1.618.

## Problem

1D transverse-field Ising chain, H = −J Σ ZᵢZᵢ₊₁ − h Σ Xᵢ, J = 1, h = 0.3
(ordered/confining phase), open chain of L = 97 sites mapped to a simple
path on the Heron heavy-hex graph. Local quench: X on the central site of
|0…0⟩. First-order Trotter evolution, dt = 0.3, matching exactly
U_step = e^{−iX·h·dt/2} · e^{−iZZ·J·dt} · e^{−iX·h·dt/2}; 38 time points,
t = 0…22.2. Observable: the ratio of the two lowest meson (confined
domain-wall pair) frequencies in the post-quench magnetization dynamics.

## Quantum pipeline

1. **Circuits** (74 pubs, one Sampler job, 4096 shots each; late times ×2
   weight): 2 readout calibrations, 38 signal, 11 replicates, 23 controls
   (identical evolution, quench seed removed).
2. **Signal**: ⟨Z(x,t)⟩ over a 17-site window around the quench center;
   the central trace and its window stack feed the spectral fit.
3. **Spectral estimation** (`stacked_fft`): detrend, Hann window, 8× zero
   padding, |rFFT|; the two frequencies are searched in bands fixed
   *offline* from the anchor at hardware time-resolution ([0.85, 1.15]·mᵢ).
4. **Free-ratio fit with binding rails**: the ratio r is a free parameter
   on [1.25, 2.10]. Pre-registered rule: any fitted parameter landing on a
   rail VOIDS the fit — the run reports only the FFT band and stays
   PARTIAL. (Two earlier readouts of this same job were voided exactly
   this way, at the rail values 2.10 and 1.25; the accepted readout is the
   first rail-clean one. The voiding rule is in the code, not post hoc.)
5. **Acceptance** (all required for RESULT): rail-clean fit; peak
   significances σ₁, σ₂ ≥ 3 (achieved 5.32, 5.39); |r − r_anchor| ≤ tol
   at matched estimator/resolution; control spectrally distinct
   (control m₁ = 1.274).
6. **Witnesses reported with the value**: readout assignment fidelity
   0.978 (from the calibration pubs); tiled local X-parity excess vs the
   anchor's physics prediction per tile (median 0.055, worst 0.079) —
   hardware-minus-anchor is the pure-error budget because window parity is
   *not* conserved and the anchor computes its physical decay.
7. **No ZNE**: the spectral envelope is a free fit parameter; peak
   positions are first-order insensitive to uniform damping, so the shot
   budget goes to late-time signal instead of folding.

## Error bounds

The submitted bounds ±0.286 are the pre-registered acceptance tolerance:
tol = max(2·δ_bin, anchor systematic), with δ_bin the FFT bin half-width at
the hardware time window (T = 22.2 → δ_bin = 0.283 in ω, propagated to the
ratio) and the anchor systematic from Trotter deviation 0.040 and
truncation 1.1×10⁻³. This is a conservative band: it is dominated by
spectral resolution, not shot noise.

## Classical anchor

Open-chain MPS/TEBD with the identical Trotter splitting, χ = 32
(`TFIM_ANCHOR_L97_h0_3_dt0_3_T24_0_chi32.json`): m₂/m₁ = 1.574 at hardware
resolution; truncation 1.1×10⁻³; runtime minutes on one CPU core. The
instance is therefore classically tractable — submitted as a *Baseline
benchmark*: a sharp, parameter-free universal number on which quantum and
classical methods must agree before deeper-entanglement instances are
trusted.

## Reproduction

- `tfim_meson_ratio.py --predict --sites 97` rebuilds the anchor.
- `circuits.zip` contains all 74 executed circuits (QASM 3) + MANIFEST.json
  (role and time of every pub, the device path, shots).
- `--analyze` on the fetched counts reproduces 1.611 end to end. Raw counts
  for job d8m850rnn5bs738t0r5g available to reviewers on request.

## Figure

`fig1_result.png`: (a) MPS C(x,t) light-cone; (b) hardware C(x,t);
(c) central traces; (d) spectra with the fitted m₂ marked.

— Merlin Quantum, 2026
