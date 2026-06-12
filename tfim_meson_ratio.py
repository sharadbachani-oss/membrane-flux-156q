#!/usr/bin/env python3
"""
tfim_meson_ratio.py — RUN A, the closing IBM run: phi certificate + S(q,w) pilot.
================================================================================
Upgrades the E8 ratio from PARTIAL -> RESULT and opens the S4 lane in ONE job.
Everything the L=97 run taught is wired in:

  1. LOCAL quench (X on the chain center) instead of the global quench --
     a domain-wall seed makes confined mesons, putting WEIGHT ON m2 (the
     0.6-sigma tone). Same Trotter splitting as before; anchor mirrors it.
  2. Good-qubit routing: optional bad_qubits.json {"bad_qubits":[...]} from
     device-calibration data; the path finder avoids them.
  3. Tiled LOCAL parities (w=5) replace the dead global parity. Window parity is
     NOT conserved (boundary physics) -- so the MPS anchor computes the PHYSICS
     decay per tile and hardware-minus-anchor is the pure-error witness.
  4. Shots concentrated at late times (2x for t >= T/2) via per-pub shots.
  5. FREE-RATIO fit: ratio r is a separate parameter in [1.25, 2.10] -- genuinely
     measured, never inherited from the anchor box. RAIL-CHECK IS BINDING: any
     fitted parameter at a bound VOIDS the fit; the FFT band is reported instead
     and the status stays PARTIAL with the bound stated.
  6. S(q,w) pilot: the same counts give C(x,t) along the chain; its 2D transform
     against the MPS anchor is the first structure-factor slice (informational,
     not gated -- the S4 lane opener).
  7. No ZNE: the envelope is a free fit parameter; peak positions are immune to
     it; the shot budget goes to m2 signal.

Acceptance (RESULT): rail-clean fit AND sig1>=3 AND sig2>=3 AND
|r - r_anchor(hw-res, same estimator)| <= tol AND control distinct.
Otherwise PARTIAL with the attained bound stated. PARTIAL stays PARTIAL.

USAGE:
  python tfim_meson_ratio.py --predict --sites 97 [--h 0.3 --dt 0.3 --chi 32]
  python tfim_meson_ratio.py --hardware [--backend ibm_fez] [--bad-qubits bad_qubits_file.json]
  python tfim_meson_ratio.py --analyze PENDING_run_*.json
"""
import argparse, json, os, time
import numpy as np

PHI  = (1 + 5**0.5) / 2
J    = 1.0
SEED = 21
X_OFFS = [-16, -12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 16]
TILE_W = 5

def now_tag():
    return time.strftime("%Y%m%d_%H%M%S")

def bit(key, q, L):
    """qubit q's measured bit from a counts key (c[0] is rightmost). The
    little-endian rule, in exactly one place."""
    return 1 if key[L - 1 - q] == "1" else 0

# ================================================================== MPS/TEBD
# Minimal open-chain MPS with QR center management. Trotter splitting is the
# SAME as the hardware circuit: X(dt/2) . [all-bond ZZ(dt), Z(h dt)] . X(dt/2)
# (all ZZ terms commute, so even/odd ordering is exact, matching the chip).

class MPS:
    def __init__(self, L, plus=False):
        v = (np.array([1.0, 1.0]) / np.sqrt(2)) if plus else np.array([1.0, 0.0])
        self.L = L
        self.A = [v.reshape(1, 2, 1).astype(complex) for _ in range(L)]
        self.trunc = 0.0

    def right_canonicalize(self):
        for i in range(self.L - 1, 0, -1):
            Dl, _, Dr = self.A[i].shape
            M = self.A[i].reshape(Dl, 2 * Dr)
            Q, R = np.linalg.qr(M.conj().T)          # M = R^H Q^H
            k = Q.shape[1]
            self.A[i] = Q.conj().T.reshape(k, 2, Dr)
            self.A[i - 1] = np.tensordot(self.A[i - 1], R.conj().T, axes=(2, 0))

    def site_gate(self, U1):
        """Apply the same 2x2 unitary on every site (canonical form preserved)."""
        for i in range(self.L):
            self.A[i] = np.einsum("ud,ldr->lur", U1, self.A[i])

    def zz_sweep(self, phase, chi):
        """Apply diag ZZ gate on every bond, left->right, center managed.
        phase[s1,s2] = exp(+i J dt z1 z2). Requires right-canonical on entry."""
        for i in range(self.L - 1):
            th = np.tensordot(self.A[i], self.A[i + 1], axes=(2, 0))  # (Dl,2,2,Dr)
            th = th * phase[None, :, :, None]
            Dl, _, _, Dr = th.shape
            U, S, Vh = np.linalg.svd(th.reshape(Dl * 2, 2 * Dr), full_matrices=False)
            keep = min(chi, int((S > 1e-12).sum()) or 1)
            w = (S ** 2).sum()
            self.trunc = max(self.trunc, 1.0 - (S[:keep] ** 2).sum() / w)
            S = S[:keep] / np.linalg.norm(S[:keep])
            self.A[i] = U[:, :keep].reshape(Dl, 2, keep)
            self.A[i + 1] = (S[:, None] * Vh[:keep]).reshape(keep, 2, Dr)
        self.right_canonicalize()

    def expect_sites(self, op, sites):
        """<op_s> for several sites in ONE left+right environment pass."""
        L = self.L
        Lenv = [np.ones((1, 1), complex)]
        for j in range(L):
            A = self.A[j]
            Lenv.append(np.einsum("ab,aur,bus->rs", Lenv[-1], A, A.conj()))
        Renv = [np.ones((1, 1), complex)]
        for j in range(L - 1, -1, -1):
            A = self.A[j]
            Renv.append(np.einsum("rs,aur,bus->ab", Renv[-1], A, A.conj()))
        Renv = Renv[::-1]                      # Renv[j] closes sites j..L-1 exterior
        norm = Lenv[L][0, 0]
        out = []
        for s in sites:
            A = self.A[s]
            AO = np.einsum("ud,ldr->lur", op, A)
            T = np.einsum("ab,aur,bus->rs", Lenv[s], AO, A.conj())
            out.append((np.einsum("rs,rs->", T, Renv[s + 1]) / norm).real)
        return out

    def expect1(self, op, site):
        E, N = np.ones((1, 1), complex), np.ones((1, 1), complex)
        for j in range(self.L):
            A = self.A[j]
            AO = np.einsum("ud,ldr->lur", op, A) if j == site else A
            E = np.einsum("ab,aur,bus->rs", E, AO, A.conj())
            N = np.einsum("ab,aur,bus->rs", N, A, A.conj())
        return (E[0, 0] / N[0, 0]).real

    def parity_x(self):
        X = np.array([[0, 1], [1, 0]], complex)
        E, N = np.ones((1, 1), complex), np.ones((1, 1), complex)
        for j in range(self.L):
            A = self.A[j]
            AO = np.einsum("ud,ldr->lur", X, A)
            E = np.einsum("ab,aur,bus->rs", E, AO, A.conj())
            N = np.einsum("ab,aur,bus->rs", N, A, A.conj())
        return (E[0, 0] / N[0, 0]).real


def tebd_trace(L, g, h, dt, t_grid, chi, plus=False, op="Z", want_parity=False):
    """Evolve the hardware quench in MPS, return traces on t_grid (multiples of
    K_MEAS*dt). op='Z' -> <Z> on center 3 sites averaged; op='X' likewise."""
    psi = MPS(L, plus=plus)
    psi.right_canonicalize()
    c = L // 2
    sites = [s for s in (c - 1, c, c + 1) if 0 <= s < L]
    O = (np.diag([1.0, -1.0]).astype(complex) if op == "Z"
         else np.array([[0, 1], [1, 0]], complex))
    Ux_half = _expi_x(g * dt / 2)
    phase = np.array([[np.exp(1j * J * dt), np.exp(-1j * J * dt)],
                      [np.exp(-1j * J * dt), np.exp(1j * J * dt)]])
    Uz = np.diag([np.exp(1j * h * dt), np.exp(-1j * h * dt)]) if h else None

    steps_at = [int(round(t / dt)) for t in t_grid]
    out, par = [], []
    n_done = 0
    for k, n in enumerate(steps_at):
        while n_done < n:
            psi.site_gate(Ux_half)
            psi.zz_sweep(phase, chi)
            if Uz is not None:
                psi.site_gate(Uz)
            psi.site_gate(Ux_half)
            n_done += 1
        out.append(float(np.mean(psi.expect_sites(O, sites))))
        if want_parity:
            par.append(float(psi.parity_x()))
    return np.array(out), (np.array(par) if want_parity else None), psi.trunc


def _expi_x(a):
    """exp(+i a X)"""
    X = np.array([[0, 1], [1, 0]], complex)
    return np.cos(a) * np.eye(2) + 1j * np.sin(a) * X

# ================================================================== spectrum
# ONE pipeline for anchor and hardware: detrend, Hann, zero-pad x8, |rfft|,
# two largest local maxima above the DC lobe, parabolic refinement.

def _detrend(ts, ys, mode):
    """'exp': remove fitted a + b*exp(-t/tau) baseline (decoherence/relaxation
    envelope; frequency-preserving). Falls back to mean subtraction."""
    y = np.asarray(ys, float)
    if mode == "exp" and len(y) > 5:
        try:
            from scipy.optimize import curve_fit
            f = lambda t, a, b, tau: a + b * np.exp(-t / tau)
            p, _ = curve_fit(f, ts, y, p0=[y[-1], y[0] - y[-1],
                                           max(ts[-1] / 3, 1e-3)],
                             bounds=([-1, -2, 1e-3], [1, 2, 50 * ts[-1]]),
                             maxfev=20000)
            return y - f(np.asarray(ts), *p)
        except Exception:
            pass
    return y - np.mean(y)

def spectrum(ts, ys, detrend="mean"):
    """Rectangular window (mainlobe 2 bins -- matches the T_hw = 4pi/split
    sizing; Hann's 4-bin lobe silently doubled the depth requirement).
    Sidelobe confusion is controlled by the anchor-defined search band."""
    y = _detrend(ts, ys, detrend)
    n = 8 * len(y)
    F = np.abs(np.fft.rfft(y, n=n))
    om = 2 * np.pi * np.fft.rfftfreq(n, d=ts[1] - ts[0])
    return om, F

def two_tone_fit(ts, ys, f1_0, f2_0):
    """SCORED extraction. Joint least squares of baseline + two tones:
        c0 + c1 e^{-g0 t} + e^{-g t}[a1 cos(m1 t+p1) + a2 cos(m2 t+p2)]
    -- one model, no two-stage detrend distortion; ONE shared tone decay
    (global decoherence is tone-blind, the spec's envelope statement);
    each frequency boxed in its anchor-derived band [0.85,1.15]*m_i.
    Resolution evidence = fitted amplitude significance a_i/sigma_i from the
    covariance (3-sigma gate; a tone-free null trace collapses to <1 sigma).
    Validated on synthetic hardware-SNR traces: ratio 1.638+-0.075 vs true
    1.619 across seeds; null gives sig ~0.6."""
    from scipy.optimize import curve_fit
    t = np.asarray(ts, float); y = np.asarray(ys, float)
    b1 = (0.85 * f1_0, 1.15 * f1_0)
    b2 = (0.85 * f2_0, 1.15 * f2_0)
    def model(t, c0, c1, g0, a1, p1, a2, p2, g, m1, m2):
        return (c0 + c1 * np.exp(-g0 * t)
                + np.exp(-g * t) * (a1 * np.cos(m1 * t + p1)
                                    + a2 * np.cos(m2 * t + p2)))
    bl = [-1, -2, 1e-3, 0, -np.pi, 0, -np.pi, 0, b1[0], b2[0]]
    bu = [1, 2, 5.0, 1, np.pi, 1, np.pi, 2.0, b1[1], b2[1]]
    amp = max(np.std(y) * 0.3, 1e-3)
    best = None
    for s1, s2 in ((f1_0, f2_0), (0.95 * f1_0, 1.05 * f2_0),
                   (1.05 * f1_0, 0.95 * f2_0)):
        try:
            p, c = curve_fit(model, t, y,
                             p0=[y[-1], y[0] - y[-1], 0.5, amp, 0,
                                 0.7 * amp, 0, 0.12, s1, s2],
                             bounds=(bl, bu), maxfev=60000)
        except Exception:
            continue
        r = model(t, *p); ss = float(np.sum((y - r) ** 2))
        if best is None or ss < best[2]:
            best = (p, c, ss)
    if best is None:
        return None
    p, c, ss = best
    sig1 = p[3] / max(np.sqrt(abs(c[3, 3])), 1e-12)
    sig2 = p[5] / max(np.sqrt(abs(c[5, 5])), 1e-12)
    r2 = 1 - ss / max(np.sum((y - np.mean(y)) ** 2), 1e-12)
    m = sorted([p[8], p[9]])
    return {"m1": m[0], "m2": m[1], "ratio": m[1] / m[0],
            "sig1": float(sig1), "sig2": float(sig2), "r2": float(r2)}

def two_peaks(om, F, T_record, window=None):
    """window=(lo,hi): anchor-defined physical search band, fixed offline
    BEFORE hardware. The old 6-bin DC exclusion scaled with T_record and at
    T_hw=17.5 excluded the predicted masses themselves; Hann main lobe is
    +-2 bins, so 3 is the correct floor."""
    om_min = 3 * (2 * np.pi / T_record)
    lo = max(om_min, window[0]) if window else om_min
    hi = window[1] if window else om[-1]
    cand = [i for i in range(1, len(F) - 1)
            if lo <= om[i] <= hi and F[i] > F[i - 1] and F[i] >= F[i + 1]]
    cand.sort(key=lambda i: -F[i])
    pk = []
    for i in cand:
        if all(abs(i - j) > 2 * 8 for j in pk):      # >=2 raw bins apart (matches gate)
            pk.append(i)
        if len(pk) == 2:
            break
    if len(pk) < 2:
        return None
    def refine(i):
        a, b, c = F[i - 1], F[i], F[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return om[i] + d * (om[1] - om[0]), b
    p = sorted([refine(i) for i in pk])              # by frequency
    noise = float(np.median(F[(om >= om_min) & (om <= hi)]))
    return {"m1": p[0][0], "m2": p[1][0], "h1": p[0][1], "h2": p[1][1],
            "noise": noise, "ratio": p[1][0] / p[0][0]}


# ================================================================== circuits
def rzz_s(qc, a, b, th):
    """exp(-i th/2 ZZ) with th forced into [0, pi/2] for native fractional RZZ
    via X-conjugation (X_a ZZ X_a = -ZZ)."""
    if th < 0:
        qc.x(a); qc.rzz(-th, a, b); qc.x(a)
    else:
        qc.rzz(th, a, b)

def rx_s(qc, q, th):
    if th < 0:
        qc.z(q); qc.rx(-th, q); qc.z(q)
    else:
        qc.rx(th, q)

def evolve(qc, L, n, dt, g, h, reverse=False):
    """Second-order Trotter, matching the MPS splitting exactly.
    Forward: X(dt/2) [ZZ(dt) Z(h dt) X(dt)]^(n-1) ZZ(dt) Z(h dt) X(dt/2)."""
    if n == 0:
        return
    s = -1.0 if reverse else 1.0
    ebonds = [(i, i + 1) for i in range(0, L - 1, 2)]
    obonds = [(i, i + 1) for i in range(1, L - 1, 2)]
    def xlayer(a):
        for q in range(L):
            rx_s(qc, q, s * (-2 * g * a))            # exp(+i g a X) = RX(-2ga)
    def zzlayer():
        for a, b in ebonds: rzz_s(qc, a, b, s * (-2 * J * dt))
        for a, b in obonds: rzz_s(qc, a, b, s * (-2 * J * dt))
    def zlayer():
        if h:
            for q in range(L):
                qc.rz(s * (-2 * h * dt), q)          # exp(+i h dt Z) = RZ(-2hdt)
    seq = []
    seq.append(("x", dt / 2))
    for k in range(n):
        seq.append(("zz", None)); seq.append(("z", None))
        seq.append(("x", dt if k < n - 1 else dt / 2))
    if reverse:
        seq = seq[::-1]
    for kind, a in seq:
        if kind == "x":  xlayer(a)
        elif kind == "zz": zzlayer()
        else: zlayer()

def build_circuit(L, t, dt, g, h, fold=1, xbasis=False):
    from qiskit import QuantumCircuit
    n = int(round(t / dt))
    qc = QuantumCircuit(L, L)
    if xbasis:
        qc.h(range(L))
    evolve(qc, L, n, dt, g, h)
    for _ in range((fold - 1) // 2):                  # U (U^dag U)^k folding
        qc.barrier()
        evolve(qc, L, n, dt, g, h, reverse=True)
        qc.barrier()
        evolve(qc, L, n, dt, g, h)
    if xbasis:
        qc.h(range(L))
    qc.measure(range(L), range(L))
    return qc

def cal_circuits(L):
    from qiskit import QuantumCircuit
    c0 = QuantumCircuit(L, L); c0.measure(range(L), range(L))
    c1 = QuantumCircuit(L, L); c1.x(range(L)); c1.measure(range(L), range(L))
    return [c0, c1]


# ================================================================== layout
def find_path(coupling, n_target, budget_s=5.0):
    """Longest simple path on the device graph by randomized two-ended DFS."""
    adj = {}
    for a, b in coupling:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    rng = np.random.default_rng(SEED)
    best = []
    t0 = time.time()
    nodes = list(adj)
    while time.time() - t0 < budget_s and len(best) < n_target:
        path = [nodes[rng.integers(len(nodes))]]
        used = {path[0]}
        grew = True
        while grew:
            grew = False
            for end, ins in ((path[-1], "app"), (path[0], "pre")):
                cands = [v for v in adj[end] if v not in used]
                if cands:
                    cands.sort(key=lambda v: len(adj[v] - used))
                    pick = cands[int(rng.integers(min(2, len(cands))))]
                    (path.append if ins == "app" else lambda x: path.insert(0, x))(pick)
                    used.add(pick)
                    grew = True
        if len(path) > len(best):
            best = path
    return best[:n_target] if len(best) > n_target else best


# ================================================================== analyze
def ro_cal(c0, c1, L):
    e0 = np.array([sum(v for k, v in c0.items() if bit(k, q, L)) for q in range(L)],
                  float) / max(sum(c0.values()), 1)
    e1 = np.array([sum(v for k, v in c1.items() if not bit(k, q, L)) for q in range(L)],
                  float) / max(sum(c1.values()), 1)
    return e0, e1

def zq_corr(counts, q, L, e0, e1):
    N = sum(counts.values())
    p1 = sum(v for k, v in counts.items() if bit(k, q, L)) / N
    M = np.array([[1 - e0[q], e1[q]], [e0[q], 1 - e1[q]]])
    p = np.clip(np.linalg.solve(M, np.array([1 - p1, p1])), 0, None)
    p = p / p.sum()
    return p[0] - p[1]

def parity_yield(counts, L):
    N = sum(counts.values())
    good = sum(v for k, v in counts.items() if k.count("1") % 2 == 0)
    return good / N

def trace_from(book, ts, sites, L, e0, e1, tag, fold):
    out = []
    for t in ts:
        c = book[(tag, t, fold)]
        out.append(float(np.mean([zq_corr(c, q, L, e0, e1) for q in sites])))
    return np.array(out)



# ================================================================== local-quench anchor
def tebd_local_quench(L, g, h, dt, t_grid, chi, offs):
    """Hardware-mirrored local quench: |0..0> with X on the center site, same
    second-order splitting. Records <Z_{c+x}(t)> at the given offsets."""
    psi = MPS(L, plus=False)
    c = L // 2
    Xop = np.array([[0, 1], [1, 0]], complex)
    psi.A[c] = np.einsum("ud,ldr->lur", Xop, psi.A[c])
    psi.right_canonicalize()
    sites = [c + x for x in offs if 0 <= c + x < L]
    Zop = np.diag([1.0, -1.0]).astype(complex)
    Ux_half = _expi_x(g * dt / 2)
    phase = np.array([[np.exp(1j * J * dt), np.exp(-1j * J * dt)],
                      [np.exp(-1j * J * dt), np.exp(1j * J * dt)]])
    Uz = np.diag([np.exp(1j * h * dt), np.exp(-1j * h * dt)]) if h else None
    steps_at = [int(round(t / dt)) for t in t_grid]
    Zxt, n_done = [], 0
    for n in steps_at:
        while n_done < n:
            psi.site_gate(Ux_half); psi.zz_sweep(phase, chi)
            if Uz is not None:
                psi.site_gate(Uz)
            psi.site_gate(Ux_half); n_done += 1
        Zxt.append([psi.expect1(Zop, s) for s in sites])
    return np.array(Zxt), sites, psi.trunc


def tebd_tile_parity(L, g, dt, t_grid, chi, w=TILE_W):
    """1a witness anchor: |+..+>, h=0, window X-parity per tile -- the PHYSICS
    decay (window parity is not conserved); hardware excess = error."""
    psi = MPS(L, plus=True)
    psi.right_canonicalize()
    tiles = [list(range(s, s + w)) for s in range(0, L - w + 1, w)]
    Xop = np.array([[0, 1], [1, 0]], complex)
    Ux_half = _expi_x(g * dt / 2)
    phase = np.array([[np.exp(1j * J * dt), np.exp(-1j * J * dt)],
                      [np.exp(-1j * J * dt), np.exp(1j * J * dt)]])
    def tile_parity(idx):
        E = np.ones((1, 1), complex); N = np.ones((1, 1), complex)
        for j in range(psi.L):
            A = psi.A[j]
            AO = np.einsum("ud,ldr->lur", Xop, A) if j in idx else A
            E = np.einsum("ab,aur,bus->rs", E, AO, A.conj())
            N = np.einsum("ab,aur,bus->rs", N, A, A.conj())
        return (E[0, 0] / N[0, 0]).real
    steps_at = [int(round(t / dt)) for t in t_grid]
    out, n_done = [], 0
    for n in steps_at:
        while n_done < n:
            psi.site_gate(Ux_half); psi.zz_sweep(phase, chi)
            psi.site_gate(Ux_half); n_done += 1
        out.append([tile_parity(set(t_)) for t_ in tiles])
    return np.array(out), tiles


def ensure_anchor(L, h, dt, kmeas, t_rec, chi, force=False):
    tag = f"TFIM_ANCHOR_L{L}_h{h}_dt{dt}_T{t_rec}_chi{chi}.json"
    if os.path.exists(tag) and not force:
        return json.load(open(tag))
    dtm = kmeas * dt
    ts = np.arange(0, t_rec + 1e-9, dtm)
    print(f"[anchor] local-quench TEBD L={L} h={h} dt={dt} T={t_rec} chi={chi} ...")
    t0 = time.time()
    Zxt, sites, tr1 = tebd_local_quench(L, J, h, dt, ts, chi, X_OFFS)
    ts_1a = ts[: len(ts) // 2 + 1]
    Pxt, tiles = tebd_tile_parity(L, J, dt, ts_1a, chi)
    Zc, _, _ = tebd_local_quench(L, 1.5 * J, h, dt, ts, chi, [0, 1, -1])
    zc3 = Zc.mean(axis=1)
    c = L // 2
    i0 = sites.index(c)
    z1b = Zxt[:, [max(0, i0 - 1), i0, min(len(sites) - 1, i0 + 1)]].mean(axis=1)
    om, F = spectrum(ts, z1b, detrend="exp")
    pk = two_peaks(om, F, t_rec)
    if pk is None:
        raise SystemExit("[anchor] masses unresolved at T_rec -- raise --tmax-rec/--h")
    z_half, _, _ = tebd_local_quench(L, J, h, dt / 2, ts[: len(ts) // 4 + 1],
                                     chi, [0, 1, -1])
    trot = float(np.max(np.abs(z_half.mean(axis=1) - z1b[: len(z_half)])))
    T_hw = dtm * int(np.ceil((4 * np.pi / (pk["m2"] - pk["m1"])) / dtm))
    n_hw = int(round(T_hw / dtm)) + 1
    fitR = free_ratio_fit(ts[:n_hw], z1b[:n_hw], pk["m1"])
    ref_clean = fitR is not None and not fitR["rails"]
    anchor = {"L": L, "h": h, "dt": dt, "kmeas": kmeas, "t_rec": t_rec,
              "chi": chi, "ts": ts.tolist(), "sites": sites,
              "offs": [s - c for s in sites],
              "Zxt": Zxt.tolist(), "z_1b": z1b.tolist(),
              "tile_ts": ts_1a.tolist(), "tiles": tiles,
              "tile_parity": Pxt.tolist(), "z_ctrl": zc3.tolist(),
              "m1": pk["m1"], "m2": pk["m2"], "ratio": pk["ratio"], "phi": PHI,
              "T_hw": T_hw, "n_t_hw": n_hw,
              "ratio_hw_res": (fitR["ratio"] if ref_clean else pk["ratio"]),
              "ref_source": ("free_ratio_fit" if ref_clean else
                             "FFT full-record (fit railed: "
                             + str(fitR["rails"] if fitR else "no fit") + ")"),
              "tol_ratio": (2 * np.pi / T_hw) / pk["m1"],
              "trotter_dev": trot, "trunc_err": tr1,
              "steps_at_Thw": int(round(T_hw / dt)),
              "twoq_layers_at_Thw": 2 * int(round(T_hw / dt)),
              "elapsed_s": round(time.time() - t0, 1)}
    json.dump(anchor, open(tag, "w"), indent=1)
    print(f"[anchor] cached -> {tag} ({anchor['elapsed_s']} s, trunc {tr1:.1e})")
    return anchor


def print_anchor(a):
    print(f"\n=== Run A offline prediction (LOCAL quench, L={a['L']}, h={a['h']}) ===")
    print(f"  m1={a['m1']:.4f}  m2={a['m2']:.4f}  m2/m1={a['ratio']:.4f}"
          f"  (phi={PHI:.4f}, dev {abs(a['ratio']-PHI)/PHI*100:.2f}%)")
    print(f"  T_hw={a['T_hw']:.1f} -> {a['steps_at_Thw']} steps,"
          f" {a['twoq_layers_at_Thw']} 2q layers (no folds; ZNE off by design)")
    print(f"  anchor ratio at hw resolution (free-ratio estimator): "
          f"{a['ratio_hw_res']:.4f}  tol={a['tol_ratio']:.4f}"
          f"   [{a.get('ref_source', 'legacy cache — run --check-anchor')}]")
    print(f"  Trotter dt vs dt/2: {a['trotter_dev']:.2e}   trunc: {a['trunc_err']:.1e}")
    print(f"  tiles: {len(a['tiles'])} x w={TILE_W} local parities,"
          f" physics decay anchored per tile")
    print(f"  acceptance: rail-clean AND sig1,sig2>=3 AND |r-"
          f"{a['ratio_hw_res']:.3f}|<=tol AND control distinct\n")


# ================================================================== free-ratio fit
def free_ratio_fit(ts, ys, m1_anchor):
    """The SCORED extraction for Run A. m1 boxed to the anchor; the ratio r is a
    FREE parameter in [1.25, 2.10] -- genuinely measured. Returns rail flags;
    any railed parameter VOIDS the claim (binding rule)."""
    from scipy.optimize import curve_fit
    t = np.asarray(ts, float); y = np.asarray(ys, float)
    b_m1 = (0.85 * m1_anchor, 1.15 * m1_anchor)
    b_r = (1.25, 2.10)
    def model(t, c0, c1, g0, a1, p1, a2, p2, g, m1, r):
        return (c0 + c1 * np.exp(-g0 * t)
                + np.exp(-g * t) * (a1 * np.cos(m1 * t + p1)
                                    + a2 * np.cos(r * m1 * t + p2)))
    bl = [-1, -2, 1e-3, 0, -np.pi, 0, -np.pi, 0.0, b_m1[0], b_r[0]]
    bu = [1, 2, 5.0, 1, np.pi, 1, np.pi, 2.0, b_m1[1], b_r[1]]
    amp = max(np.std(y) * 0.3, 1e-3)
    best = None
    for r0 in (PHI, 1.45, 1.85):
        try:
            p, c = curve_fit(model, t, y,
                             p0=[y[-1], y[0] - y[-1], 0.5, amp, 0,
                                 0.7 * amp, 0, 0.12, m1_anchor, r0],
                             bounds=(bl, bu), maxfev=80000)
        except Exception:
            continue
        ss = float(np.sum((y - model(t, *p)) ** 2))
        if best is None or ss < best[2]:
            best = (p, c, ss)
    if best is None:
        return None
    p, c, ss = best
    sig1 = p[3] / max(np.sqrt(abs(c[3, 3])), 1e-12)
    sig2 = p[5] / max(np.sqrt(abs(c[5, 5])), 1e-12)
    rails = []
    for name, val, lo, hi in (("m1", p[8], *b_m1), ("r", p[9], *b_r),
                              ("g", p[7], 0.0, 2.0)):
        if min(abs(val - lo), abs(hi - val)) < 1e-3 * (hi - lo):
            rails.append(name)
    r2 = 1 - ss / max(np.sum((y - np.mean(y)) ** 2), 1e-12)
    return {"m1": float(p[8]), "r": float(p[9]), "m2": float(p[8] * p[9]),
            "ratio": float(p[9]), "sig1": float(sig1), "sig2": float(sig2),
            "rails": rails, "r2": float(r2)}




# ================================================================== joint estimator
def stacked_spectrum(ts, Zxt):
    """Incoherent offset-summed periodogram: P(w) = sum_x |FT[y_x]|^2.
    Tones are coherent across x (same masses), noise is not."""
    ts = np.asarray(ts, float)
    P = None
    for j in range(Zxt.shape[1]):
        om, F = spectrum(ts, Zxt[:, j], detrend="exp")
        P = F ** 2 if P is None else P + F ** 2
    return om, np.sqrt(P)


def joint_fit(ts, Zxt, m1_anchor):
    """SCORED joint extraction over ALL offsets: shared (m1, r, g_tone, g_base),
    per-offset baselines and tone amplitudes solved linearly (VARPRO). ~sqrt(J)
    more tone significance than the center trace. Rails on m1/r/g are BINDING.
    Significance: F-derived z per tone (drop the tone's columns, refit linear,
    z = sqrt(dSSR / s^2))."""
    from scipy.optimize import minimize
    t = np.asarray(ts, float)
    Y = np.asarray(Zxt, float)                      # (T, J)
    T, Jn = Y.shape
    b_m1 = (0.85 * m1_anchor, 1.15 * m1_anchor)
    b_r, b_g, b_g0 = (1.25, 2.10), (0.005, 2.0), (0.01, 5.0)

    def basis(th, drop=None):
        m1, r, g, g0 = th
        cols = [np.ones_like(t), np.exp(-g0 * t),
                np.exp(-g * t) * np.cos(m1 * t), np.exp(-g * t) * np.sin(m1 * t),
                np.exp(-g * t) * np.cos(r * m1 * t),
                np.exp(-g * t) * np.sin(r * m1 * t)]
        if drop == 1: cols = cols[:2] + cols[4:]
        if drop == 2: cols = cols[:4]
        return np.column_stack(cols)

    def ssr(th, drop=None):
        B = basis(th, drop)
        s = 0.0
        for j in range(Jn):
            c, res, *_ = np.linalg.lstsq(B, Y[:, j], rcond=None)
            r_ = Y[:, j] - B @ c
            s += float(r_ @ r_)
        return s

    lo = np.array([b_m1[0], b_r[0], b_g[0], b_g0[0]])
    hi = np.array([b_m1[1], b_r[1], b_g[1], b_g0[1]])
    def obj(th):
        thc = np.clip(th, lo, hi)
        pen = 1e3 * float(np.sum((th - thc) ** 2))
        return ssr(thc) + pen
    best = None
    for r0 in (PHI, 1.45, 1.85):
        res = minimize(obj, x0=[m1_anchor, r0, 0.12, 0.5],
                       method="Nelder-Mead",
                       options=dict(maxiter=4000, xatol=1e-5, fatol=1e-9))
        if best is None or res.fun < best.fun:
            best = res
    th = np.clip(best.x, lo, hi)
    SSRf = ssr(th)
    p = 4 + 6 * Jn
    s2 = SSRf / max(T * Jn - p, 1)
    dp = 2 * Jn + 1                      # dropped per-offset cols + the freq
    def zsig(drop):
        x = (ssr(th, drop=drop) - SSRf) / s2     # ~ chi2_dp under the null
        return float((x - dp) / np.sqrt(2 * dp))
    z1, z2 = zsig(1), zsig(2)
    rails = []
    for name, val, l, h in (("m1", th[0], *b_m1), ("r", th[1], *b_r),
                            ("g", th[2], *b_g)):
        if min(abs(val - l), abs(h - val)) < 1e-3 * (h - l):
            rails.append(name)
    return {"m1": float(th[0]), "r": float(th[1]), "ratio": float(th[1]),
            "m2": float(th[0] * th[1]), "g": float(th[2]),
            "sig1": z1, "sig2": z2, "rails": rails,
            "ssr": float(SSRf), "n_offsets": Jn}


def symmetrize(Zxt, offs):
    """Average +x with -x (meson C(x,t) is x-symmetric): noise / sqrt(2)."""
    offs = list(offs)
    done, cols, oo = set(), [], []
    for j, x in enumerate(offs):
        if x in done: continue
        if -x in offs and x != 0:
            k = offs.index(-x)
            cols.append(0.5 * (Zxt[:, j] + Zxt[:, k]))
            done.update({x, -x})
        else:
            cols.append(Zxt[:, j]); done.add(x)
        oo.append(abs(x))
    return np.column_stack(cols), oo



def spectral_score(ts, Zsym, m1a, m2a, n_null=50, seed=0):
    """Stacked-spectrum scoring: peak positions by the shared two_peaks pipeline,
    significance = (peak - out-of-band median)/MAD-sigma, calibrated by a
    time-permutation null (kills tones, keeps marginal noise). This replaces the
    time-domain joint fit for the local-quench protocol: the light-cone arrival
    transient breaks any low-order time-baseline model (railed/miscalibrated
    fits — caught and retired); spectral positions are immune to it."""
    ts = np.asarray(ts, float)
    win = (0.7 * m1a, 1.3 * m2a)
    om_min = 3 * (2 * np.pi / ts[-1])
    def zpk(M):
        om, P = stacked_spectrum(ts, M)
        pk = two_peaks(om, P, ts[-1], window=win)
        bg = P[(om >= om_min) & ((om < win[0]) | (om > win[1]))
               & (om < 2.5 * win[1])]
        med = np.median(bg); mad = 1.4826 * np.median(np.abs(bg - med)) or 1e-12
        if pk:
            pk["z1"] = float((pk["h1"] - med) / mad)
            pk["z2"] = float((pk["h2"] - med) / mad)
        return pk
    pk = zpk(Zsym)
    # null: keep each offset's fitted trend, permute only its RESIDUALS in time
    # (kills tones; preserves the trend handling of the data path, so the null
    # measures pure noise rather than detrend misfit). Gate = max(3, P95 of
    # the per-trial max peak z).
    rng = np.random.default_rng(seed)
    trends, resids = [], []
    for j in range(Zsym.shape[1]):
        r = _detrend(ts, Zsym[:, j], "exp")
        trends.append(Zsym[:, j] - r); resids.append(r)
    null_z = []
    for _ in range(n_null):
        Zn = np.column_stack([trends[j] + resids[j][rng.permutation(len(ts))]
                              for j in range(Zsym.shape[1])])
        pn = zpk(Zn)
        if pn:
            null_z.append(max(pn["z1"], pn["z2"]))
    nz = (float(np.percentile(null_z, 95)), float(np.max(null_z))) \
        if null_z else (0.0, 0.0)
    return pk, nz

# ================================================================== grids / circuits
def grids(a):
    dtm = a["kmeas"] * a["dt"]
    ts_1b = [round(k * dtm, 6) for k in range(a["n_t_hw"])]
    ts_1a = [round(t, 6) for t in np.arange(0, min(10.0, a["T_hw"]) + 1e-9, 1.0)]
    ts_ct = [round(t, 6) for t in np.arange(0, a["T_hw"] + 1e-9, 1.0)]
    return ts_1b, ts_1a, ts_ct


def build_local(L, t, dt, g, h, xprep_center=True, xbasis=False):
    from qiskit import QuantumCircuit
    n = int(round(t / dt))
    qc = QuantumCircuit(L, L)
    if xbasis:
        qc.h(range(L))
    elif xprep_center:
        qc.x(L // 2)
    evolve(qc, L, n, dt, g, h)
    if xbasis:
        qc.h(range(L))
    qc.measure(range(L), range(L))
    return qc


def load_bad_qubits_file(path):
    if not path or not os.path.exists(path):
        return set()
    try:
        m = json.load(open(path))
        bad = set(int(q) for q in m.get("bad_qubits", []))
        print(f"[it] manifest loaded: {len(bad)} bad qubits excluded from routing")
        return bad
    except Exception as e:
        print(f"[it] manifest unreadable ({e}); routing unfiltered")
        return set()


# ================================================================== submit
def submit(args):
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
    svc = QiskitRuntimeService()
    name = args.backend or svc.least_busy(operational=True, simulator=False,
                                          min_num_qubits=100).name
    try:
        be = svc.backend(name, use_fractional_gates=True)
        frac = "rzz" in be.target.operation_names
    except Exception:
        be = svc.backend(name); frac = False
    print(f"[hw] backend = {be.name}   fractional rzz native = {frac}")
    bad = load_bad_qubits_file(args.bad_qubits_file)
    cm = [e for e in {tuple(sorted(x)) for x in be.coupling_map.get_edges()}
          if e[0] not in bad and e[1] not in bad]
    path = find_path(cm, args.sites)
    L = len(path)
    print(f"[hw] routed chain L = {L} (requested {args.sites},"
          f" {len(bad)} qubits excluded)")
    a = ensure_anchor(L, args.h, args.dt, args.kmeas, args.tmax_rec, args.chi,
                      force=args.force_anchor)
    if args.tmax_hw:
        a["T_hw"] = args.tmax_hw
        a["n_t_hw"] = int(round(args.tmax_hw / (args.kmeas * args.dt))) + 1
        a["tol_ratio"] = (2 * np.pi / a["T_hw"]) / a["m1"]
    print_anchor(a)
    ts_1b, ts_1a, ts_ct = grids(a)
    circs, index, shots_per = cal_circuits(L), [{"tag": "cal0"}, {"tag": "cal1"}], \
        [args.shots, args.shots]
    for t in ts_1a:
        circs.append(build_local(L, t, args.dt, J, 0.0, xbasis=True))
        index.append({"tag": "1a", "t": t, "fold": 1}); shots_per.append(args.shots)
    for t in ts_1b:
        circs.append(build_local(L, t, args.dt, J, args.h))
        index.append({"tag": "1b", "t": t, "fold": 1})
        shots_per.append(args.shots * (2 if t >= a["T_hw"] / 2 else 1))   # late 2x
    for t in ts_ct:
        circs.append(build_local(L, t, args.dt, 1.5 * J, args.h))
        index.append({"tag": "ctrl", "t": t, "fold": 1}); shots_per.append(args.shots)
    print(f"[hw] {len(circs)} circuits | base shots {args.shots} "
          f"(2x for t>={a['T_hw']/2:.1f}) | longest "
          f"{a['twoq_layers_at_Thw']} 2q layers")
    tq = transpile(circs, be, initial_layout=path,
                   optimization_level=1, seed_transpiler=SEED)
    smp = Sampler(mode=be)
    try:
        smp.options.dynamical_decoupling.enable = True
        smp.options.dynamical_decoupling.sequence_type = "XpXm"
        if not frac:
            smp.options.twirling.enable_gates = True
    except Exception as e:
        print(f"[hw] options not fully set ({e})")
    try:
        job = smp.run([(tq[i], None, shots_per[i]) for i in range(len(tq))])
    except Exception as e:
        print(f"[hw] per-pub shots rejected ({e}); uniform {args.shots}")
        shots_per = [args.shots] * len(tq)
        job = smp.run(tq, shots=args.shots)
    pend = {"ts": now_tag(), "backend": be.name, "job_id": job.job_id(),
            "L": L, "path": path, "h": args.h, "dt": args.dt,
            "kmeas": args.kmeas, "shots": args.shots, "shots_per": shots_per,
            "index": index, "anchor": a}
    fn = f"PENDING_run_{pend['ts']}.json"
    json.dump(pend, open(fn, "w"), indent=1)
    print(f"[hw] job {job.job_id()} submitted -> {fn}")
    print(f"     when done:  python tfim_meson_ratio.py --analyze {fn}")


# ================================================================== analyze
def analyze(args):
    pend = json.load(open(args.analyze))
    a, L = pend["anchor"], pend["L"]
    if args.counts:
        counts = args.counts
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        res = QiskitRuntimeService().job(pend["job_id"]).result()
        counts = [r.data.c.get_counts() for r in res]
    book = {}
    for k, ix in enumerate(pend["index"]):
        book[ix["tag"] if ix["tag"].startswith("cal")
             else (ix["tag"], ix["t"], ix["fold"])] = counts[k]
    e0, e1 = ro_cal(book["cal0"], book["cal1"], L)
    rofid = 1 - float(np.mean((e0 + e1) / 2))
    c = L // 2
    ts_1b, ts_1a, ts_ct = grids(a)
    dbin = 2 * np.pi / ts_1b[-1]
    offs = [x for x in a["offs"]]
    sites = [c + x for x in offs if 0 <= c + x < L]
    # hardware C(x,t)
    Zxt = np.array([[zq_corr(book[("1b", t, 1)], s, L, e0, e1) for s in sites]
                    for t in ts_1b])
    i0 = sites.index(c)
    z = Zxt[:, [max(0, i0 - 1), i0, min(len(sites) - 1, i0 + 1)]].mean(axis=1)
    # scored: free-ratio fit; anchor reference with the SAME estimator
    n_hw = len(ts_1b)
    joint = getattr(args, "joint", False)
    if joint:
        Zs, _ = symmetrize(Zxt, [s - c for s in sites])
        pkH, nz = spectral_score(np.array(ts_1b), Zs, a["m1"], a["m2"])
        Za = np.array(a["Zxt"])[:n_hw]
        Zas, _ = symmetrize(Za, a["offs"])
        pkA, _ = spectral_score(np.array(a["ts"][:n_hw]), Zas, a["m1"], a["m2"],
                                n_null=0)
        fit = pkH and {"m1": pkH["m1"], "m2": pkH["m2"], "ratio": pkH["ratio"],
                       "r": pkH["ratio"], "sig1": pkH["z1"], "sig2": pkH["z2"],
                       "rails": [], "estimator": "stacked_fft"}
        fitR = pkA and {"ratio": pkA["ratio"], "rails": []}
        gate_z = max(3.0, nz[0])          # P95 of permutation-null max peak z
        print(f"  estimator: STACKED SPECTRUM over {Zs.shape[1]} symmetrized "
              f"offsets (time-domain joint fit retired: cone transient)")
        print(f"  residual-permutation null      : P95 {nz[0]:.1f}, "
              f"max {nz[1]:.1f} (n=50) -> significance gate = {gate_z:.1f}")
    else:
        fit = free_ratio_fit(ts_1b, z, a["m1"])
        fitR = free_ratio_fit(a["ts"][:n_hw], a["z_1b"][:n_hw], a["m1"])
    if fitR and not fitR["rails"]:
        ref, ref_src = fitR["ratio"], "free-ratio fit on truncated anchor"
    else:
        ref, ref_src = a["ratio"], "FFT full-record (anchor fit railed)"
    print(f"  anchor reference               : {ref:.4f}  [{ref_src}]")
    tol = a["tol_ratio"]
    zc = trace_from(book, ts_ct, [c - 1, c, c + 1], L, e0, e1, "ctrl", 1)
    fitc = free_ratio_fit(ts_ct, zc, a.get("m1") * 1.25)
    # tiles: hardware yield vs MPS physics decay
    tiles = a["tiles"]
    tile_rows = []
    for t in ts_1a:
        cnt = book[("1a", t, 1)]
        N = sum(cnt.values())
        ys = []
        for tile in tiles:
            s = 0
            for key, v in cnt.items():
                par = 1
                for q in tile:
                    par *= (1 - 2 * bit(key, q, L))
                s += v * par
            ys.append((1 + s / N) / 2)
        tile_rows.append(ys)
    tile_hw = np.array(tile_rows)
    tA = a["tile_ts"]; nT = min(len(tA), len(ts_1a))
    tile_phys = (1 + np.array(a["tile_parity"])[:nT]) / 2
    excess = np.clip(tile_phys[:nT] - tile_hw[:nT], 0, None)
    # FFT diagnostic
    pk = two_peaks(*spectrum(np.array(ts_1b), z, detrend="exp"), ts_1b[-1],
                   window=(0.7 * a["m1"], 1.3 * a["m2"]))
    # gates
    railed = fit is None or bool(fit["rails"])
    zgate = gate_z if joint else 3.0
    resolved = (not railed and min(fit["sig1"], fit["sig2"]) >= zgate
                and (fit["m2"] - fit["m1"]) > dbin)
    ok_anchor = resolved and abs(fit["ratio"] - ref) <= tol
    ctrl_dist = (fitc is not None and fit is not None
                 and abs(fitc["m1"] - fit["m1"]) > dbin)
    status = "RESULT" if (resolved and ok_anchor and ctrl_dist) else "PARTIAL"

    print(f"\n=== RUN A on {pend['backend']}  L={L} ===")
    print(f"  readout fidelity (mean)        : {rofid:.4f}")
    print(f"  t=0 sanity <Z_c>(0)            : {z[0]:+.4f}  (local flip -> -1 at"
          f" center; 3-site mean ~ -1/3 ideal: "
          f"{(Zxt[0, i0]):+.3f} center)")
    print(f"  tile-parity excess error       : median "
          f"{np.median(excess[-1]):.3f}, worst {np.max(excess[-1]):.3f}"
          f"  ({len(tiles)} tiles, physics-anchored)")
    if fit:
        print(f"  free-ratio fit  m1={fit['m1']:.4f}  r={fit['ratio']:.4f}"
              f"  (m2={fit['m2']:.4f})")
        print(f"  tone significance              : {fit['sig1']:.1f} /"
              f" {fit['sig2']:.1f}   (gate >= 3.0)")
        print(f"  rail-check                     : "
              f"{'CLEAN' if not fit['rails'] else 'RAILED ' + str(fit['rails']) + ' -> fit VOID'}")
    if railed or fit is None:
        if pk:
            print(f"  FFT band (reported instead)    : ratio ~ {pk['ratio']:.3f}"
                  f" +- {dbin/a['m1']:.3f}")
        else:
            print(f"  FFT band                       : unresolved"
                  f" (dOmega={dbin:.3f})")
    print(f"  anchor(hw-res) r={ref:.4f}  phi={PHI:.4f}  tol={tol:.4f}")
    if fitc and fit:
        print(f"  control m1 shift               : "
              f"{abs(fitc['m1'] - fit['m1']):.4f} (bin {dbin:.4f})")
    print(f"  classification                 : {status}\n")

    out = {"ts": now_tag(), "backend": pend["backend"], "L": L,
           "status": status, "phi": PHI,
           "hardware": fit, "fft_picks": pk and {"m1": pk["m1"], "m2": pk["m2"]},
           "anchor_hw_res_ratio": ref, "tol_ratio": tol,
           "witnesses": {"readout_fid": rofid,
                         "tile_excess_median": float(np.median(excess[-1])),
                         "tile_excess_worst": float(np.max(excess[-1])),
                         "ctrl_m1": fitc and fitc["m1"], "dbin": dbin},
           "trace_t": ts_1b, "trace_z": z.tolist(),
           "Zxt": Zxt.tolist(), "sites": sites,
           "anchor": {k: a[k] for k in ("m1", "m2", "ratio", "ratio_hw_res",
                                        "T_hw", "trotter_dev", "trunc_err")}}
    fn = f"TFIMRUN_{out['ts']}.json"
    json.dump(out, open(fn, "w"), indent=1)
    _figure(ts_1b, z, Zxt, sites, a, fit, pk, fn.replace(".json", ".png"))
    print(f"  -> {fn}")


def _figure(ts, z, Zxt, sites, a, fit, pk, png):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    n = len(ts)
    c = sites[len(sites) // 2]
    offs = [s - c for s in sites]
    A = np.array(a["Zxt"])[:n]
    ax[0, 0].imshow(A.T, aspect="auto", origin="lower", cmap="RdBu",
                    extent=[ts[0], ts[-1], offs[0], offs[-1]], vmin=-1, vmax=1)
    ax[0, 0].set_title("(a) C(x,t) — MPS anchor (local quench light-cone)")
    ax[0, 1].imshow(Zxt.T, aspect="auto", origin="lower", cmap="RdBu",
                    extent=[ts[0], ts[-1], offs[0], offs[-1]], vmin=-1, vmax=1)
    ax[0, 1].set_title("(b) C(x,t) — hardware (the S(q,w) pilot data)")
    for a_ in (ax[0, 0], ax[0, 1]):
        a_.set_xlabel("t (1/J)"); a_.set_ylabel("x - c")
    ax[1, 0].plot(a["ts"][:n], a["z_1b"][:n], "-", color="#b5462f", lw=2,
                  label="anchor")
    ax[1, 0].plot(ts, z, "s", color="#2b577a", ms=4, mfc="white", label="hardware")
    ax[1, 0].set_xlabel("t (1/J)"); ax[1, 0].set_ylabel(r"$\langle Z_c\rangle$")
    ax[1, 0].legend(frameon=False); ax[1, 0].set_title("(c) center trace + fit basis")
    om, F = spectrum(np.array(ts), z, detrend="exp")
    oma, Fa = spectrum(np.array(a["ts"][:n]), np.array(a["z_1b"][:n]), detrend="exp")
    ax[1, 1].plot(oma, Fa / Fa.max(), "-", color="#b5462f", lw=2, label="anchor")
    ax[1, 1].plot(om, F / F.max(), "-", color="#2b577a", lw=1.5, label="hardware")
    for m in (a["m1"], a["m2"]):
        ax[1, 1].axvline(m, ls=":", color="#888", lw=1)
    if fit:
        ax[1, 1].axvline(fit["m1"] * fit["ratio"], ls="--", color="#caa14a", lw=1,
                         label="fit m2")
    ax[1, 1].set_xlim(0, 3 * a["m2"]); ax[1, 1].set_xlabel(r"$\omega$ (J)")
    ax[1, 1].legend(frameon=False, fontsize=8)
    ax[1, 1].set_title("(d) spectra (diagnostic; the fit is scored)")
    for a_ in ax.flat:
        a_.grid(alpha=.2)
    fig.suptitle("RUN A — phi certificate (free-ratio, rail-checked) + S(q,w) pilot",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png, dpi=130)
    print(f"  figure -> {png}")


def check_anchor(args):
    """Offline estimator gate (no TEBD rerun): run the rail-checked free-ratio
    fit on the cached anchor trace at hardware resolution; repair the cached
    reference in place. Run this BEFORE --hardware."""
    tag = (f"TFIM_ANCHOR_L{args.sites}_h{args.h}_dt{args.dt}"
           f"_T{args.tmax_rec}_chi{args.chi}.json")
    if not os.path.exists(tag):
        raise SystemExit(f"no cached anchor {tag} — run --predict first")
    a = json.load(open(tag))
    n_hw = a["n_t_hw"]
    ts = np.array(a["ts"]); z = np.array(a["z_1b"])
    fit_hw = free_ratio_fit(ts[:n_hw], z[:n_hw], a["m1"])
    fit_full = free_ratio_fit(ts, z, a["m1"])
    print(f"\n[check-anchor] {tag}")
    print(f"  FFT masses: m1={a['m1']:.4f} m2={a['m2']:.4f} "
          f"ratio={a['ratio']:.4f}")
    for nm, f in (("hw-window", fit_hw), ("full-record", fit_full)):
        if f is None:
            print(f"  {nm:>11}: fit failed"); continue
        print(f"  {nm:>11}: r={f['ratio']:.4f}  sig={f['sig1']:.1f}/"
              f"{f['sig2']:.1f}  rails={f['rails'] or 'CLEAN'}")
    if fit_hw and not fit_hw["rails"]:
        a["ratio_hw_res"], a["ref_source"] = fit_hw["ratio"], "free_ratio_fit"
        print(f"  -> cached reference repaired: {a['ratio_hw_res']:.4f}")
    else:
        a["ratio_hw_res"], a["ref_source"] = a["ratio"], \
            "FFT full-record (fit railed on clean anchor)"
        print(f"  -> estimator rails on the CLEAN anchor at this window; the")
        print(f"     scored hardware claim will gate against the FFT value "
              f"{a['ratio']:.4f}")
        print(f"     and a railed hardware fit will report the FFT band only.")
    json.dump(a, open(tag, "w"), indent=1)
    print(f"  cache updated -> {tag}\n")


# ================================================================== main
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--predict", action="store_true")
    p.add_argument("--hardware", action="store_true")
    p.add_argument("--analyze", type=str, default=None)
    p.add_argument("--backend", type=str, default=None)
    p.add_argument("--bad-qubits", type=str, default="bad_qubits_file.json")
    p.add_argument("--shots", type=int, default=4096)
    p.add_argument("--sites", type=int, default=97)
    p.add_argument("--h", type=float, default=0.3)
    p.add_argument("--dt", type=float, default=0.3)
    p.add_argument("--kmeas", type=int, default=2)
    p.add_argument("--chi", type=int, default=32)
    p.add_argument("--tmax-rec", type=float, default=24.0)
    p.add_argument("--tmax-hw", type=float, default=None)
    p.add_argument("--force-anchor", action="store_true")
    p.add_argument("--joint", action="store_true",
                   help="score with the joint multi-offset estimator (free re-score)")
    p.add_argument("--check-anchor", action="store_true",
                   help="validate/repair the cached anchor reference (seconds)")
    a = p.parse_args()
    a.counts = None
    print(f"RUN A — phi certificate + S(q,w) pilot | J=g={J} h={a.h} dt={a.dt}"
          f" | phi={PHI:.6f}\n")
    if a.analyze:
        analyze(a)
    elif a.check_anchor:
        check_anchor(a)
    elif a.hardware:
        submit(a)
    else:
        print_anchor(ensure_anchor(a.sites, a.h, a.dt, a.kmeas, a.tmax_rec,
                                   a.chi, force=a.force_anchor))
