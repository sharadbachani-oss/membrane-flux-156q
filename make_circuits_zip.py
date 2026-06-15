#!/usr/bin/env python3
"""
make_circuits_zip.py — convert the recovered executed circuit (QPY) to QASM 3
and bundle it with a manifest into circuits.zip for the tracker submission.

Run on a machine with qiskit installed (the submission PC):
    pip install qiskit
    python3 make_circuits_zip.py

Produces:
    circuit_d8hm6ltv8cos73f4l6ug.qasm   (QASM 3, reviewer-runnable)
    MANIFEST.json                        (job id, backend, shots, qubit count)
    circuits.zip                         (both of the above)

It also runs a trade-secret scan on the emitted QASM and aborts if any
internal token appears (none should — these are native hardware gates only).
"""
import json, zipfile, sys, re

QPY = "circuit_d8hm6ltv8cos73f4l6ug.qpy"
JOB = "d8hm6ltv8cos73f4l6ug"
BACKEND = "ibm_kingston"
SHOTS = 4096

# tokens that must never appear in a public artifact
FORBIDDEN = re.compile(
    r"s21|N=6|mu_?star|membrane.?anchor|betti|dodecahed|hexagene|fiedler|"
    r"hamming|3\.927051|0\.3574|0\.8375|0\.83923|gamma_E|omega21\b|graph.?invariant",
    re.IGNORECASE,
)

def main():
    try:
        from qiskit import qpy
        from qiskit.qasm3 import dumps
    except ImportError:
        sys.exit("qiskit not installed. Run: pip install qiskit")

    with open(QPY, "rb") as f:
        circuits = qpy.load(f)
    qc = circuits[0]
    print(f"loaded circuit: {qc.num_qubits} qubits, depth {qc.depth()}, "
          f"{sum(qc.count_ops().values())} ops")
    print("op counts:", dict(qc.count_ops()))

    qasm = dumps(qc)

    # trade-secret scan on the emitted text
    hits = FORBIDDEN.findall(qasm)
    if hits:
        sys.exit(f"ABORT — forbidden tokens in QASM: {set(hits)}. Do not ship.")
    print("leak scan: clean (native gates only, no internal tokens)")

    qasm_file = f"circuit_{JOB}.qasm"
    with open(qasm_file, "w") as f:
        f.write(qasm)

    manifest = {
        "job_id": JOB,
        "backend": BACKEND,
        "shots": SHOTS,
        "num_qubits": qc.num_qubits,
        "depth": qc.depth(),
        "op_counts": {k: int(v) for k, v in qc.count_ops().items()},
        "note": "single executed circuit; native heavy-hex gates, no SWAP networks; "
                "21-cell membrane chain mapped to a Hamiltonian path on ibm_kingston.",
    }
    with open("MANIFEST.json", "w") as f:
        json.dump(manifest, f, indent=2)

    with zipfile.ZipFile("circuits.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(qasm_file)
        z.write("MANIFEST.json")
    print(f"wrote circuits.zip ({qasm_file} + MANIFEST.json)")

if __name__ == "__main__":
    main()
