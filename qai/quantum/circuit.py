"""Quantum circuit abstraction and exact statevector simulator.

Provides the shared building blocks used across the harness: gate library
(unitary matrices), a circuit DSL, and a pure-PyTorch exact statevector
simulator supporting mixed gate sets, measurements, observables, and
parameterized (trainable) rotations with full autograd support.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

I_GATE = torch.eye(2, dtype=torch.complex128)

X_GATE = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)

Y_GATE = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)

Z_GATE = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)

H_GATE = (1 / math.sqrt(2)) * torch.tensor(
    [[1, 1], [1, -1]], dtype=torch.complex128
)

S_GATE = torch.tensor([[1, 0], [0, 1j]], dtype=torch.complex128)

T_GATE = torch.tensor(
    [[1, 0], [0, complex(math.cos(math.pi / 4), math.sin(math.pi / 4))]],
    dtype=torch.complex128,
)

SX_GATE = 0.5 * torch.tensor(
    [[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=torch.complex128
)

PAULI_XYZ = {"X": X_GATE, "Y": Y_GATE, "Z": Z_GATE, "I": I_GATE}


def rx(theta: float | torch.Tensor) -> torch.Tensor:
    """Rotation about X: exp(-i theta/2 X) = [[c, -is], [-is, c]]."""
    t = _as_tensor(theta)
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    mat = torch.stack([torch.stack([c, -1j * s]), torch.stack([-1j * s, c])])
    return mat.to(torch.complex128)


def ry(theta: float | torch.Tensor) -> torch.Tensor:
    """Rotation about Y: exp(-i theta/2 Y) = [[c, -s], [s, c]] (real)."""
    t = _as_tensor(theta)
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    mat = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    return mat.to(torch.complex128)


def rz(theta: float | torch.Tensor) -> torch.Tensor:
    """Rotation about Z: exp(-i theta/2 Z) = diag(e^{-i theta/2}, e^{+i theta/2})."""
    t = _as_tensor(theta)
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    mat = torch.stack(
        [torch.stack([c - 1j * s, torch.zeros_like(c)]),
         torch.stack([torch.zeros_like(s), c + 1j * s])]
    )
    return mat.to(torch.complex128)


def _as_tensor(theta: Any) -> torch.Tensor:
    if isinstance(theta, torch.Tensor):
        t = theta.to(torch.float64)
        # Single-element tensors (e.g. nn.Parameter([x])) act as scalars.
        return t.reshape(()) if t.numel() == 1 else t
    return torch.tensor(float(theta), dtype=torch.float64)


CX_GATE = torch.tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    dtype=torch.complex128,
)

CZ_GATE = torch.tensor(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
    dtype=torch.complex128,
)

SWAP_GATE = torch.tensor(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
    dtype=torch.complex128,
)

# name -> (builder, n_qubits). Parameters are resolved at build time.
GATE_LIBRARY: Dict[str, Tuple[Callable[..., torch.Tensor], int]] = {
    "I": (lambda: I_GATE, 1),
    "X": (lambda: X_GATE, 1),
    "Y": (lambda: Y_GATE, 1),
    "Z": (lambda: Z_GATE, 1),
    "H": (lambda: H_GATE, 1),
    "S": (lambda: S_GATE, 1),
    "SDG": (lambda: S_GATE.conj().T, 1),
    "T": (lambda: T_GATE, 1),
    "TDG": (lambda: T_GATE.conj().T, 1),
    "SX": (lambda: SX_GATE, 1),
    "RX": (rx, 1),
    "RY": (ry, 1),
    "RZ": (rz, 1),
    "CX": (lambda: CX_GATE, 2),
    "CZ": (lambda: CZ_GATE, 2),
    "SWAP": (lambda: SWAP_GATE, 2),
}


@dataclass
class GateOp:
    """One instruction in a circuit."""

    name: str
    qubits: Tuple[int, ...]
    params: Tuple[float, ...] = ()

    def build_matrix(self) -> torch.Tensor:
        builder, _n = GATE_LIBRARY[self.name]
        return builder(*self.params)

    @property
    def n_qubits(self) -> int:
        return GATE_LIBRARY[self.name][1]

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "qubits": list(self.qubits), "params": list(self.params)}


@dataclass
class QuantumCircuit:
    """Hardware-agnostic quantum circuit: an ordered list of :class:`GateOp`."""

    n_qubits: int
    ops: List[GateOp] = field(default_factory=list)
    name: str = "circuit"

    def add(self, name: str, *qubits: int, params: Sequence[Any] = ()) -> "QuantumCircuit":
        if name not in GATE_LIBRARY:
            raise ValueError(f"Unknown gate {name!r}; known: {sorted(GATE_LIBRARY)}")
        nq = GATE_LIBRARY[name][1]
        if len(qubits) != nq:
            raise ValueError(f"Gate {name} expects {nq} qubit(s), got {len(qubits)}")
        for q in qubits:
            if not (0 <= q < self.n_qubits):
                raise ValueError(f"Qubit index {q} out of range [0, {self.n_qubits})")
        # Preserve differentiable (tensor) parameters; cast scalars to float;
        # reject non-finite (NaN/Inf) scalar parameters.
        clean = []
        for prm in params:
            if isinstance(prm, torch.Tensor):
                if torch.isfinite(prm).all():
                    clean.append(prm)
                else:
                    raise ValueError(f"non-finite parameter for gate {name!r}")
            else:
                v = float(prm)
                if v != v or v in (float("inf"), float("-inf")):
                    raise ValueError(f"non-finite parameter for gate {name!r}")
                clean.append(v)
        clean = tuple(clean)
        self.ops.append(GateOp(name, tuple(qubits), clean))
        return self

    # -- introspection ---------------------------------------------------
    def count_gates(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for op in self.ops:
            counts[op.name] = counts.get(op.name, 0) + 1
        return counts

    def depth(self) -> int:
        """Circuit depth: max number of gates touching any qubit."""
        per_q = [0] * self.n_qubits
        for op in self.ops:
            end = max(per_q[q] for q in op.qubits) + 1
            for q in op.qubits:
                per_q[q] = end
        return max(per_q) if per_q else 0

    def copy(self) -> "QuantumCircuit":
        return QuantumCircuit(self.n_qubits, list(self.ops), self.name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_qubits": self.n_qubits,
            "ops": [op.to_dict() for op in self.ops],
        }


class StatevectorSimulator:
    """Exact statevector simulator with autograd-safe operations.

    Qubit 0 is the most significant bit of the computational basis index.
    """

    def __init__(self, n_qubits: int, dtype: torch.dtype = torch.complex128):
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        self.n_qubits = n_qubits
        self.dtype = dtype

    def zero_state(self, batch: int = 1) -> torch.Tensor:
        state = torch.zeros(batch, 2**self.n_qubits, dtype=self.dtype)
        state[:, 0] = 1.0
        return state.squeeze(0) if batch == 1 else state

    def apply_matrix(
        self, state: torch.Tensor, matrix: torch.Tensor, qubits: Sequence[int]
    ) -> torch.Tensor:
        """Apply an arbitrary unitary to the given qubit subset."""
        if state.ndim == 1:
            state = state.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        n = self.n_qubits
        # Build the full operator via tensor-product embedding
        full = _embed_operator(matrix, list(qubits), n)
        # Row-vector convention: |psi'> = U|psi>  =>  s' = s @ U^T
        out = state @ full.T
        return out.squeeze(0) if squeeze else out

    def run(self, circuit: QuantumCircuit, batch: int = 1) -> torch.Tensor:
        state = self.zero_state(batch)
        for op in circuit.ops:
            state = self.apply_matrix(state, op.build_matrix(), op.qubits)
        return state

    def probabilities(self, state: torch.Tensor) -> torch.Tensor:
        return (state.real**2 + state.imag**2).clamp_min(0)

    def measure_all(
        self, state: torch.Tensor, shots: int, generator: Optional[torch.Generator] = None
    ) -> Dict[str, int]:
        """Sample measurement counts from the computational-basis distribution."""
        probs = self.probabilities(state)
        flat = probs.reshape(-1) if probs.ndim == 1 else probs[0].reshape(-1)
        flat = flat / flat.sum()
        gen_arg = {"generator": generator} if generator is not None else {}
        sample = torch.multinomial(flat, shots, replacement=True, **gen_arg)
        counts: Dict[str, int] = {}
        n = self.n_qubits
        for idx in sample.tolist():
            key = format(idx, f"0{n}b")
            counts[key] = counts.get(key, 0) + 1
        return counts

    def expectation(self, state: torch.Tensor, observable: str) -> torch.Tensor:
        """Expectation of a Pauli-string observable like 'ZZI' (q0 is first char)."""
        pauli = _embed_operator(
            _kron_pauli_string(observable), list(range(len(observable))), self.n_qubits
        )
        if state.ndim == 1:
            state = state.unsqueeze(0)
        vals = torch.einsum("bi,ij,bj->b", state.conj(), pauli, state)
        return vals.real.squeeze(0) if vals.numel() == 1 else vals.real


def _kron_pauli_string(obs: str) -> torch.Tensor:
    mat = torch.ones(1, 1, dtype=torch.complex128)
    for ch in obs:
        mat = torch.kron(mat, PAULI_XYZ[ch.upper()])
    return mat


def _embed_operator(matrix: torch.Tensor, qubits: Sequence[int], n: int) -> torch.Tensor:
    """Embed a k-qubit operator on `qubits` into the full n-qubit space.

    The first entry of ``qubits`` is the most-significant axis of ``matrix``
    (e.g. the control of CX), matching the convention that qubit 0 is the
    most-significant bit of the computational-basis index. Qubits not in the
    list are left untouched (identity delta between input and output bits).
    """
    dim = 2**n
    k = len(qubits)
    if k == 0:
        return torch.eye(dim, dtype=matrix.dtype)
    qubits = list(qubits)
    idx = torch.arange(dim)

    # Sub-index of each basis state on the gate qubits (qubits[0] = MSB).
    sub = torch.zeros(dim, dtype=torch.long)
    for pos, q in enumerate(qubits):
        sub |= ((idx >> (n - 1 - q)) & 1) << (k - 1 - pos)

    # Bits outside the gate qubits must agree between row and column indices.
    untouched_mask = 0
    for q in range(n):
        if q not in qubits:
            untouched_mask |= 1 << (n - 1 - q)
    agree = ((idx[:, None] ^ idx[None, :]) & untouched_mask) == 0

    values = matrix[sub[:, None], sub[None, :]]
    full = torch.where(agree, values, torch.zeros(1, dtype=matrix.dtype))
    return full.to(matrix.dtype)
