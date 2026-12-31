"""Unified Model Registry for the Q-INTELLIGENCE Harness.

Registers every model family in the repository behind one factory interface:

- Q-INTELLIGENCE models  (``qai.neural``, ``qai.transformer``)
- VoidFormer models      (``voidformer.models`` via the harness model factory)

The registry decouples harness pipelines from concrete imports: stages look
models up by name, so any stage (train, benchmark, eval) can run against any
registered architecture without code changes.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn


class ModelRegistry:
    """Registry of model factories addressable by name."""

    _models: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    @classmethod
    def register(
        cls,
        name: str,
        factory: Callable[..., nn.Module],
        family: str,
        quantum: bool,
        description: str = "",
    ) -> None:
        cls._models[name.lower()] = {
            "name": name,
            "factory": factory,
            "family": family,
            "quantum": quantum,
            "description": description,
        }

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------
    @classmethod
    def get_info(cls, name: str) -> Dict[str, Any]:
        info = cls._models.get(name.lower())
        if info is None:
            raise KeyError(
                f"Unknown model: {name!r}. Registered models: {sorted(cls._models)}"
            )
        return info

    @classmethod
    def list_models(cls) -> List[Dict[str, Any]]:
        """List registered models with metadata (factory excluded)."""
        return [
            {
                "name": info["name"],
                "family": info["family"],
                "quantum": info["quantum"],
                "description": info["description"],
            }
            for info in cls._models.values()
        ]

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> nn.Module:
        """Instantiate a registered model by name."""
        info = cls.get_info(name)
        return info["factory"](**kwargs)

    @classmethod
    def count_parameters(cls, name: str, **kwargs: Any) -> int:
        """Instantiate a model and count trainable parameters."""
        model = cls.create(name, **kwargs)
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @classmethod
    def is_registered(cls, name: str) -> bool:
        return name.lower() in cls._models

    @classmethod
    def names(cls) -> List[str]:
        return sorted(cls._models)


# ----------------------------------------------------------------------
# Default registrations (entire repository model surface)
# ----------------------------------------------------------------------
def _register_defaults() -> None:
    """Register the repository's full model surface.

    VoidFormer models are imported lazily so that ``import qai.harness``
    remains safe in environments where only the ``qai`` package is installed.
    """
    from qai.neural import ClassicalANN, HybridANN, QuantumANN
    from qai.transformer import (
        ClassicalTransformer,
        HybridQuantumTransformer,
        QuantumNativeTransformer,
    )

    ModelRegistry.register(
        "classical_ann",
        lambda **kw: ClassicalANN(
            in_features=kw.get("in_features", 2),
            hidden_features=kw.get("hidden_features", 8),
            out_features=kw.get("out_features", 2),
        ),
        family="qai.neural",
        quantum=False,
        description="Multi-layer perceptron classification baseline",
    )
    ModelRegistry.register(
        "quantum_ann",
        lambda **kw: QuantumANN(
            in_features=kw.get("in_features", 2),
            out_features=kw.get("out_features", 2),
            n_qubits=kw.get("n_qubits", 2),
            n_layers=kw.get("n_layers", 1),
            backend_name=kw.get("backend", "default.qubit"),
        ),
        family="qai.neural",
        quantum=True,
        description="PennyLane QNode ANN with parameterized rotations and ring entanglement",
    )
    ModelRegistry.register(
        "hybrid_ann",
        lambda **kw: HybridANN(
            in_features=kw.get("in_features", 2),
            hidden_features=kw.get("hidden_features", 8),
            out_features=kw.get("out_features", 2),
            n_qubits=kw.get("n_qubits", 2),
            backend_name=kw.get("backend", "default.qubit"),
        ),
        family="qai.neural",
        quantum=True,
        description="Classical projection + quantum core + classical decoder",
    )
    ModelRegistry.register(
        "classical_transformer",
        lambda **kw: ClassicalTransformer(
            vocab_size=kw.get("vocab_size", 8),
            d_model=kw.get("d_model", 16),
            n_heads=kw.get("n_heads", 1),
            max_seq_len=kw.get("max_seq_len", 8),
        ),
        family="qai.transformer",
        quantum=False,
        description="Scaled dot-product attention transformer (Model A)",
    )
    ModelRegistry.register(
        "hybrid_transformer",
        lambda **kw: HybridQuantumTransformer(
            vocab_size=kw.get("vocab_size", 8),
            d_model=kw.get("d_model", 16),
            n_qubits=kw.get("n_qubits", 2),
            backend_name=kw.get("backend", "default.qubit"),
        ),
        family="qai.transformer",
        quantum=True,
        description="Quantum state-fidelity overlap attention + QFFN (Model B)",
    )
    ModelRegistry.register(
        "quantum_native_transformer",
        lambda **kw: QuantumNativeTransformer(
            vocab_size=kw.get("vocab_size", 8),
            n_qubits=kw.get("n_qubits", 3),
            n_layers=kw.get("n_layers", 1),
            backend_name=kw.get("backend", "default.qubit"),
        ),
        family="qai.transformer",
        quantum=True,
        description="Autoregressive register-native transformer (Model C)",
    )

    # --- VoidFormer family (lazy import; optional at runtime) ---
    try:
        from voidformer.harness.model_factory import create_model

        def _classical_factory(**kw: Any) -> nn.Module:
            return create_model(model_type="classical", **kw)

        def _quantum_factory(**kw: Any) -> nn.Module:
            return create_model(model_type="quantum", **kw)

        ModelRegistry.register(
            "voidformer_classical",
            _classical_factory,
            family="voidformer.models",
            quantum=False,
            description="VoidFormer deterministic transformer stack",
        )
        ModelRegistry.register(
            "voidformer_quantum",
            _quantum_factory,
            family="voidformer.models",
            quantum=True,
            description="QuantumVoidFormer: VQC layers, collapse engine, superposition thinking",
        )
    except ImportError:
        # voidformer package not installed in this environment; the Q-INTELLIGENCE
        # model surface remains fully registered.
        pass


_register_defaults()
