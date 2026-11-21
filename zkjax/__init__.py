"""zkjax: JAX Pallas-based Zero-Knowledge Proof Framework for Transparent AI."""

from zkjax.fiat_shamir import FiatShamirTranscript
from zkjax.field import (
    BABYBEAR,
    DEFAULT_FIELD,
    FP4,
    GOLDILOCKS_MODULUS,
    MERSENNE31,
    PrimeField,
    QuadraticExtensionField,
    QuarticExtensionField,
)
from zkjax import pallas_kernels
from zkjax import pcs
from zkjax import proofs
from zkjax.quantization import QuantConfig
from zkjax.serialization import (
    deserialize_gkr_proof,
    deserialize_model_commitment,
    deserialize_receipt,
    serialize_gkr_proof,
    serialize_model_commitment,
    serialize_receipt,
)
from zkjax.soundness import (
    SoundnessAnalysis,
    analyze_circuit_soundness,
    estimate_proof_size_bytes,
)
from zkjax.tracer import CompiledZKModel, compile_jax_to_zk_circuit, nn
from zkjax.transparent_ai import (
    ModelCommitment,
    ProverModelState,
    VerifiableModel,
    VerificationReport,
    ZKReceipt,
    commit_model,
    prove,
    verifiable,
    verify,
)

__version__ = "0.3.0"

__all__ = [
    "BABYBEAR",
    "CompiledZKModel",
    "DEFAULT_FIELD",
    "FP4",
    "FiatShamirTranscript",
    "GOLDILOCKS_MODULUS",
    "MERSENNE31",
    "ModelCommitment",
    "PrimeField",
    "ProverModelState",
    "QuadraticExtensionField",
    "QuantConfig",
    "QuarticExtensionField",
    "SoundnessAnalysis",
    "VerifiableModel",
    "VerificationReport",
    "ZKReceipt",
    "analyze_circuit_soundness",
    "commit_model",
    "compile_jax_to_zk_circuit",
    "deserialize_gkr_proof",
    "deserialize_model_commitment",
    "deserialize_receipt",
    "estimate_proof_size_bytes",
    "nn",
    "pallas_kernels",
    "pcs",
    "proofs",
    "prove",
    "serialize_gkr_proof",
    "serialize_model_commitment",
    "serialize_receipt",
    "verifiable",
    "verify",
]
