"""zkjax: JAX Pallas-based Zero-Knowledge Proof Framework for Transparent AI."""

from zkjax.audit import (
    AuditBundle,
    AuditCaseResult,
    AuditVerificationReport,
    GuardrailGate,
    run_confidential_eval,
    verify_audit_bundle,
)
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
from zkjax import inferenceproofs
from zkjax.inferenceproofs import SixCheckReport, run_six_checks_benchmark
from zkjax.pipeline import (
    ChainedZKReceipt,
    PipelineCommitment,
    PipelineVerificationReport,
    ProverPipelineState,
    VerifiablePipeline,
)
from zkjax.quantization import QuantConfig
from zkjax.serialization import (
    deserialize_audit_bundle,
    deserialize_chained_receipt,
    deserialize_gkr_proof,
    deserialize_model_commitment,
    deserialize_pipeline_commitment,
    deserialize_receipt,
    inspect_wire_bytes,
    serialize_audit_bundle,
    serialize_chained_receipt,
    serialize_gkr_proof,
    serialize_model_commitment,
    serialize_pipeline_commitment,
    serialize_receipt,
)
from zkjax.soundness import (
    SECURITY_PROFILES,
    SecurityProfile,
    SoundnessAnalysis,
    analyze_circuit_soundness,
    estimate_proof_size_bytes,
    resolve_security_profile,
)
from zkjax.tracer import CompiledZKModel, compile_jax_to_zk_circuit, nn
from zkjax.tracer.nn import apply_rope, grouped_query_attention, llama3_block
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

__version__ = "0.4.0"

__all__ = [
    "AuditBundle",
    "AuditCaseResult",
    "AuditVerificationReport",
    "BABYBEAR",
    "ChainedZKReceipt",
    "CompiledZKModel",
    "DEFAULT_FIELD",
    "FP4",
    "FiatShamirTranscript",
    "GOLDILOCKS_MODULUS",
    "GuardrailGate",
    "MERSENNE31",
    "ModelCommitment",
    "PipelineCommitment",
    "PipelineVerificationReport",
    "PrimeField",
    "ProverModelState",
    "ProverPipelineState",
    "QuadraticExtensionField",
    "QuantConfig",
    "QuarticExtensionField",
    "SECURITY_PROFILES",
    "SecurityProfile",
    "SixCheckReport",
    "SoundnessAnalysis",
    "VerifiableModel",
    "VerifiablePipeline",
    "VerificationReport",
    "ZKReceipt",
    "analyze_circuit_soundness",
    "apply_rope",
    "commit_model",
    "compile_jax_to_zk_circuit",
    "deserialize_audit_bundle",
    "deserialize_chained_receipt",
    "deserialize_gkr_proof",
    "deserialize_model_commitment",
    "deserialize_pipeline_commitment",
    "deserialize_receipt",
    "estimate_proof_size_bytes",
    "grouped_query_attention",
    "inferenceproofs",
    "inspect_wire_bytes",
    "llama3_block",
    "nn",
    "pallas_kernels",
    "pcs",
    "proofs",
    "prove",
    "resolve_security_profile",
    "run_confidential_eval",
    "run_six_checks_benchmark",
    "serialize_audit_bundle",
    "serialize_chained_receipt",
    "serialize_gkr_proof",
    "serialize_model_commitment",
    "serialize_pipeline_commitment",
    "serialize_receipt",
    "verifiable",
    "verify",
    "verify_audit_bundle",
]
