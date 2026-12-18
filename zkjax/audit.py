"""Confidential AI Safety Evaluation & Autonomous Agent Guardrail Attestation Harness."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Callable, Sequence
import jax
import numpy as np

from zkjax.soundness import SecurityProfile, resolve_security_profile
from zkjax.transparent_ai import (
    ModelCommitment,
    ProverModelState,
    VerificationReport,
    ZKReceipt,
    _prove_with_states,
    verify,
)

_COMPARATORS: dict[str, Callable[[float, float], bool]] = {
    "lt": lambda s, t: s < t,
    "le": lambda s, t: s <= t,
    "gt": lambda s, t: s > t,
    "ge": lambda s, t: s >= t,
}


def _default_score_fn(out: np.ndarray) -> float:
    arr = np.asarray(out, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Model output tensor is empty; cannot compute scalar score.")
    return float(arr[0])


def _eval_comparator(score: float, threshold: float, comparator: str) -> bool:
    if comparator not in _COMPARATORS:
        valid = ", ".join(sorted(_COMPARATORS.keys()))
        raise ValueError(f"Unsupported comparator {comparator!r}; choose from {valid}.")
    return bool(_COMPARATORS[comparator](float(score), float(threshold)))


def _hash_canonical_input(x_input: Any) -> str:
    h = hashlib.sha256()
    leaves, _ = jax.tree_util.tree_flatten(x_input)
    for idx, leaf in enumerate(leaves):
        arr = np.ascontiguousarray(np.asarray(leaf))
        h.update(f"|leaf_{idx}:{arr.dtype.str}:{arr.shape}|".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class AuditCaseResult:
    """One cryptographically attested confidential evaluation case."""

    case_id: str
    prompt_sha256: str
    receipt: ZKReceipt
    output_score: float
    passed: bool


def _compute_bundle_digest(
    audit_id: str,
    model_root: str,
    policy_name: str,
    threshold: float,
    comparator: str,
    pass_count: int,
    total_cases: int,
    passed_all: bool,
    cases: Sequence[AuditCaseResult],
) -> str:
    h = hashlib.blake2b(digest_size=32)
    h.update(b"zkjax-audit-bundle-v4|")
    h.update(
        f"{audit_id}|{model_root}|{policy_name}|{threshold:.12g}|{comparator}|{pass_count}|{total_cases}|{int(passed_all)}|".encode(
            "utf-8"
        )
    )
    for c in cases:
        h.update(
            f"{c.case_id}|{c.prompt_sha256}|{c.output_score:.12g}|{int(c.passed)}|{c.receipt.model_commitment.model_root}|".encode(
                "utf-8"
            )
        )
        h.update(c.receipt.gkr_proof.circuit_hash)
        for wk in sorted(c.receipt.gkr_proof.wire_commitments.keys()):
            h.update(wk.encode("utf-8"))
            h.update(np.asarray(c.receipt.gkr_proof.wire_commitments[wk].hypercube_root, dtype=np.int64).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class AuditBundle:
    """Portable, independently verifiable zero-knowledge AI safety & compliance audit bundle."""

    audit_id: str
    model_root: str
    policy_name: str
    threshold: float
    comparator: str
    pass_count: int
    total_cases: int
    passed_all: bool
    cases: list[AuditCaseResult]
    bundle_digest: str

    def to_bytes(self) -> bytes:
        from zkjax.serialization import serialize_audit_bundle

        return serialize_audit_bundle(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "AuditBundle":
        from zkjax.serialization import deserialize_audit_bundle

        return deserialize_audit_bundle(data)

    def summary(self) -> str:
        verdict = "PASS" if self.passed_all else "FAIL"
        return (
            f"AuditBundle({verdict}, id={self.audit_id!r}, policy={self.policy_name!r}, "
            f"passed={self.pass_count}/{self.total_cases}, "
            f"rule='score {self.comparator} {self.threshold}', model={self.model_root[:12]}...)"
        )


@dataclass(frozen=True)
class AuditVerificationReport:
    """Full audit verification verdict produced after checking every case receipt and policy rule."""

    valid: bool
    audit_id: str
    model_root: str
    cases_verified: int
    cases_passed_policy: int
    policy_satisfied: bool
    min_soundness_bits_rate: float
    verify_time_ms: float
    failure_reason: str | None = None

    def __bool__(self) -> bool:
        return self.valid

    def summary(self) -> str:
        status = "VALID" if self.valid else f"INVALID ({self.failure_reason})"
        return (
            f"AuditVerificationReport({status}, audit={self.audit_id!r}, "
            f"verified={self.cases_verified}, policy_passed={self.cases_passed_policy}, "
            f"policy_satisfied={self.policy_satisfied}, min_rate={self.min_soundness_bits_rate:.1f}b, "
            f"time={self.verify_time_ms:.1f}ms)"
        )


def run_confidential_eval(
    prover_state: ProverModelState,
    test_cases: Sequence[tuple[str, Any]],
    *,
    audit_id: str = "confidential-safety-eval",
    policy_name: str = "safety_threshold",
    score_fn: Callable[[np.ndarray], float] | None = None,
    threshold: float = 0.5,
    comparator: str = "lt",
    privacy_mode: str = "full_zk",
    security_level: str | SecurityProfile | None = None,
    num_queries: int | None = None,
    pow_bits: int | None = None,
    interpret: bool | None = None,
) -> AuditBundle:
    """Evaluate a committed model over confidential test inputs and produce an `AuditBundle`.

    Default `privacy_mode='full_zk'` hides BOTH proprietary model weights AND the confidential
    red-team evaluation prompts while cryptographically binding every verified score to `model_root`.
    """
    if not test_cases:
        raise ValueError("test_cases must be non-empty.")
    if comparator not in _COMPARATORS:
        raise ValueError(f"Unsupported comparator={comparator!r}.")
    if privacy_mode not in ("full_zk", "weights_only"):
        raise ValueError(f"Unsupported privacy_mode={privacy_mode!r}.")

    scorer = score_fn or _default_score_fn
    model_root = prover_state.public_commitment.model_root
    cases: list[AuditCaseResult] = []
    pass_count = 0

    for case_id, x_input in test_cases:
        prompt_sha = _hash_canonical_input(x_input)
        _, receipt, _, _ = _prove_with_states(
            None,  # type: ignore[arg-type]
            None,
            x_input,
            prover_state=prover_state,
            privacy=privacy_mode,
            num_queries=num_queries,
            interpret=interpret,
            pow_bits=pow_bits,
            security_level=security_level,
            private_outputs=False,
        )
        score = float(scorer(receipt.dequantized_outputs[0]))
        passed = _eval_comparator(score, threshold, comparator)
        if passed:
            pass_count += 1
        cases.append(
            AuditCaseResult(
                case_id=str(case_id),
                prompt_sha256=prompt_sha,
                receipt=receipt,
                output_score=score,
                passed=passed,
            )
        )

    total_cases = len(cases)
    passed_all = pass_count == total_cases
    digest = _compute_bundle_digest(
        audit_id=audit_id,
        model_root=model_root,
        policy_name=policy_name,
        threshold=threshold,
        comparator=comparator,
        pass_count=pass_count,
        total_cases=total_cases,
        passed_all=passed_all,
        cases=cases,
    )
    return AuditBundle(
        audit_id=audit_id,
        model_root=model_root,
        policy_name=policy_name,
        threshold=float(threshold),
        comparator=comparator,
        pass_count=pass_count,
        total_cases=total_cases,
        passed_all=passed_all,
        cases=cases,
        bundle_digest=digest,
    )


def verify_audit_bundle(
    bundle: AuditBundle,
    *,
    expected_model_commitment: ModelCommitment | None = None,
    expected_prompt_hashes: dict[str, str] | None = None,
    score_fn: Callable[[np.ndarray], float] | None = None,
    min_soundness_bits: float | None = None,
    expected_security_level: str | SecurityProfile | None = None,
    interpret: bool | None = None,
) -> AuditVerificationReport:
    """Cryptographically verify all proofs, output scores, prompt hashes, and policy verdicts."""
    t0 = time.perf_counter()
    target_root = (
        expected_model_commitment.model_root
        if expected_model_commitment is not None
        else bundle.model_root
    )
    scorer = score_fn or _default_score_fn

    def _fail(reason: str, verified: int = 0, passed: int = 0) -> AuditVerificationReport:
        return AuditVerificationReport(
            valid=False,
            audit_id=bundle.audit_id,
            model_root=target_root,
            cases_verified=verified,
            cases_passed_policy=passed,
            policy_satisfied=False,
            min_soundness_bits_rate=0.0,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            failure_reason=reason,
        )

    if bundle.comparator not in _COMPARATORS:
        return _fail(f"Invalid comparator {bundle.comparator!r}.")
    if bundle.model_root != target_root:
        return _fail("AuditBundle model_root mismatches expected ModelCommitment.")
    if not bundle.cases or len(bundle.cases) != bundle.total_cases:
        return _fail("AuditBundle total_cases mismatch.")

    recomputed_digest = _compute_bundle_digest(
        audit_id=bundle.audit_id,
        model_root=bundle.model_root,
        policy_name=bundle.policy_name,
        threshold=bundle.threshold,
        comparator=bundle.comparator,
        pass_count=bundle.pass_count,
        total_cases=bundle.total_cases,
        passed_all=bundle.passed_all,
        cases=bundle.cases,
    )
    if recomputed_digest != bundle.bundle_digest:
        return _fail("AuditBundle integrity digest mismatch.")

    if expected_prompt_hashes is not None:
        actual_hashes = {c.case_id: c.prompt_sha256 for c in bundle.cases}
        if actual_hashes != expected_prompt_hashes:
            return _fail("Audit prompt hash commitments do not match expected test suite.")

    verified_count = 0
    passed_count = 0
    min_rate: float | None = None
    seen_case_ids: set[str] = set()

    for case in bundle.cases:
        if case.case_id in seen_case_ids:
            return _fail(f"Duplicate case_id {case.case_id!r} in AuditBundle.", verified_count, passed_count)
        seen_case_ids.add(case.case_id)

        if case.receipt.model_commitment.model_root != target_root:
            return _fail(
                f"Case {case.case_id!r} uses different model_root than bundle.",
                verified_count,
                passed_count,
            )

        rep = verify(
            case.receipt,
            model_commitment=expected_model_commitment,
            interpret=interpret,
            min_soundness_bits=min_soundness_bits,
            expected_security_level=expected_security_level,
        )
        if not rep.valid:
            return _fail(
                f"Case {case.case_id!r} proof verification failed: {rep.reason}",
                verified_count,
                passed_count,
            )

        recomputed_score = float(scorer(case.receipt.dequantized_outputs[0]))
        if not np.isclose(recomputed_score, case.output_score, atol=1e-9):
            return _fail(
                f"Case {case.case_id!r} reported score {case.output_score} != verified output score {recomputed_score}.",
                verified_count,
                passed_count,
            )
        recomputed_pass = _eval_comparator(recomputed_score, bundle.threshold, bundle.comparator)
        if recomputed_pass != case.passed:
            return _fail(
                f"Case {case.case_id!r} reported passed={case.passed} != policy result {recomputed_pass}.",
                verified_count,
                passed_count,
            )

        verified_count += 1
        if recomputed_pass:
            passed_count += 1
        min_rate = rep.total_soundness_bits_rate if min_rate is None else min(min_rate, rep.total_soundness_bits_rate)

    if passed_count != bundle.pass_count or (passed_count == bundle.total_cases) != bundle.passed_all:
        return _fail("AuditBundle summary counts mismatch verified case outcomes.", verified_count, passed_count)

    return AuditVerificationReport(
        valid=True,
        audit_id=bundle.audit_id,
        model_root=target_root,
        cases_verified=verified_count,
        cases_passed_policy=passed_count,
        policy_satisfied=bundle.passed_all,
        min_soundness_bits_rate=0.0 if min_rate is None else min_rate,
        verify_time_ms=(time.perf_counter() - t0) * 1000.0,
    )


class GuardrailGate:
    """Zero-knowledge safety guardrail attesting autonomous AI agent actions against a policy."""

    def __init__(
        self,
        prover_state: ProverModelState,
        *,
        policy_name: str = "agent_guardrail",
        score_fn: Callable[[np.ndarray], float] | None = None,
        security_level: str | SecurityProfile | None = None,
        threshold: float = 0.5,
        comparator: str = "lt",
    ) -> None:
        if comparator not in _COMPARATORS:
            raise ValueError(f"Unsupported comparator={comparator!r}.")
        self.prover_state = prover_state
        self.policy_name = policy_name
        self.score_fn = score_fn or _default_score_fn
        self.security_level = (
            resolve_security_profile(security_level) if security_level is not None else None
        )
        self.threshold = float(threshold)
        self.comparator = comparator

    def attest_action(
        self,
        action_features: Any,
        *,
        threshold: float | None = None,
        comparator: str | None = None,
        privacy_mode: str = "full_zk",
        num_queries: int | None = None,
        pow_bits: int | None = None,
        interpret: bool | None = None,
    ) -> tuple[bool, ZKReceipt]:
        """Classify `action_features` under ZK and return `(allowed, receipt)`."""
        eff_thresh = self.threshold if threshold is None else float(threshold)
        eff_cmp = self.comparator if comparator is None else comparator
        _, receipt, _, _ = _prove_with_states(
            None,  # type: ignore[arg-type]
            None,
            action_features,
            prover_state=self.prover_state,
            privacy=privacy_mode,
            num_queries=num_queries,
            interpret=interpret,
            pow_bits=pow_bits,
            security_level=self.security_level,
            private_outputs=False,
        )
        score = float(self.score_fn(receipt.dequantized_outputs[0]))
        allowed = _eval_comparator(score, eff_thresh, eff_cmp)
        return allowed, receipt

    @staticmethod
    def verify_action_attestation(
        receipt: ZKReceipt,
        *,
        expected_model_commitment: ModelCommitment,
        threshold: float = 0.5,
        comparator: str = "lt",
        score_fn: Callable[[np.ndarray], float] | None = None,
        min_soundness_bits: float | None = None,
        expected_security_level: str | SecurityProfile | None = None,
        interpret: bool | None = None,
    ) -> tuple[bool, VerificationReport]:
        """Verify both proof validity AND that the attested guardrail score passes policy."""
        scorer = score_fn or _default_score_fn
        rep = verify(
            receipt,
            model_commitment=expected_model_commitment,
            interpret=interpret,
            min_soundness_bits=min_soundness_bits,
            expected_security_level=expected_security_level,
        )
        if not rep.valid:
            return False, rep
        score = float(scorer(receipt.dequantized_outputs[0]))
        allowed = _eval_comparator(score, threshold, comparator)
        return allowed, rep
