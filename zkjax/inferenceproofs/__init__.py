"""Lucid Computing `inferenceproofs.ai` (`adapter/1`) integration for `zkjax`."""

from zkjax.inferenceproofs.adapter import run_adapter_subcommand
from zkjax.inferenceproofs.harness import (
    SixCheckReport,
    make_quantity,
    run_six_checks_benchmark,
)
from zkjax.inferenceproofs.model import (
    TokenLMConfig,
    build_lm_fn,
    compute_model_dir_digest,
    create_tiny_lm_model_dir,
    generate_unproved_reference,
    load_model_dir,
    perturb_model_dir,
    tokens_to_onehot,
)

__all__ = [
    "SixCheckReport",
    "TokenLMConfig",
    "build_lm_fn",
    "compute_model_dir_digest",
    "create_tiny_lm_model_dir",
    "generate_unproved_reference",
    "load_model_dir",
    "make_quantity",
    "perturb_model_dir",
    "run_adapter_subcommand",
    "run_six_checks_benchmark",
    "tokens_to_onehot",
]
