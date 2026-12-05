"""Proposed Dual-Branch Hybrid Deep Learning package (Task T3.3)."""

from src.models.proposed.attention import DualBranchAttentionFusion
from src.models.proposed.dual_branch_net import (
    DualBranchDataset,
    DualBranchHybridNet,
    ProposedExperimentResult,
    ProposedTrainingOutput,
    build_dual_branch_dataset,
    run_proposed_and_ablation_experiments,
    train_dual_branch_model,
)
from src.models.proposed.optuna_tuner import (
    OptunaStudyResult,
    ResidualBoosterOutput,
    fit_validation_residual_booster,
    run_optuna_study,
)
from src.models.proposed.spatial_branch import CausalTCNBlock, SpatialCNNBranch
from src.models.proposed.temporal_branch import TemporalBiLSTMBranch

__all__ = [
    "CausalTCNBlock",
    "DualBranchAttentionFusion",
    "DualBranchDataset",
    "DualBranchHybridNet",
    "OptunaStudyResult",
    "ProposedExperimentResult",
    "ProposedTrainingOutput",
    "ResidualBoosterOutput",
    "SpatialCNNBranch",
    "TemporalBiLSTMBranch",
    "build_dual_branch_dataset",
    "fit_validation_residual_booster",
    "run_optuna_study",
    "run_proposed_and_ablation_experiments",
    "train_dual_branch_model",
]
