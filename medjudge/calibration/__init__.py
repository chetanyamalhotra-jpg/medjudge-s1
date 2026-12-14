"""Vector calibration, finite-sample LTT conformal risk control, and energy OOD gating."""

from medjudge.calibration.ltt_conformal import (
    LttCalibrationResult,
    LttThresholdResult,
    fit_ltt_thresholds,
    min_n_for_zero_error_certification,
    one_sided_clopper_pearson_ucb,
)
from medjudge.calibration.ood_energy import (
    EnergyOodGate,
    compute_energy_score,
    compute_neg_entropy,
)
from medjudge.calibration.ood_mahalanobis import HybridOodGate, MahalanobisOodGate
from medjudge.calibration.vector_scaling import (
    VectorCalibrator,
    fit_prior_shift_bias,
)

__all__ = [
    "EnergyOodGate",
    "HybridOodGate",
    "LttCalibrationResult",
    "LttThresholdResult",
    "MahalanobisOodGate",
    "VectorCalibrator",
    "compute_energy_score",
    "compute_neg_entropy",
    "fit_ltt_thresholds",
    "fit_prior_shift_bias",
    "min_n_for_zero_error_certification",
    "one_sided_clopper_pearson_ucb",
]
