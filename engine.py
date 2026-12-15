"""Numerical decision engine for cloud-repair candidate acceptance."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

ACTION_NODATA = 0
ACTION_KEEP = 1
ACTION_ACCEPT = 2
ACTION_REVIEW = 3
ACTION_REJECT = 4

SELECTED_NONE = 0
SELECTED_REVIEW = 254
SELECTED_REJECT = 255
SELECTED_NODATA = 0

MASK_CLEAR = 0
MASK_THIN = 1
MASK_THICK = 2
MASK_UNCERTAIN = 3
MASK_NODATA = 255


@dataclass(frozen=True)
class EvaluationConfig:
    """Conservative thresholds for per-pixel decisions."""

    thin_max_risk: float = 0.55
    thin_agreement_max_risk: float = 0.35
    thick_max_risk: float = 0.35
    agreement_max_risk: float = 0.18
    reference_max_risk: float = 0.20
    review_max_risk: float = 0.85
    min_support_for_thick: int = 2
    no_uncertainty_penalty: float = 0.25
    uncertainty_weight: float = 0.70


def _nanmedian(values, axis):
    """Return nanmedian without emitting expected all-NaN warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def estimate_reference_risk(reference_stack, band_scales):
    """Estimate per-pixel temporal inconsistency from reference images.

    Parameters
    ----------
    reference_stack:
        Array with shape ``(references, bands, rows, columns)``. Missing
        values must be NaN.
    band_scales:
        Positive per-band scale array with shape ``(bands,)``.
    """
    stack = np.asarray(reference_stack, dtype=np.float32)
    scales = np.asarray(band_scales, dtype=np.float32)
    if stack.ndim != 4:
        raise ValueError("reference_stack must have four dimensions")
    rows, columns = stack.shape[2:]
    if stack.shape[0] < 2:
        return np.zeros((rows, columns), dtype=np.float32)

    safe_scales = np.maximum(scales, 1e-6)[None, :, None, None]
    median = _nanmedian(stack, axis=0)
    valid_count = np.isfinite(stack).sum(axis=0).max(axis=0)
    mad = _nanmedian(np.abs(stack - median[None, ...]) / safe_scales, axis=0)
    risk = _nanmedian(mad, axis=0)
    risk = np.where(valid_count >= 2, risk, 0.5)
    return np.clip(risk, 0.0, 1.0).astype(np.float32)


def evaluate_window(
    mask,
    candidates,
    band_scales,
    uncertainties=None,
    reference_risk=None,
    config=None,
):
    """Evaluate one raster window.

    Parameters
    ----------
    mask:
        Two-dimensional array using 0 clear, 1 thin, 2 thick, 3 uncertain,
        and 255 outside analysis.
    candidates:
        Four-dimensional array ``(candidate, band, row, column)``.
        Missing or invalid values must be NaN.
    band_scales:
        Positive normalization scales with shape ``(bands,)``.
    uncertainties:
        Optional normalized uncertainty array with shape
        ``(candidate, row, column)``. Higher means less reliable. NaN means
        that no uncertainty layer is available for that candidate.
    reference_risk:
        Optional per-pixel temporal inconsistency in ``[0, 1]``.
    config:
        Optional :class:`EvaluationConfig`.
    """
    config = config or EvaluationConfig()
    mask = np.asarray(mask, dtype=np.int16)
    candidates = np.asarray(candidates, dtype=np.float32)
    scales = np.asarray(band_scales, dtype=np.float32)

    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if candidates.ndim != 4:
        raise ValueError(
            "candidates must have shape (candidate, band, row, column)"
        )

    count, band_count, rows, columns = candidates.shape
    if count < 1:
        raise ValueError("at least one candidate is required")
    if mask.shape != (rows, columns):
        raise ValueError("mask and candidate dimensions do not match")
    if scales.shape != (band_count,):
        raise ValueError("band_scales length must match candidate band count")
    if np.any(scales <= 0):
        raise ValueError("band_scales must be positive")

    if uncertainties is None:
        uncertainty_stack = np.full(
            (count, rows, columns), np.nan, dtype=np.float32
        )
    else:
        uncertainty_stack = np.asarray(uncertainties, dtype=np.float32)
        if uncertainty_stack.shape != (count, rows, columns):
            raise ValueError(
                "uncertainty stack shape does not match candidates"
            )

    if reference_risk is None:
        ref_risk = np.zeros((rows, columns), dtype=np.float32)
    else:
        ref_risk = np.asarray(reference_risk, dtype=np.float32)
        if ref_risk.shape != (rows, columns):
            raise ValueError("reference_risk shape does not match the window")
        ref_risk = np.where(np.isfinite(ref_risk), ref_risk, 1.0)
        ref_risk = np.clip(ref_risk, 0.0, 1.0)

    finite_candidates = np.isfinite(candidates)
    valid = finite_candidates.all(axis=1)
    safe_candidates = np.where(valid[:, None, :, :], candidates, np.nan)
    valid_count = valid.sum(axis=0).astype(np.uint8)

    consensus = _nanmedian(safe_candidates, axis=0)
    safe_scales = np.maximum(scales, 1e-6)[None, :, None, None]
    deviation_all = _nanmedian(
        np.abs(safe_candidates - consensus[None, ...]) / safe_scales,
        axis=1,
    )
    deviation_all = np.clip(deviation_all, 0.0, 1.0)

    disagreement = _nanmedian(deviation_all, axis=0)
    disagreement = np.where(valid_count >= 2, disagreement, 1.0)
    disagreement = np.clip(disagreement, 0.0, 1.0)

    has_uncertainty = np.isfinite(uncertainty_stack)
    normalized_uncertainty = np.clip(uncertainty_stack, 0.0, 1.0)
    uncertainty_dominant = (
        config.uncertainty_weight * normalized_uncertainty
        + (1.0 - config.uncertainty_weight) * deviation_all
    )
    with_uncertainty = np.clip(
        uncertainty_dominant
        + 0.2 * np.abs(normalized_uncertainty - deviation_all),
        0.0,
        1.0,
    )
    without_uncertainty = np.minimum(
        1.0, deviation_all + config.no_uncertainty_penalty
    )
    candidate_risk = np.where(
        has_uncertainty, with_uncertainty, without_uncertainty
    )
    candidate_risk = np.where(valid, candidate_risk, np.inf)

    best_index = np.argmin(candidate_risk, axis=0).astype(np.uint8)
    best_risk = np.take_along_axis(
        candidate_risk, best_index[None, :, :], axis=0
    )[0]
    any_valid = valid_count > 0
    best_risk = np.where(any_valid, best_risk, 1.0)
    best_risk = np.clip(best_risk, 0.0, 1.0)

    action = np.full((rows, columns), ACTION_REVIEW, dtype=np.uint8)
    selected = np.zeros((rows, columns), dtype=np.uint8)
    output_risk = np.full((rows, columns), 255, dtype=np.uint8)

    in_analysis = (mask >= MASK_CLEAR) & (mask <= MASK_UNCERTAIN)
    action[~in_analysis] = ACTION_NODATA
    output_risk[~in_analysis] = 255

    clear = in_analysis & (mask == MASK_CLEAR)
    action[clear] = ACTION_KEEP
    selected[clear] = SELECTED_NONE
    output_risk[clear] = 0

    thin = in_analysis & (mask == MASK_THIN)
    thin_accept = (
        thin
        & any_valid
        & (best_risk <= config.thin_max_risk)
        & (
            (valid_count < 2)
            | (disagreement <= config.thin_agreement_max_risk)
        )
    )
    thin_review = (
        thin & ~thin_accept & any_valid & (best_risk <= config.review_max_risk)
    )
    thin_reject = thin & ~thin_accept & ~thin_review
    _set_accept(
        action, selected, output_risk, thin_accept, best_index, best_risk
    )
    action[thin_review] = ACTION_REVIEW
    selected[thin_review] = SELECTED_REVIEW
    output_risk[thin_review] = np.maximum(
        50, np.rint(best_risk[thin_review] * 100.0).astype(np.uint8)
    )
    action[thin_reject] = ACTION_REJECT
    selected[thin_reject] = SELECTED_REJECT
    output_risk[thin_reject] = 100

    thick = in_analysis & (mask == MASK_THICK)
    thick_accept = (
        thick
        & any_valid
        & (valid_count >= config.min_support_for_thick)
        & (disagreement <= config.agreement_max_risk)
        & (best_risk <= config.thick_max_risk)
        & (ref_risk <= config.reference_max_risk)
    )
    thick_review = (
        thick
        & ~thick_accept
        & any_valid
        & (best_risk <= config.review_max_risk)
    )
    thick_reject = thick & ~thick_accept & ~thick_review
    _set_accept(
        action, selected, output_risk, thick_accept, best_index, best_risk
    )
    action[thick_review] = ACTION_REVIEW
    selected[thick_review] = SELECTED_REVIEW
    output_risk[thick_review] = np.maximum(
        50, np.rint(best_risk[thick_review] * 100.0).astype(np.uint8)
    )
    action[thick_reject] = ACTION_REJECT
    selected[thick_reject] = SELECTED_REJECT
    output_risk[thick_reject] = 100

    uncertain = in_analysis & (mask == MASK_UNCERTAIN)
    uncertain_review = (
        uncertain & any_valid & (best_risk <= config.review_max_risk)
    )
    uncertain_reject = uncertain & ~uncertain_review
    action[uncertain_review] = ACTION_REVIEW
    selected[uncertain_review] = SELECTED_REVIEW
    output_risk[uncertain_review] = np.maximum(
        50, np.rint(best_risk[uncertain_review] * 100.0).astype(np.uint8)
    )
    action[uncertain_reject] = ACTION_REJECT
    selected[uncertain_reject] = SELECTED_REJECT
    output_risk[uncertain_reject] = 100

    return {
        "action": action,
        "selected": selected,
        "risk": output_risk,
        "best_risk": (best_risk * 100.0).astype(np.uint8),
        "valid_count": valid_count,
        "disagreement": (disagreement * 100.0).astype(np.uint8),
    }


def _set_accept(
    action, selected, output_risk, accept_mask, best_index, best_risk
):
    """Write accepted candidate decisions into output arrays."""
    if not np.any(accept_mask):
        return
    action[accept_mask] = ACTION_ACCEPT
    selected[accept_mask] = best_index[accept_mask] + 1
    risk_values = np.rint(best_risk[accept_mask] * 100.0)
    output_risk[accept_mask] = np.clip(risk_values, 0, 100).astype(np.uint8)
