"""GDAL raster orchestration for the Cloud Repair QA decision engine."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os

import numpy as np
from osgeo import gdal

from .engine import (
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_NODATA,
    ACTION_REJECT,
    ACTION_REVIEW,
    EvaluationConfig,
    MASK_CLEAR,
    MASK_NODATA,
    MASK_THICK,
    MASK_THIN,
    MASK_UNCERTAIN,
    estimate_reference_risk,
    evaluate_window,
)
from . import PLUGIN_NAME, PLUGIN_VERSION

gdal.UseExceptions()


def _open_raster(path, label):
    dataset = gdal.Open(path, gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"Cannot open {label}: {path}")
    return dataset


def _same_grid(reference, dataset, label):
    if (
        dataset.RasterXSize != reference.RasterXSize
        or dataset.RasterYSize != reference.RasterYSize
    ):
        raise ValueError(
            f"{label} dimensions do not match the target raster "
            f"({dataset.RasterXSize}x{dataset.RasterYSize} vs "
            f"{reference.RasterXSize}x{reference.RasterYSize})"
        )

    ref_gt = reference.GetGeoTransform()
    data_gt = dataset.GetGeoTransform()
    if not np.allclose(ref_gt, data_gt, rtol=1e-9, atol=1e-7):
        raise ValueError(
            f"{label} geotransform does not match the target raster"
        )

    ref_srs = reference.GetSpatialRef()
    data_srs = dataset.GetSpatialRef()
    if ref_srs is not None and data_srs is not None:
        if not ref_srs.IsSame(data_srs):
            raise ValueError(f"{label} CRS does not match the target raster")
    elif reference.GetProjection() != dataset.GetProjection():
        raise ValueError(
            f"{label} projection does not match the target raster"
        )


def _band_nodata(band):
    nodata = band.GetNoDataValue()
    if nodata is None:
        return None
    if np.isnan(nodata):
        return None
    return float(nodata)


def _read_block(dataset, xoff, yoff, xsize, ysize):
    """Read a multi-band block as float32 with NoData converted to NaN."""
    block = np.empty((dataset.RasterCount, ysize, xsize), dtype=np.float32)
    for band_index in range(1, dataset.RasterCount + 1):
        band = dataset.GetRasterBand(band_index)
        values = band.ReadAsArray(xoff, yoff, xsize, ysize).astype(np.float32)
        nodata = _band_nodata(band)
        if nodata is not None:
            values[values == nodata] = np.nan
        block[band_index - 1] = values
    return block


def _read_single_band_block(dataset, xoff, yoff, xsize, ysize):
    band = dataset.GetRasterBand(1)
    values = band.ReadAsArray(xoff, yoff, xsize, ysize).astype(np.float32)
    nodata = _band_nodata(band)
    if nodata is not None:
        values[values == nodata] = np.nan
    return values


def _estimate_band_scales(dataset, maximum_dimension=512):
    """Estimate robust normalization scales using a lower-resolution sample."""
    columns = dataset.RasterXSize
    rows = dataset.RasterYSize
    scale_ratio = min(
        1.0, float(maximum_dimension) / float(max(columns, rows))
    )
    sample_columns = max(1, int(round(columns * scale_ratio)))
    sample_rows = max(1, int(round(rows * scale_ratio)))
    scales = []
    for band_index in range(1, dataset.RasterCount + 1):
        band = dataset.GetRasterBand(band_index)
        sample = band.ReadAsArray(
            0,
            0,
            columns,
            rows,
            buf_xsize=sample_columns,
            buf_ysize=sample_rows,
        ).astype(np.float64)
        nodata = _band_nodata(band)
        valid = np.isfinite(sample)
        if nodata is not None:
            valid &= sample != nodata
        values = np.abs(sample[valid])
        if values.size:
            scale = float(np.percentile(values, 95))
        else:
            scale = 1.0
        if not np.isfinite(scale) or scale < 1e-6:
            scale = 1.0
        scales.append(scale)
    return np.asarray(scales, dtype=np.float32)


def _create_output(path, rows, columns, geotransform, projection):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        path,
        columns,
        rows,
        1,
        gdal.GDT_Byte,
        options=["COMPRESS=DEFLATE", "TILED=YES"],
    )
    if dataset is None:
        raise ValueError(f"Cannot create output raster: {path}")
    dataset.SetGeoTransform(geotransform)
    if projection:
        dataset.SetProjection(projection)
    band = dataset.GetRasterBand(1)
    band.SetNoDataValue(255)
    return dataset


def _mask_block(raw_mask):
    values = np.asarray(raw_mask, dtype=np.float32)
    encoded = np.full(values.shape, MASK_NODATA, dtype=np.uint8)
    finite = np.isfinite(values)
    integer_like = np.isclose(values, np.rint(values))
    valid_classes = (
        finite
        & integer_like
        & (values >= MASK_CLEAR)
        & (values <= MASK_UNCERTAIN)
    )
    encoded[valid_classes] = np.rint(values[valid_classes]).astype(np.uint8)
    return encoded


def _percent(count, total):
    if total == 0:
        return 0.0
    return round((float(count) / float(total)) * 100.0, 4)


def evaluate_rasters(
    target_path,
    mask_path,
    candidate_paths,
    action_path,
    selected_path,
    risk_path,
    report_path=None,
    uncertainty_paths=None,
    reference_paths=None,
    config=None,
    uncertainty_scale=1.0,
    block_size=512,
    progress_callback=None,
):
    """Evaluate georeferenced rasters and write decision outputs."""
    config = config or EvaluationConfig()
    uncertainty_paths = list(uncertainty_paths or [])
    reference_paths = list(reference_paths or [])
    candidate_paths = list(candidate_paths)

    if not candidate_paths:
        raise ValueError("At least one candidate raster is required")
    if len(candidate_paths) > 253:
        raise ValueError("At most 253 candidate rasters are supported")
    if uncertainty_paths and len(uncertainty_paths) != len(candidate_paths):
        raise ValueError(
            "The uncertainty layer list must be empty or match candidates "
            "one-to-one"
        )
    if uncertainty_scale <= 0:
        raise ValueError("Uncertainty scale must be greater than zero")
    if block_size < 1:
        raise ValueError("Block size must be at least one pixel")

    target = _open_raster(target_path, "target raster")
    mask_dataset = _open_raster(mask_path, "cloud mask")
    candidate_datasets = [
        _open_raster(path, f"candidate {index + 1}")
        for index, path in enumerate(candidate_paths)
    ]
    uncertainty_datasets = [
        _open_raster(path, f"uncertainty {index + 1}")
        for index, path in enumerate(uncertainty_paths)
    ]
    reference_datasets = [
        _open_raster(path, f"reference {index + 1}")
        for index, path in enumerate(reference_paths)
    ]

    rows = target.RasterYSize
    columns = target.RasterXSize
    bands = target.RasterCount
    geotransform = target.GetGeoTransform()
    projection = target.GetProjection()

    _same_grid(target, mask_dataset, "Cloud mask")
    if mask_dataset.RasterCount != 1:
        raise ValueError("Cloud mask must contain exactly one band")

    for index, dataset in enumerate(candidate_datasets):
        _same_grid(target, dataset, f"Candidate {index + 1}")
        if dataset.RasterCount != bands:
            raise ValueError(
                f"Candidate {index + 1} band count ({dataset.RasterCount}) "
                f"does not match target ({bands})"
            )
    for index, dataset in enumerate(uncertainty_datasets):
        _same_grid(target, dataset, f"Uncertainty {index + 1}")
        if dataset.RasterCount != 1:
            raise ValueError(f"Uncertainty {index + 1} must have one band")
    for index, dataset in enumerate(reference_datasets):
        _same_grid(target, dataset, f"Reference {index + 1}")
        if dataset.RasterCount != bands:
            raise ValueError(
                f"Reference {index + 1} band count does not match target"
            )

    band_scales = _estimate_band_scales(target)
    action_dataset = _create_output(
        action_path, rows, columns, geotransform, projection
    )
    selected_dataset = _create_output(
        selected_path, rows, columns, geotransform, projection
    )
    risk_dataset = _create_output(
        risk_path, rows, columns, geotransform, projection
    )
    action_band = action_dataset.GetRasterBand(1)
    selected_band = selected_dataset.GetRasterBand(1)
    risk_band = risk_dataset.GetRasterBand(1)

    action_counts = {
        ACTION_NODATA: 0,
        ACTION_KEEP: 0,
        ACTION_ACCEPT: 0,
        ACTION_REVIEW: 0,
        ACTION_REJECT: 0,
    }
    mask_counts = {
        MASK_CLEAR: 0,
        MASK_THIN: 0,
        MASK_THICK: 0,
        MASK_UNCERTAIN: 0,
        MASK_NODATA: 0,
    }
    selected_counts = [0] * len(candidate_paths)

    block_rows = max(1, int(block_size))
    block_columns = max(1, int(block_size))
    total_blocks = ((rows + block_rows - 1) // block_rows) * (
        (columns + block_columns - 1) // block_columns
    )
    completed_blocks = 0

    for yoff in range(0, rows, block_rows):
        current_rows = min(block_rows, rows - yoff)
        for xoff in range(0, columns, block_columns):
            current_columns = min(block_columns, columns - xoff)

            raw_mask = _read_single_band_block(
                mask_dataset, xoff, yoff, current_columns, current_rows
            )
            mask = _mask_block(raw_mask)

            candidate_stack = np.empty(
                (len(candidate_paths), bands, current_rows, current_columns),
                dtype=np.float32,
            )
            for index, dataset in enumerate(candidate_datasets):
                candidate_stack[index] = _read_block(
                    dataset, xoff, yoff, current_columns, current_rows
                )

            if uncertainty_datasets:
                uncertainties = np.empty(
                    (len(uncertainty_datasets), current_rows, current_columns),
                    dtype=np.float32,
                )
                for index, dataset in enumerate(uncertainty_datasets):
                    values = _read_single_band_block(
                        dataset, xoff, yoff, current_columns, current_rows
                    )
                    with np.errstate(invalid="ignore"):
                        uncertainties[index] = np.clip(
                            values / float(uncertainty_scale), 0.0, 1.0
                        )
            else:
                uncertainties = None

            if len(reference_datasets) >= 2:
                references = np.empty(
                    (
                        len(reference_datasets),
                        bands,
                        current_rows,
                        current_columns,
                    ),
                    dtype=np.float32,
                )
                for index, dataset in enumerate(reference_datasets):
                    references[index] = _read_block(
                        dataset, xoff, yoff, current_columns, current_rows
                    )
                reference_risk = estimate_reference_risk(
                    references, band_scales
                )
            else:
                reference_risk = None

            result = evaluate_window(
                mask=mask,
                candidates=candidate_stack,
                band_scales=band_scales,
                uncertainties=uncertainties,
                reference_risk=reference_risk,
                config=config,
            )

            action_band.WriteArray(result["action"], xoff, yoff)
            selected_band.WriteArray(result["selected"], xoff, yoff)
            risk_band.WriteArray(result["risk"], xoff, yoff)

            for action_code in action_counts:
                action_counts[action_code] += int(
                    np.count_nonzero(result["action"] == action_code)
                )
            for mask_code in mask_counts:
                mask_counts[mask_code] += int(
                    np.count_nonzero(mask == mask_code)
                )
            accepted = result["action"] == ACTION_ACCEPT
            accepted_indices = result["selected"][accepted]
            for index in range(len(candidate_paths)):
                selected_counts[index] += int(
                    np.count_nonzero(accepted_indices == index + 1)
                )

            completed_blocks += 1
            if progress_callback:
                progress_callback(
                    completed_blocks,
                    total_blocks,
                    f"Evaluated block {completed_blocks}/{total_blocks}",
                )

    action_dataset.FlushCache()
    selected_dataset.FlushCache()
    risk_dataset.FlushCache()
    action_dataset = None
    selected_dataset = None
    risk_dataset = None

    analyzed_pixels = (
        sum(action_counts.values()) - action_counts[ACTION_NODATA]
    )
    warnings_list = []
    if len(candidate_paths) < 2:
        warnings_list.append(
            "Only one candidate was provided. Thick-cloud acceptance still "
            "requires the configured support count."
        )
    if len(uncertainty_datasets) < len(candidate_paths):
        warnings_list.append(
            "One or more candidates have no uncertainty layer; a conservative "
            "penalty was applied."
        )
    if len(reference_datasets) == 1:
        warnings_list.append(
            "Only one reference image was provided; temporal inconsistency "
            "cannot be estimated."
        )
    if not reference_datasets:
        warnings_list.append(
            "No reference images were provided; reference stability was not "
            "evaluated."
        )

    report = {
        "plugin": PLUGIN_NAME,
        "version": PLUGIN_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "target": os.path.abspath(target_path),
            "cloud_mask": os.path.abspath(mask_path),
            "candidates": [
                {
                    "index": index + 1,
                    "path": os.path.abspath(path),
                    "has_uncertainty": bool(index < len(uncertainty_datasets)),
                }
                for index, path in enumerate(candidate_paths)
            ],
            "reference_count": len(reference_datasets),
        },
        "parameters": {
            "uncertainty_scale": float(uncertainty_scale),
            "block_size": int(block_size),
            "thin_max_risk": float(config.thin_max_risk),
            "thin_agreement_max_risk": float(config.thin_agreement_max_risk),
            "thick_max_risk": float(config.thick_max_risk),
            "agreement_max_risk": float(config.agreement_max_risk),
            "reference_max_risk": float(config.reference_max_risk),
            "review_max_risk": float(config.review_max_risk),
            "min_support_for_thick": int(config.min_support_for_thick),
            "no_uncertainty_penalty": float(config.no_uncertainty_penalty),
        },
        "summary": {
            "rows": rows,
            "columns": columns,
            "bands": bands,
            "total_pixels": rows * columns,
            "analyzed_pixels": analyzed_pixels,
            "action_counts": {
                "nodata": action_counts[ACTION_NODATA],
                "keep_original": action_counts[ACTION_KEEP],
                "accept_candidate": action_counts[ACTION_ACCEPT],
                "manual_review": action_counts[ACTION_REVIEW],
                "reject_automatic_repair": action_counts[ACTION_REJECT],
            },
            "action_percent_of_analyzed": {
                "keep_original": _percent(
                    action_counts[ACTION_KEEP], analyzed_pixels
                ),
                "accept_candidate": _percent(
                    action_counts[ACTION_ACCEPT], analyzed_pixels
                ),
                "manual_review": _percent(
                    action_counts[ACTION_REVIEW], analyzed_pixels
                ),
                "reject_automatic_repair": _percent(
                    action_counts[ACTION_REJECT], analyzed_pixels
                ),
            },
            "cloud_mask_counts": {
                "clear": mask_counts[MASK_CLEAR],
                "thin": mask_counts[MASK_THIN],
                "thick": mask_counts[MASK_THICK],
                "uncertain": mask_counts[MASK_UNCERTAIN],
                "outside_analysis": mask_counts[MASK_NODATA],
            },
            "accepted_by_candidate": {
                str(index + 1): count
                for index, count in enumerate(selected_counts)
            },
        },
        "warnings": warnings_list,
    }

    if report_path:
        report_parent = os.path.dirname(os.path.abspath(report_path))
        if report_parent:
            os.makedirs(report_parent, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)

    target = None
    mask_dataset = None
    candidate_datasets = []
    uncertainty_datasets = []
    reference_datasets = []
    return report
