"""QGIS Processing algorithm for cloud-repair result acceptance."""

from __future__ import annotations

from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterRasterLayer,
)

from ..core.engine import EvaluationConfig
from ..core.raster import evaluate_rasters


def _layer_paths(layers):
    """Return normalized local or /vsi raster paths from QGIS layers."""
    paths = []
    for layer in layers or []:
        if layer is None or not layer.isValid():
            continue
        source = layer.source().strip()
        if source:
            paths.append(source.split("|")[0])
    return paths


class EvaluateCandidatesAlgorithm(QgsProcessingAlgorithm):
    """Audit cloud-removal results with conservative evidence rules."""

    TARGET = "TARGET"
    MASK = "MASK"
    CANDIDATES = "CANDIDATES"
    UNCERTAINTIES = "UNCERTAINTIES"
    REFERENCES = "REFERENCES"
    UNCERTAINTY_SCALE = "UNCERTAINTY_SCALE"
    THIN_MAX_RISK = "THIN_MAX_RISK"
    THICK_MAX_RISK = "THICK_MAX_RISK"
    AGREEMENT_MAX_RISK = "AGREEMENT_MAX_RISK"
    REFERENCE_MAX_RISK = "REFERENCE_MAX_RISK"
    REVIEW_MAX_RISK = "REVIEW_MAX_RISK"
    MIN_SUPPORT = "MIN_SUPPORT"
    BLOCK_SIZE = "BLOCK_SIZE"
    ACTION_OUTPUT = "ACTION_OUTPUT"
    SELECTED_OUTPUT = "SELECTED_OUTPUT"
    RISK_OUTPUT = "RISK_OUTPUT"
    REPORT_OUTPUT = "REPORT_OUTPUT"

    def name(self):
        return "evaluate_candidates"

    def displayName(self):  # noqa: N802 - QGIS Processing API
        return "Evaluate Cloud Repair Candidates"

    def group(self):
        return "Cloud Repair QA"

    def groupId(self):  # noqa: N802 - QGIS Processing API
        return "cloud_repair_qa"

    def shortHelpString(self):  # noqa: N802 - QGIS Processing API
        return (
            "<p>Audits outputs from multiple cloud-removal tools without "
            "running or training a cloud-removal model.</p>"
            "<p>The cloud mask must use 0=clear, 1=thin, 2=thick, "
            "3=uncertain. Candidate 1..N are compared with the original "
            "observation. The algorithm writes keep, accept, review, and "
            "reject decisions, a selected-candidate map, a risk map, and an "
            "optional JSON audit report.</p>"
            "<p>All raster inputs must share one CRS, extent, pixel grid, "
            "size, and band count. Candidate uncertainty layers are optional "
            "and must be paired with candidates in the same order.</p>"
            "<p>The default policy is conservative: insufficient thick-cloud "
            "evidence is not automatically accepted.</p>"
        )

    def createInstance(self):  # noqa: N802 - QGIS Processing API
        return EvaluateCandidatesAlgorithm()

    def initAlgorithm(self, config=None):  # noqa: N802 - QGIS Processing API
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.TARGET, "Original cloudy target image"
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterLayer(
                self.MASK,
                "Cloud mask (0=clear, 1=thin, 2=thick, 3=uncertain)",
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.CANDIDATES,
                "Candidate cloud-removal results (ordered, 1..N)",
                layerType=QgsProcessing.TypeRaster,
                optional=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.UNCERTAINTIES,
                "Optional uncertainty rasters, ordered like candidates",
                layerType=QgsProcessing.TypeRaster,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.REFERENCES,
                "Optional historical reference rasters",
                layerType=QgsProcessing.TypeRaster,
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.UNCERTAINTY_SCALE,
                "Uncertainty scale (value for maximum uncertainty)",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=1.0,
                minValue=0.000001,
                maxValue=1.0e12,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.THIN_MAX_RISK,
                "Maximum risk for accepting thin-cloud correction",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.55,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.THICK_MAX_RISK,
                "Maximum risk for accepting thick-cloud reconstruction",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.35,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.AGREEMENT_MAX_RISK,
                "Maximum candidate disagreement for thick-cloud acceptance",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.18,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.REFERENCE_MAX_RISK,
                "Maximum temporal reference inconsistency",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.20,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.REVIEW_MAX_RISK,
                "Maximum risk retained for manual review",
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.85,
                minValue=0.0,
                maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_SUPPORT,
                "Minimum valid candidates required for thick cloud",
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=2,
                minValue=1,
                maxValue=253,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.BLOCK_SIZE,
                "Processing block size in pixels",
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=512,
                minValue=16,
                maxValue=8192,
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.ACTION_OUTPUT, "Action map"
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.SELECTED_OUTPUT, "Selected-candidate map"
            )
        )
        self.addParameter(
            QgsProcessingParameterRasterDestination(
                self.RISK_OUTPUT, "Risk map (0-100)"
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.REPORT_OUTPUT,
                "JSON audit report",
                fileFilter="JSON report (*.json)",
                optional=True,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        target_layer = self.parameterAsRasterLayer(
            parameters, self.TARGET, context
        )
        mask_layer = self.parameterAsRasterLayer(
            parameters, self.MASK, context
        )
        if target_layer is None or not target_layer.isValid():
            raise ValueError("A valid target raster layer is required")
        if mask_layer is None or not mask_layer.isValid():
            raise ValueError("A valid cloud mask raster layer is required")

        candidate_layers = self.parameterAsLayerList(
            parameters, self.CANDIDATES, context
        )
        uncertainty_layers = (
            self.parameterAsLayerList(parameters, self.UNCERTAINTIES, context)
            if self.UNCERTAINTIES in parameters
            else []
        )
        reference_layers = (
            self.parameterAsLayerList(parameters, self.REFERENCES, context)
            if self.REFERENCES in parameters
            else []
        )

        candidate_paths = _layer_paths(candidate_layers)
        uncertainty_paths = _layer_paths(uncertainty_layers)
        reference_paths = _layer_paths(reference_layers)
        if not candidate_paths:
            raise ValueError(
                "Select at least one candidate cloud-removal raster"
            )
        if uncertainty_paths and len(uncertainty_paths) != len(
            candidate_paths
        ):
            raise ValueError(
                "Select either no uncertainty rasters or one per candidate"
            )

        config = EvaluationConfig(
            thin_max_risk=self.parameterAsDouble(
                parameters, self.THIN_MAX_RISK, context
            ),
            thick_max_risk=self.parameterAsDouble(
                parameters, self.THICK_MAX_RISK, context
            ),
            agreement_max_risk=self.parameterAsDouble(
                parameters, self.AGREEMENT_MAX_RISK, context
            ),
            reference_max_risk=self.parameterAsDouble(
                parameters, self.REFERENCE_MAX_RISK, context
            ),
            review_max_risk=self.parameterAsDouble(
                parameters, self.REVIEW_MAX_RISK, context
            ),
            min_support_for_thick=self.parameterAsInt(
                parameters, self.MIN_SUPPORT, context
            ),
        )

        action_path = self.parameterAsOutputLayer(
            parameters, self.ACTION_OUTPUT, context
        )
        selected_path = self.parameterAsOutputLayer(
            parameters, self.SELECTED_OUTPUT, context
        )
        risk_path = self.parameterAsOutputLayer(
            parameters, self.RISK_OUTPUT, context
        )
        report_path = (
            self.parameterAsFileOutput(parameters, self.REPORT_OUTPUT, context)
            if self.REPORT_OUTPUT in parameters
            else None
        )

        def progress_callback(done, total, message):
            feedback.setProgress(int((done / max(total, 1)) * 100.0))
            feedback.pushInfo(message)

        report = evaluate_rasters(
            target_path=_layer_paths([target_layer])[0],
            mask_path=_layer_paths([mask_layer])[0],
            candidate_paths=candidate_paths,
            action_path=action_path,
            selected_path=selected_path,
            risk_path=risk_path,
            report_path=report_path,
            uncertainty_paths=uncertainty_paths,
            reference_paths=reference_paths,
            config=config,
            uncertainty_scale=self.parameterAsDouble(
                parameters, self.UNCERTAINTY_SCALE, context
            ),
            block_size=self.parameterAsInt(
                parameters, self.BLOCK_SIZE, context
            ),
            progress_callback=progress_callback,
        )

        summary = report["summary"]
        feedback.pushInfo(
            "Accepted pixels: {0}; review: {1}; reject: {2}".format(
                summary["action_counts"]["accept_candidate"],
                summary["action_counts"]["manual_review"],
                summary["action_counts"]["reject_automatic_repair"],
            )
        )

        results = {
            self.ACTION_OUTPUT: action_path,
            self.SELECTED_OUTPUT: selected_path,
            self.RISK_OUTPUT: risk_path,
        }
        if report_path:
            results[self.REPORT_OUTPUT] = report_path
        return results
