"""Processing provider registration."""

from __future__ import annotations

import os

from qgis.PyQt.QtGui import QIcon
from qgis.core import QgsProcessingProvider

from .algorithm import EvaluateCandidatesAlgorithm
from ..core import PLUGIN_VERSION


class CloudRepairQAProvider(QgsProcessingProvider):
    """Provide the Cloud Repair QA Processing algorithms."""

    def id(self):
        return "cloud_repair_qa"

    def name(self):
        return "Cloud Repair QA"

    def longName(self):  # noqa: N802 - QGIS Processing API
        return "Cloud Repair QA - Model-Agnostic Result Acceptance"

    def version(self):
        return PLUGIN_VERSION

    def icon(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "icons", "icon.svg"
        )
        return QIcon(path)

    def loadAlgorithms(self):  # noqa: N802 - QGIS Processing API
        self.addAlgorithm(EvaluateCandidatesAlgorithm())
