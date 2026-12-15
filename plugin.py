"""QGIS menu and Processing provider registration."""

from __future__ import annotations

import os

from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction
from qgis.core import QgsApplication

from .processing.provider import CloudRepairQAProvider


class CloudRepairQAPlugin:
    """Register the Cloud Repair QA Processing provider."""

    MENU_TEXT = "&Cloud Repair QA"

    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.action = None

    def initGui(self):  # noqa: N802 - QGIS plugin API
        """Register provider, menu action, and toolbar action."""
        self.provider = CloudRepairQAProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

        icon_path = os.path.join(
            os.path.dirname(__file__), "icons", "icon.svg"
        )
        self.action = QAction(
            QIcon(icon_path),
            "Evaluate Cloud Repair Candidates",
            self.iface.mainWindow(),
        )
        self.action.triggered.connect(self.open_algorithm_dialog)
        self.iface.addPluginToRasterMenu(self.MENU_TEXT, self.action)
        self.iface.addToolBarIcon(self.action)

    def unload(self):
        """Remove the provider and user-interface actions."""
        if self.action is not None:
            self.iface.removeToolBarIcon(self.action)
            self.iface.removePluginRasterMenu(self.MENU_TEXT, self.action)
            self.action = None
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None

    def open_algorithm_dialog(self):
        """Open the Processing dialog for the main algorithm."""
        import processing

        processing.execAlgorithmDialog(
            "cloud_repair_qa:evaluate_candidates", {}
        )
