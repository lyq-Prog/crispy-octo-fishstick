"""Cloud Repair QA QGIS plugin."""

from __future__ import annotations


def classFactory(iface):  # noqa: N802 - QGIS plugin entry point
    """Create the plugin instance for QGIS."""
    from .plugin import CloudRepairQAPlugin

    return CloudRepairQAPlugin(iface)
