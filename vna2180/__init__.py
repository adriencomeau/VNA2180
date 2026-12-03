#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA2180 package.

This package provides hardware control, measurement processing,
calibration, analysis, plotting, and persistence utilities for
the VNA2180 vector network analyzer.
"""

__version__ = "1.2.3"

from .hardware import VNA2180
from .rawio import VNARawIO
from .measurement import VNAMeasurement
from .processing import VNAMeasurementProcessor
from .calibration import VNACalibration
from .analysis import VNAAnalyzer
from .printer import VNAPrinter
from .plotter import VNAPlotter

__all__ = [
    "VNA2180",
    "VNARawIO",
    "VNAMeasurement",
    "VNAMeasurementProcessor",
    "VNACalibration",
    "VNAAnalyzer",
    "VNAPrinter",
    "VNAPlotter",
]
