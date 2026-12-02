#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA measurement container.

This module defines a lightweight container around a pandas DataFrame
that tracks pipeline state for a VNA measurement.

It does not perform decoding, conditioning, calibration, plotting,
or analysis.
"""

# ============================================================
# Imports
# ============================================================

# Third-party


# ============================================================
# Measurement container
# ============================================================

class VNAMeasurement:
    """Container for VNA measurement data and pipeline state.

    This class owns a pandas DataFrame and formalizes the processing
    pipeline stages that already exist implicitly via ``df.attrs``.

    Pipeline stages (by convention)
    -------------------------------
      raw → decoded → conditioned → phasors → averaged → calibrated

    Notes
    -----
    * This class does not modify data values.
    * It exists to make pipeline state explicit and testable.
    """

    def __init__(self, df):
        self.df = df

    # --------------------------------------------------------
    # Stage helpers
    # --------------------------------------------------------

    def mark(self, stage):
        """Mark a pipeline stage as completed."""
        self.df.attrs[stage] = True
        return self

    def require(self, stage):
        """Require that a given pipeline stage has been completed."""
        if not self.df.attrs.get(stage, False):
            raise RuntimeError(f"Required stage '{stage}' not present")
        return self

    # --------------------------------------------------------
    # Convenience accessors
    # --------------------------------------------------------

    @property
    def freqs(self):
        """Return frequency axis in MHz as float array."""
        return self.df["freq_MHz"].astype(float).values

    @property
    def is_calibrated(self):
        """True if calibrated stage has been completed."""
        return bool(self.df.attrs.get("calibrated", False))

    # --------------------------------------------------------
    # Operator helpers
    # --------------------------------------------------------

    def promptRunLabel(self):
        """Prompt for a run label (Open / Short / Load / DUT)."""
        label = input("Enter run label (e.g. Open, Short, Load, DUT): ").strip()
        return label if label else "Unlabeled"

    def promptToEnd(self):
        """Prompt to pause until operator ends."""
        label = input("Enter to End: ").strip()
        return label if label else "Unlabeled"
