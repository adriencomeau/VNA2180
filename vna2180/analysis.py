#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA analysis utilities.

This module contains analysis logic that operates on calibrated,
averaged DUT results. It does not perform calibration, plotting,
or hardware interaction.

Primary responsibility:
- Identify best (minimum SWR) operating point
- Extract summary metrics for reporting
"""

# ============================================================
# Imports
# ============================================================

# Third-party
import numpy as np


# ============================================================
# Analyzer
# ============================================================

class VNAAnalyzer:
    """Analyze calibrated DUT results.

    This class inspects a calibrated, frequency-averaged DUT result
    structure and derives summary metrics such as minimum SWR and
    associated impedance values.
    """

    def analyze_dut(self, dutAvg):
        """Analyze a calibrated DUT sweep and attach summary fields.

        Parameters
        ----------
        dutAvg : dict
            Result structure containing at least a calibrated DataFrame
            under key ``'df'``.

        Returns
        -------
        dict
            The same dutAvg structure with added keys:
            - best
            - best_idx
            - best_freq
            - best_swr
            - summary
        """
        if "df" not in dutAvg:
            raise RuntimeError("dutAvg missing DataFrame")

        df = dutAvg["df"]

        if "SWR" not in df.columns or "freq_MHz" not in df.columns:
            raise RuntimeError("Required columns missing for analysis")

        idx_best = df["SWR"].idxmin()
        best_raw = df.loc[idx_best]

        best = {}
        for k, v in best_raw.items():
            if isinstance(v, complex):
                best[k] = v.real
            else:
                best[k] = v

        dutAvg["best"] = best
        dutAvg["best_idx"] = idx_best
        dutAvg["best_freq"] = float(best["freq_MHz"])
        dutAvg["best_swr"] = float(best["SWR"])
        dutAvg["summary"] = {
            "freq_MHz": best["freq_MHz"],
            "SWR": best["SWR"],
            "Z": best["Z"],
            "Rs": best.get("Rs", np.nan),
            "Xs": best.get("Xs", np.nan),
            "Q": best.get("Q", np.nan),
            "ReturnLoss": best.get("ReturnLoss", np.nan),
            "PctReflectedPower": best.get("PctReflectedPower", np.nan),
        }

        return dutAvg
