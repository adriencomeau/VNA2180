#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA result printing utilities.

This module formats and prints analyzed VNA results to the console.
It performs no computation, calibration, plotting, or I/O.
"""

# ============================================================
# Imports
# ============================================================

# Third-party
import numpy as np


# ============================================================
# Printer
# ============================================================

class VNAPrinter:
    """Formatted console output for VNA analysis results."""

    def print(self, dutAvg):
        """Print summary for best row and rows with SWR <= 3."""
        df = dutAvg["df"]
        best = dutAvg["best"]
        best_freq = dutAvg["best_freq"]

        exclude_cols = {"V", "I", "e00", "e11", "E", "Z", "valid", "Gamma"}

        print("BEST (calibrated):")
        best_items = [(k, v) for k, v in best.items() if k not in exclude_cols]
        for k, v in best_items:
            if isinstance(v, (float, int)):
                print(f"{k:<20} {v:8.2f}")
            else:
                print(f"{k:<20} {v}")

        mask = df["SWR"] <= 3.0
        view = df.loc[mask].drop(columns=exclude_cols, errors="ignore")

        print(f"DUT (SWR ≤ 3.0, centered on {best_freq:.2f} MHz):")
        cols = view.columns.tolist()
        print("  ".join(f"{c:>12}" for c in cols))

        for _, r in view.iterrows():
            mark = "*" if np.isclose(r["freq_MHz"], best_freq) else " "
            print(
                mark
                + " "
                + "  ".join(
                    f"{r[c]:12.2f}" if isinstance(r[c], (float, int)) else f"{str(r[c]):>12}"
                    for c in cols
                )
            )

        print("* = minimum SWR")

    def print_precal(self, dutAvg, cal, max_rows=5):
        """Diagnostic print for inputs to apply_calibration()."""
        print("=== PRE-CALIBRATION DIAGNOSTIC ===")

        df_dut = dutAvg["df"]
        print("[DUT AVG]")
        print("Rows:", len(df_dut))
        print("freq_MHz dtype:", df_dut["freq_MHz"].dtype)
        print("freq_MHz complex?:", np.iscomplexobj(df_dut["freq_MHz"]))
        print(
            "freq range:",
            df_dut["freq_MHz"].iloc[0],
            "→",
            df_dut["freq_MHz"].iloc[-1],
        )
        print(
            "freq unique step:",
            np.unique(np.diff(df_dut["freq_MHz"].values))[:5],
        )
        print("DUT head:")
        print(df_dut[["freq_MHz", "V", "I"]].head(max_rows))

        df_cal = cal["df"]
        print("[CAL]")
        print("Rows:", len(df_cal))
        print("freq_MHz dtype:", df_cal["freq_MHz"].dtype)
        print("freq_MHz complex?:", np.iscomplexobj(df_cal["freq_MHz"]))
        print(
            "freq range:",
            df_cal["freq_MHz"].iloc[0],
            "→",
            df_cal["freq_MHz"].iloc[-1],
        )
        print(
            "freq unique step:",
            np.unique(np.diff(df_cal["freq_MHz"].values))[:5],
        )
        print("CAL head:")
        print(df_cal[["freq_MHz", "e00", "e11", "E", "valid"]].head(max_rows))

        dut_freqs = df_dut["freq_MHz"].astype(float).values
        cal_freqs = df_cal["freq_MHz"].astype(float).values
        nearest = np.min(np.abs(dut_freqs[:, None] - cal_freqs[None, :]), axis=1)

        print("[NN DISTANCE CHECK]")
        print("Max |Δf| (MHz):", np.max(nearest))
        print("Mean |Δf| (MHz):", np.mean(nearest))
        print("=== END PRE-CAL DIAGNOSTIC ===")

    def print_df_schema(self, df, title="DataFrame schema"):
        """Print DataFrame dtypes and complex contamination at a glance."""
        print(f"=== {title} ===")
        print(f"Rows: {len(df)}")

        for col in df.columns:
            s = df[col]
            dtype = s.dtype
            is_complex = np.iscomplexobj(s.values)
            first = s.dropna().iloc[0] if not s.dropna().empty else None
            print(
                f"{col:18s}  "
                f"dtype={dtype!s:12s}  "
                f"complex={is_complex!s:5s}  "
                f"first={first}"
            )
