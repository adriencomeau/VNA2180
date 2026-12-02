#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Created on Mon Dec 22 10:37:01 2025

@author: acomeau
"""

# ============================================================
# Imports
# ============================================================
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

import re
from pathlib import Path

import pandas as pd

class VNAPrinter:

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
        print("freq range:", df_dut["freq_MHz"].iloc[0], "→", df_dut["freq_MHz"].iloc[-1])
        print("freq unique step:", np.unique(np.diff(df_dut["freq_MHz"].values))[:5])
        print("DUT head:")
        print(df_dut[["freq_MHz", "V", "I"]].head(max_rows))
        df_cal = cal["df"]
        print("[CAL]")
        print("Rows:", len(df_cal))
        print("freq_MHz dtype:", df_cal["freq_MHz"].dtype)
        print("freq_MHz complex?:", np.iscomplexobj(df_cal["freq_MHz"]))
        print("freq range:", df_cal["freq_MHz"].iloc[0], "→", df_cal["freq_MHz"].iloc[-1])
        print("freq unique step:", np.unique(np.diff(df_cal["freq_MHz"].values))[:5])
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
        """Print dtypes and complex contamination at a glance."""
        print(f"=== {title} ===")
        print(f"Rows: {len(df)}")
        for col in df.columns:
            s = df[col]
            dtype = s.dtype
            is_complex = np.iscomplexobj(s.values)
            first = s.dropna().iloc[0] if not s.dropna().empty else None
            print(f"{col:18s}  dtype={dtype!s:12s}  complex={is_complex!s:5s}  first={first}")
    
class VNAPlotter:

    def saveAndShowFig(self, fig, title, outdir="plots"):
        """Save plot to PNG and show non-blocking.
        Parameters
        ----------
        fig : matplotlib.figure.Figure
        title : str
            Title used for both plot title and filename.
        outdir : str
            Output directory for PNG.
        Returns
        -------
        pathlib.Path
            Path to saved PNG.
        """
        Path(outdir).mkdir(parents=True, exist_ok=True)
        # Apply title to first axes (your existing convention)
        full_title = f"{title}"
        if fig.axes:
            fig.axes[0].set_title(full_title)
        # Filename-safe
        fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", full_title).strip("_")
        png = Path(outdir) / f"{fname}.png"
        fig.savefig(png, dpi=150, bbox_inches="tight")
        plt.show(block=False)
        plt.pause(0.1)
        return png

    def saveAndShowPlt(self, plt_mod, title, outdir="plots"):
        """Save the current pyplot figure to PNG and show non-blocking."""
        Path(outdir).mkdir(parents=True, exist_ok=True)
        fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", title).strip("_")
        png = Path(outdir) / f"{fname}.png"
        plt_mod.savefig(png, dpi=150, bbox_inches="tight")
        plt_mod.show(block=False)
        plt_mod.pause(0.1)
        return png

    def plotDecoded(self, df, runLabel, tag, idx=0, outdir="plots"):
        """Plot decoded raw ADC sequences for one row."""
        if not df.attrs.get("decoded", False):
            raise RuntimeError("Data not decoded")
        row = df.iloc[idx]
        v = row["voltageRaw"]
        i = row["currentRaw"]
        fig, ax = plt.subplots()
        ax.plot(v, "o-", label="voltageRaw")
        ax.plot(i, "o-", label="currentRaw")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("ADC counts")
        title = f"{runLabel}, {tag} Decoded Raw Frame {idx}"
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        return self.saveAndShowFig(fig, title, outdir)

    def plotConditioned(self, df, runLabel, tag, idx=0, outdir="plots"):
        """Plot conditioned waveforms (3x repeated for visualization)."""
        if not df.attrs.get("conditioned", False):
            raise RuntimeError("Data not conditioned")
        row = df.iloc[idx]
        v2 = row["voltage"] * 3
        i2 = row["current"] * 3
        vdc = sum(v2) / len(v2)
        idc = sum(i2) / len(i2)
        fig, ax = plt.subplots()
        ax.plot(v2, "o-", label="voltage (3×)")
        ax.plot(i2, "o-", label="current (3×)")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("ADC counts")
        title = f"{runLabel}, {tag} Conditioned Frame {idx} (3 cycles)"
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        text = f"DC(voltage) = {vdc:+.3e} DC(current) = {idc:+.3e}"
        ax.text(
            0.02,
            0.98,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )
        ax.axvline(len(row["voltage"]) - 1, color="k", linestyle="--", alpha=0.4)
        return self.saveAndShowFig(fig, title, outdir)

    def plot(self, dutAvg, label):
        """Main SWR/RL plot panel with best-point summary."""
        if not isinstance(dutAvg, dict):
            raise RuntimeError("plot() expects dutAvg result structure")
        if "df" not in dutAvg or "best" not in dutAvg or "best_freq" not in dutAvg:
            raise RuntimeError("dutAvg missing analysis results (call analyze_dut first)")
        df = dutAvg["df"]
        best = dutAvg["best"]
        fmin = dutAvg["best_freq"]
        required = {"freq_MHz", "SWR", "ReturnLoss"}
        if not required.issubset(df.columns):
            raise RuntimeError("Required calibrated columns missing")
        fig = plt.figure(figsize=(10, 6))
        fig.suptitle(f"{label}", fontsize=14, fontweight="bold")
        gs = GridSpec(
            2,
            2,
            width_ratios=[4, 1],
            height_ratios=[1, 1],
            hspace=0.1,
            wspace=0.25,
        )
        ax_swr = fig.add_subplot(gs[0, 0])
        ax_rl = fig.add_subplot(gs[1, 0], sharex=ax_swr)
        ax_txt = fig.add_subplot(gs[:, 1])
        SWR_MIN, SWR_MAX = 0.0, 10.0
        RL_MIN, RL_MAX = 0.0, 40.0
        swr_plot = df["SWR"].clip(lower=SWR_MIN, upper=SWR_MAX)
        rl_plot = df["ReturnLoss"].clip(lower=RL_MIN, upper=RL_MAX)
        ax_swr.plot(df["freq_MHz"], swr_plot, zorder=3, linewidth=2, marker="o", markersize=3)
        ax_swr.axvline(fmin, linestyle="--", zorder=2)
        ax_swr.axhline(1.0, color="red", linewidth=0.8, alpha=0.7, zorder=1)
        ax_swr.axhline(3.0, color="red", linewidth=0.8, alpha=0.7, zorder=1)
        ax_swr.set_ylabel("SWR")
        ax_swr.set_ylim(SWR_MIN, SWR_MAX)
        ax_swr.grid(True)
        ax_rl.plot(df["freq_MHz"], rl_plot, linewidth=2, marker="o", markersize=3)
        ax_rl.axvline(fmin, linestyle="--")
        ax_rl.set_ylabel("Return Loss (dB)")
        ax_rl.set_xlabel("Frequency (MHz)")
        ax_rl.set_ylim(RL_MIN, RL_MAX)
        ax_rl.invert_yaxis()
        ax_rl.grid(True)
        ax_txt.axis("off")
        lines = [
            f"SWR min : {best['SWR']:.2f}",
            f"f min   : {best['freq_MHz']:.2f} MHz",
        ]
        if "Rs" in best:
            lines.append(f"Rs      : {best['Rs']:.2f} Ω")
        if "Xs" in best:
            lines.append(f"Xs      : {best['Xs']:.2f} Ω")
        if "Q" in best and not pd.isna(best["Q"]):
            lines.append(f"Q       : {best['Q']:.2f}")
        if "Ls_nH" in best and not pd.isna(best["Ls_nH"]):
            lines.append(f"Ls      : {best['Ls_nH']:.2f} nH")
        if "Cs_nF" in best and not pd.isna(best["Cs_nF"]):
            lines.append(f"Cs      : {best['Cs_nF']:.2f} nF")
        if "Rp" in best and not pd.isna(best["Rp"]):
            lines.append(f"Rp      : {best['Rp']:.2f} Ω")
        if "Xp" in best and not pd.isna(best["Xp"]):
            lines.append(f"Xp      : {best['Xp']:.2f} Ω")
        if "Lp_nH" in best and not pd.isna(best["Lp_nH"]):
            lines.append(f"Lp      : {best['Lp_nH']:.2f} nH")
        if "Cp_nF" in best and not pd.isna(best["Cp_nF"]):
            lines.append(f"Cp      : {best['Cp_nF']:.2f} nF")
        if "ReturnLoss" in best:
            lines.append(f"RL      : {best['ReturnLoss']:.2f} dB")
        if "PctReflectedPower" in best:
            lines.append(f"% Refl  : {best['PctReflectedPower']:.2f} %")
        ax_txt.text(
            0.0,
            1.0,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=10,
            family="monospace",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        return self.saveAndShowFig(fig, label)
