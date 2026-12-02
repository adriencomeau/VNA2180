#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA plotting utilities.

This module contains all visualization routines for VNA measurements,
including time-domain diagnostics, SWR / return-loss summaries, and
Smith charts.

Plotting is strictly read-only with respect to data.
"""

# ============================================================
# Imports
# ============================================================

# Standard library
import re
from pathlib import Path

# Third-party
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import numpy as np
import skrf as rf
import skrf.plotting


# ============================================================
# Plotter
# ============================================================

class VNAPlotter:
    """Visualization routines for VNA measurements and analysis results."""

    def saveAndShowFig(self, fig, title, outdir="plots"):
        """Save a matplotlib Figure to PNG and show non-blocking."""
        Path(outdir).mkdir(parents=True, exist_ok=True)
        if fig.axes:
            fig.axes[0].set_title(title)
        fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", title).strip("_")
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
        """Plot decoded raw ADC sequences for one measurement row."""
        if not df.attrs.get("decoded", False):
            raise RuntimeError("Data not decoded")
        row = df.iloc[idx]
        fig, ax = plt.subplots()
        ax.plot(row["voltageRaw"], "o-", label="voltageRaw")
        ax.plot(row["currentRaw"], "o-", label="currentRaw")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("ADC counts")
        title = f"{runLabel}, {tag} Decoded Raw Frame {idx}"
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        return self.saveAndShowFig(fig, title, outdir)

    def plotConditioned(self, df, runLabel, tag, idx=0, outdir="plots"):
        """Plot conditioned voltage/current waveforms (3 cycles shown)."""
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
        ax.text(
            0.02,
            0.98,
            f"DC(voltage) = {vdc:+.3e}\nDC(current) = {idc:+.3e}",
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
        """Plot SWR and return loss with best-point summary."""
        if not isinstance(dutAvg, dict):
            raise RuntimeError("plot() expects dutAvg result structure")
        if "df" not in dutAvg or "best" not in dutAvg or "best_freq" not in dutAvg:
            raise RuntimeError("dutAvg missing analysis results")
        df = dutAvg["df"]
        best = dutAvg["best"]
        fmin = dutAvg["best_freq"]
        if not {"freq_MHz", "SWR", "ReturnLoss"}.issubset(df.columns):
            raise RuntimeError("Required calibrated columns missing")
        fig = plt.figure(figsize=(10, 6))
        fig.suptitle(label, fontsize=14, fontweight="bold")
        gs = GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 1], hspace=0.1, wspace=0.25)
        ax_swr = fig.add_subplot(gs[0, 0])
        ax_rl = fig.add_subplot(gs[1, 0], sharex=ax_swr)
        ax_txt = fig.add_subplot(gs[:, 1])
        ax_swr.plot(df["freq_MHz"], df["SWR"].clip(0, 10), marker="o", linewidth=2)
        ax_swr.axvline(fmin, linestyle="--")
        ax_swr.axhline(1.0, color="red", linewidth=0.8)
        ax_swr.axhline(3.0, color="red", linewidth=0.8)
        ax_swr.set_ylabel("SWR")
        ax_swr.set_ylim(0, 10)
        ax_swr.grid(True)
        ax_rl.plot(df["freq_MHz"], df["ReturnLoss"].clip(0, 40), marker="o", linewidth=2)
        ax_rl.axvline(fmin, linestyle="--")
        ax_rl.set_ylabel("Return Loss (dB)")
        ax_rl.set_xlabel("Frequency (MHz)")
        ax_rl.set_ylim(0, 40)
        ax_rl.invert_yaxis()
        ax_rl.grid(True)
        ax_txt.axis("off")
                
        def _fmt(label, value, fmt="{:.2f}", unit=""):
            if value is None or pd.isna(value):
                return f"{label:<8}:"
            if np.isinf(value):
                return f"{label:<8}: ∞"
            return f"{label:<8}: {fmt.format(value)}{unit}"
         
        PLOT_TABLE_FIELDS = [
            # --- frequency / SWR ---
            ("freq_MHz", "f", "{:.2f}", " MHz"),
            ("SWR", "SWR", "{:.2f}", ""),
            ("ReturnLoss", "RL", "{:.2f}", " dB"),
            ("PctReflectedPower", "% Refl", "{:.2f}", " %"),
        
            # --- series equivalent ---
            ("Rs", "Rs", "{:.2f}", " Ω"),
            ("Xs", "Xs", "{:.2f}", " Ω"),
            ("Q", "Q", "{:.2f}", ""),
            ("Ls_nH", "Ls", "{:.2f}", " nH"),
            ("Cs_nF", "Cs", "{:.2f}", " nF"),
        
            # --- parallel equivalent ---
            ("Rp", "Rp", "{:.2f}", " Ω"),
            ("Xp", "Xp", "{:.2f}", " Ω"),
            ("Lp_nH", "Lp", "{:.2f}", " nH"),
            ("Cp_nF", "Cp", "{:.2f}", " nF"),
        
            # --- misc diagnostics ---
            ("Zmag", "|Z|", "{:.2f}", " Ω"),
            ("Phase_deg", "∠Z", "{:.2f}", "°"),
        ]

        lines = []
        
        for key, label, fmt, unit in PLOT_TABLE_FIELDS:
            lines.append(_fmt(label, best.get(key), fmt, unit))
            
        print("\n".join(lines))
        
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

    def plotS21(self, dutAvg, label, outdir="plots"):
        """Plot calibrated S21 magnitude and phase."""
    
        df = dutAvg["df"].sort_values("freq_MHz")
    
        fig, (ax_mag, ax_phase) = plt.subplots(
            2, 1,
            figsize=(10, 7),
            sharex=True
        )
    
        # ---- S21 magnitude ----
    
        ax_mag.plot(
            df["freq_MHz"],
            df["S21_dB"],
            linewidth=1.5
        )
    
        ax_mag.axhline(0, color="red", linewidth=0.8)
        ax_mag.set_ylabel("S21 (dB)")
        ax_mag.grid(True)
    
        # ---- S21 phase ----
    
        phase_deg = np.rad2deg(
            np.unwrap(np.angle(df["S21"].values))
        )
    
        ax_phase.plot(
            df["freq_MHz"],
            phase_deg,
            linewidth=1.5
        )
    
        ax_phase.axhline(0, color="red", linewidth=0.8)
        ax_phase.set_ylabel("S21 Phase (deg)")
        ax_phase.set_xlabel("Frequency (MHz)")
        ax_phase.grid(True)
    
        fig.tight_layout()
    
        return self.saveAndShowFig(
            fig, f"{label} S21", outdir
        )


    def plot_smith(self, dutAvg, label, outdir="plots"):
        """Plot Smith chart from calibrated DUT data."""
        if not isinstance(dutAvg, dict) or "df" not in dutAvg:
            raise RuntimeError("plot_smith expects dutAvg result structure")
        df = dutAvg["df"]
        if "Gamma" not in df.columns or "freq_MHz" not in df.columns:
            raise RuntimeError("Gamma or freq_MHz missing")
        freq_Hz = df["freq_MHz"].astype(float).values * 1e6
        gamma = df["Gamma"].values
        ntw = rf.Network(
            frequency=rf.Frequency.from_f(freq_Hz, unit="Hz"),
            s=gamma[:, None, None],
        )
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111)
        rf.plotting.plot_smith(ntw.s.squeeze(), ax=ax)
        ax.set_title(label)
        return self.saveAndShowFig(fig, f"{label}_smith", outdir)
