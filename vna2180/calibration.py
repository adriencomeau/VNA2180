#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA calibration utilities.

This module implements OSL (Open / Short / Load) calibration logic.
It operates on averaged phasor data and produces per-frequency
error terms used to calibrate DUT measurements.

Responsibilities:
- Build OSL calibration from stored sweeps
- Attach calibration terms to DUT data
- Compute calibrated Γ, Z, SWR, and derived quantities
"""

# ============================================================
# Imports
# ============================================================

# Third-party
import numpy as np
import pandas as pd


# ============================================================
# Calibration
# ============================================================

class VNACalibration:
    """OSL calibration engine for VNA measurements."""

    def loadCal(self, rawIOObject, procObject, open_file, short_file, load_file):
        """Load and build OSL calibration from three stored sweeps.

        Parameters
        ----------
        rawIOObject : VNARawIO
            Object responsible for loading raw sweep files.
        procObject : VNAMeasurementProcessor
            Object providing decode / condition / phasor extraction.
        open_file, short_file, load_file : str
            Filenames for OPEN, SHORT, and LOAD sweeps.

        Returns
        -------
        dict
            Calibration structure containing per-frequency OSL terms.
        """
        # ---- OPEN ----
        openMeas = rawIOObject.loadRaw(open_file)
        openMeas = procObject.decodeMeas(openMeas)
        openMeas = procObject.conditionMeas(openMeas)
        openMeas = procObject.extractPhasorsFromMeas(openMeas)
        openAvg = procObject.avgPhasorsByFreq(openMeas)

        # ---- SHORT ----
        shortMeas = rawIOObject.loadRaw(short_file)
        shortMeas = procObject.decodeMeas(shortMeas)
        shortMeas = procObject.conditionMeas(shortMeas)
        shortMeas = procObject.extractPhasorsFromMeas(shortMeas)
        shortAvg = procObject.avgPhasorsByFreq(shortMeas)

        # ---- LOAD ----
        loadMeas = rawIOObject.loadRaw(load_file)
        loadMeas = procObject.decodeMeas(loadMeas)
        loadMeas = procObject.conditionMeas(loadMeas)
        loadMeas = procObject.extractPhasorsFromMeas(loadMeas)
        loadAvg = procObject.avgPhasorsByFreq(loadMeas)

        # ---- BUILD CALIBRATION ----
        return self.build_osl_calibration(openAvg, shortAvg, loadAvg)

    def loadCalPortB(self, rawIOObject, procObject,
                     thru1_file, thru2_file):
        """Load Port B gain-specific THRU calibration."""
    
        tables = {}
    
        for gain, filename in [
            (0x05, thru1_file),
            (0x06, thru2_file),
        ]:
    
            meas = rawIOObject.loadRaw(filename)
            meas = procObject.decodeMeas(meas)
            meas = procObject.conditionMeas(meas)
            meas = procObject.extractPhasorsFromMeas(meas)
    
            avg = procObject.avgPhasorsByFreq(meas)
    
            df = avg["df"].copy()
    
            df["H_thru"] = df["I"] / df["V"]
    
            df["valid"] = (
                np.isfinite(df["H_thru"])
                & (np.abs(df["H_thru"]) > 0)
            )
    
            if not df["valid"].all():
                raise RuntimeError(
                    f"Invalid Port B calibration: {filename}"
                )
    
            tables[gain] = df.sort_values(
                "freq_MHz"
            ).reset_index(drop=True)
    
        return {
            "kind": "THRU",
            "tables": tables,
        }

    def apply_calibration(self, dutAvg, cal, Z0=50.0, require_exact_freq=False):
        """Apply OSL calibration to an averaged DUT sweep."""
        df = self.attach_calibration_rows(
            dut_df=dutAvg["df"],
            cal_df=cal["df"],
            require_exact_freq=require_exact_freq,
        )

        df = self.compute_calibrated_Z(df=df, Z0=Z0)
        df = self.compute_derived_quantities(df)

        dutAvg["df"] = df
        dutAvg["columns"] = list(df.columns)

        return dutAvg

    def applyCalibrationPortB(self, dutAvg, cal, gain=0x05):
        """Apply gain-specific Port B THRU calibration."""
    
        if cal["kind"] != "THRU":
            raise RuntimeError("Expected THRU calibration")
    
        if gain not in cal["tables"]:
            raise RuntimeError(
                f"No calibration for A86{gain:02X}"
            )
    
        df = dutAvg["df"].copy()
        cal_df = cal["tables"][gain]
    
        # ---- frequency grids ----
    
        f = df["freq_MHz"].to_numpy(dtype=float)
        fc = cal_df["freq_MHz"].to_numpy(dtype=float)
    
        if np.any(f < fc[0]) or np.any(f > fc[-1]):
            raise RuntimeError(
                "DUT frequency outside calibration range"
            )
    
        # ---- interpolate complex calibration ----
    
        Hc = cal_df["H_thru"].to_numpy(dtype=complex)
    
        mag_dB = np.interp(
            f, fc, 20 * np.log10(np.abs(Hc))
        )
    
        phase_rad = np.interp(
            f, fc, np.unwrap(np.angle(Hc))
        )
    
        H_thru = (
            10**(mag_dB / 20)
            * np.exp(1j * phase_rad)
        )
    
        # ---- raw transmission ----
    
        df["H_raw"] = df["I"] / df["V"]
        df["H_thru"] = H_thru
    
        # ---- calibrated transmission ----
    
        df["S21"] = df["H_raw"] / df["H_thru"]
    
        df["S21_mag"] = np.abs(df["S21"])
    
        with np.errstate(divide="ignore"):
            df["S21_dB"] = 20 * np.log10(df["S21_mag"])
    
        df["S21_phase_deg"] = np.angle(
            df["S21"], deg=True
        )
    
        dutAvg["df"] = df
        dutAvg["columns"] = list(df.columns)
    
        return dutAvg

    def gamma_from_VI(self, V, I, Z0=50.0):
        """Compute reflection coefficient Γ from complex V/I."""
        Z = V / I
        return (Z - Z0) / (Z + Z0)

    def build_osl_calibration(self, openAvg, shortAvg, loadAvg, Z0=50.0):
        """Solve OSL error terms per frequency."""

        def solve_osl_terms(g_open_m, g_short_m, g_load_m):
            e00 = g_load_m
            dO = g_open_m - e00
            dS = g_short_m - e00
            if abs(dO - dS) < 1e-18:
                return None
            e11 = (dO + dS) / (dO - dS)
            E = dO * (1 - e11)
            return (e00, e11, E)

        dfO = openAvg["df"]
        dfS = shortAvg["df"]
        dfL = loadAvg["df"]

        df = (
            dfO.merge(dfS, on="freq_MHz", suffixes=("_O", "_S"))
               .merge(dfL, on="freq_MHz", suffixes=("", "_L"))
        )

        rows = []

        for _, row in df.iterrows():
            f = row["freq_MHz"]

            gO = self.gamma_from_VI(row["V_O"], row["I_O"], Z0)
            gS = self.gamma_from_VI(row["V_S"], row["I_S"], Z0)
            gL = self.gamma_from_VI(row["V"], row["I"], Z0)

            terms = solve_osl_terms(gO, gS, gL)

            if terms is None:
                rows.append({"freq_MHz": f, "valid": False})
                continue

            e00, e11, E = terms

            rows.append(
                {
                    "freq_MHz": f,
                    "e00": e00,
                    "e11": e11,
                    "E": E,
                    "valid": True,
                }
            )

        cal_df = pd.DataFrame(rows)
        cal_df["freq_MHz"] = cal_df["freq_MHz"].astype(float)

        return {
            "kind": "OSL",
            "df": cal_df,
            "columns": list(cal_df.columns),
        }

    def attach_calibration_rows(self, dut_df, cal_df, require_exact_freq=False):
        """Attach nearest-neighbor calibration terms to DUT rows."""
        df = dut_df.copy()
        df["freq_MHz"] = df["freq_MHz"].astype(float)

        cal_freqs = cal_df["freq_MHz"].astype(float).values
        cal_rows = []

        for _, row in df.iterrows():
            f = float(row["freq_MHz"])
            idx = int(np.argmin(np.abs(cal_freqs - f)))

            if require_exact_freq and abs(cal_freqs[idx] - f) > 1:
                raise RuntimeError(
                    f"Calibration frequency mismatch: DUT {f} MHz vs CAL {cal_freqs[idx]} MHz"
                )

            cal_row = cal_df.iloc[idx]

            cal_rows.append(
                {
                    "cal_freq_MHz": float(cal_row["freq_MHz"]),
                    "e00": cal_row["e00"],
                    "e11": cal_row["e11"],
                    "E": cal_row["E"],
                    "cal_valid": cal_row.get("valid", True),
                }
            )

        cal_portion_df = pd.DataFrame(cal_rows, index=df.index)

        return pd.concat([df, cal_portion_df], axis=1)

    def compute_calibrated_Z(self, df, Z0=50.0):
        """Compute calibrated Γ, Z, and SWR."""
        Gamma = []
        Z = []
        SWR = []

        def apply_osl(g_meas, e00, e11, E):
            return (g_meas - e00) / (E + e11 * (g_meas - e00))

        def swr_from_gamma(g):
            rho = abs(g)
            if rho >= 1.0:
                return float("inf")
            return (1 + rho) / (1 - rho)

        for _, row in df.iterrows():
            if not row["cal_valid"]:
                Gamma.append(np.nan)
                Z.append(np.nan)
                SWR.append(np.nan)
                continue

            g_meas = self.gamma_from_VI(row["V"], row["I"], Z0)
            g_cal = apply_osl(g_meas, row["e00"], row["e11"], row["E"])

            Gamma.append(g_cal)

            den = (1.0 - g_cal)
            if abs(den) < 1e-15:
                Z.append(np.nan)
            else:
                Z.append(Z0 * (1.0 + g_cal) / den)

            SWR.append(swr_from_gamma(g_cal))

        df["Gamma"] = Gamma
        df["Z"] = Z
        df["SWR"] = SWR

        return df

    def compute_derived_quantities(self, df):
        """Compute secondary impedance and reflection metrics."""
        df["Rs"] = df["Z"].apply(lambda z: z.real)
        df["Xs"] = df["Z"].apply(lambda z: z.imag)
        df["Zmag"] = df["Z"].apply(abs)
        df["Phase_deg"] = df["Z"].apply(lambda z: np.degrees(np.angle(z)))

        df["Rho"] = df["Gamma"].apply(abs)
        df["ReturnLoss"] = df["Rho"].apply(
            lambda r: -20.0 * np.log10(r) if r > 0 else np.inf
        )
        df["PctReflectedPower"] = df["Rho"].apply(lambda r: 100.0 * r * r)

        omega = 2.0 * np.pi * df["freq_MHz"].astype(float) * 1e6

        df["Q"] = np.where(df["Rs"] > 0, np.abs(df["Xs"]) / df["Rs"], np.nan)

        df["Ls_nH"] = np.nan
        df["Cs_nF"] = np.nan
        
        mask_L = df["Xs"] > 0
        mask_C = df["Xs"] < 0
        
        df.loc[mask_L, "Ls_nH"] = 1e9 * df.loc[mask_L, "Xs"] / omega[mask_L]
        df.loc[mask_C, "Cs_nF"] = 1e9 * -1.0 / (omega[mask_C] * df.loc[mask_C, "Xs"])

        df["Rp"] = np.where(df["Q"].notna(), df["Rs"] * (1.0 + df["Q"] ** 2), np.nan)
        df["Xp"] = np.where(df["Q"].notna(), df["Xs"] * (1.0 + df["Q"] ** 2), np.nan)

        df["Lp_nH"] = np.nan
        df["Cp_nF"] = np.nan
        
        mask_Lp = df["Xp"] > 0
        mask_Cp = df["Xp"] < 0
        
        df.loc[mask_Lp, "Lp_nH"] = 1e9 * df.loc[mask_Lp, "Xp"] / omega[mask_Lp]
        df.loc[mask_Cp, "Cp_nF"] = 1e9 * -1.0 / (omega[mask_Cp] * df.loc[mask_Cp, "Xp"])

        for c in ["SWR", "ReturnLoss", "PctReflectedPower", "Phase_deg", "Q"]:
            if c in df:
                df[c] = df[c].astype(float)

        df.attrs["calibrated"] = True

        return df
