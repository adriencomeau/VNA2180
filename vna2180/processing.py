#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA measurement processing pipeline.

This module implements the signal-processing stages that transform
raw VNA measurement frames into averaged complex phasors suitable
for calibration.

Processing stages:
- Decode raw frames
- Remove DC components
- Extract fundamental phasors
- Average phasors by frequency
"""

# ============================================================
# Imports
# ============================================================

# Standard library
import statistics

# Third-party
import numpy as np

# Local
from .measurement import VNAMeasurement


# ============================================================
# Measurement processor
# ============================================================

class VNAMeasurementProcessor:
    """Processing engine for VNA measurement data.

    This class performs all signal-processing transformations on
    measurement data but does not perform calibration, plotting,
    hardware I/O, or analysis.
    """

    def decode(self, meas: VNAMeasurement) -> VNAMeasurement:
        """Decode raw frames in a VNAMeasurement."""
        meas.require("raw")
        meas.df = self.decodeMeas(meas.df)
        meas.mark("decoded")
        return meas

    def condition(self, meas: VNAMeasurement) -> VNAMeasurement:
        """Remove DC components from decoded samples."""
        meas.require("decoded")
        meas.df = self.conditionMeas(meas.df)
        meas.mark("conditioned")
        return meas

    def extract_phasors(self, meas: VNAMeasurement) -> VNAMeasurement:
        """Extract fundamental phasors from conditioned samples."""
        meas.require("conditioned")
        meas.df = self.extractPhasorsFromMeas(meas.df)
        meas.mark("phasors")
        return meas

    def decodeMeas(self, df):
        """Decode raw 72-byte frames into protocol fields."""

        def decode_frame(frame):
            if len(frame) != 72:
                raise RuntimeError("Invalid frame length")
            dds = int.from_bytes(frame[0:4], "big", signed=False)
            cur = [
                int.from_bytes(frame[i:i + 2], "big", signed=False)
                for i in range(4, 36, 2)
            ]
            vol = [
                int.from_bytes(frame[i:i + 2], "big", signed=False)
                for i in range(36, 70, 2)
            ]
            tag = int.from_bytes(frame[70:72], "big", signed=False)
            return (dds, cur, vol, tag)

        if "frame" not in df.columns:
            raise RuntimeError("No raw frames to decode")

        df = df.copy()
        decoded = df["frame"].apply(decode_frame)

        df["dds_word32"] = decoded.apply(lambda x: x[0])
        df["currentRaw"] = decoded.apply(lambda x: x[1])
        df["voltageRaw"] = decoded.apply(lambda x: x[2])
        df["tag16"] = decoded.apply(lambda x: x[3])

        df.attrs["decoded"] = True
        return df

    def conditionMeas(self, df):
        """Remove DC from decoded samples (retain AC)."""
        if "voltageRaw" not in df.columns or "currentRaw" not in df.columns:
            raise RuntimeError("Measurement data not decoded")

        df = df.copy()

        def condition_row(row):
            v = row["voltageRaw"][:16]
            i = row["currentRaw"]
            vdc = statistics.mean(v)
            idc = statistics.mean(i)
            return ([x - vdc for x in v], [x - idc for x in i])

        conditioned = df.apply(condition_row, axis=1)

        df["voltage"] = conditioned.apply(lambda x: x[0])
        df["current"] = conditioned.apply(lambda x: x[1])

        df.attrs["conditioned"] = True
        return df

    def extractPhasorsFromMeas(self, df):
        """Extract fundamental (k=1) phasors from conditioned samples."""

        def phasor_row(row):
            v = np.asarray(row["voltage"], float)
            i = np.asarray(row["current"], float)
            if len(v) != len(i):
                raise RuntimeError("Voltage/current length mismatch")
            N = len(v)
            n = np.arange(N)
            kernel = np.exp(+1j * 2 * np.pi * n / N)
            return (np.sum(v * kernel), np.sum(i * kernel))

        if not df.attrs.get("conditioned", False):
            raise RuntimeError("Measurement data not conditioned")

        if "voltage" not in df.columns or "current" not in df.columns:
            raise RuntimeError("Conditioned voltage/current not present")

        df = df.copy()
        phasors = df.apply(phasor_row, axis=1)

        df["V"] = phasors.apply(lambda x: x[0])
        df["I"] = phasors.apply(lambda x: x[1])

        df.attrs["phasors"] = True
        return df

    def avgPhasorsByFreq(self, df):
        """Average V/I phasors per frequency."""
        if not df.attrs.get("phasors", False):
            raise RuntimeError("Phasors not extracted")

        if not {"freq_MHz", "V", "I"}.issubset(df.columns):
            raise RuntimeError("Required columns missing for averaging")

        avg_df = (
            df.groupby("freq_MHz", as_index=False)
              .agg(V=("V", "mean"), I=("I", "mean"))
        )

        avg_df["freq_MHz"] = avg_df["freq_MHz"].astype(float)
        avg_df.attrs["averaged"] = True

        return {
            "df": avg_df,
            "columns": list(avg_df.columns),
        }
