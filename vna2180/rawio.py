#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA raw measurement I/O.

This module handles persistence of raw VNA sweeps to and from disk.
Raw data is stored as JSON metadata plus base64-encoded binary frames.

This module performs no decoding, processing, calibration, or plotting.
"""

# ============================================================
# Imports
# ============================================================

# Standard library
import base64
import json
import os

# Third-party
import pandas as pd


# ============================================================
# Raw I/O
# ============================================================

class VNARawIO:
    """Load and save RAW VNA measurement sweeps."""

    def loadRaw(self, filename):
        """Load a RAW JSON container and return a RAW-stage DataFrame."""
        path = os.path.join("./raw", filename)
        with open(path, "r") as fh:
            raw = json.load(fh)
        if "frames" not in raw or "meta" not in raw:
            raise RuntimeError("Invalid raw file format")
        frames = [base64.b64decode(b) for b in raw["frames"]]
        df = pd.DataFrame(raw["meta"])
        if len(df) != len(frames):
            raise RuntimeError("Meta/frame length mismatch")
        df["frame"] = frames
        df.attrs["stage"] = "raw"
        return df

    def saveRaw(self, filename, df):
        """Persist a RAW-stage DataFrame to JSON + base64 frames."""
        if df.attrs.get("stage") != "raw":
            raise RuntimeError("saveRaw expects raw measurement DataFrame")
        raw = {
            "meta": df.drop(columns=["frame"]).to_dict(orient="list"),
            "frames": [base64.b64encode(b).decode("ascii") for b in df["frame"]],
        }
        os.makedirs("./raw", exist_ok=True)
        path = os.path.join("./raw", filename)
        with open(path, "w") as fh:
            json.dump(raw, fh, indent=2)
