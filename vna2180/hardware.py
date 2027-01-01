#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""
VNA2180 hardware control.

This module implements low-level serial control of the VNA2180,
including DDS tuning, relay routing, detector configuration,
and raw sweep acquisition.

This module performs no decoding, processing, calibration,
analysis, or plotting.
"""

# ============================================================
# Imports
# ============================================================

# Standard library
import binascii
import time

# Third-party
import numpy as np
import pandas as pd
import serial


# ============================================================
# Hardware interface
# ============================================================

class VNA2180:
    """Low-level hardware driver for the VNA2180."""

    def __init__(self, port="/dev/vna2180", baud=57600, timeout=0.5, verbose=False):
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.verbose = verbose
        self.ser = serial.Serial(port, baud, timeout=timeout, exclusive=True)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        self.last_freq_MHz = None
        self.last_dds_word = None
        self.last_ddsclk_MHz = None

    # --------------------------------------------------------
    # Serial helpers
    # --------------------------------------------------------

    def send(self, data, label=None, delay=0.05):
        """Send raw bytes to the VNA."""
        self.ser.write(data)
        self.ser.flush()
        if self.verbose:
            if label:
                print(f"TX -> {label}")
            print("     HEX  :", binascii.hexlify(data).decode())
            try:
                print("     ASCII:", data.decode("ascii"))
            except Exception:
                print("     ASCII: (binary)")
        time.sleep(delay)

    def read_frame_once(self):
        """Read a single 72-byte measurement frame."""
        frame = bytearray()
        t0 = time.time()
        while len(frame) < 72 and (time.time() - t0) < 1.0:
            chunk = self.ser.read(72 - len(frame))
            if chunk:
                frame.extend(chunk)
        return bytes(frame)

    # --------------------------------------------------------
    # Device commands
    # --------------------------------------------------------

    def initArm(self):
        """Initialize / arm device."""
        self.send(bytes([0x41, 0x86, 0x05]), "INIT / ARM")

    def relayArm(self, port="A"):
        """Route relays for selected port."""
        if port == "A":
            self.send(bytes([0x4B, 0x2B]), "RELAY ARM A (K+)")
            self.send(bytes([0x4B, 0xAB]), "ROUTE A")
        elif port == "B":
            self.send(bytes([0x4B, 0x2B]), "RELAY ARM B (TEMP)")
            self.send(bytes([0x4B, 0xAB]), "ROUTE B (TEMP)")
        else:
            raise ValueError("port must be 'A' or 'B'")

    def detectorConfig(self):
        """Configure detector."""
        self.send(bytes.fromhex("59 25 64 29 63 1A 7F"), "DETECTOR CONFIG")

    def setDDS(self, freq_MHz, ddsclk_MHz=400.0):
        """Program DDS tuning word."""
        self.last_freq_MHz = float(freq_MHz)
        self.last_ddsclk_MHz = float(ddsclk_MHz)
        self.last_dds_word = int((freq_MHz / ddsclk_MHz) * (2**32) + 0.5) & 0xFFFFFFFF
        self.send(
            f"G{self.last_dds_word:08X}".encode(),
            f"SET DDS {freq_MHz:.6f} MHz",
        )

    def getRaw(self):
        """Acquire a single raw measurement frame."""
        u_cmd = b"U" + bytes([0x03]) + f"{self.last_dds_word:08X}".encode("ascii")
        self.send(u_cmd, f"MEASURE @ {self.last_freq_MHz:.6f} MHz")
        frame = self.read_frame_once()
        if len(frame) != 72:
            frame = self.read_frame_once()
        if len(frame) != 72:
            raise RuntimeError("Incomplete measurement frame")
        return frame

    def getRawPortB(self, freq_MHz, ddsclk_MHz=400.0):
        """Acquire a synchronized Port B raw measurement frame."""
    
        self.last_freq_MHz = float(freq_MHz)
        self.last_ddsclk_MHz = float(ddsclk_MHz)
    
        self.last_dds_word = int(
            (freq_MHz / ddsclk_MHz) * (2**32) + 0.5
        ) & 0xFFFFFFFF
    
        dds_header = self.last_dds_word.to_bytes(4, "big")
    
        t_cmd = (
            b"T"
            + bytes([0x0B])
            + f"{self.last_dds_word:08X}".encode("ascii")
        )
    
        lowFrequency = freq_MHz < 0.1
    
        if lowFrequency:
            self.send(bytes.fromhex("4A 40"), "J40")
    
        try:
    
            # ----------------------------------------------------
            # Discard residual serial data
            # ----------------------------------------------------
    
            self.ser.reset_input_buffer()
    
            self.send(
                t_cmd,
                f"MEASURE B @ {self.last_freq_MHz:.6f} MHz"
            )
    
            # ----------------------------------------------------
            # Synchronize on expected DDS word
            # ----------------------------------------------------
    
            header = bytearray()
            received = bytearray()
            discarded = 0
            t0 = time.monotonic()
    
            while time.monotonic() - t0 < 1.0:
    
                chunk = self.ser.read(1)
    
                if not chunk:
                    continue
    
                received.extend(chunk)
                header.extend(chunk)
    
                if len(header) > 4:
                    del header[0]
                    discarded += 1
    
                if header == dds_header:
                    break
    
            else:
                print(f"Expected DDS: {dds_header.hex()}", flush=True)
                print(f"Received bytes: {len(received)}", flush=True)
                print(f"Raw data: {received.hex()}", flush=True)
                raise RuntimeError(
                    f"Port B synchronization failed at "
                    f"{freq_MHz:.6f} MHz"
                )
    
            if discarded:
                print(
                    f"Port B: discarded {discarded} bytes "
                    f"at {freq_MHz:.6f} MHz"
                )
    
            # ----------------------------------------------------
            # Read remainder of frame
            # ----------------------------------------------------
    
            frame = bytearray(header)
            t0 = time.monotonic()
    
            while len(frame) < 72 and time.monotonic() - t0 < 1.0:
    
                chunk = self.ser.read(72 - len(frame))
    
                if chunk:
                    frame.extend(chunk)
    
            if len(frame) != 72:
                raise RuntimeError(
                    f"Incomplete Port B measurement frame: "
                    f"{len(frame)} bytes at {freq_MHz:.6f} MHz"
                )
    
            return bytes(frame)
    
        finally:
    
            if lowFrequency:
                self.send(bytes.fromhex("4A 10"), "J10")
            
    # --------------------------------------------------------
    # Cal acquisition
    # --------------------------------------------------------
    def calibratePort(self,port="A",runCal=True,f_start=3.0,f_stop=30.0,df=0.05,navg=4,settle_time=0.05,rawIOObject=None):
        """
        Interactive O/S/L calibration capture.
    
        Prompts operator to connect calibration standards,
        acquires sweeps, and saves raw files.
        """
    
        if not runCal:
            return
    
        if rawIOObject is None:
            raise RuntimeError("calibratePort requires rawIOObject")
    
        cal_states = ["OPEN", "SHORT", 'LOAD']
    
        for state in cal_states:
            print("\n===================================")
            print(f"CALIBRATION STEP: {state}")
            print(f"Port {port}: PLEASE CONNECT {state}")
            input("Press <Enter> when ready...")
            print("Measuring...")
    
            meas = self.acquireRawSweep(
                port=port,
                f_start=f_start,
                f_stop=f_stop,
                df=df,
                navg=navg,
                settle_time=settle_time,
                label=state,
            )
    
            fname = f"CAL_{port}_{state}_B.raw"
            rawIOObject.saveRaw(fname, meas)
    
            print(f"Saved: {fname}")
        
    def calibratePortB(self, rawIOObject=None, runCal=True):
        """Interactive Port B THRU calibration acquisition."""
    
        if not runCal:
            return
    
        if rawIOObject is None:
            raise RuntimeError("calibratePortB requires rawIOObject")
    
        # --------------------------------------------------------
        # Operator preparation
        # --------------------------------------------------------
    
        print("\n===================================")
        print("PORT B CALIBRATION")
        print("Connect a short cable between Port A and Port B")
    
        input("Press <Enter> when ready...")
    
        # --------------------------------------------------------
        # Calibration frequency grid (MHz)
        # --------------------------------------------------------
    
        freqs = (
            [k / 1000.0 for k in range(5, 100, 5)]
            + [0.1, 0.2, 0.4, 0.6, 0.8]
            + list(range(1, 183))
        )
    
        # --------------------------------------------------------
        # Initialization
        # --------------------------------------------------------
    
        self.send(bytes.fromhex("41 86 05"), "A 86 05")
        self.send(bytes.fromhex("4A 10"), "J10")
        self.send(bytes.fromhex("41 86 05"), "A 86 05")
    
        self.send(bytes.fromhex("4B 2B"), "K2B")
        self.send(b"G01EDA662", "INITIAL DDS")
        self.send(bytes.fromhex("4B AB"), "KAB")
        self.send(b"B", "B")
    
        # --------------------------------------------------------
        # Preliminary measurements
        # --------------------------------------------------------
    
        # To be implemented after confirming the exact sequence
        # involving M00CD, M0029 and A86 05/09/0D.
    
        # --------------------------------------------------------
        # Two calibration sweeps
        # --------------------------------------------------------
    
        for sweep in [1, 2]:
    
            rows = []
            frames = []
    
            if sweep == 1:
    
                self.send(bytes.fromhex("41 86 05"), "A 86 05")
                self.send(b"M03FF", "M03FF")
    
                label = "THRU_1"
    
            else:
    
                self.send(b"M0100", "M0100")
                self.send(bytes.fromhex("41 86 06"), "A 86 06")
    
                label = "THRU_2"
    
            print(f"\nPORT B CALIBRATION SWEEP {sweep}")
    
            for f in freqs:
    
                print(f"Sweep {sweep}: {f:.6f} MHz")
    
                frame = self.getRawPortB(f)
    
                frames.append(frame)
    
                rows.append({
                    "port": "B",
                    "label": label,
                    "freq_MHz": float(f),
                    "sample": 0,
                })
    
            # ----------------------------------------------------
            # Save raw calibration data
            # ----------------------------------------------------
    
            df_raw = pd.DataFrame(rows)
            df_raw["frame"] = frames
            df_raw.attrs["stage"] = "raw"
    
            fname = f"CAL_B_THRU_{sweep}.raw"
    
            rawIOObject.saveRaw(fname, df_raw)
    
            print(f"Saved: {fname}")
    
        print("\nPort B calibration acquisition complete.")
    

    # --------------------------------------------------------
    # Sweep acquisition
    # --------------------------------------------------------

    def acquireRawSweep(self,port="A",f_start=3.0,f_stop=8.0,df=0.05,navg=4,settle_time=0.05,label="DUT"):
        """Acquire a frequency sweep and return RAW-stage DataFrame."""
        freqs = np.arange(f_start, f_stop + df / 2, df)
        rows = []
        frames = []

        for f in freqs:
            print(f"{f}MHz")
            self.setDDS(f)
            for k in range(navg):
                time.sleep(settle_time)
                frames.append(self.getRaw())
                rows.append({"port": port,"label": label,"freq_MHz": f,"sample": k})

        df_raw = pd.DataFrame(rows)
        df_raw["frame"] = frames
        df_raw.attrs["stage"] = "raw"
        return df_raw

    def acquireRawSweepPortB(self, f_start=3.0, f_stop=30.0,
                            df=0.05, navg=1, settle_time=0.05,
                            gain=0x05, amplitude=0x03FF,
                            label="DUT"):
    
        """Acquire a Port B transmission sweep."""
    
        if gain not in (0x05, 0x06):
            raise ValueError("Invalid Port B receiver gain")
    
        if not 1 <= amplitude <= 0x03FF:
            raise ValueError("Invalid DDS amplitude")
    
        self.send(
            f"M{amplitude:04X}".encode("ascii"),
            "DDS AMPLITUDE"
        )
    
        self.send(
            bytes([0x41, 0x86, gain]),
            "PORT B RECEIVER GAIN"
        )
    
        freqs = np.arange(f_start, f_stop + df / 2, df)
    
        rows = []
        frames = []
    
        for f in freqs:
    
            print(f"{f:.6f} MHz")
    
            for k in range(navg):
    
                time.sleep(settle_time)
    
                frames.append(self.getRawPortB(f))
    
                rows.append({
                    "port": "B",
                    "label": label,
                    "freq_MHz": float(f),
                    "sample": k,
                    "A": gain,
                    "M": amplitude,
                })
    
        df_raw = pd.DataFrame(rows)
        df_raw["frame"] = frames
        df_raw.attrs["stage"] = "raw"
    
        return df_raw


    # --------------------------------------------------------
    # Shutdown
    # --------------------------------------------------------

    def rfOff(self):
        """Disable RF output."""
        self.send(b"B", "RF OFF / EXIT MODE", delay=0.15)

    def relayOff(self):
        """Disable relays."""
        self.send(bytes([0x4B, 0x28]), "RELAY OFF")

    def final(self):
        """Return device to normalized state."""
        self.send(bytes([0x4B, 0xAB]), "FINAL NORMALIZE")

    def close(self):
        """Close serial port."""
        self.ser.close()

    def testPortB(self, rawIOObject, label="THRU", freq_MHz=14.0):
    
        rows = []
        frames = []
    
        for a in [0x05, 0x06]:
    
            for m in [0x03FF, 0x0100]:
    
                self.send(
                    f"M{m:04X}".encode("ascii"),
                    f"M{m:04X}"
                )
    
                self.send(
                    bytes([0x41, 0x86, a]),
                    f"A86{a:02X}"
                )
    
                time.sleep(0.1)
    
                for k in range(4):
    
                    frame = self.getRawPortB(freq_MHz)
    
                    frames.append(frame)
    
                    rows.append({
                        "port": "B",
                        "label": label,
                        "freq_MHz": freq_MHz,
                        "sample": k,
                        "A": a,
                        "M": m,
                    })
    
        df_raw = pd.DataFrame(rows)
        df_raw["frame"] = frames
        df_raw.attrs["stage"] = "raw"
    
        rawIOObject.saveRaw(
            f"TEST_B_{label}.raw",
            df_raw
        )
    
        return df_raw
    
