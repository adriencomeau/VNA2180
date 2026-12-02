#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2025-2026 Adrien Comeau
# SPDX-License-Identifier: GPL-3.0-or-later

"""VNA2180 control + processing pipeline.

This file implements an end-to-end workflow for the VNA2180:
  Raw (serial) frames → decode → condition (DC removal) → phasors →
  OSL calibration → Γ, Z, SWR → derived quantities → plots/prints.

Refactor goals for this version:
  * No behavior/logic changes (formatting + comments only)
  * Clear sectioning and docstrings
  * Pipeline stages are explicit and validated

V11    What we started with AC has copy vna11.py
V12    Generated code, vna.plot() make 1 long line
V12.1  Fixed line plotter
V13.0  First attempt at refactorint to classes
V13.1  w/ VNA2180 class removed
V13.2  # Work with a previous sweep (offline, refactored pipeline) PASSED
V13.3  # Work with a OSL as i/p PASSED



"""

from vna2180 import (
    VNA2180,
    VNARawIO,
    VNAMeasurement,
    VNAMeasurementProcessor,
    VNACalibration,
    VNAAnalyzer,
    VNAPrinter,
    VNAPlotter,
)

# ----------------------------
# Gather calibration data (hardware)
# ----------------------------
if 0:
    vnaObject = VNA2180(verbose=False)
    rawIOObject = VNARawIO()

    # ---- session bring-up ----
    vnaObject.initArm()
    vnaObject.relayArm(port="A")
    vnaObject.detectorConfig()

    # ---- interactive calibration capture ----
    vnaObject.calibratePort(port="A",runCal=True,f_start=3.0,f_stop=30.0,df=0.005,navg=1,settle_time=0.05,rawIOObject=rawIOObject)

    # ---- shutdown ----
    vnaObject.rfOff()
    vnaObject.relayOff()
    vnaObject.final()
    vnaObject.close()



# ----------------------------
# Calibrated Port B sweep
# ----------------------------

if 1:

    vnaObject   = VNA2180(verbose=False)
    rawIOObject = VNARawIO()
    procObject  = VNAMeasurementProcessor()
    calObject   = VNACalibration()
    plotObject = VNAPlotter()
    
    gain = 0x06
    amplitude = 0x03FF

    try:

        # ---- load calibration ----

        calInfo = calObject.loadCalPortB(
            rawIOObject,
            procObject,
            "CAL_B_THRU_1.raw",
            "CAL_B_THRU_2.raw",
        )

        run_label = input("Enter run label: ").strip() or "DUT"

        # ---- session initialization ----

        vnaObject.send(bytes.fromhex("41 86 05"))
        vnaObject.send(bytes.fromhex("4A 10"))
        vnaObject.send(bytes.fromhex("41 86 05"))
        vnaObject.send(bytes.fromhex("4B 2B"))
        vnaObject.send(b"G01EDA662")
        vnaObject.send(bytes.fromhex("4B AB"))
        vnaObject.send(b"B")

        # ---- acquire raw sweep ----

        dut_df = vnaObject.acquireRawSweepPortB(
            f_start=20.0,
            f_stop=40.0,
            df=0.05,
            navg=5,
            gain=gain,
            amplitude=amplitude,
            label=run_label,
        )

        rawIOObject.saveRaw(
            f"Meas_B_{run_label}.raw",
            dut_df
        )

        # ---- process ----

        meas = VNAMeasurement(dut_df).mark("raw")
        meas = procObject.decode(meas)
        meas = procObject.condition(meas)
        meas = procObject.extract_phasors(meas)

        dutAvg = procObject.avgPhasorsByFreq(meas.df)

        # ---- calibration ----

        dutAvg = calObject.applyCalibrationPortB(
            dutAvg, calInfo, gain=gain
        )

        plotObject.plotS21(dutAvg, run_label)
        
        # ---- print ----

        print(dutAvg["df"][
            ["freq_MHz", "S21_dB", "S21_phase_deg"]
        ])

    finally:

        vnaObject.rfOff()
        vnaObject.relayOff()
        vnaObject.final()
        vnaObject.close()

# ----------------------------
# Verify Port B calibration
# ----------------------------

if 0:

    rawIOObject = VNARawIO()
    procObject = VNAMeasurementProcessor()
    calObject = VNACalibration()

    calInfo = calObject.loadCalPortB(
        rawIOObject,
        procObject,
        "CAL_B_THRU_1.raw",
        "CAL_B_THRU_2.raw",
    )

    raw = rawIOObject.loadRaw("TEST_B_THRU.raw")

    for (a, m), dut_df in raw.groupby(["A", "M"]):

        if a == 0x06 and m == 0x03FF:
            continue  # Known saturated measurement

        meas = VNAMeasurement(dut_df).mark("raw")

        meas = procObject.decode(meas)
        meas = procObject.condition(meas)
        meas = procObject.extract_phasors(meas)

        dutAvg = procObject.avgPhasorsByFreq(meas.df)

        dutAvg = calObject.applyCalibrationPortB(
            dutAvg, calInfo, gain=a
        )

        print(f"\nA86{a:02X} M{m:04X}")

        print(dutAvg["df"][
            ["freq_MHz", "S21_dB", "S21_phase_deg"]
        ])

if 0:

    vnaObject = VNA2180(verbose=True)
    rawIOObject = VNARawIO()

    try:

        input("Connect A to B. Press Enter...")

        vnaObject.send(bytes.fromhex("41 86 05"))
        vnaObject.send(bytes.fromhex("4A 10"))
        vnaObject.send(bytes.fromhex("41 86 05"))
        vnaObject.send(bytes.fromhex("4B 2B"))
        vnaObject.send(b"G01EDA662")
        vnaObject.send(bytes.fromhex("4B AB"))
        vnaObject.send(b"B")

        vnaObject.testPortB(rawIOObject, label="THRU")

        vnaObject.rfOff()

        input("Remove cable. Terminate both ports "
              "with 50 ohms. Press Enter...")

        vnaObject.send(bytes.fromhex("41 86 05"))
        vnaObject.send(bytes.fromhex("4A 10"))
        vnaObject.send(bytes.fromhex("41 86 05"))
        vnaObject.send(bytes.fromhex("4B 2B"))
        vnaObject.send(b"G01EDA662")
        vnaObject.send(bytes.fromhex("4B AB"))
        vnaObject.send(b"B")

        vnaObject.testPortB(rawIOObject, label="ISOLATION")

    finally:

        vnaObject.rfOff()
        vnaObject.relayOff()
        vnaObject.final()
        vnaObject.close()

# ----------------------------
# Gather Port B calibration data
# ----------------------------

if 0:

    vnaObject = VNA2180(verbose=True)
    rawIOObject = VNARawIO()

    try:
        vnaObject.calibratePortB(rawIOObject=rawIOObject, runCal=True)
    finally:
        vnaObject.rfOff()
        vnaObject.relayOff()
        vnaObject.final()
        vnaObject.close()
        
# ----------------------------
# Make a calibrated sweep measurement (hardware, refactored)
# ----------------------------
if 0:
    # ---- objects ----
    vnaObject    = VNA2180(verbose=True)
    rawIOObject  = VNARawIO()
    procObject   = VNAMeasurementProcessor()
    calObject    = VNACalibration()
    anaObject    = VNAAnalyzer()
    prtObject    = VNAPrinter()
    plotObject   = VNAPlotter()

    # ---- session setup ----
    run_label = input("Enter run label (e.g. DUT): ").strip() or "DUT"

    vnaObject.initArm()
    vnaObject.relayArm(port="A")
    vnaObject.detectorConfig()

    # ---- load calibration (offline, same as working path) ----
    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN_B.raw","CAL_A_SHORT_B.raw","CAL_A_LOAD_B.raw",)

    # ---- acquire raw sweep (hardware) ----
    dut_df = vnaObject.acquireRawSweep(port="A",f_start=6.540,f_stop=15.0,df=0.01,navg=1,label=run_label)
    # ---- persist raw measurement ----
    fname = f"Meas_A_{run_label}.raw"
    rawIOObject.saveRaw(fname, dut_df)

    meas = VNAMeasurement(dut_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df,runLabel=run_label,tag="as Measurement",idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df,runLabel=run_label,tag="as Measurement",idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    # ---- calibration + analysis ----
    dutAvg = calObject.apply_calibration(dutAvg, calInfo)
    dutAvg = anaObject.analyze_dut(dutAvg)
    # ---- presentation ----
    plotObject.plot(dutAvg, run_label)
    plotObject.plot_smith(dutAvg, run_label)
    # ---- print ----
    prtObject.print(dutAvg)

    # ---- shutdown ----
    vnaObject.rfOff()
    vnaObject.relayOff()
    vnaObject.final()
    vnaObject.close()



# ----------------------------
# Make a calibrated sweep measurement (hardware, refactored)
# ----------------------------
if 0:
    # ---- objects ----
    vnaObject    = VNA2180(verbose=True)
    rawIOObject  = VNARawIO()
    procObject   = VNAMeasurementProcessor()
    calObject    = VNACalibration()
    anaObject    = VNAAnalyzer()
    prtObject    = VNAPrinter()
    plotObject   = VNAPlotter()

    # ---- session setup ----
    run_label = input("Enter run label (e.g. DUT): ").strip() or "DUT"

    vnaObject.initArm()
    vnaObject.relayArm(port="A")
    vnaObject.detectorConfig()

    # ---- load calibration (offline, same as working path) ----
    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN_B.raw","CAL_A_SHORT_B.raw","CAL_A_LOAD_B.raw",)

    # ---- acquire raw sweep (hardware) ----
    dut_df = vnaObject.acquireRawSweep(port="A",f_start=7.0,f_stop=7.3,df=0.01,navg=1,label=run_label)
    # ---- persist raw measurement ----
    fname = f"Meas_A_{run_label}.raw"
    rawIOObject.saveRaw(fname, dut_df)

    meas = VNAMeasurement(dut_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df,runLabel=run_label,tag="as Measurement",idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df,runLabel=run_label,tag="as Measurement",idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    # ---- calibration + analysis ----
    dutAvg = calObject.apply_calibration(dutAvg, calInfo)
    dutAvg = anaObject.analyze_dut(dutAvg)
    # ---- presentation ----
    plotObject.plot(dutAvg, run_label)
    plotObject.plot_smith(dutAvg, run_label)
    # ---- print ----
    prtObject.print(dutAvg)

    # ---- shutdown ----
    vnaObject.rfOff()
    vnaObject.relayOff()
    vnaObject.final()
    vnaObject.close()


    # ---- objects ----
    vnaObject    = VNA2180(verbose=False)
    rawIOObject  = VNARawIO()
    procObject   = VNAMeasurementProcessor()
    calObject    = VNACalibration()
    anaObject    = VNAAnalyzer()
    prtObject    = VNAPrinter()
    plotObject   = VNAPlotter()

    # ---- session setup ----

    vnaObject.initArm()
    vnaObject.relayArm(port="A")
    vnaObject.detectorConfig()

    # ---- load calibration (offline, same as working path) ----
    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN_B.raw","CAL_A_SHORT_B.raw","CAL_A_LOAD_B.raw",)

    # ---- acquire raw sweep (hardware) ----

    dut_df = vnaObject.acquireRawSweep(port="A",f_start=14.0,f_stop=14.35,df=0.01,navg=3,label=run_label)
    # ---- persist raw measurement ----
    fname = f"Meas_A_{run_label}.raw"
    rawIOObject.saveRaw(fname, dut_df)

    meas = VNAMeasurement(dut_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df,runLabel=run_label,tag="as Measurement",idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df,runLabel=run_label,tag="as Measurement",idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    # ---- calibration + analysis ----
    dutAvg = calObject.apply_calibration(dutAvg, calInfo)
    dutAvg = anaObject.analyze_dut(dutAvg)
    # ---- presentation ----
    plotObject.plot(dutAvg, run_label)
    plotObject.plot_smith(dutAvg, run_label)
    # ---- print ----
    prtObject.print(dutAvg)

    # ---- shutdown ----
    vnaObject.rfOff()
    vnaObject.relayOff()
    vnaObject.final()
    vnaObject.close()


# ----------------------------
# Work with a previous sweep (offline, refactored pipeline)
# ----------------------------
if 0:
    rawIOObject = VNARawIO()
    procObject = VNAMeasurementProcessor()
    calObject = VNACalibration()
    anaObject = VNAAnalyzer()
    prtObject = VNAPrinter()
    plotObject = VNAPlotter()

    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN.raw","CAL_A_SHORT.raw","CAL_A_LOAD.raw",)

    meas_df = rawIOObject.loadRaw("Meas_A_40m extended.raw")
    meas = VNAMeasurement(meas_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df, runLabel='runLabel', tag="40m extended as Measurement", idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df, runLabel='runLabel', tag="40m extended as Measurement", idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    dutAvg = calObject.apply_calibration(dutAvg, calInfo)
    dutAvg = anaObject.analyze_dut(dutAvg)
    plotObject.plot(dutAvg, "40m extended")
    plotObject.plot_smith(dutAvg, "40m extended")
    prtObject.print(dutAvg)


if 0:
    # ----------------------------
    # OPEN as DUT (exact frequency match)
    # ----------------------------
    rawIOObject = VNARawIO()
    procObject = VNAMeasurementProcessor()
    calObject = VNACalibration()
    anaObject = VNAAnalyzer()
    prtObject = VNAPrinter()
    plotObject = VNAPlotter()

    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN.raw","CAL_A_SHORT.raw","CAL_A_LOAD.raw",)

    meas_df = rawIOObject.loadRaw("CAL_A_OPEN.raw")
    meas = VNAMeasurement(meas_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df, runLabel='runLabel', tag="OPEN as Measurement", idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df, runLabel='runLabel', tag="OPEN as Measurement", idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    dutAvg = calObject.apply_calibration(dutAvg, calInfo, require_exact_freq=True)
    dutAvg = anaObject.analyze_dut(dutAvg)
    plotObject.plot(dutAvg, "OPEN")
    plotObject.plot_smith(dutAvg, "OPEN")
    #prtObject.print(dutAvg)

    # ----------------------------
    # SHORT as DUT (exact frequency match)
    # ----------------------------
    rawIOObject = VNARawIO()
    procObject = VNAMeasurementProcessor()
    calObject = VNACalibration()
    anaObject = VNAAnalyzer()
    prtObject = VNAPrinter()
    plotObject = VNAPlotter()

    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN.raw","CAL_A_SHORT.raw","CAL_A_LOAD.raw",)

    meas_df = rawIOObject.loadRaw("CAL_A_SHORT.raw")
    meas = VNAMeasurement(meas_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df, runLabel='runLabel', tag="SHORT as Measurement", idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df, runLabel='runLabel', tag="SHORT as Measurement", idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    dutAvg = calObject.apply_calibration(dutAvg, calInfo, require_exact_freq=True)
    dutAvg = anaObject.analyze_dut(dutAvg)
    plotObject.plot(dutAvg, "SHORT")
    plotObject.plot_smith(dutAvg, "SHORT")
    #prtObject.print(dutAvg)

    # ----------------------------
    # LOAD as DUT (exact frequency match)
    # ----------------------------
    rawIOObject = VNARawIO()
    procObject = VNAMeasurementProcessor()
    calObject = VNACalibration()
    anaObject = VNAAnalyzer()
    prtObject = VNAPrinter()
    plotObject = VNAPlotter()

    calInfo = calObject.loadCal(rawIOObject, procObject,"CAL_A_OPEN.raw","CAL_A_SHORT.raw","CAL_A_LOAD.raw",)

    meas_df = rawIOObject.loadRaw("CAL_A_LOAD.raw")
    meas = VNAMeasurement(meas_df).mark("raw")
    meas = procObject.decode(meas)
    plotObject.plotDecoded(meas.df, runLabel='runLabel', tag="LOAD as Measurement", idx=0)
    meas = procObject.condition(meas)
    plotObject.plotConditioned(meas.df, runLabel='runLabel', tag="LOAD as Measurement", idx=0)
    meas = procObject.extract_phasors(meas)
    dutAvg = procObject.avgPhasorsByFreq(meas.df)
    dutAvg = calObject.apply_calibration(dutAvg, calInfo, require_exact_freq=True)
    dutAvg = anaObject.analyze_dut(dutAvg)
    plotObject.plot(dutAvg, 'LOAD')
    plotObject.plot_smith(dutAvg, "LOAD")
    #prtObject.print(dutAvg)
