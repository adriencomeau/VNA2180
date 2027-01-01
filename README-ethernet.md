# VNA2180 Ethernet gateway — interface version 1

Development update against the user's uploaded VNA2180 1.2.3 source snapshot.
The GUI and gateway use the same Tk-independent measurement engine, including
the current Port A/B acquisition sequences, calibration loading/validation,
automatic gain logic, clipping handling, progress, cancellation, RAW saving,
and hardware shutdown. Existing project files, GUI settings, calibration
files, and data directories are not replaced.

## Apply the patch

From the existing source checkout on the Raspberry Pi:

```bash
cd ~/Projects/VNA2180
git apply --check ~/VNA2180-Ethernet-v1.patch
git apply ~/VNA2180-Ethernet-v1.patch
git status
python3 -m unittest discover -s tests -v
```

If the check fails, stop; the patch was generated from the supplied source
snapshot. Do not force it or reset existing local changes. No Git commit or
version bump is required to try this development version.

Launch the GUI normally to verify it still works:

```bash
cd ~/vna2180
python3 -u ~/Projects/VNA2180/vna_app.py
```

## Start the gateway manually

Use a second terminal. Initial testing binds only to loopback:

```bash
cd ~/Projects/VNA2180
python3 -u -m vna2180.scpi_server --data-dir ~/vna2180 --cal-dir ~/vna2180/raw
```

The service defaults to TCP port 5025, device /dev/vna2180, and the user's
existing OSL/THRU calibration files. No serial device is opened when the
service starts. No systemd service is installed yet. Stop with Ctrl+C; the
server requests cancellation and waits for the acquisition worker to finish.

After the loopback test, stop the server and restart it bound to the Pi's
trusted laboratory IPv4 interface (replace PI_LAN_IP with the actual IP):

```bash
hostname -I
cd ~/Projects/VNA2180
python3 -u -m vna2180.scpi_server --bind PI_LAN_IP --data-dir ~/vna2180 --cal-dir ~/vna2180/raw
```

No login/authentication or TLS is implemented because this is a local,
SCPI-style bench instrument. Do NOT forward TCP 5025 to the internet or
expose it to untrusted clients. Keep the GUI and server under the same Linux
account and run them from the same updated source checkout. The operation
lock spans an entire GUI calibration (including the time between standards)
or sweep and a gateway acquisition. Linux serial exclusive access is also
requested. Old copies of the software that do not use these locks should not
run concurrently with the gateway.

## Idle keep-alive

The gateway sends the existing RF OFF (ASCII B / hex 42) command every
60 seconds while idle, using the same hardware lock as the GUI and sweep
worker. It skips busy periods, closes the serial port after each pulse,
and logs successful writes and serial failures without affecting the
last trace or SCPI error queue. This is an inactivity-timer workaround
confirmed by a 12-minute bench test, not a hardware power-on command
or a verified AutoPwrOff enable/disable command. A successful write does
not verify the VNA is powered on. The gateway cannot send a pulse during
a long interactive calibration prompt, because the GUI owns the lock.

The existing systemd service uses the new 60-second default without edits.
To disable the keep-alive, start the server with `--keepalive-interval 0`.

## Command inventory

Commands are case-insensitive ASCII, one command per LF-terminated line (CRLF
accepted); optional leading colon. Setters/actions have no immediate response.
Queries return one ASCII line. This is an intentionally limited SCPI-style
protocol, not a claim of full IEEE 488.2/SCPI compliance.

| Write | Query | Values / function |
|---|---|---|
| — | *IDN? | Gateway identity, host name, application version; no serial I/O |
| SENS:FUNC S11 or S21 | SENS:FUNC? | Measurement type |
| SENS:FREQ:STAR value | SENS:FREQ:STAR? | 5000–182000000 Hz |
| SENS:FREQ:STOP value | SENS:FREQ:STOP? | 5000–182000000 Hz |
| SENS:FREQ:STEP value | SENS:FREQ:STEP? | Positive Hz |
| SENS:AVER:COUN value | SENS:AVER:COUN? | Integer 1–128 |
| SENS:GAIN AUTO, LOW, or HIGH | SENS:GAIN? | Port B receiver gain, codes 0/5/6 internally |
| SOUR:AMPL:CODE value | SOUR:AMPL:CODE? | Port B amplitude code, integer 1–1023, not volts |
| INIT | — | Begin single calibrated sweep asynchronously |
| ABOR | — | Request cancellation; processed at existing capture checkpoints |
| — | *OPC? | Wait for the current attempt to finish, then return 1 even if it failed |
| — | FETC? | Completed trace as repeated frequency Hz, real, imaginary triplets |
| — | SYST:STAT? | IDLE, RUNNING, COMPLETE, ABORTED, ERROR |
| — | SYST:ERR? | Pop error as code,quoted message; 0,"No error" if empty |

Default settings match the GUI: S21, 3–30 MHz, 50 kHz step, 1 average,
LOW gain, source amplitude code 1023. Frequency arithmetic and the nominal
200,000 requested frames limit are shared with the existing GUI (automatic
gain probing may read additional frames, as in the GUI). The start/stop
relationship, grid size and calibration coverage are validated on INIT.
The step is not coerced to make the last point equal the stop frequency.

Only completed sweeps are fetchable: an attempted new sweep or changed setting
invalidates the previous result. Partial aborted traces are saved as RAW when
the original pipeline produces complete points but are not available via FETC?.
A failed query returns ERR,quoted message; failed writes put an error in the
global queue without extra output. Check SYST:STAT? and SYST:ERR? after
*OPC?. Configuration and result state are global to the gateway, so use one
controlling automation client; a second connection can issue ABOR while
another is waiting for *OPC?. No interactive calibration or remote arbitrary
filesystem paths are exposed. The gateway's S11 mode does not require an
antenna project. The GUI's S11 project requirements remain unchanged.

FETC? returns uncorrected-reference-plane calibrated complex data (no GUI
presentation-only port extension or trace math). Clipped/invalid points
are represented as NaN. Results use Hz at the interface and MHz inside the
original engine. RAW data are saved in DATA_DIR/raw with the existing file
format and the SCPI measurement label.

## Test the network interface

From the Pi (loopback) or radioBox2 (change host to vna2180.local after binding LAN):

```bash
printf '*IDN?\n' | nc -w 2 127.0.0.1 5025
```

For a hardware test use a suitable connected DUT and a calibration covering
the requested frequency and gain. The example does a 3-point S21 sweep:

```python
import socket

with socket.create_connection(("vna2180.local", 5025), timeout=5) as sock:
    sock.settimeout(120)
    with sock.makefile("rwb") as stream:
        def write(cmd):
            stream.write((cmd + "\n").encode("ascii"))
            stream.flush()

        def query(cmd):
            write(cmd)
            line = stream.readline()
            if not line:
                raise ConnectionError("Gateway disconnected")
            return line.decode("ascii").strip()

        print(query("*IDN?"))
        for cmd in (
            "SENS:FUNC S21",
            "SENS:FREQ:STAR 3000000",
            "SENS:FREQ:STOP 3100000",
            "SENS:FREQ:STEP 50000",
            "SENS:AVER:COUN 1",
            "SENS:GAIN LOW",
            "SOUR:AMPL:CODE 1023",
            "INIT",
        ):
            write(cmd)
        print("OPC:", query("*OPC?"))
        state = query("SYST:STAT?")
        print("State:", state)
        if state == "COMPLETE":
            print("Frequency, real, imaginary:", query("FETC?"))
        else:
            print("Error:", query("SYST:ERR?"))
```

## Verification and limitations

Nine hardware-free regression tests passed in the development environment,
including actual synthetic OSL and THRU calibration processing, clipping,
RAW output, query parsing, the TCP connection, locking, cancellation, stale
data prevention, and GUI method reuse. Missing serial and plotting imports
were stubbed for those tests; no real serial port was opened. The GUI itself
was not rendered or exercised interactively, and the modified code has not
yet been run against the physical VNA/Pi. Existing pandas complex-cast
warnings appeared in the calibration math; that math was deliberately not
changed. The next step is a short local GUI sweep and a short network sweep
on the Pi. The source archive lacks icons and other packaging assets, so no
DEB package was built. The existing package builder already includes all
Python modules in vna2180.
