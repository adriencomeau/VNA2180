# VNA2180

A native Linux desktop application for controlling the VNA2180
vector network analyzer.

## Features

- Direct serial communication with the VNA2180
- Configurable frequency sweeps
- Open, Short and Load (OSL) calibration
- Complex impedance measurement
- Reflection coefficient and SWR analysis
- Graphical measurement display
- Smith chart plotting
- Raw measurement and calibration data storage
- Offline measurement processing

## Installation

Download the latest Debian package from the GitHub Releases
section.

Install using:

```bash
sudo apt install ./vna2180_1.2.2_all.deb
```

Launch VNA2180 from the desktop application menu or run:

```bash
vna2180
```

## Building from source

The Debian package can be built using:

```bash
bash build-vna2180-deb.sh
```

## Dependencies

- Python 3
- Tkinter
- NumPy
- Pandas
- Matplotlib
- PySerial
- SciPy
- scikit-rf

## Development

VNA2180 is an independently developed application and is not
affiliated with the original instrument manufacturer.

## License

Copyright (C) 2025-2026 Adrien Comeau

This project is licensed under the GNU General Public License
version 3 or later (GPL-3.0-or-later).

See the LICENSE file for details.
