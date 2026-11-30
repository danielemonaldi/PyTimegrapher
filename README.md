<div align="center">

  <img src="assets/icon.svg" width="120" alt="PyTimegrapher icon">

  # *PyTimegrapher*

  ![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
  ![PyQt5](https://img.shields.io/badge/GUI-PyQt5%20%2B%20PyQtGraph-green)
  ![DSP](https://img.shields.io/badge/DSP-96kHz%20Real--Time-orange)
  ![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)

</div>

**PyTimegrapher** is a real-time acoustic timegrapher for mechanical watches written in Python. Using a standard or piezoelectric contact microphone sampled at 96 kHz, it isolates the escapement's acoustic signature to compute daily **Rate**, **Beat Error**, **Amplitude**, and **Beat Rate (BPH)** with sub-millisecond precision.

## Features

* **High-Resolution Audio Pipeline:** Non-blocking 96 kHz audio capture (`sounddevice`) decoupled from DSP computation via a dedicated worker thread.
* **3-Impulse Escapement Detection:** Stateful Butterworth bandpass filtering (2.2 kHz – 6.5 kHz) and envelope extraction to resolve **Unlock (t₁)**, **Impulse (t₂)**, and **Drop (t₃)** peaks.
* **Real-Time Horological Metrics:**
  * **Rate (s/d):** Ordinary Least Squares (OLS) regression over an even-count rolling window to cancel tick/tock asymmetry.
  * **Beat Error (ms):** Half-difference between alternating even ("tick") and odd ("tock") semi-oscillation intervals.
  * **Amplitude (°):** Trigonometric calculation derived from the measured lift time (`Δt = t₃ - t₁`) and configurable Lift Angle (`30° – 70°`).
* **Auto-BPH Detection:** Automatic frequency locking across 9 standard watchmaking beat rates with manual override support.
* **Live Dot-Matrix & Scope UI:** Hardware-accelerated `PyQtGraph` interface featuring a continuous two-trace scrolling timing tape and a live 3-impulse acoustic envelope oscilloscope.

## Supported Beat Rates (BPH)

| Frequency (Hz) | Beats Per Hour (BPH) | Nominal Period (T₀) |
| :--- | :--- | :--- |
| 1.67 Hz | 12,000 | 300.00 ms |
| 2.00 Hz | 14,400 | 250.00 ms |
| 2.50 Hz | 18,000 | 200.00 ms |
| 2.75 Hz | 19,800 | 181.82 ms |
| 3.00 Hz | 21,600 | 166.67 ms |
| 3.50 Hz | 25,200 | 142.86 ms |
| 4.00 Hz | 28,800 | 125.00 ms |
| 5.00 Hz | 36,000 | 100.00 ms |
| 6.00 Hz | 43,200 | 83.33 ms |

## Mathematical Model

Given a nominal beat period `T₀ = 3600 / BPH` and a measured average period `T̄`:

**Daily Rate (R):**

$$R = 86400 \cdot \left( \frac{T_0 - \bar{T}}{\bar{T}} \right) \quad [\mathrm{s/d}]$$

**Beat Error (BE):**

$$BE = 500 \cdot \left\vert{} \bar{T}_{\mathrm{even}} - \bar{T}_{\mathrm{odd}} \right\vert{} \quad [\mathrm{ms}]$$

**Balance Amplitude (Φ):**

$$\Phi = \frac{\theta_{\mathrm{lift}}}{2 \sin\left(\frac{\pi \cdot \Delta t_{\mathrm{lift}}}{2 T_0}\right)} \quad [^\circ]$$

## Architecture

The codebase follows **SOLID** principles with strict separation of concerns and protocol-based Dependency Injection (`typing.Protocol`):

```text
pytimegrapher/
├── config.py              # Immutable dataclasses for Audio, DSP, Horology, and UI settings
├── main.py                # Composition root and thread coordinator
├── audio/
│   └── streamer.py        # Low-latency 96 kHz PortAudio input stream & worker thread
├── dsp/
│   ├── filters.py         # Stateful SOS Butterworth bandpass & envelope extractor
│   └── detector.py        # Adaptive MAD thresholding & 3-impulse peak resolver
├── core/
│   ├── models.py          # Immutable DTOs (AudioChunk, EscapementBeatEvent, TimegrapherMetrics)
│   ├── interfaces.py      # Abstract Protocols decoupling layers
│   └── horology.py        # Rate, Beat Error, Amplitude, and Auto-BPH engine
└── ui/
    └── main_window.py     # PyQt5 + PyQtGraph LCD display, scrolling tape, and controls
```

## Installation & Usage

### Prerequisites
* Python 3.10 or higher
* An audio interface or microphone supporting **96,000 Hz** input (a piezoelectric contact mic clipped to the watch case is strongly recommended for accurate amplitude readings).

### Setup

```bash
git clone [https://github.com/](https://github.com/)<your-username>/pytimegrapher.git
cd pytimegrapher
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

1. Place the watch on your microphone/sensor in a quiet environment.
2. Wait ~2–3 seconds for **Auto-Detect** to lock onto the movement's BPH (or select it manually from the dropdown).
3. Adjust the **Lift Angle** to match your movement's technical specification (default: `52.0°`).

## License

This project is licensed under the Apache License 2.0. See the `LICENSE` file for details.