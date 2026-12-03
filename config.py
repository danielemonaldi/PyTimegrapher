"""Global configuration constants for PyTimegrapher."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class AudioConfig:
    """Configuration parameters for high-precision audio acquisition."""

    sample_rate: int = 48000  # Native USB audio rate (avoids OS resampling jitter)
    block_size: int = 2048  # ~42.6 ms latency per block at 48 kHz
    channels: int = 1
    dtype: str = "float32"


@dataclass(frozen=True)
class DSPConfig:
    """Configuration parameters for digital signal processing and impulse detection."""

    bandpass_low_hz: float = 1200.0  # Rejects 50/60 Hz hum, voice, and desk vibrations
    bandpass_high_hz: float = 7000.0  # Clean mechanical escapement band for USB piezo mics
    filter_order: int = 4
    envelope_lowpass_hz: float = 1400.0
    threshold_sigma_multiplier: float = 4.0
    min_beat_holdoff_sec: float = 0.065
    pre_trigger_ms: float = 6.0  # Pre-onset margin inside the smooth timing template
    impulse_window_ms: float = 20.0  # Post-onset duration of the smooth timing template
    max_correlation_lag_ms: float = 10.0  # Synchronous search window (+/- 10 ms around predicted beat)
    template_ema_alpha: float = 0.08
    min_stack_beats_for_amplitude: int = 4
    min_lift_time_ms: float = 3.0
    max_lift_time_ms: float = 22.0


@dataclass(frozen=True)
class HorologyConfig:
    """Standard horological constants and measurement window settings."""

    standard_bph_rates: Tuple[int, ...] = (
        12000,
        14400,
        18000,
        19800,
        21600,
        25200,
        28800,
        36000,
        43200,
    )
    default_lift_angle_deg: float = 52.0
    min_lift_angle_deg: float = 30.0
    max_lift_angle_deg: float = 70.0
    regression_window_beats: int = 160  # Must be even; ~20-26s integration for sub-0.5 s/d stability
    bph_detection_min_beats: int = 8
    bph_lock_tolerance_ratio: float = 0.065
    min_valid_amplitude_deg: float = 90.0
    max_valid_amplitude_deg: float = 355.0
    seconds_per_day: float = 86400.0


@dataclass(frozen=True)
class UIConfig:
    """Visual styling and refresh configuration for the PyTimegrapher interface."""

    window_title: str = "PyTimegrapher"
    icon_path: str = "assets/icon.svg"
    window_width: int = 1120
    window_height: int = 720
    refresh_rate_hz: int = 60
    max_tape_points: int = 600
    tape_span_ms: float = 20.0  # Vertical wrap span in milliseconds (-10ms to +10ms)