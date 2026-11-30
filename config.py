"""Global configuration constants for PyTimegrapher."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class AudioConfig:
    """Configuration parameters for high-precision audio acquisition."""

    sample_rate: int = 96000
    block_size: int = 4096
    channels: int = 1
    dtype: str = "float32"


@dataclass(frozen=True)
class DSPConfig:
    """Configuration parameters for digital signal processing and impulse detection."""

    bandpass_low_hz: float = 2200.0
    bandpass_high_hz: float = 6500.0
    filter_order: int = 4
    envelope_lowpass_hz: float = 1200.0
    threshold_sigma_multiplier: float = 4.2
    min_beat_holdoff_sec: float = 0.065  # Supports up to 43,200 BPH (~83.3 ms period)
    pre_trigger_ms: float = 2.0  # Margin before coarse trigger for alignment
    impulse_window_ms: float = 20.0  # Lookahead window for Unlock -> Impulse -> Drop
    max_correlation_lag_ms: float = 3.0  # Max allowed sub-sample alignment shift
    template_ema_alpha: float = 0.08  # Coherent stacking smoothing factor (~12-25 beats)
    min_stack_beats_for_amplitude: int = 4  # Minimum stacked beats before resolving lift time
    min_lift_time_ms: float = 2.5  # Minimum valid physical lift duration
    max_lift_time_ms: float = 18.0  # Maximum valid physical lift duration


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
    regression_window_beats: int = 120  # Must be even; ~15s at 28,800 BPH for high Rate stability
    bph_detection_min_beats: int = 8
    bph_lock_tolerance_ratio: float = 0.065  # 6.5% tolerance for BPH auto-locking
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