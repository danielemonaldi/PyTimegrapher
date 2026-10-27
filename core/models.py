"""Immutable Data Transfer Objects (DTOs) for inter-module communication."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class AudioChunk:
    """Represents a raw audio buffer captured from the hardware input stream."""

    samples: npt.NDArray[np.float32]
    sample_rate: int
    start_timestamp_sec: float


@dataclass(frozen=True)
class EscapementBeatEvent:
    """Represents a single detected watch beat and its 3-impulse microstructure."""

    beat_index: int
    unlock_timestamp_sec: float
    impulse_timestamp_sec: Optional[float]
    drop_timestamp_sec: Optional[float]
    lift_time_sec: Optional[float]
    peak_snr_db: float
    waveform_snippet: npt.NDArray[np.float32]


@dataclass(frozen=True)
class TimegrapherMetrics:
    """Aggregated horological metrics computed by the business logic engine."""

    rate_s_per_day: Optional[float]
    amplitude_deg: Optional[float]
    beat_error_ms: Optional[float]
    detected_bph: Optional[int]
    is_auto_bph: bool
    lift_angle_deg: float
    latest_phase_residual_ms: float
    is_even_beat: bool
    latest_beat_timestamp_sec: float