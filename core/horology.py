"""Horological business logic engine for Rate, Beat Error, Amplitude, and Auto-BPH."""

from collections import deque
from typing import Deque, Optional
import numpy as np

from config import HorologyConfig
from core.interfaces import IHorologyEngine
from core.models import EscapementBeatEvent, TimegrapherMetrics


class HorologyEngine(IHorologyEngine):
    """Computes watchmaking metrics from escapement beat events in real time."""

    def __init__(self, config: HorologyConfig) -> None:
        self._config = config
        self._lift_angle_deg: float = config.default_lift_angle_deg
        self._manual_bph: Optional[int] = None
        self._detected_bph: Optional[int] = None

        self._timestamps: Deque[float] = deque(maxlen=config.regression_window_beats)
        self._lift_times: Deque[float] = deque(maxlen=config.regression_window_beats)
        self._inter_beat_intervals: Deque[float] = deque(
            maxlen=config.regression_window_beats
        )
        self._phase_reference_sec: Optional[float] = None
        self._beat_counter: int = 0

    def set_bph_override(self, bph: Optional[int]) -> None:
        if bph is not None and bph not in self._config.standard_bph_rates:
            raise ValueError(f"Unsupported BPH value: {bph}")
        self._manual_bph = bph
        self.reset()

    def set_lift_angle(self, lift_angle_deg: float) -> None:
        self._lift_angle_deg = float(
            np.clip(
                lift_angle_deg,
                self._config.min_lift_angle_deg,
                self._config.max_lift_angle_deg,
            )
        )

    def reset(self) -> None:
        self._timestamps.clear()
        self._lift_times.clear()
        self._inter_beat_intervals.clear()
        self._phase_reference_sec = None
        self._beat_counter = 0
        if self._manual_bph is None:
            self._detected_bph = None

    def register_beat(self, event: EscapementBeatEvent) -> TimegrapherMetrics:
        t_curr = event.unlock_timestamp_sec

        if self._timestamps:
            dt = t_curr - self._timestamps[-1]
            if 0.060 <= dt <= 0.360:
                self._inter_beat_intervals.append(dt)
            elif dt > 1.2:
                self.reset()

        self._timestamps.append(t_curr)
        self._beat_counter += 1

        if event.lift_time_sec is not None:
            self._lift_times.append(event.lift_time_sec)

        active_bph = self._resolve_active_bph()
        nominal_period_sec = 3600.0 / active_bph if active_bph else None

        rate_s_d: Optional[float] = None
        beat_error_ms: Optional[float] = None
        amplitude_deg: Optional[float] = None
        phase_residual_ms: float = 0.0

        if nominal_period_sec is not None:
            phase_residual_ms = self._compute_phase_residual_ms(
                t_curr, nominal_period_sec
            )
            rate_s_d = self._compute_rate_seconds_per_day(nominal_period_sec)
            beat_error_ms = self._compute_beat_error_ms(nominal_period_sec)
            amplitude_deg = self._compute_amplitude_degrees(nominal_period_sec)

        return TimegrapherMetrics(
            rate_s_per_day=rate_s_d,
            amplitude_deg=amplitude_deg,
            beat_error_ms=beat_error_ms,
            detected_bph=active_bph,
            is_auto_bph=(self._manual_bph is None),
            lift_angle_deg=self._lift_angle_deg,
            latest_phase_residual_ms=phase_residual_ms,
            is_even_beat=(self._beat_counter % 2 == 0),
            latest_beat_timestamp_sec=t_curr,
        )

    def _resolve_active_bph(self) -> Optional[int]:
        if self._manual_bph is not None:
            return self._manual_bph

        if len(self._inter_beat_intervals) < self._config.bph_detection_min_beats:
            return self._detected_bph

        intervals = np.asarray(self._inter_beat_intervals, dtype=np.float64)
        median_dt = float(np.median(intervals))

        best_bph: Optional[int] = None
        smallest_rel_error = float("inf")

        for candidate_bph in self._config.standard_bph_rates:
            nominal_dt = 3600.0 / candidate_bph
            rel_error = abs(median_dt - nominal_dt) / nominal_dt
            if rel_error < smallest_rel_error:
                smallest_rel_error = rel_error
                best_bph = candidate_bph

        if smallest_rel_error <= self._config.bph_lock_tolerance_ratio:
            self._detected_bph = best_bph

        return self._detected_bph

    def _compute_phase_residual_ms(
        self, current_timestamp_sec: float, nominal_period_sec: float
    ) -> float:
        if self._phase_reference_sec is None:
            self._phase_reference_sec = current_timestamp_sec
            return 0.0

        elapsed = current_timestamp_sec - self._phase_reference_sec
        expected_elapsed = (self._beat_counter - 1) * nominal_period_sec
        return float((elapsed - expected_elapsed) * 1000.0)

    def _compute_rate_seconds_per_day(
        self, nominal_period_sec: float
    ) -> Optional[float]:
        n_samples = len(self._timestamps)
        if n_samples < 8:
            return None

        even_count = (n_samples // 2) * 2
        times = np.asarray(list(self._timestamps)[-even_count:], dtype=np.float64)

        diffs = np.diff(times)
        if np.any(np.abs(diffs - nominal_period_sec) > 0.25 * nominal_period_sec):
            valid_diffs = diffs[
                np.abs(diffs - nominal_period_sec) <= 0.15 * nominal_period_sec
            ]
            if len(valid_diffs) < 4:
                return None
            measured_period = float(np.median(valid_diffs))
        else:
            indices = np.arange(even_count, dtype=np.float64)
            idx_mean = np.mean(indices)
            t_mean = np.mean(times)
            numerator = np.sum((indices - idx_mean) * (times - t_mean))
            denominator = np.sum((indices - idx_mean) ** 2)
            if denominator <= 0.0:
                return None
            measured_period = float(numerator / denominator)

        rate = self._config.seconds_per_day * (
            (nominal_period_sec - measured_period) / measured_period
        )
        return float(np.clip(rate, -999.0, 999.0))

    def _compute_beat_error_ms(self, nominal_period_sec: float) -> Optional[float]:
        n_samples = len(self._timestamps)
        if n_samples < 8:
            return None

        times = np.asarray(self._timestamps, dtype=np.float64)
        intervals = np.diff(times)

        even_intervals = intervals[0::2]
        odd_intervals = intervals[1::2]

        valid_even = even_intervals[
            np.abs(even_intervals - nominal_period_sec) <= 0.15 * nominal_period_sec
        ]
        valid_odd = odd_intervals[
            np.abs(odd_intervals - nominal_period_sec) <= 0.15 * nominal_period_sec
        ]

        if len(valid_even) < 2 or len(valid_odd) < 2:
            return None

        mean_even = float(np.median(valid_even))
        mean_odd = float(np.median(valid_odd))

        # Standard metrological definition: half the difference between alternating intervals
        beat_error_ms = 0.5 * abs(mean_even - mean_odd) * 1000.0
        return float(np.clip(beat_error_ms, 0.0, 9.9))

    def _compute_amplitude_degrees(self, nominal_period_sec: float) -> Optional[float]:
        if len(self._lift_times) < 4:
            return None

        median_lift_time = float(
            np.median(np.asarray(self._lift_times, dtype=np.float64))
        )
        arg = (np.pi * median_lift_time) / (2.0 * nominal_period_sec)

        if arg <= 0.0 or arg >= (np.pi / 2.0):
            return None

        sin_val = np.sin(arg)
        if sin_val <= 1e-6:
            return None

        amplitude = self._lift_angle_deg / (2.0 * sin_val)
        if (
            self._config.min_valid_amplitude_deg
            <= amplitude
            <= self._config.max_valid_amplitude_deg
        ):
            return float(amplitude)
        return None