"""Horological business logic engine with integer beat-index tracking, robust OLS, and phase Beat Error."""

from collections import deque
from typing import Deque, Optional, Tuple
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

        self._raw_last_ts: Optional[float] = None
        self._inter_beat_intervals: Deque[float] = deque(maxlen=40)

        self._tracked_beats: Deque[Tuple[int, float]] = deque(
            maxlen=config.regression_window_beats
        )
        self._lift_times: Deque[float] = deque(maxlen=config.regression_window_beats)

        self._phase_reference_sec: Optional[float] = None
        self._phase_reference_k: int = 0
        self._last_valid_metrics: Optional[TimegrapherMetrics] = None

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
        self._raw_last_ts = None
        self._inter_beat_intervals.clear()
        self._tracked_beats.clear()
        self._lift_times.clear()
        self._phase_reference_sec = None
        self._phase_reference_k = 0
        self._last_valid_metrics = None
        if self._manual_bph is None:
            self._detected_bph = None

    def register_beat(self, event: EscapementBeatEvent) -> TimegrapherMetrics:
        t_curr = event.unlock_timestamp_sec

        if self._raw_last_ts is not None:
            raw_dt = t_curr - self._raw_last_ts
            if raw_dt > 1.5:
                self.reset()
            elif 0.075 <= raw_dt <= 0.340:
                self._inter_beat_intervals.append(raw_dt)
        self._raw_last_ts = t_curr

        if event.lift_time_sec is not None:
            self._lift_times.append(event.lift_time_sec)

        active_bph = self._resolve_active_bph()
        if active_bph is None:
            return TimegrapherMetrics(
                rate_s_per_day=None,
                amplitude_deg=None,
                beat_error_ms=None,
                detected_bph=None,
                is_auto_bph=(self._manual_bph is None),
                lift_angle_deg=self._lift_angle_deg,
                latest_phase_residual_ms=0.0,
                is_even_beat=True,
                latest_beat_timestamp_sec=t_curr,
            )

        nominal_period_sec = 3600.0 / active_bph

        if not self._tracked_beats:
            beat_k = 0
            self._phase_reference_sec = t_curr
            self._phase_reference_k = 0
            self._tracked_beats.append((beat_k, t_curr))
        else:
            last_k, last_t = self._tracked_beats[-1]
            dt = t_curr - last_t
            step_k = int(round(dt / nominal_period_sec))

            if step_k < 1 or step_k > 10:
                return self._fallback_metrics(active_bph, t_curr)

            expected_dt = step_k * nominal_period_sec
            if abs(dt - expected_dt) > (0.12 * nominal_period_sec):
                return self._fallback_metrics(active_bph, t_curr)

            beat_k = last_k + step_k
            self._tracked_beats.append((beat_k, t_curr))

        phase_residual_ms = self._compute_phase_residual_ms(
            beat_k, t_curr, nominal_period_sec
        )
        measured_period = self._compute_measured_period()
        rate_s_d = self._compute_rate_seconds_per_day(nominal_period_sec, measured_period)
        beat_error_ms = self._compute_beat_error_ms(measured_period or nominal_period_sec)
        amplitude_deg = self._compute_amplitude_degrees(nominal_period_sec)

        metrics = TimegrapherMetrics(
            rate_s_per_day=rate_s_d,
            amplitude_deg=amplitude_deg,
            beat_error_ms=beat_error_ms,
            detected_bph=active_bph,
            is_auto_bph=(self._manual_bph is None),
            lift_angle_deg=self._lift_angle_deg,
            latest_phase_residual_ms=phase_residual_ms,
            is_even_beat=(beat_k % 2 == 0),
            latest_beat_timestamp_sec=t_curr,
        )
        self._last_valid_metrics = metrics
        return metrics

    def _fallback_metrics(
        self, active_bph: int, t_curr: float
    ) -> TimegrapherMetrics:
        if self._last_valid_metrics is not None:
            return self._last_valid_metrics
        return TimegrapherMetrics(
            rate_s_per_day=None,
            amplitude_deg=None,
            beat_error_ms=None,
            detected_bph=active_bph,
            is_auto_bph=(self._manual_bph is None),
            lift_angle_deg=self._lift_angle_deg,
            latest_phase_residual_ms=0.0,
            is_even_beat=True,
            latest_beat_timestamp_sec=t_curr,
        )

    def _resolve_active_bph(self) -> Optional[int]:
        if self._manual_bph is not None:
            return self._manual_bph

        if self._detected_bph is not None:
            return self._detected_bph

        if len(self._inter_beat_intervals) < self._config.bph_detection_min_beats:
            return None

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

        if (
            best_bph is not None
            and smallest_rel_error <= self._config.bph_lock_tolerance_ratio
        ):
            self._detected_bph = best_bph

        return self._detected_bph

    def _compute_phase_residual_ms(
        self, beat_k: int, current_timestamp_sec: float, nominal_period_sec: float
    ) -> float:
        if self._phase_reference_sec is None:
            self._phase_reference_sec = current_timestamp_sec
            self._phase_reference_k = beat_k
            return 0.0

        elapsed = current_timestamp_sec - self._phase_reference_sec
        expected_elapsed = (beat_k - self._phase_reference_k) * nominal_period_sec
        return float((elapsed - expected_elapsed) * 1000.0)

    def _compute_measured_period(self) -> Optional[float]:
        """Computes the true average beat period by averaging robust OLS slopes for even and odd beats."""
        if len(self._tracked_beats) < 10:
            return None

        even_pts = [(k, t) for k, t in self._tracked_beats if k % 2 == 0]
        odd_pts = [(k, t) for k, t in self._tracked_beats if k % 2 == 1]

        slope_even = self._robust_ols_slope(even_pts)
        slope_odd = self._robust_ols_slope(odd_pts)

        if slope_even is not None and slope_odd is not None:
            return 0.5 * (slope_even + slope_odd)
        if slope_even is not None:
            return slope_even
        return slope_odd

    def _compute_rate_seconds_per_day(
        self, nominal_period_sec: float, measured_period: Optional[float]
    ) -> Optional[float]:
        if measured_period is None or measured_period <= 0.0:
            return None

        rate = self._config.seconds_per_day * (
            (nominal_period_sec - measured_period) / measured_period
        )
        return float(np.clip(rate, -999.0, 999.0))

    @staticmethod
    def _robust_ols_slope(points: list[Tuple[int, float]]) -> Optional[float]:
        """Two-pass MAD-trimmed Ordinary Least Squares slope (dt / dk)."""
        if len(points) < 4:
            return None

        ks = np.asarray([p[0] for p in points], dtype=np.float64)
        ts = np.asarray([p[1] for p in points], dtype=np.float64)

        k_mean = float(np.mean(ks))
        t_mean = float(np.mean(ts))
        denom = float(np.sum((ks - k_mean) ** 2))
        if denom <= 0.0:
            return None
        slope_1 = float(np.sum((ks - k_mean) * (ts - t_mean)) / denom)
        intercept_1 = t_mean - slope_1 * k_mean

        residuals = ts - (slope_1 * ks + intercept_1)
        med_res = float(np.median(residuals))
        mad = float(np.median(np.abs(residuals - med_res))) * 1.4826
        threshold = max(2.5 * mad, 0.00015)

        inlier_mask = np.abs(residuals - med_res) <= threshold
        if int(np.sum(inlier_mask)) < 4:
            return slope_1

        ks_clean = ks[inlier_mask]
        ts_clean = ts[inlier_mask]
        k_mean_2 = float(np.mean(ks_clean))
        t_mean_2 = float(np.mean(ts_clean))
        denom_2 = float(np.sum((ks_clean - k_mean_2) ** 2))
        if denom_2 <= 0.0:
            return slope_1

        return float(np.sum((ks_clean - k_mean_2) * (ts_clean - t_mean_2)) / denom_2)

    def _compute_beat_error_ms(self, period_sec: float) -> Optional[float]:
        """Calculates Beat Error (ms) as the detrended median phase separation between even and odd beats."""
        even_phases = [t - k * period_sec for k, t in self._tracked_beats if k % 2 == 0]
        odd_phases = [t - k * period_sec for k, t in self._tracked_beats if k % 2 == 1]

        if len(even_phases) < 4 or len(odd_phases) < 4:
            return None

        beat_error_ms = (
            abs(float(np.median(odd_phases)) - float(np.median(even_phases))) * 1000.0
        )
        return float(np.clip(beat_error_ms, 0.0, 9.9))

    def _compute_amplitude_degrees(self, nominal_period_sec: float) -> Optional[float]:
        """Calculates balance wheel amplitude in degrees using the trigonometric lift equation."""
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