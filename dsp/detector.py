"""Real-time escapement detector using FFT cross-correlation and frozen coherent stacking."""

from typing import Optional
import numpy as np
import numpy.typing as npt
from scipy import signal

from config import AudioConfig, DSPConfig
from core.interfaces import IBeatDetector, ISignalFilter
from core.models import AudioChunk, EscapementBeatEvent


class EscapementBeatDetector(IBeatDetector):
    """Detects watch escapement beats with sub-sample cross-correlation and drift-free template stacking."""

    _TEMPLATE_FREEZE_BEATS: int = 32
    _MIN_NCC_SCORE: float = 0.50

    def __init__(
        self,
        audio_cfg: AudioConfig,
        dsp_cfg: DSPConfig,
        signal_filter: ISignalFilter,
    ) -> None:
        self._audio_cfg = audio_cfg
        self._dsp_cfg = dsp_cfg
        self._filter = signal_filter

        self._sample_rate = audio_cfg.sample_rate
        self._pre_samples = int((dsp_cfg.pre_trigger_ms / 1000.0) * self._sample_rate)
        self._post_samples = int(
            (dsp_cfg.impulse_window_ms / 1000.0) * self._sample_rate
        )
        self._window_samples = self._pre_samples + self._post_samples
        self._max_lag_samples = int(
            (dsp_cfg.max_correlation_lag_ms / 1000.0) * self._sample_rate
        )
        self._holdoff_sec = dsp_cfg.min_beat_holdoff_sec

        self._last_beat_timestamp_sec: float = -10.0
        self._beat_counter: int = 0
        self._noise_floor_mad: float = 1e-4

        # Coherently stacked beat envelope template (frozen after _TEMPLATE_FREEZE_BEATS to prevent drift)
        self._template_env: Optional[npt.NDArray[np.float32]] = None
        self._stacked_beats_count: int = 0

        # Carry-over buffer to handle beats straddling audio block boundaries
        self._residual_envelope: npt.NDArray[np.float32] = np.empty(0, dtype=np.float32)
        self._residual_start_sec: float = 0.0

    def reset(self) -> None:
        """Resets detector state, stacked template, and carry-over buffers."""
        self._filter.reset()
        self._last_beat_timestamp_sec = -10.0
        self._beat_counter = 0
        self._noise_floor_mad = 1e-4
        self._template_env = None
        self._stacked_beats_count = 0
        self._residual_envelope = np.empty(0, dtype=np.float32)

    def process_chunk(self, chunk: AudioChunk) -> list[EscapementBeatEvent]:
        """Processes an incoming audio chunk and extracts sub-sample aligned beat events."""
        _, current_env = self._filter.process(chunk.samples)

        if self._residual_envelope.size > 0:
            env = np.concatenate((self._residual_envelope, current_env))
            base_time_sec = self._residual_start_sec
        else:
            env = current_env
            base_time_sec = chunk.start_timestamp_sec

        # Robust background noise estimation via Median Absolute Deviation (MAD)
        median_val = float(np.median(env))
        mad = float(np.median(np.abs(env - median_val))) * 1.4826
        self._noise_floor_mad = 0.92 * self._noise_floor_mad + 0.08 * max(mad, 1e-6)

        dynamic_threshold = median_val + (
            self._dsp_cfg.threshold_sigma_multiplier * self._noise_floor_mad
        )

        tail_samples = self._window_samples + self._max_lag_samples
        searchable_limit = max(0, env.size - tail_samples)

        events: list[EscapementBeatEvent] = []
        idx = self._pre_samples

        while idx < searchable_limit:
            if env[idx] > dynamic_threshold:
                candidate_time_sec = base_time_sec + (idx / self._sample_rate)

                if (
                    candidate_time_sec - self._last_beat_timestamp_sec
                ) >= self._holdoff_sec:
                    event = self._process_triggered_beat(
                        env=env,
                        trigger_idx=idx,
                        base_time_sec=base_time_sec,
                        noise_floor=self._noise_floor_mad,
                    )
                    if event is not None:
                        events.append(event)
                        self._last_beat_timestamp_sec = event.unlock_timestamp_sec
                        idx += int(self._holdoff_sec * self._sample_rate * 0.85)
                        continue
            idx += 1

        if env.size > tail_samples:
            self._residual_envelope = env[-tail_samples:].copy()
            self._residual_start_sec = base_time_sec + (
                (env.size - tail_samples) / self._sample_rate
            )
        else:
            self._residual_envelope = env.copy()
            self._residual_start_sec = base_time_sec

        return events

    def _process_triggered_beat(
        self,
        env: npt.NDArray[np.float32],
        trigger_idx: int,
        base_time_sec: float,
        noise_floor: float,
    ) -> Optional[EscapementBeatEvent]:
        """Aligns a triggered beat via normalized FFT cross-correlation."""
        start_idx = trigger_idx - self._pre_samples
        end_idx = start_idx + self._window_samples

        if start_idx < 0 or end_idx > env.size:
            return None

        raw_snippet = env[start_idx:end_idx]
        peak_amp = float(np.max(raw_snippet))
        if peak_amp <= 1e-9:
            return None

        norm_snippet = (raw_snippet / peak_amp).astype(np.float32)

        # 1. Sub-sample alignment against the template
        fractional_lag_samples = 0.0
        if self._template_env is None:
            self._template_env = norm_snippet.copy()
            self._stacked_beats_count = 1
        else:
            fractional_lag_samples, ncc_score = self._estimate_subsample_lag(
                snippet=norm_snippet,
                template=self._template_env,
            )

            # Reject spurious non-watch noise spikes once template is established
            if self._stacked_beats_count >= 5 and ncc_score < self._MIN_NCC_SCORE:
                return None

            # Update template only during initial warm-up, then freeze to eliminate rate drift
            if self._stacked_beats_count < self._TEMPLATE_FREEZE_BEATS:
                aligned_snippet = self._shift_array_zero_padded(
                    norm_snippet, -int(round(fractional_lag_samples))
                )
                alpha = self._dsp_cfg.template_ema_alpha
                self._template_env = (
                    (1.0 - alpha) * self._template_env + alpha * aligned_snippet
                ).astype(np.float32)
                max_tpl = float(np.max(self._template_env))
                if max_tpl > 1e-9:
                    self._template_env /= max_tpl
                self._stacked_beats_count += 1

        # Exact sub-sample timestamp of the beat
        aligned_timestamp_sec = base_time_sec + (
            (trigger_idx + fractional_lag_samples) / float(self._sample_rate)
        )

        # 2. Extract Unlock (t1), Impulse (t2), and Drop (t3) from the stacked template
        t2_sec: Optional[float] = None
        t3_sec: Optional[float] = None
        lift_time_sec: Optional[float] = None

        if (
            self._template_env is not None
            and self._stacked_beats_count >= self._dsp_cfg.min_stack_beats_for_amplitude
        ):
            t1_offset, t2_offset, t3_offset = self._resolve_stacked_impulses(
                self._template_env
            )
            if t1_offset is not None and t3_offset is not None:
                lift_time_sec = t3_offset - t1_offset
                t3_sec = aligned_timestamp_sec + lift_time_sec
                if t2_offset is not None:
                    t2_sec = aligned_timestamp_sec + (t2_offset - t1_offset)

        snr_db = float(20.0 * np.log10(max(peak_amp, 1e-9) / max(noise_floor, 1e-9)))
        self._beat_counter += 1

        display_waveform = (
            self._template_env.copy() if self._template_env is not None else norm_snippet
        )

        return EscapementBeatEvent(
            beat_index=self._beat_counter,
            unlock_timestamp_sec=aligned_timestamp_sec,
            impulse_timestamp_sec=t2_sec,
            drop_timestamp_sec=t3_sec,
            lift_time_sec=lift_time_sec,
            peak_snr_db=snr_db,
            waveform_snippet=display_waveform,
        )

    def _estimate_subsample_lag(
        self,
        snippet: npt.NDArray[np.float32],
        template: npt.NDArray[np.float32],
    ) -> tuple[float, float]:
        """Computes sub-sample lag and normalized correlation score via FFT."""
        corr = signal.correlate(snippet, template, mode="full", method="fft")
        center_idx = snippet.size - 1

        low_bound = max(1, center_idx - self._max_lag_samples)
        high_bound = min(corr.size - 2, center_idx + self._max_lag_samples)

        search_region = corr[low_bound : high_bound + 1]
        if search_region.size == 0:
            return 0.0, 0.0

        peak_idx = low_bound + int(np.argmax(search_region))
        peak_val = float(corr[peak_idx])

        norm_denom = float(np.linalg.norm(snippet) * np.linalg.norm(template))
        ncc_score = peak_val / norm_denom if norm_denom > 1e-12 else 0.0

        # 3-point parabolic interpolation for sub-sample precision
        y_prev = float(corr[peak_idx - 1])
        y_curr = peak_val
        y_next = float(corr[peak_idx + 1])
        denom = y_prev - 2.0 * y_curr + y_next

        delta = 0.0
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (y_prev - y_next) / denom, -0.5, 0.5))

        return float((peak_idx - center_idx) + delta), float(ncc_score)

    @staticmethod
    def _shift_array_zero_padded(
        arr: npt.NDArray[np.float32], shift: int
    ) -> npt.NDArray[np.float32]:
        """Shifts a 1D array by an integer offset with zero padding."""
        if shift == 0:
            return arr
        result = np.zeros_like(arr)
        if shift > 0:
            if shift < arr.size:
                result[shift:] = arr[:-shift]
        else:
            abs_shift = -shift
            if abs_shift < arr.size:
                result[:-abs_shift] = arr[abs_shift:]
        return result

    def _resolve_stacked_impulses(
        self, stacked_env: npt.NDArray[np.float32]
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """Isolates Unlock (t1), Impulse (t2), and Drop (t3) offsets from the stacked envelope."""
        min_peak_dist = max(1, int(0.0005 * self._sample_rate))
        peaks, _ = signal.find_peaks(
            stacked_env,
            distance=min_peak_dist,
            height=0.12,
            prominence=0.08,
        )

        if peaks.size < 2:
            return None, None, None

        t1_idx = int(peaks[0])
        t1_sec = t1_idx / float(self._sample_rate)

        min_lift_sec = self._dsp_cfg.min_lift_time_ms / 1000.0
        max_lift_sec = self._dsp_cfg.max_lift_time_ms / 1000.0

        valid_drop_candidates = [
            int(p)
            for p in peaks[1:]
            if min_lift_sec <= ((int(p) - t1_idx) / float(self._sample_rate)) <= max_lift_sec
        ]

        if not valid_drop_candidates:
            return t1_sec, None, None

        t3_idx = valid_drop_candidates[-1]
        t3_sec = t3_idx / float(self._sample_rate)

        t2_sec: Optional[float] = None
        if len(valid_drop_candidates) >= 2:
            t2_idx = valid_drop_candidates[0]
            t2_sec = t2_idx / float(self._sample_rate)

        return t1_sec, t2_sec, t3_sec