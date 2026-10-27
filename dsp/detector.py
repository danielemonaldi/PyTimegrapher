"""Real-time 3-impulse escapement detector (Unlock, Impulse, Drop)."""

from typing import Optional
import numpy as np
import numpy.typing as npt
from scipy import signal

from config import AudioConfig, DSPConfig
from core.interfaces import IBeatDetector, ISignalFilter
from core.models import AudioChunk, EscapementBeatEvent


class EscapementBeatDetector(IBeatDetector):
    """Detects watch escapement beats and resolves the 3-impulse microstructure."""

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
        self._window_samples = int(
            (dsp_cfg.impulse_window_ms / 1000.0) * self._sample_rate
        )
        self._holdoff_sec = dsp_cfg.min_beat_holdoff_sec

        self._last_beat_timestamp_sec: float = -10.0
        self._beat_counter: int = 0
        self._noise_floor_mad: float = 1e-4

        self._residual_envelope: npt.NDArray[np.float32] = np.empty(0, dtype=np.float32)
        self._residual_start_sec: float = 0.0

    def reset(self) -> None:
        self._filter.reset()
        self._last_beat_timestamp_sec = -10.0
        self._beat_counter = 0
        self._noise_floor_mad = 1e-4
        self._residual_envelope = np.empty(0, dtype=np.float32)

    def process_chunk(self, chunk: AudioChunk) -> list[EscapementBeatEvent]:
        _, current_env = self._filter.process(chunk.samples)

        if self._residual_envelope.size > 0:
            env = np.concatenate((self._residual_envelope, current_env))
            base_time_sec = self._residual_start_sec
        else:
            env = current_env
            base_time_sec = chunk.start_timestamp_sec

        median_val = float(np.median(env))
        mad = float(np.median(np.abs(env - median_val))) * 1.4826
        self._noise_floor_mad = 0.92 * self._noise_floor_mad + 0.08 * max(mad, 1e-6)

        dynamic_threshold = median_val + (
            self._dsp_cfg.threshold_sigma_multiplier * self._noise_floor_mad
        )

        tail_samples = 2 * self._window_samples
        searchable_limit = max(0, env.size - tail_samples)

        events: list[EscapementBeatEvent] = []
        idx = 0

        while idx < searchable_limit:
            if env[idx] > dynamic_threshold:
                candidate_time_sec = base_time_sec + (idx / self._sample_rate)

                if (candidate_time_sec - self._last_beat_timestamp_sec) >= self._holdoff_sec:
                    event = self._analyze_impulse_window(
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

    def _analyze_impulse_window(
        self,
        env: npt.NDArray[np.float32],
        trigger_idx: int,
        base_time_sec: float,
        noise_floor: float,
    ) -> Optional[EscapementBeatEvent]:
        start_idx = max(0, trigger_idx - int(0.0005 * self._sample_rate))
        end_idx = min(env.size, trigger_idx + self._window_samples)
        snippet = env[start_idx:end_idx]

        if snippet.size < 32:
            return None

        min_peak_dist = max(1, int(0.00035 * self._sample_rate))
        prominence = max(noise_floor * 1.8, float(np.max(snippet)) * 0.12)

        peaks, _ = signal.find_peaks(
            snippet,
            distance=min_peak_dist,
            prominence=prominence,
        )

        if peaks.size == 0:
            return None

        t1_local_idx = int(peaks[0])
        t1_sec = base_time_sec + ((start_idx + t1_local_idx) / self._sample_rate)

        t2_sec: Optional[float] = None
        t3_sec: Optional[float] = None
        lift_time_sec: Optional[float] = None

        if peaks.size >= 3:
            t2_local_idx = int(peaks[1])
            remaining_peaks = peaks[2:]
            best_drop_idx = int(
                remaining_peaks[np.argmax(snippet[remaining_peaks])]
            )
            t2_sec = base_time_sec + ((start_idx + t2_local_idx) / self._sample_rate)
            t3_sec = base_time_sec + ((start_idx + best_drop_idx) / self._sample_rate)
        elif peaks.size == 2:
            t3_local_idx = int(peaks[1])
            t3_sec = base_time_sec + ((start_idx + t3_local_idx) / self._sample_rate)

        if t3_sec is not None:
            candidate_lift_ms = (t3_sec - t1_sec) * 1000.0
            if (
                self._dsp_cfg.min_lift_time_ms
                <= candidate_lift_ms
                <= self._dsp_cfg.max_lift_time_ms
            ):
                lift_time_sec = t3_sec - t1_sec

        peak_amp = float(np.max(snippet))
        snr_db = float(20.0 * np.log10(max(peak_amp, 1e-9) / max(noise_floor, 1e-9)))

        self._beat_counter += 1
        return EscapementBeatEvent(
            beat_index=self._beat_counter,
            unlock_timestamp_sec=t1_sec,
            impulse_timestamp_sec=t2_sec,
            drop_timestamp_sec=t3_sec,
            lift_time_sec=lift_time_sec,
            peak_snr_db=snr_db,
            waveform_snippet=snippet.copy(),
        )