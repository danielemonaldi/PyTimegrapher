"""Synchronous phase-locked escapement detector using FFT autocorrelation and dual-envelope stacking."""

from collections import deque
from typing import Deque, Optional
import numpy as np
import numpy.typing as npt
from scipy import signal

from config import AudioConfig, DSPConfig
from core.interfaces import IBeatDetector, ISignalFilter
from core.models import AudioChunk, EscapementBeatEvent


class EscapementBeatDetector(IBeatDetector):
    """Detects watch beats via autocorrelation BPH lock and synchronous Tick/Tock cross-correlation."""

    _STANDARD_BPH_RATES = (12000, 14400, 18000, 19800, 21600, 25200, 28800, 36000, 43200)
    _ACQUISITION_SECONDS: float = 2.5
    _SMOOTH_LPF_HZ: float = 350.0  # Smooth macro-envelope for ultra-repeatable sub-sample timing
    _SHARP_LPF_HZ: float = 1400.0  # Sharp envelope for Unlock/Impulse/Drop separation
    _MIN_NCC_SCORE: float = 0.55
    _MAX_CONSECUTIVE_MISSES: int = 24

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

        # Stateful dual envelope low-pass filters
        self._smooth_sos = signal.butter(
            2, self._SMOOTH_LPF_HZ, btype="lowpass", fs=self._sample_rate, output="sos"
        )
        self._sharp_sos = signal.butter(
            2, self._SHARP_LPF_HZ, btype="lowpass", fs=self._sample_rate, output="sos"
        )
        self._smooth_zi = np.zeros((self._smooth_sos.shape[0], 2), dtype=np.float64)
        self._sharp_zi = np.zeros((self._sharp_sos.shape[0], 2), dtype=np.float64)

        # Timing template geometry (26 ms total: 6 ms pre-onset + 20 ms post-onset)
        self._tpl_pre = int((dsp_cfg.pre_trigger_ms / 1000.0) * self._sample_rate)
        self._tpl_post = int((dsp_cfg.impulse_window_ms / 1000.0) * self._sample_rate)
        self._tpl_len = self._tpl_pre + self._tpl_post
        self._max_lag = int((dsp_cfg.max_correlation_lag_ms / 1000.0) * self._sample_rate)

        # Sharp amplitude/scope window geometry (26 ms total: 2 ms pre-onset + 24 ms post-onset)
        self._sharp_pre = int(0.002 * self._sample_rate)
        self._sharp_post = int(0.024 * self._sample_rate)
        self._sharp_len = self._sharp_pre + self._sharp_post

        self._acq_samples = int(self._ACQUISITION_SECONDS * self._sample_rate)

        # Continuous sample-accurate buffers
        self._smooth_buf: npt.NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._sharp_buf: npt.NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._buf_start_sample: int = 0

        # Synchronous lock state
        self._locked_bph: Optional[int] = None
        self._nominal_period_sec: float = 0.0
        self._nominal_period_samples: float = 0.0
        self._templates: list[Optional[npt.NDArray[np.float64]]] = [None, None]
        self._template_norms: list[float] = [1.0, 1.0]
        self._pred_onset: list[float] = [0.0, 0.0]
        self._next_k: int = 0
        self._beat_counter: int = 0
        self._consecutive_misses: int = 0

        # Coherent median stacks of sharp envelopes for clean amplitude & scope display
        self._sharp_stacks: list[Deque[npt.NDArray[np.float32]]] = [
            deque(maxlen=20),
            deque(maxlen=20),
        ]

    def reset(self) -> None:
        """Resets all filter states, buffers, and synchronous BPH lock."""
        self._filter.reset()
        self._smooth_zi = np.zeros((self._smooth_sos.shape[0], 2), dtype=np.float64)
        self._sharp_zi = np.zeros((self._sharp_sos.shape[0], 2), dtype=np.float64)
        self._smooth_buf = np.empty(0, dtype=np.float64)
        self._sharp_buf = np.empty(0, dtype=np.float64)
        self._buf_start_sample = 0
        self._unlock_bph()
        self._beat_counter = 0

    def _unlock_bph(self) -> None:
        """Releases synchronous lock so the detector can re-acquire BPH cleanly."""
        self._locked_bph = None
        self._nominal_period_sec = 0.0
        self._nominal_period_samples = 0.0
        self._templates = [None, None]
        self._template_norms = [1.0, 1.0]
        self._pred_onset = [0.0, 0.0]
        self._next_k = 0
        self._consecutive_misses = 0
        self._sharp_stacks[0].clear()
        self._sharp_stacks[1].clear()

    def process_chunk(self, chunk: AudioChunk) -> list[EscapementBeatEvent]:
        """Processes an audio chunk through dual envelopes and synchronous beat extraction."""
        bp_signal, _ = self._filter.process(chunk.samples)
        rectified = np.abs(bp_signal).astype(np.float64)

        smooth_chunk, self._smooth_zi = signal.sosfilt(
            self._smooth_sos, rectified, zi=self._smooth_zi
        )
        sharp_chunk, self._sharp_zi = signal.sosfilt(
            self._sharp_sos, rectified, zi=self._sharp_zi
        )

        if self._smooth_buf.size == 0:
            self._smooth_buf = smooth_chunk
            self._sharp_buf = sharp_chunk
        else:
            self._smooth_buf = np.concatenate((self._smooth_buf, smooth_chunk))
            self._sharp_buf = np.concatenate((self._sharp_buf, sharp_chunk))

        if self._locked_bph is None:
            if self._smooth_buf.size < self._acq_samples:
                return []
            locked = self._try_lock_bph_and_templates()
            if not locked:
                # Keep the most recent 1.5s and wait for clearer watch ticks
                keep = int(1.5 * self._sample_rate)
                if self._smooth_buf.size > keep:
                    trim = self._smooth_buf.size - keep
                    self._smooth_buf = self._smooth_buf[trim:]
                    self._sharp_buf = self._sharp_buf[trim:]
                    self._buf_start_sample += trim
                return []

        return self._extract_ready_beats()

    def _try_lock_bph_and_templates(self) -> bool:
        """Locks onto the watch BPH via FFT autocorrelation comb and builds frozen median templates."""
        acq_smooth = self._smooth_buf[-self._acq_samples :]
        acq_start_sample = self._buf_start_sample + (
            self._smooth_buf.size - self._acq_samples
        )

        # Decimate to ~1,000 Hz for fast, sharp autocorrelation
        decim = max(1, int(round(self._sample_rate / 1000.0)))
        n_bins = acq_smooth.size // decim
        env_1k = acq_smooth[: n_bins * decim].reshape(n_bins, decim).mean(axis=1)
        fs_1k = self._sample_rate / float(decim)

        med = float(np.median(env_1k))
        mad = float(np.median(np.abs(env_1k - med))) * 1.4826
        if mad <= 1e-9 or float(np.max(env_1k)) < med + 4.5 * mad:
            return False

        # Threshold noise floor to zero before autocorrelation for crisp harmonic peaks
        x = np.maximum(env_1k - (med + 1.5 * mad), 0.0)
        if int(np.count_nonzero(x)) < 15:
            return False

        acf_full = signal.correlate(x, x, mode="full", method="fft")
        acf = acf_full[x.size - 1 :]
        if acf[0] <= 1e-12:
            return False
        acf = acf / acf[0]

        best_bph: Optional[int] = None
        best_score: float = -1.0

        for bph in self._STANDARD_BPH_RATES:
            t_bins = (3600.0 / bph) * fs_1k
            if int(4.15 * t_bins) >= acf.size:
                continue

            tol_odd = max(4, int(0.04 * t_bins))
            tol_even2 = max(3, int(0.015 * 2.0 * t_bins))
            tol_even4 = max(3, int(0.015 * 4.0 * t_bins))

            p1 = self._window_max(acf, int(round(t_bins)), tol_odd)
            p2 = self._window_max(acf, int(round(2.0 * t_bins)), tol_even2)
            p3 = self._window_max(acf, int(round(3.0 * t_bins)), tol_odd)
            p4 = self._window_max(acf, int(round(4.0 * t_bins)), tol_even4)

            # Anti-harmonic check at half-period prevents picking half the true BPH (e.g. 14,400 vs 28,800)
            half_lo = max(1, int(0.42 * t_bins))
            half_hi = min(acf.size, int(0.58 * t_bins) + 1)
            p_half = float(np.max(acf[half_lo:half_hi])) if half_hi > half_lo else 0.0

            if p2 < 0.20 or p1 < 0.12:
                continue

            score = 0.20 * p1 + 0.35 * p2 + 0.20 * p3 + 0.25 * p4 - 0.50 * p_half
            if score > best_score:
                best_score = score
                best_bph = bph

        if best_bph is None or best_score < 0.22:
            return False

        # Build clean median-folded 2-beat cycle to isolate Tick and Tock templates
        nominal_period_sec = 3600.0 / best_bph
        nominal_period_samples = nominal_period_sec * self._sample_rate
        two_t = int(round(2.0 * nominal_period_samples))
        num_cycles = acq_smooth.size // two_t
        if num_cycles < 3:
            return False

        cycles = acq_smooth[: num_cycles * two_t].reshape(num_cycles, two_t)
        folded = np.median(cycles, axis=0)
        base = float(np.median(folded))

        # Roll folded buffer so the strongest beat sits safely at 25% of the cycle
        peak0_raw = int(np.argmax(folded))
        shift_to_quarter = int(0.25 * two_t) - peak0_raw
        rolled = np.roll(folded, shift_to_quarter)

        idx0 = int(0.25 * two_t)
        idx1_est = idx0 + int(round(nominal_period_samples))
        search_margin = int(0.015 * self._sample_rate)
        s_lo = max(0, idx1_est - search_margin)
        s_hi = min(two_t, idx1_est + search_margin + 1)
        idx1 = s_lo + int(np.argmax(rolled[s_lo:s_hi]))

        lookback = int(0.014 * self._sample_rate)
        onset0_rolled = self._find_rising_onset(rolled, idx0, lookback, base)
        onset1_rolled = self._find_rising_onset(rolled, idx1, lookback, base)

        tpl0 = self._slice_template(rolled, onset0_rolled, base)
        tpl1 = self._slice_template(rolled, onset1_rolled, base)
        if tpl0 is None or tpl1 is None:
            return False

        norm0 = float(np.linalg.norm(tpl0))
        norm1 = float(np.linalg.norm(tpl1))
        if norm0 <= 1e-6 or norm1 <= 1e-6:
            return False

        # Map folded onset phases back to exact absolute sample positions
        phase0 = (onset0_rolled - shift_to_quarter) % two_t
        phase1 = (onset1_rolled - shift_to_quarter) % two_t
        delta_01 = (phase1 - phase0) % two_t

        min_valid_onset = acq_start_sample + self._tpl_pre + self._max_lag + self._sharp_pre
        s0 = acq_start_sample + phase0
        while s0 < min_valid_onset:
            s0 += two_t
        s1 = s0 + delta_01

        self._locked_bph = best_bph
        self._nominal_period_sec = nominal_period_sec
        self._nominal_period_samples = nominal_period_samples
        self._templates = [tpl0, tpl1]
        self._template_norms = [norm0, norm1]
        self._pred_onset = [float(s0), float(s1)]
        self._next_k = 0
        self._consecutive_misses = 0
        return True

    def _extract_ready_beats(self) -> list[EscapementBeatEvent]:
        """Extracts all synchronously framed beats currently available in the sample buffer."""
        events: list[EscapementBeatEvent] = []
        buf_end_sample = self._buf_start_sample + self._smooth_buf.size

        if self._smooth_buf.size == 0:
            return events

        med = float(np.median(self._smooth_buf))
        mad = max(
            float(np.median(np.abs(self._smooth_buf - med))) * 1.4826,
            1e-7,
        )

        while self._locked_bph is not None:
            parity = self._next_k % 2
            pred = self._pred_onset[parity]
            pred_int = int(round(pred))

            slice_start = pred_int - self._tpl_pre - self._max_lag
            slice_end = pred_int + self._tpl_post + self._max_lag
            needed_end = max(slice_end, pred_int + self._max_lag + self._sharp_post)

            if needed_end > buf_end_sample:
                break

            if slice_start < self._buf_start_sample:
                self._pred_onset[parity] += 2.0 * self._nominal_period_samples
                self._next_k += 1
                continue

            local_start = slice_start - self._buf_start_sample
            local_end = slice_end - self._buf_start_sample
            search_smooth = self._smooth_buf[local_start:local_end]
            search_clean = np.maximum(search_smooth - med, 0.0)

            template = self._templates[parity]
            assert template is not None

            corr = signal.correlate(search_clean, template, mode="valid", method="fft")
            peak_idx = int(np.argmax(corr))
            peak_corr = float(corr[peak_idx])

            matched = search_clean[peak_idx : peak_idx + self._tpl_len]
            matched_norm = float(np.linalg.norm(matched))
            denom = matched_norm * self._template_norms[parity]
            ncc = peak_corr / denom if denom > 1e-12 else 0.0
            peak_amp = float(np.max(matched))

            if ncc >= self._MIN_NCC_SCORE and peak_amp > 3.5 * mad:
                self._consecutive_misses = 0

                # 3-point parabolic interpolation for sub-sample precision
                delta = 0.0
                if 0 < peak_idx < corr.size - 1:
                    y0 = float(corr[peak_idx - 1])
                    y1 = peak_corr
                    y2 = float(corr[peak_idx + 1])
                    d = y0 - 2.0 * y1 + y2
                    if abs(d) > 1e-12:
                        delta = float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))

                exact_onset_sample = float(slice_start + peak_idx + delta + self._tpl_pre)
                exact_timestamp_sec = exact_onset_sample / float(self._sample_rate)

                # Gently track phase drift so watches running fast/slow stay centered in the search window
                phase_err = exact_onset_sample - pred
                self._pred_onset[parity] = (
                    pred + 0.30 * phase_err + 2.0 * self._nominal_period_samples
                )

                # Coherent median stacking on the sharp envelope for Amplitude & Scope
                sharp_start = int(round(exact_onset_sample)) - self._sharp_pre
                sharp_end = sharp_start + self._sharp_len
                t2_sec: Optional[float] = None
                t3_sec: Optional[float] = None
                lift_time_sec: Optional[float] = None
                display_waveform = np.zeros(self._sharp_len, dtype=np.float32)

                if sharp_start >= self._buf_start_sample and sharp_end <= buf_end_sample:
                    s_loc = sharp_start - self._buf_start_sample
                    raw_sharp = self._sharp_buf[s_loc : s_loc + self._sharp_len]
                    sharp_peak = float(np.max(raw_sharp))
                    if sharp_peak > 1e-9:
                        norm_sharp = (raw_sharp / sharp_peak).astype(np.float32)
                        self._sharp_stacks[parity].append(norm_sharp)

                        if (
                            len(self._sharp_stacks[parity])
                            >= self._dsp_cfg.min_stack_beats_for_amplitude
                        ):
                            stacked_sharp = np.median(
                                np.asarray(self._sharp_stacks[parity], dtype=np.float32),
                                axis=0,
                            )
                            max_s = float(np.max(stacked_sharp))
                            if max_s > 1e-9:
                                stacked_sharp /= max_s
                            display_waveform = stacked_sharp

                            t1_off, t2_off, t3_off = self._resolve_stacked_impulses(
                                stacked_sharp, self._nominal_period_sec
                            )
                            if t1_off is not None and t3_off is not None:
                                lift_time_sec = t3_off - t1_off
                                t3_sec = exact_timestamp_sec + lift_time_sec
                                if t2_off is not None:
                                    t2_sec = exact_timestamp_sec + (t2_off - t1_off)
                        else:
                            display_waveform = norm_sharp

                snr_db = float(20.0 * np.log10(max(peak_amp, 1e-9) / mad))
                self._beat_counter += 1

                events.append(
                    EscapementBeatEvent(
                        beat_index=self._beat_counter,
                        unlock_timestamp_sec=exact_timestamp_sec,
                        impulse_timestamp_sec=t2_sec,
                        drop_timestamp_sec=t3_sec,
                        lift_time_sec=lift_time_sec,
                        peak_snr_db=snr_db,
                        waveform_snippet=display_waveform,
                    )
                )
            else:
                self._consecutive_misses += 1
                self._pred_onset[parity] += 2.0 * self._nominal_period_samples
                if self._consecutive_misses >= self._MAX_CONSECUTIVE_MISSES:
                    self._unlock_bph()
                    break

            self._next_k += 1

        # Trim consumed samples safely while keeping margin for both Tick and Tock cursors
        if self._locked_bph is not None:
            min_needed = (
                int(min(self._pred_onset[0], self._pred_onset[1]))
                - self._tpl_pre
                - self._max_lag
                - self._sharp_pre
            )
            if min_needed > self._buf_start_sample:
                trim = min(min_needed - self._buf_start_sample, self._smooth_buf.size)
                self._smooth_buf = self._smooth_buf[trim:]
                self._sharp_buf = self._sharp_buf[trim:]
                self._buf_start_sample += trim

        return events

    def _slice_template(
        self, folded_rolled: npt.NDArray[np.float64], onset_idx: int, baseline: float
    ) -> Optional[npt.NDArray[np.float64]]:
        """Extracts a baseline-removed, normalized timing template aligned on its rising onset."""
        start = onset_idx - self._tpl_pre
        end = start + self._tpl_len
        if start < 0 or end > folded_rolled.size:
            return None
        raw = np.maximum(folded_rolled[start:end] - baseline, 0.0)
        peak = float(np.max(raw))
        if peak <= 1e-9:
            return None
        return raw / peak

    @staticmethod
    def _find_rising_onset(
        arr: npt.NDArray[np.float64], peak_idx: int, max_lookback: int, baseline: float
    ) -> int:
        """Finds the leading Unlock rising edge before the beat peak (forward scan from silence)."""
        peak_val = float(arr[peak_idx])
        threshold = baseline + 0.20 * (peak_val - baseline)
        start = max(0, peak_idx - max_lookback)
        for idx in range(start, peak_idx + 1):
            if arr[idx] >= threshold:
                return idx
        return peak_idx

    @staticmethod
    def _window_max(arr: npt.NDArray[np.float64], center: int, half_width: int) -> float:
        lo = max(1, center - half_width)
        hi = min(arr.size, center + half_width + 1)
        if hi <= lo:
            return 0.0
        return float(np.max(arr[lo:hi]))

    def _resolve_stacked_impulses(
        self, stacked_env: npt.NDArray[np.float32], nominal_period_sec: float
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """Resolves Unlock (t1), Impulse (t2), and Drop (t3) using BPH-scaled physical lift bounds."""
        min_peak_dist = max(1, int(0.0005 * self._sample_rate))

        # Unlock (t1) sits near sharp_pre (2.0 ms); search between 1.0 ms and 4.8 ms
        u_lo = int(0.0010 * self._sample_rate)
        u_hi = min(stacked_env.size, int(0.0048 * self._sample_rate))
        if u_hi <= u_lo:
            return None, None, None

        unlock_region = stacked_env[u_lo:u_hi]
        u_peaks, _ = signal.find_peaks(
            unlock_region, distance=min_peak_dist, height=0.08, prominence=0.03
        )
        if u_peaks.size > 0:
            t1_idx = u_lo + int(u_peaks[0])
        else:
            t1_idx = u_lo + int(np.argmax(unlock_region))
        t1_sec = t1_idx / float(self._sample_rate)

        # Physically valid Drop window scaled to nominal beat period (~150° to 350° across 40°-60° lift)
        drop_lo = t1_idx + int(0.038 * nominal_period_sec * self._sample_rate)
        drop_hi = min(
            stacked_env.size - 1,
            t1_idx + int(0.115 * nominal_period_sec * self._sample_rate),
        )
        if drop_hi <= drop_lo + 2:
            return t1_sec, None, None

        drop_region = stacked_env[drop_lo:drop_hi]
        d_peaks, d_props = signal.find_peaks(
            drop_region, distance=min_peak_dist, height=0.04, prominence=0.02
        )
        if d_peaks.size == 0:
            return t1_sec, None, None

        # Choose the strongest mechanical impulse in the Drop band (avoids trailing noise ripples)
        best_drop_pos = int(np.argmax(d_props["peak_heights"]))
        t3_idx = drop_lo + int(d_peaks[best_drop_pos])
        t3_sec = t3_idx / float(self._sample_rate)

        # Optional Impulse peak (t2) between Unlock and Drop
        t2_sec: Optional[float] = None
        if drop_lo > t1_idx + min_peak_dist:
            imp_region = stacked_env[t1_idx + min_peak_dist : drop_lo]
            if imp_region.size > 0:
                t2_idx = t1_idx + min_peak_dist + int(np.argmax(imp_region))
                t2_sec = t2_idx / float(self._sample_rate)

        return t1_sec, t2_sec, t3_sec