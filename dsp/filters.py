"""Stateful Butterworth bandpass filtering and Hilbert envelope extraction."""

import numpy as np
import numpy.typing as npt
from scipy import signal

from config import AudioConfig, DSPConfig
from core.interfaces import ISignalFilter


class AcousticBandpassFilter(ISignalFilter):
    """Implements a stateful SOS bandpass filter and smoothed Hilbert envelope extractor."""

    def __init__(self, audio_cfg: AudioConfig, dsp_cfg: DSPConfig) -> None:
        self._sample_rate = audio_cfg.sample_rate
        nyquist = 0.5 * self._sample_rate

        low_norm = dsp_cfg.bandpass_low_hz / nyquist
        high_norm = dsp_cfg.bandpass_high_hz / nyquist

        self._bp_sos = signal.butter(
            dsp_cfg.filter_order,
            [low_norm, high_norm],
            btype="bandpass",
            output="sos",
        )
        self._bp_zi = signal.sosfilt_zi(self._bp_sos)

        env_norm = dsp_cfg.envelope_lowpass_hz / nyquist
        self._env_sos = signal.butter(
            2,
            env_norm,
            btype="lowpass",
            output="sos",
        )
        self._env_zi = signal.sosfilt_zi(self._env_sos)

    def process(
        self, samples: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        filtered, self._bp_zi = signal.sosfilt(self._bp_sos, samples, zi=self._bp_zi)
        filtered_f32 = np.asarray(filtered, dtype=np.float32)

        rectified = np.abs(filtered_f32)
        envelope, self._env_zi = signal.sosfilt(
            self._env_sos, rectified, zi=self._env_zi
        )
        envelope_f32 = np.asarray(envelope, dtype=np.float32)

        return filtered_f32, envelope_f32

    def reset(self) -> None:
        self._bp_zi = signal.sosfilt_zi(self._bp_sos)
        self._env_zi = signal.sosfilt_zi(self._env_sos)