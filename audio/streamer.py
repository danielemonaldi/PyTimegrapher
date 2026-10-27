"""Dedicated real-time microphone streamer using sounddevice and worker threads."""

import queue
import threading
from typing import Callable, Optional
import numpy as np
import sounddevice as sd

from config import AudioConfig
from core.interfaces import IAudioStreamer
from core.models import AudioChunk


class SoundDeviceAudioStreamer(IAudioStreamer):
    """Captures high-sample-rate audio in a non-blocking callback and dispatches on a worker thread."""

    def __init__(
        self, config: AudioConfig, device_index: Optional[int] = None
    ) -> None:
        self._config = config
        self._device_index = device_index
        self._subscribers: list[Callable[[AudioChunk], None]] = []
        self._audio_queue: queue.Queue[Optional[AudioChunk]] = queue.Queue(maxsize=128)
        self._stream: Optional[sd.InputStream] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._is_running = threading.Event()
        self._samples_captured: int = 0

    def subscribe(self, callback: Callable[[AudioChunk], None]) -> None:
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def start(self) -> None:
        if self._is_running.is_set():
            return

        self._samples_captured = 0
        self._is_running.set()

        self._worker_thread = threading.Thread(
            target=self._dispatch_loop,
            name="PyTimegrapherDSPWorker",
            daemon=True,
        )
        self._worker_thread.start()

        self._stream = sd.InputStream(
            samplerate=self._config.sample_rate,
            blocksize=self._config.block_size,
            device=self._device_index,
            channels=self._config.channels,
            dtype=self._config.dtype,
            latency="low",
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if not self._is_running.is_set():
            return

        self._is_running.clear()

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            pass

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: dict,
        status: sd.CallbackFlags,
    ) -> None:
        _ = time_info
        _ = status
        mono_samples = np.asarray(indata[:, 0], dtype=np.float32).copy()
        chunk_start_sec = self._samples_captured / float(self._config.sample_rate)
        self._samples_captured += frames

        chunk = AudioChunk(
            samples=mono_samples,
            sample_rate=self._config.sample_rate,
            start_timestamp_sec=chunk_start_sec,
        )

        try:
            self._audio_queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
                self._audio_queue.put_nowait(chunk)
            except queue.Empty:
                pass

    def _dispatch_loop(self) -> None:
        while self._is_running.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if chunk is None:
                break

            for subscriber in self._subscribers:
                subscriber(chunk)