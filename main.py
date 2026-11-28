"""Application entry point wiring Audio, DSP, Horology Core, and PyTimegrapher UI via Dependency Injection."""

import sys
import threading
from PyQt5 import QtWidgets

from audio.streamer import SoundDeviceAudioStreamer
from config import AudioConfig, DSPConfig, HorologyConfig, UIConfig
from core.horology import HorologyEngine
from core.models import AudioChunk
from dsp.detector import EscapementBeatDetector
from dsp.filters import AcousticBandpassFilter
from ui.window import TelemetryBridge, TimegrapherMainWindow


class TimegrapherCoordinator:
    """Mediates between the real-time audio worker thread, DSP pipeline, and Qt UI."""

    def __init__(
        self,
        detector: EscapementBeatDetector,
        engine: HorologyEngine,
        bridge: TelemetryBridge,
    ) -> None:
        self._detector = detector
        self._engine = engine
        self._bridge = bridge
        self._lock = threading.Lock()
        self._epoch: int = 0

    def on_audio_chunk(self, chunk: AudioChunk) -> None:
        with self._lock:
            current_epoch = self._epoch
            beat_events = self._detector.process_chunk(chunk)
            for event in beat_events:
                metrics = self._engine.register_beat(event)
                self._bridge.beat_detected.emit(event, metrics, current_epoch)

    def request_reset(self) -> int:
        """Thread-safe reset of DSP and Horology states. Returns the new epoch ID."""
        with self._lock:
            self._epoch += 1
            self._detector.reset()
            self._engine.reset()
            return self._epoch


def main() -> int:
    """Instantiates configurations, injects dependencies, and starts the PyTimegrapher application."""
    app = QtWidgets.QApplication(sys.argv)

    audio_cfg = AudioConfig()
    dsp_cfg = DSPConfig()
    horology_cfg = HorologyConfig()
    ui_cfg = UIConfig()

    signal_filter = AcousticBandpassFilter(audio_cfg=audio_cfg, dsp_cfg=dsp_cfg)
    beat_detector = EscapementBeatDetector(
        audio_cfg=audio_cfg,
        dsp_cfg=dsp_cfg,
        signal_filter=signal_filter,
    )
    horology_engine = HorologyEngine(config=horology_cfg)
    telemetry_bridge = TelemetryBridge()

    coordinator = TimegrapherCoordinator(
        detector=beat_detector,
        engine=horology_engine,
        bridge=telemetry_bridge,
    )

    audio_streamer = SoundDeviceAudioStreamer(config=audio_cfg)
    audio_streamer.subscribe(coordinator.on_audio_chunk)

    def handle_toggle_running(should_run: bool) -> bool:
        """Starts or stops the 96 kHz audio streamer safely."""
        if should_run:
            try:
                audio_streamer.start()
                return True
            except Exception as exc:
                QtWidgets.QMessageBox.critical(
                    window,
                    "Audio Hardware Error",
                    f"Failed to start 96 kHz microphone stream:\n{exc}\n\n"
                    "Verify that your audio interface supports 96,000 Hz input.",
                )
                return False
        else:
            audio_streamer.stop()
            return False

    window = TimegrapherMainWindow(
        ui_cfg=ui_cfg,
        horology_cfg=horology_cfg,
        horology_engine=horology_engine,
        telemetry_bridge=telemetry_bridge,
        on_reset=coordinator.request_reset,
        on_toggle_running=handle_toggle_running,
    )
    window.set_running_state(False)
    window.show()

    exit_code = app.exec_()
    audio_streamer.stop()
    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())