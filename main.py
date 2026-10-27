"""Application entry point wiring Audio, DSP, Horology Core, and PyTimegrapher UI via Dependency Injection."""

import sys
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

    def on_audio_chunk(self, chunk: AudioChunk) -> None:
        beat_events = self._detector.process_chunk(chunk)
        for event in beat_events:
            metrics = self._engine.register_beat(event)
            self._bridge.beat_detected.emit(event, metrics)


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

    window = TimegrapherMainWindow(
        ui_cfg=ui_cfg,
        horology_cfg=horology_cfg,
        horology_engine=horology_engine,
        beat_detector=beat_detector,
        telemetry_bridge=telemetry_bridge,
    )
    window.show()

    try:
        audio_streamer.start()
    except Exception as exc:
        QtWidgets.QMessageBox.critical(
            window,
            "Audio Hardware Error",
            f"Failed to initialize 96 kHz microphone stream:\n{exc}\n\n"
            "Verify that your audio interface supports 96,000 Hz input.",
        )

    exit_code = app.exec_()
    audio_streamer.stop()
    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())