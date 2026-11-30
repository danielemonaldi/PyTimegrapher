"""PyQt5 + PyQtGraph visual interface for PyTimegrapher."""

from collections import deque
from pathlib import Path
from typing import Callable, Deque, Optional
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from config import HorologyConfig, UIConfig
from core.interfaces import IHorologyEngine
from core.models import EscapementBeatEvent, TimegrapherMetrics


class TelemetryBridge(QtCore.QObject):
    """Thread-safe Qt signal bridge transferring DSP worker outputs to the GUI thread."""

    beat_detected = QtCore.pyqtSignal(object, object, int)  # (event, metrics, epoch)


class TimegrapherMainWindow(QtWidgets.QMainWindow):
    """Main application window displaying metrics, tape, and controls."""

    def __init__(
        self,
        ui_cfg: UIConfig,
        horology_cfg: HorologyConfig,
        horology_engine: IHorologyEngine,
        telemetry_bridge: TelemetryBridge,
        on_reset: Callable[[], int],
        on_toggle_running: Callable[[bool], bool],
    ) -> None:
        """Initializes the PyTimegrapher UI.

        Args:
            ui_cfg: UI styling and geometry configuration.
            horology_cfg: Horological configuration constants.
            horology_engine: Injected horological business logic engine.
            telemetry_bridge: Qt signal bridge for thread-safe UI updates.
            on_reset: Thread-safe reset callback returning the new active epoch ID.
            on_toggle_running: Callback to start/stop audio capture, returning actual state.
        """
        super().__init__()
        self._ui_cfg = ui_cfg
        self._horology_cfg = horology_cfg
        self._engine = horology_engine
        self._bridge = telemetry_bridge
        self._on_reset_callback = on_reset
        self._on_toggle_running = on_toggle_running
        self._active_epoch: int = 0
        self._is_running: bool = False

        self._even_x: Deque[float] = deque(maxlen=ui_cfg.max_tape_points)
        self._even_y: Deque[float] = deque(maxlen=ui_cfg.max_tape_points)
        self._odd_x: Deque[float] = deque(maxlen=ui_cfg.max_tape_points)
        self._odd_y: Deque[float] = deque(maxlen=ui_cfg.max_tape_points)
        self._plot_x_cursor: int = 0

        self._setup_window()
        self._build_layout()
        self._connect_signals()

    def _setup_window(self) -> None:
        self.setWindowTitle(self._ui_cfg.window_title)
        self.resize(self._ui_cfg.window_width, self._ui_cfg.window_height)

        icon_file = Path(self._ui_cfg.icon_path)
        if icon_file.exists():
            self.setWindowIcon(QtGui.QIcon(str(icon_file)))

        self.setStyleSheet(
            """
            QMainWindow {
                background-color: #1E2229;
            }
            QFrame#LcdBezel {
                background-color: #0D1410;
                border: 4px solid #3A404A;
                border-radius: 8px;
            }
            QFrame#HeaderBanner, QFrame#FooterBanner {
                background-color: #132219;
                border-bottom: 1px solid #284B36;
                border-top: 1px solid #284B36;
            }
            QLabel.LcdMetric {
                color: #39FF7A;
                font-family: "Consolas", "Courier New", monospace;
                font-size: 22px;
                font-weight: bold;
            }
            QLabel.LcdFooter {
                color: #2AD866;
                font-family: "Consolas", "Courier New", monospace;
                font-size: 16px;
                font-weight: bold;
            }
            QGroupBox {
                color: #D4DAE2;
                font-family: "Segoe UI", sans-serif;
                font-weight: bold;
                border: 1px solid #3A404A;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QComboBox, QDoubleSpinBox, QPushButton {
                background-color: #2B313C;
                color: #F0F4F8;
                border: 1px solid #4F5868;
                border-radius: 4px;
                padding: 5px 10px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #3B4352;
            }
            QPushButton#ToggleRunButton[running="true"] {
                background-color: #B86B11;
                font-weight: bold;
                min-width: 90px;
            }
            QPushButton#ToggleRunButton[running="false"] {
                background-color: #1F7A3E;
                font-weight: bold;
                min-width: 90px;
            }
            QPushButton#ClearButton {
                background-color: #8B2635;
                font-weight: bold;
            }
            """
        )

    def _build_layout(self) -> None:
        central_widget = QtWidgets.QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # --- DIGITAL LCD SCREEN BEZEL ---
        lcd_bezel = QtWidgets.QFrame()
        lcd_bezel.setObjectName("LcdBezel")
        lcd_layout = QtWidgets.QVBoxLayout(lcd_bezel)
        lcd_layout.setContentsMargins(8, 8, 8, 8)
        lcd_layout.setSpacing(4)

        header_frame = QtWidgets.QFrame()
        header_frame.setObjectName("HeaderBanner")
        header_layout = QtWidgets.QHBoxLayout(header_frame)
        header_layout.setContentsMargins(14, 8, 14, 8)

        self._lbl_rate = QtWidgets.QLabel("Rate: --- s/d")
        self._lbl_rate.setProperty("class", "LcdMetric")
        self._lbl_amplitude = QtWidgets.QLabel("Amplitude: ---°")
        self._lbl_amplitude.setProperty("class", "LcdMetric")
        self._lbl_amplitude.setAlignment(QtCore.Qt.AlignCenter)
        self._lbl_beat_error = QtWidgets.QLabel("Beat Error: -.- ms")
        self._lbl_beat_error.setProperty("class", "LcdMetric")
        self._lbl_beat_error.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        header_layout.addWidget(self._lbl_rate, 1)
        header_layout.addWidget(self._lbl_amplitude, 1)
        header_layout.addWidget(self._lbl_beat_error, 1)
        lcd_layout.addWidget(header_frame)

        pg.setConfigOptions(antialias=True, background="#0D1410", foreground="#284B36")
        graphics_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        self._tape_plot = pg.PlotWidget(title="CONTINUOUS DOT-MATRIX TIMING TRACE")
        self._tape_plot.showGrid(x=True, y=True, alpha=0.35)
        self._tape_plot.setLabel("left", "Phase Offset", units="ms")
        self._tape_plot.setLabel("bottom", "Sweep Time Index (Beats)")
        half_span = self._ui_cfg.tape_span_ms / 2.0
        self._tape_plot.setYRange(-half_span, half_span, padding=0.05)

        self._even_scatter = pg.ScatterPlotItem(
            size=6, pen=pg.mkPen(None), brush=pg.mkBrush("#39FF7A"), name="Tick (Even)",
        )
        self._odd_scatter = pg.ScatterPlotItem(
            size=6, pen=pg.mkPen(None), brush=pg.mkBrush("#B8FFCE"), name="Tock (Odd)",
        )
        self._tape_plot.addItem(self._even_scatter)
        self._tape_plot.addItem(self._odd_scatter)

        self._scope_plot = pg.PlotWidget(
            title="ESCAPEMENT ACOUSTIC ENVELOPE (UNLOCK / IMPULSE / DROP)"
        )
        self._scope_plot.showGrid(x=True, y=True, alpha=0.35)
        self._scope_plot.setLabel("left", "Envelope Magnitude")
        self._scope_plot.setLabel("bottom", "Window Time", units="ms")
        self._scope_curve = self._scope_plot.plot(
            pen=pg.mkPen(color="#39FF7A", width=2)
        )

        graphics_splitter.addWidget(self._tape_plot)
        graphics_splitter.addWidget(self._scope_plot)
        graphics_splitter.setStretchFactor(0, 3)
        graphics_splitter.setStretchFactor(1, 1)
        lcd_layout.addWidget(graphics_splitter, 1)

        footer_frame = QtWidgets.QFrame()
        footer_frame.setObjectName("FooterBanner")
        footer_layout = QtWidgets.QHBoxLayout(footer_frame)
        footer_layout.setContentsMargins(14, 6, 14, 6)

        self._lbl_bph = QtWidgets.QLabel("Beat Rate: ----- (Auto)")
        self._lbl_bph.setProperty("class", "LcdFooter")
        self._lbl_snr = QtWidgets.QLabel("Acoustic SNR: --.- dB")
        self._lbl_snr.setProperty("class", "LcdFooter")
        self._lbl_snr.setAlignment(QtCore.Qt.AlignCenter)
        self._lbl_lift = QtWidgets.QLabel(
            f"Lift Angle: {self._horology_cfg.default_lift_angle_deg:.1f}°"
        )
        self._lbl_lift.setProperty("class", "LcdFooter")
        self._lbl_lift.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        footer_layout.addWidget(self._lbl_bph, 1)
        footer_layout.addWidget(self._lbl_snr, 1)
        footer_layout.addWidget(self._lbl_lift, 1)
        lcd_layout.addWidget(footer_frame)

        main_layout.addWidget(lcd_bezel, 1)

        # --- HARDWARE CONTROL PANEL ---
        controls_group = QtWidgets.QGroupBox("PYTIMEGRAPHER HARDWARE CONTROLS")
        controls_layout = QtWidgets.QHBoxLayout(controls_group)
        controls_layout.setSpacing(20)

        lbl_bph_ctrl = QtWidgets.QLabel("Beat Rate (BPH):")
        lbl_bph_ctrl.setStyleSheet("color: #F0F4F8; font-size: 14px;")
        self._combo_bph = QtWidgets.QComboBox()
        self._combo_bph.addItem("Auto-Detect", userData=None)
        for bph in self._horology_cfg.standard_bph_rates:
            self._combo_bph.addItem(f"{bph} BPH", userData=bph)

        lbl_lift_ctrl = QtWidgets.QLabel("Lift Angle (°):")
        lbl_lift_ctrl.setStyleSheet("color: #F0F4F8; font-size: 14px;")
        self._spin_lift = QtWidgets.QDoubleSpinBox()
        self._spin_lift.setRange(
            self._horology_cfg.min_lift_angle_deg,
            self._horology_cfg.max_lift_angle_deg,
        )
        self._spin_lift.setSingleStep(0.5)
        self._spin_lift.setDecimals(1)
        self._spin_lift.setValue(self._horology_cfg.default_lift_angle_deg)

        self._btn_toggle_run = QtWidgets.QPushButton("START")
        self._btn_toggle_run.setObjectName("ToggleRunButton")
        self._btn_toggle_run.setProperty("running", "false")

        self._btn_clear = QtWidgets.QPushButton("CLEAR TRACE / RESET")
        self._btn_clear.setObjectName("ClearButton")

        controls_layout.addWidget(lbl_bph_ctrl)
        controls_layout.addWidget(self._combo_bph)
        controls_layout.addWidget(lbl_lift_ctrl)
        controls_layout.addWidget(self._spin_lift)
        controls_layout.addStretch(1)
        controls_layout.addWidget(self._btn_toggle_run)
        controls_layout.addWidget(self._btn_clear)

        main_layout.addWidget(controls_group)

    def _connect_signals(self) -> None:
        self._bridge.beat_detected.connect(self._on_beat_detected)
        self._combo_bph.currentIndexChanged.connect(self._on_bph_changed)
        self._spin_lift.valueChanged.connect(self._on_lift_angle_changed)
        self._btn_toggle_run.clicked.connect(self._on_toggle_run_clicked)
        self._btn_clear.clicked.connect(self._on_clear_clicked)

    def set_running_state(self, is_running: bool) -> None:
        """Synchronizes the Start/Stop button appearance with the actual stream state."""
        self._is_running = is_running
        self._btn_toggle_run.setText("STOP" if is_running else "START")
        self._btn_toggle_run.setProperty("running", "true" if is_running else "false")
        self._btn_toggle_run.style().unpolish(self._btn_toggle_run)
        self._btn_toggle_run.style().polish(self._btn_toggle_run)

    @QtCore.pyqtSlot(object, object, int)
    def _on_beat_detected(
        self, event: EscapementBeatEvent, metrics: TimegrapherMetrics, epoch: int
    ) -> None:
        if epoch != self._active_epoch:
            return

        if metrics.rate_s_per_day is not None:
            sign = "+" if metrics.rate_s_per_day >= 0 else ""
            self._lbl_rate.setText(f"Rate: {sign}{metrics.rate_s_per_day:.0f} s/d")
        else:
            self._lbl_rate.setText("Rate: --- s/d")

        if metrics.amplitude_deg is not None:
            self._lbl_amplitude.setText(f"Amplitude: {metrics.amplitude_deg:.0f}°")
        else:
            self._lbl_amplitude.setText("Amplitude: ---°")

        if metrics.beat_error_ms is not None:
            self._lbl_beat_error.setText(f"Beat Error: {metrics.beat_error_ms:.1f} ms")
        else:
            self._lbl_beat_error.setText("Beat Error: -.- ms")

        mode_str = "Auto" if metrics.is_auto_bph else "Manual"
        bph_str = str(metrics.detected_bph) if metrics.detected_bph else "-----"
        self._lbl_bph.setText(f"Beat Rate: {bph_str} ({mode_str})")
        self._lbl_snr.setText(f"Acoustic SNR: {event.peak_snr_db:.1f} dB")
        self._lbl_lift.setText(f"Lift Angle: {metrics.lift_angle_deg:.1f}°")

        span = self._ui_cfg.tape_span_ms
        wrapped_phase_ms = ((metrics.latest_phase_residual_ms + (span / 2.0)) % span) - (
            span / 2.0
        )

        self._plot_x_cursor += 1
        if metrics.is_even_beat:
            self._even_x.append(float(self._plot_x_cursor))
            self._even_y.append(wrapped_phase_ms)
            self._even_scatter.setData(
                np.asarray(self._even_x), np.asarray(self._even_y)
            )
        else:
            self._odd_x.append(float(self._plot_x_cursor))
            self._odd_y.append(wrapped_phase_ms)
            self._odd_scatter.setData(
                np.asarray(self._odd_x), np.asarray(self._odd_y)
            )

        min_x = max(0, self._plot_x_cursor - self._ui_cfg.max_tape_points)
        self._tape_plot.setXRange(min_x, max(100, self._plot_x_cursor + 10), padding=0)

        snippet = event.waveform_snippet
        if snippet.size > 0:
            time_axis_ms = np.linspace(0.0, 20.0, snippet.size)
            self._scope_curve.setData(time_axis_ms, snippet)

    def _on_bph_changed(self, index: int) -> None:
        selected_bph: Optional[int] = self._combo_bph.itemData(index)
        self._engine.set_bph_override(selected_bph)
        self._on_clear_clicked()

    def _on_lift_angle_changed(self, value: float) -> None:
        self._engine.set_lift_angle(value)
        self._lbl_lift.setText(f"Lift Angle: {value:.1f}°")

    def _on_toggle_run_clicked(self) -> None:
        target_state = not self._is_running
        actual_state = self._on_toggle_running(target_state)
        self.set_running_state(actual_state)

    def _on_clear_clicked(self) -> None:
        self._active_epoch = self._on_reset_callback()
        self._clear_tape_buffers()
        self._lbl_rate.setText("Rate: --- s/d")
        self._lbl_amplitude.setText("Amplitude: ---°")
        self._lbl_beat_error.setText("Beat Error: -.- ms")
        mode_str = "Auto" if self._combo_bph.currentData() is None else "Manual"
        self._lbl_bph.setText(f"Beat Rate: ----- ({mode_str})")
        self._lbl_snr.setText("Acoustic SNR: --.- dB")

    def _clear_tape_buffers(self) -> None:
        self._even_x.clear()
        self._even_y.clear()
        self._odd_x.clear()
        self._odd_y.clear()
        self._plot_x_cursor = 0

        self._even_scatter.setData([], [])
        self._odd_scatter.setData([], [])
        self._scope_curve.setData([], [])
        self._tape_plot.setXRange(0, 100, padding=0)