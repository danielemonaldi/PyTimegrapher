"""Abstract protocols defining boundaries between Audio, DSP, Core, and UI layers."""

from typing import Callable, Optional, Protocol
import numpy as np
import numpy.typing as npt
from core.models import AudioChunk, EscapementBeatEvent, TimegrapherMetrics


class IAudioStreamer(Protocol):
    """Contract for real-time audio acquisition services."""

    def start(self) -> None:
        ...

    def stop(self) -> None:
        ...

    def subscribe(self, callback: Callable[[AudioChunk], None]) -> None:
        ...


class ISignalFilter(Protocol):
    """Contract for stateful acoustic filtering and envelope extraction."""

    def process(
        self, samples: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        ...

    def reset(self) -> None:
        ...


class IBeatDetector(Protocol):
    """Contract for 3-impulse escapement beat detection."""

    def process_chunk(self, chunk: AudioChunk) -> list[EscapementBeatEvent]:
        ...

    def reset(self) -> None:
        ...


class IHorologyEngine(Protocol):
    """Contract for horological metric computation and BPH detection."""

    def register_beat(self, event: EscapementBeatEvent) -> TimegrapherMetrics:
        ...

    def set_bph_override(self, bph: Optional[int]) -> None:
        ...

    def set_lift_angle(self, lift_angle_deg: float) -> None:
        ...

    def reset(self) -> None:
        ...