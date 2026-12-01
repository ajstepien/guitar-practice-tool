"""Qt audio-device glue for mixer.live.StemMixerEngine -- the only place that
actually touches QAudioSink/QIODevice. Keeping this separate from the engine
means the mixing math itself (mixer/live.py) stays plain numpy and unit-
testable with no audio hardware or QApplication involved.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QIODevice
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink

from mixer.live import StemMixerEngine

# ~100ms of pre-mixed audio buffered ahead inside QAudioSink -- small enough
# that a mute toggle (which takes effect in render_frames, not retroactively
# in whatever's already buffered) is barely perceptible, large enough to
# avoid underrun glitches on a slow render callback.
BUFFER_MS = 100


class _EngineIODevice(QIODevice):
    """Pulls PCM bytes from a StemMixerEngine whenever QAudioSink wants more.
    PySide6's QAudioSink drives this via the Qt event loop on the same
    (GUI) thread the engine itself is mutated from, so no locking is needed.
    """

    def __init__(self, engine: StemMixerEngine, parent=None):
        super().__init__(parent)
        self._engine = engine

    def readData(self, maxlen: int) -> bytes:
        bytes_per_frame = 4 * self._engine.channels  # float32
        frames = maxlen // bytes_per_frame
        if frames <= 0:
            return b""
        return self._engine.render_frames(frames).tobytes()

    def writeData(self, _data) -> int:
        return -1  # read-only stream

    def isSequential(self) -> bool:
        return True

    def bytesAvailable(self) -> int:
        return 1 << 30  # effectively unbounded streaming source


class LiveStemMixer:
    """Owns the QAudioSink and the StemMixerEngine it's playing out loud.
    `load()` is cheap to call repeatedly (every rebuild) as long as the
    samplerate/channel count don't change -- it just swaps the engine's
    in-memory arrays, the sink itself keeps running.
    """

    def __init__(self):
        self.engine = StemMixerEngine()
        self._device = _EngineIODevice(self.engine)
        self._device.open(QIODevice.OpenModeFlag.ReadOnly)
        self._sink: QAudioSink | None = None
        self._volume = 0.8

    def load(self, tracks: dict[str, np.ndarray], click: np.ndarray | None, samplerate: int):
        prev_sr, prev_ch = self.engine.samplerate, self.engine.channels
        was_playing = self.is_playing()
        self.engine.load(tracks, click, samplerate)
        needs_new_sink = self._sink is None or self.engine.samplerate != prev_sr or self.engine.channels != prev_ch
        if needs_new_sink:
            if self._sink is not None:
                self._sink.stop()
            fmt = QAudioFormat()
            fmt.setSampleRate(self.engine.samplerate)
            fmt.setChannelCount(self.engine.channels)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
            self._sink = QAudioSink(fmt)
            self._sink.setBufferFrameCount(int(self.engine.samplerate * BUFFER_MS / 1000.0))
            self._sink.setVolume(self._volume)
            self._sink.start(self._device)
            if not was_playing:
                self._sink.suspend()

    def play(self):
        if self._sink is not None:
            self._sink.resume()

    def pause(self):
        if self._sink is not None:
            self._sink.suspend()

    def stop(self):
        self.pause()
        self.engine.seek_frames(0)

    def is_playing(self) -> bool:
        return self._sink is not None and self._sink.state() == QAudio.State.ActiveState

    def set_muted(self, name: str, muted: bool):
        self.engine.set_muted(name, muted)

    def set_click_muted(self, muted: bool):
        self.engine.set_click_muted(muted)

    def set_volume(self, value: float):
        self._volume = value
        if self._sink is not None:
            self._sink.setVolume(value)

    def position_ms(self) -> float:
        return self.engine.position_frames() / self.engine.samplerate * 1000.0

    def duration_ms(self) -> float:
        return self.engine.duration_frames() / self.engine.samplerate * 1000.0

    def seek_ms(self, ms: float):
        self.engine.seek_frames(int(round(ms / 1000.0 * self.engine.samplerate)))

    def set_loop_bounds_ms(self, bounds: tuple[float, float] | None):
        if bounds is None:
            self.engine.set_loop_bounds_frames(None)
            return
        start_ms, end_ms = bounds
        sr = self.engine.samplerate
        self.engine.set_loop_bounds_frames((int(round(start_ms / 1000.0 * sr)), int(round(end_ms / 1000.0 * sr))))

    def shutdown(self):
        if self._sink is not None:
            self._sink.stop()
