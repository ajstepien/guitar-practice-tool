"""Real-time multi-stem mixing engine (pure logic, no Qt/audio-device code --
see ui/live_mixer.py for the QAudioSink/QIODevice glue that actually plays
this out loud).

Replaces the old "rebuild a single mixed-down WAV on every edit, reload it
into QMediaPlayer" flow: every stem (plus a click track) is kept in memory,
already time-aligned by beats.click_track.build_separate_tracks, and muting/
looping/seeking become instant operations on this engine instead of a
re-render + file reload. Only a change that affects the *timeline itself*
(count-in beats, start bar, click mode, speed, split-guitar on/off) needs a
fresh build_separate_tracks() call -- see ui/app.py's debounced auto-rebuild.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# How long a mute/unmute fade takes, in seconds -- an instant 0/1 gain change
# almost always lands mid-waveform, which is audible as a sharp click/pop.
# Short enough to feel instant to the ear, long enough to mask the edge.
FADE_SEC = 0.008


@dataclass
class _TrackState:
    array: np.ndarray  # (T, C) float32
    gain: float = 1.0
    target_gain: float = 1.0


@dataclass
class StemMixerEngine:
    """Call `load()` whenever the aligned tracks change (new song, or a
    timeline-affecting setting rebuilt them); call `set_muted`/`seek_frames`/
    etc. freely in between -- those never touch `load`'s result, just how
    `render_frames` reads it.
    """

    samplerate: int = 44100
    channels: int = 2
    _tracks: dict[str, _TrackState] = field(default_factory=dict)
    _click: _TrackState | None = None
    _length: int = 0
    _position: int = 0
    _loop_bounds: tuple[int, int] | None = None

    def load(self, tracks: dict[str, np.ndarray], click: np.ndarray | None, samplerate: int):
        """Replaces the playing content in place. Existing mute states (by
        name) and current playback position are preserved where possible --
        a settings-change rebuild shouldn't un-mute anything or restart
        playback from 0.
        """
        self.samplerate = samplerate
        self.channels = next(iter(tracks.values())).shape[1] if tracks else self.channels
        old_gains = {name: (t.gain, t.target_gain) for name, t in self._tracks.items()}
        new_tracks: dict[str, _TrackState] = {}
        for name, arr in tracks.items():
            gain, target = old_gains.get(name, (1.0, 1.0))
            new_tracks[name] = _TrackState(array=arr, gain=gain, target_gain=target)
        self._tracks = new_tracks

        click_gain, click_target = (
            (self._click.gain, self._click.target_gain) if self._click is not None else (1.0, 1.0)
        )
        self._click = _TrackState(array=click, gain=click_gain, target_gain=click_target) if click is not None else None

        self._length = max((len(t.array) for t in self._tracks.values()), default=0)
        if self._click is not None:
            self._length = max(self._length, len(self._click.array))
        self._position = max(0, min(self._position, max(0, self._length - 1)))
        if self._loop_bounds is not None:
            start, end = self._loop_bounds
            self._loop_bounds = (min(start, self._length), min(end, self._length))

    # -- mute / volume ----------------------------------------------------

    def set_muted(self, name: str, muted: bool):
        track = self._tracks.get(name)
        if track is not None:
            track.target_gain = 0.0 if muted else 1.0

    def set_click_muted(self, muted: bool):
        if self._click is not None:
            self._click.target_gain = 0.0 if muted else 1.0

    # -- position / looping -------------------------------------------------

    def position_frames(self) -> int:
        return self._position

    def duration_frames(self) -> int:
        return self._length

    def seek_frames(self, frame: int):
        self._position = max(0, min(frame, max(0, self._length - 1)))

    def set_loop_bounds_frames(self, bounds: tuple[int, int] | None):
        self._loop_bounds = bounds

    # -- rendering ------------------------------------------------------

    def render_frames(self, count: int) -> np.ndarray:
        """Renders exactly `count` frames (zero-padding past the end if not
        looping), advancing the internal position and applying/continuing any
        in-flight mute fades. Returns (count, channels) float32.
        """
        out = np.zeros((count, self.channels), dtype=np.float32)
        if self._length == 0 or count <= 0:
            return out

        filled = 0
        pos = self._position
        # Bounded by count+1 iterations in the worst case (a loop range
        # shorter than one output chunk) -- always makes forward progress.
        for _ in range(count + 1):
            if filled >= count:
                break
            if self._loop_bounds is not None:
                start, end = self._loop_bounds
                if pos < start or pos >= end:
                    pos = start
                segment_end = min(end, pos + (count - filled))
            else:
                segment_end = min(self._length, pos + (count - filled))
            seg_len = segment_end - pos
            if seg_len <= 0:
                break  # reached the end with no loop configured
            self._mix_segment(out, filled, pos, seg_len)
            filled += seg_len
            pos = segment_end

        self._position = pos
        return out

    def _mix_segment(self, out: np.ndarray, out_offset: int, pos: int, seg_len: int):
        tracks = list(self._tracks.values())
        if self._click is not None:
            tracks.append(self._click)
        for track in tracks:
            arr = track.array
            avail = min(seg_len, max(0, len(arr) - pos))
            if avail <= 0:
                continue
            chunk = arr[pos:pos + avail]
            if track.gain == track.target_gain:
                if track.gain != 0.0:
                    out[out_offset:out_offset + avail] += chunk * track.gain
                continue
            step = (1.0 / self.samplerate / FADE_SEC) if FADE_SEC > 0 else 1.0
            direction = 1.0 if track.target_gain > track.gain else -1.0
            ramp = track.gain + direction * step * np.arange(1, avail + 1)
            lo, hi = (track.gain, track.target_gain) if direction > 0 else (track.target_gain, track.gain)
            ramp = np.clip(ramp, lo, hi)
            out[out_offset:out_offset + avail] += chunk * ramp[:, None]
            track.gain = float(ramp[-1])
