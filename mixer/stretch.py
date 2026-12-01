"""Pitch-preserving playback-speed change for a fully-rendered backing track.

Applied as a final post-process on audio that's already been mixed and had
the click/count-in baked in (not per-stem before mixing), so every element --
song, click, count-in -- stays in relative sync without any of the timing
math elsewhere in this project needing to know about speed at all. The only
other place speed matters is the tab-sync view, which is told the current
speed separately (see MainWindow._on_speed_changed) so it can convert a real
playback position back into the tab's own (unstretched) timeline.

Uses librosa's phase-vocoder time_stretch (STFT-based) -- pure numpy/scipy,
no extra binary dependency (relevant since this project may eventually be
packaged as a standalone .exe). Quality is decent for moderate slowdowns but
a phase vocoder has known artifacts (phasiness, transient smearing) that get
more noticeable the further `speed` is from 1.0, especially below ~0.5x --
a higher-quality algorithm (e.g. Rubber Band) would need a native binary
dependency, which isn't worth the packaging cost unless this turns out
audibly unacceptable in practice.
"""

import librosa
import numpy as np


def time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Changes playback speed by `speed` (1.0 = unchanged, 0.5 = half speed,
    1.5 = 1.5x speed) while preserving pitch. Works on mono (T,) or
    multi-channel (T, C) audio.
    """
    if speed == 1.0:
        return audio
    if audio.ndim == 1:
        return librosa.effects.time_stretch(np.ascontiguousarray(audio, dtype=np.float32), rate=speed)
    stretched_channels = [
        librosa.effects.time_stretch(np.ascontiguousarray(audio[:, c], dtype=np.float32), rate=speed)
        for c in range(audio.shape[1])
    ]
    length = min(len(c) for c in stretched_channels)
    return np.stack([c[:length] for c in stretched_channels], axis=1)


def stretch_arrays_in_sync(arrays: dict[str, np.ndarray], speed: float) -> dict[str, np.ndarray]:
    """Time-stretches several same-length arrays (e.g. each separate-tracks
    stem plus the click track) that must stay sample-aligned with each
    other afterward. Stretching each independently can differ by a sample or
    two per array (phase vocoder boundary effects), so every result is
    trimmed to the shortest one -- an inaudible difference, but one that
    would otherwise let the tracks drift apart by a few ms if left alone.
    """
    if speed == 1.0:
        return arrays
    stretched = {name: time_stretch(audio, speed) for name, audio in arrays.items()}
    length = min(len(audio) for audio in stretched.values())
    return {name: audio[:length] for name, audio in stretched.items()}
