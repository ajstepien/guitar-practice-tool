import numpy as np

from mixer.stretch import stretch_arrays_in_sync, time_stretch


def _tone(duration_sec: float, sr: int = 22050, channels: int = 1) -> np.ndarray:
    t = np.arange(int(sr * duration_sec)) / sr
    mono = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    if channels == 1:
        return mono
    return np.stack([mono] * channels, axis=1)


def test_time_stretch_speed_one_is_identity():
    audio = _tone(2.0)
    assert time_stretch(audio, 1.0) is audio


def test_time_stretch_half_speed_roughly_doubles_length():
    sr = 22050
    audio = _tone(4.0, sr=sr)
    stretched = time_stretch(audio, 0.5)
    expected_len = len(audio) / 0.5
    assert stretched.ndim == 1
    assert abs(len(stretched) - expected_len) / expected_len < 0.05


def test_time_stretch_preserves_channel_count_and_alignment():
    sr = 22050
    audio = _tone(3.0, sr=sr, channels=2)
    stretched = time_stretch(audio, 1.5)
    assert stretched.ndim == 2
    assert stretched.shape[1] == 2


def test_stretch_arrays_in_sync_keeps_equal_lengths():
    sr = 22050
    arrays = {
        "a": _tone(3.0, sr=sr, channels=2),
        "b": _tone(3.0, sr=sr, channels=2) * 0.5,
        "click": _tone(3.0, sr=sr, channels=2) * 0.1,
    }
    stretched = stretch_arrays_in_sync(arrays, 0.7)
    lengths = {len(audio) for audio in stretched.values()}
    assert len(lengths) == 1, f"All stretched arrays should end up the same length, got {lengths}"


def test_stretch_arrays_in_sync_speed_one_is_identity():
    arrays = {"a": _tone(1.0)}
    assert stretch_arrays_in_sync(arrays, 1.0) is arrays
