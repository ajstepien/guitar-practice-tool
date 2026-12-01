import numpy as np

from mixer.live import StemMixerEngine


def _ramp_track(n: int, value: float, channels: int = 1) -> np.ndarray:
    """A constant-value track (easiest to assert sums against)."""
    return np.full((n, channels), value, dtype=np.float32)


def test_render_sums_unmuted_tracks():
    engine = StemMixerEngine()
    engine.load(
        {"a": _ramp_track(100, 1.0), "b": _ramp_track(100, 2.0)},
        click=None,
        samplerate=1000,
    )
    out = engine.render_frames(10)
    assert np.allclose(out[:, 0], 3.0)
    assert engine.position_frames() == 10


def test_muted_track_fades_to_silent():
    engine = StemMixerEngine()
    engine.load({"a": _ramp_track(10000, 1.0)}, click=None, samplerate=1000)
    engine.set_muted("a", True)
    # FADE_SEC=0.008 at samplerate=1000 -> fade completes in 8 samples.
    out = engine.render_frames(50)
    assert out[0, 0] > 0.0  # still fading out at the very start
    assert np.allclose(out[20:, 0], 0.0)  # fully faded by sample 20


def test_unmuted_track_starts_silent_then_fades_in():
    engine = StemMixerEngine()
    engine.load({"a": _ramp_track(10000, 1.0)}, click=None, samplerate=1000)
    engine.set_muted("a", True)
    engine.render_frames(50)  # let it fade all the way to silent first
    engine.set_muted("a", False)
    out = engine.render_frames(50)
    assert out[0, 0] < out[4, 0] < out[9, 0]  # monotonically ramping up
    assert np.allclose(out[20:, 0], 1.0)  # fully faded in


def test_click_track_mute_independent_of_stems():
    engine = StemMixerEngine()
    engine.load(
        {"a": _ramp_track(100, 1.0)},
        click=_ramp_track(100, 5.0),
        samplerate=1000,
    )
    engine.set_click_muted(True)
    out = engine.render_frames(50)
    assert np.allclose(out[20:, 0], 1.0)  # click faded out, stem untouched


def test_seek_jumps_position_instantly():
    engine = StemMixerEngine()
    engine.load({"a": np.arange(100, dtype=np.float32).reshape(-1, 1)}, click=None, samplerate=1000)
    engine.seek_frames(50)
    out = engine.render_frames(5)
    assert out[0, 0] == 50.0
    assert engine.position_frames() == 55


def test_loop_bounds_wrap_mid_render():
    engine = StemMixerEngine()
    engine.load({"a": np.arange(100, dtype=np.float32).reshape(-1, 1)}, click=None, samplerate=1000)
    engine.seek_frames(8)
    engine.set_loop_bounds_frames((5, 10))
    out = engine.render_frames(10)
    # frames 8,9 then wrap to 5,6,7,8,9 then wrap again to 5,6,7,8
    expected = [8, 9, 5, 6, 7, 8, 9, 5, 6, 7]
    assert out[:, 0].tolist() == expected
    assert engine.position_frames() == 8


def test_render_past_end_without_loop_zero_pads():
    engine = StemMixerEngine()
    engine.load({"a": _ramp_track(5, 1.0)}, click=None, samplerate=1000)
    engine.seek_frames(2)
    out = engine.render_frames(10)
    assert np.allclose(out[:3, 0], 1.0)
    assert np.allclose(out[3:, 0], 0.0)


def test_load_preserves_mute_state_and_clamps_position():
    engine = StemMixerEngine()
    engine.load({"a": _ramp_track(100, 1.0)}, click=None, samplerate=1000)
    engine.set_muted("a", True)
    engine.seek_frames(80)
    # A rebuild (e.g. count-in beats changed) produces a shorter track --
    # position must clamp into range, and the mute must survive.
    engine.load({"a": _ramp_track(20, 1.0)}, click=None, samplerate=1000)
    assert engine.position_frames() <= 19
    out = engine.render_frames(50)
    assert np.allclose(out[20:, 0], 0.0)  # still muted after the reload
