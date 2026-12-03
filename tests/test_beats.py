"""Synthetic timing test: generate clicks at a known BPM, run beat detection
and count-in on them, and verify timing is within +-10ms.

Keep this test runnable on its own: `pytest tests/test_beats.py -v`
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from beats.click_track import beat_interval, build_backing_track, build_separate_tracks
from beats.detect import detect_beats, estimate_tab_offset

TOLERANCE_SEC = 0.010


def _make_click_track(path: Path, bpm: float, duration_sec: float = 20.0, sr: int = 44100) -> list[float]:
    interval = 60.0 / bpm
    n_beats = int(duration_sec / interval)
    audio = np.zeros(int(sr * duration_sec), dtype=np.float32)

    click_len = int(0.01 * sr)
    click = (
        np.sin(2 * np.pi * 1000 * np.arange(click_len) / sr) * np.linspace(1, 0, click_len)
    ).astype(np.float32)

    true_times = []
    for i in range(n_beats):
        t = i * interval
        true_times.append(t)
        start = int(t * sr)
        end = min(start + click_len, len(audio))
        audio[start:end] += click[: end - start]

    sf.write(path, audio, sr)
    return true_times


@pytest.fixture
def click_track(tmp_path):
    bpm = 120.0
    path = tmp_path / "click_120bpm.wav"
    true_times = _make_click_track(path, bpm)
    return path, bpm, true_times


def test_detect_beats_timing_accuracy(click_track):
    """Each detected beat should land within +-10ms of some true click."""
    path, true_bpm, true_times = click_track
    info = detect_beats(path)

    assert info.bpm == pytest.approx(true_bpm, abs=1.0)
    assert len(info.beat_times) > 0

    for detected_t in info.beat_times:
        nearest_err = min(abs(detected_t - t) for t in true_times)
        assert nearest_err <= TOLERANCE_SEC, (
            f"Detected beat at {detected_t:.4f}s is {nearest_err * 1000:.1f}ms from the "
            f"nearest true click (tolerance {TOLERANCE_SEC * 1000:.0f}ms)."
        )


@pytest.mark.parametrize("count_in_beats", [4, 6, 8])
def test_count_in_lands_downbeat_one_beat_later(click_track, count_in_beats):
    """The song's first downbeat must land exactly one beat after the last
    count-in click, for both the minimum and maximum allowed count-in length.
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)

    sr = 44100
    dummy_mix = np.zeros((sr * 20, 2), dtype=np.float32)

    result = build_backing_track(
        dummy_mix, sr, info, click_mode="fixed", count_in_beats=count_in_beats,
    )

    interval = beat_interval(info.bpm)
    last_count_in_click_time = (count_in_beats - 1) * interval
    expected_downbeat_time = last_count_in_click_time + interval

    assert result.downbeat_in_output == pytest.approx(expected_downbeat_time, abs=TOLERANCE_SEC), (
        f"With a {count_in_beats}-beat count-in, the downbeat landed at "
        f"{result.downbeat_in_output:.4f}s; expected ~{expected_downbeat_time:.4f}s "
        f"(one beat after the last count-in click)."
    )


def test_count_in_shorter_than_lead_in_delays_song_instead_of_overlapping(click_track):
    """When the song's own lead-in before the reference downbeat is longer
    than the configured count-in (e.g. a long intro before beat detection's
    first downbeat), the song must not start playing until the count-in's
    own clicks are finished -- it must never sound at the same time as them,
    even if that means the downbeat lands later than one beat after the
    last click (see the comment in beats/click_track.py::_compute_timing).
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100
    count_in_beats = 4
    interval = beat_interval(info.bpm)
    count_in_duration = count_in_beats * interval

    long_lead_in = count_in_duration + 1.5  # deliberately longer than the whole count-in
    mix = np.zeros((sr * 20, 2), dtype=np.float32)
    mix[0, :] = 1.0  # marks the song's own very first sample

    result = build_backing_track(
        mix, sr, info, click_mode="off", count_in_beats=count_in_beats,
        downbeat_offset_sec=long_lead_in,
    )

    assert result.downbeat_in_output == pytest.approx(count_in_duration + long_lead_in, abs=TOLERANCE_SEC), (
        "Downbeat should land after both the full count-in and the song's own lead-in, "
        "since the lead-in is longer than the count-in and can't be preserved otherwise."
    )

    # Look only near the expected marker position -- the count-in's own
    # clicks (always rendered, even with click_mode="off") also exceed this
    # amplitude earlier in the output and aren't what this assertion checks.
    window = int(TOLERANCE_SEC * result.samplerate)
    center = int(round(count_in_duration * result.samplerate))
    region = result.audio[max(0, center - window):center + window, 0]
    marker_samples = np.flatnonzero(region > 0.5)
    assert len(marker_samples) == 1, "Song's first-sample marker should survive exactly once."
    marker_time = (max(0, center - window) + marker_samples[0]) / result.samplerate
    assert marker_time == pytest.approx(count_in_duration, abs=TOLERANCE_SEC), (
        f"The song's own first sample landed at {marker_time:.4f}s, before the count-in "
        f"({count_in_duration:.4f}s) finished -- it should never start until the count-in is done."
    )


def test_start_bar_trim_still_resolves_on_count_in(click_track):
    """Phase 1e: trimming to a later bar (playback_start_sec) with
    downbeat_offset_sec=0.0 must still land the (now-trimmed) song's first
    sample exactly one beat after the last count-in click, and must preserve
    the trimmed audio itself (not just the timing).
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100
    count_in_beats = 4

    # A marker impulse at the trim point, so we can confirm the kept audio
    # (not just the timing math) lands where expected.
    trim_sec = 4.0  # e.g. "bar 3" at 120 BPM / 4-4 time (2s per bar)
    mix = np.zeros((sr * 20, 2), dtype=np.float32)
    trim_sample = int(round(trim_sec * sr))
    mix[trim_sample, :] = 1.0

    result = build_backing_track(
        mix, sr, info, click_mode="off", count_in_beats=count_in_beats,
        playback_start_sec=trim_sec, downbeat_offset_sec=0.0,
    )

    interval = beat_interval(info.bpm)
    expected_downbeat_time = count_in_beats * interval

    assert result.downbeat_in_output == pytest.approx(expected_downbeat_time, abs=TOLERANCE_SEC), (
        f"Trimmed-start downbeat landed at {result.downbeat_in_output:.4f}s; "
        f"expected ~{expected_downbeat_time:.4f}s (one beat after the last count-in click)."
    )

    # Look only near the expected downbeat -- the count-in's own clicks (always
    # rendered, even with click_mode="off") also momentarily exceed this
    # amplitude near t=0 and aren't what this assertion is checking.
    window = int(TOLERANCE_SEC * result.samplerate)
    center = int(round(expected_downbeat_time * result.samplerate))
    region = result.audio[max(0, center - window):center + window, 0]
    marker_samples = np.flatnonzero(region > 0.5)
    assert len(marker_samples) == 1, "Trimmed audio's marker impulse should survive exactly once."
    marker_time = (max(0, center - window) + marker_samples[0]) / result.samplerate
    assert marker_time == pytest.approx(expected_downbeat_time, abs=TOLERANCE_SEC), (
        f"The trimmed song's first sample (the marker) landed at {marker_time:.4f}s, "
        f"not at the downbeat resolution point {expected_downbeat_time:.4f}s."
    )


def test_separate_tracks_match_mixed_timing_and_length(click_track):
    """Phase 3: a --mode separate export must use the exact same timing as
    the equivalent --mode mixed export of the same stems, so the two modes
    never drift apart on the same song/settings. Each per-stem track and the
    click track must all come out the same length.
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100
    count_in_beats = 4

    # Kept tiny so song + click never exceeds 0 dBFS -- otherwise
    # `build_backing_track`'s peak-limiter would scale the whole mixed
    # output by a factor that `build_separate_tracks` (which limits each
    # stem independently) has no reason to reproduce, making the two
    # genuinely incomparable rather than catching a real timing bug.
    rng = np.random.default_rng(1)
    stem_a = rng.uniform(-0.01, 0.01, size=(sr * 20, 2)).astype(np.float32)
    stem_b = rng.uniform(-0.01, 0.01, size=(sr * 20, 2)).astype(np.float32)
    mixed_input = stem_a + stem_b

    mixed = build_backing_track(
        mixed_input, sr, info, click_mode="fixed", count_in_beats=count_in_beats,
    )
    separate = build_separate_tracks(
        {"a": stem_a, "b": stem_b}, sr, info, click_mode="fixed", count_in_beats=count_in_beats,
    )
    assert not mixed.clipped
    assert not separate.clipped_stems

    assert separate.downbeat_in_output == pytest.approx(mixed.downbeat_in_output, abs=1e-9)
    assert len(separate.tracks["a"]) == len(mixed.audio)
    assert len(separate.tracks["b"]) == len(mixed.audio)
    assert separate.click_track is not None
    assert len(separate.click_track) == len(mixed.audio)

    # Summing the separate stem tracks plus the click track should
    # reconstruct the mixed export exactly.
    reconstructed = separate.tracks["a"] + separate.tracks["b"] + separate.click_track
    np.testing.assert_allclose(reconstructed, mixed.audio, atol=1e-6)


def test_separate_tracks_no_click_track_when_no_clicks(click_track):
    """With click off and no count-in, there are no click events at all --
    `click_track` should come back as None rather than a silent array.
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100

    stems = {"a": np.zeros((sr * 5, 2), dtype=np.float32)}
    result = build_separate_tracks(stems, sr, info, click_mode="off", count_in_beats=0)

    assert result.click_track is None


def test_tab_click_mode_requires_tab_click_events(click_track):
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100
    dummy = np.zeros((sr * 5, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="tab_click_events"):
        build_backing_track(dummy, sr, info, click_mode="tab", count_in_beats=4)


def test_tab_click_mode_places_clicks_at_given_times(click_track):
    """'tab' mode's continuous click should land exactly at the given
    tab_click_events, shifted into the output the same way 'follow' shifts
    info.beat_times -- with the accent flag honored as given.
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100
    count_in_beats = 4
    dummy = np.zeros((sr * 20, 2), dtype=np.float32)

    # Two tab-sourced beats: one accented (downbeat), one not, at known times.
    tab_click_events = [(2.0, True), (2.5, False)]

    result = build_backing_track(
        dummy, sr, info, click_mode="tab", count_in_beats=count_in_beats,
        tab_click_events=tab_click_events,
    )

    interval = beat_interval(info.bpm)
    new_song_start = count_in_beats * interval - info.first_downbeat
    if new_song_start < 0:
        new_song_start = 0.0

    for old_t, is_accent in tab_click_events:
        expected_t = old_t + new_song_start
        window = int(TOLERANCE_SEC * result.samplerate)
        center = int(round(expected_t * result.samplerate))
        region = result.audio[max(0, center - window):center + window, 0]
        threshold = 0.5 if is_accent else 0.3
        assert np.max(np.abs(region)) > threshold, (
            f"Expected a click (accent={is_accent}) near {expected_t:.4f}s, found none."
        )


def _impulse_track(times: list[float], duration_sec: float, sr: int = 22050) -> np.ndarray:
    """A mono audio array with a short sharp click at each given time --
    stands in for a song's real transients in the offset-estimation tests
    below, where only the *timing pattern* matters, not realism.
    """
    audio = np.zeros(int(sr * duration_sec), dtype=np.float32)
    click_len = int(0.005 * sr)
    click = np.linspace(1.0, 0.0, click_len).astype(np.float32)
    for t in times:
        start = int(round(t * sr))
        end = min(start + click_len, len(audio))
        if start < len(audio):
            audio[start:end] += click[: end - start]
    return audio


# A deliberately non-isochronous (syncopated) onset pattern, standing in for
# a tab's real notated rhythm with rests -- this is what lets offset
# estimation work at all, since a steady click grid is periodic and
# therefore ambiguous (see estimate_tab_offset's docstring / PROGRESS.md).
_SYNCOPATED_PATTERN_SEC = [0.0, 0.30, 0.45, 0.90, 1.60, 1.75, 2.50, 3.35, 3.50, 4.80, 5.95, 6.10]


def test_estimate_tab_offset_recovers_known_shift():
    sr = 22050
    true_offset = 1.734  # deliberately not a round number or a pattern multiple
    song_audio = _impulse_track(
        [t + true_offset for t in _SYNCOPATED_PATTERN_SEC], duration_sec=12.0, sr=sr
    )

    offset, confidence = estimate_tab_offset(
        song_audio, sr, _SYNCOPATED_PATTERN_SEC, search_range_sec=(-2.0, 10.0),
    )

    assert offset == pytest.approx(true_offset, abs=0.03), (
        f"Estimated offset {offset:.3f}s should be close to the true shift {true_offset:.3f}s."
    )
    assert confidence > 0.3, (
        f"Confidence {confidence:.3f} should be reasonably high for a non-repeating pattern "
        f"with a single clearly-best-matching offset."
    )


def test_estimate_tab_offset_low_confidence_on_periodic_pattern():
    """A steady (isochronous) pattern is exactly the ambiguous case the
    earlier beat-grid auto-offset attempt failed on -- confidence should
    come out low here, so the UI knows to not just silently trust it.
    """
    sr = 22050
    interval = 0.5
    periodic_pattern = [i * interval for i in range(16)]
    true_offset = 1.0  # == 2 * interval -- indistinguishable from offset 0 on this grid
    song_audio = _impulse_track(
        [t + true_offset for t in periodic_pattern], duration_sec=12.0, sr=sr
    )

    _offset, confidence = estimate_tab_offset(
        song_audio, sr, periodic_pattern, search_range_sec=(-2.0, 10.0),
    )

    assert confidence < 0.3, (
        f"Confidence {confidence:.3f} should be low for a periodic pattern, where many "
        f"offsets a multiple of {interval}s apart score about the same."
    )


def test_estimate_tab_offset_requires_at_least_two_onsets():
    sr = 22050
    song_audio = _impulse_track([1.0], duration_sec=5.0, sr=sr)
    with pytest.raises(ValueError, match="at least two"):
        estimate_tab_offset(song_audio, sr, [0.5])


def test_estimate_tab_offset_refines_via_leading_silence():
    """A tab that opens with a sustained rest (here, a 2s lead-in before its
    first note) gives a much sharper alignment signal than the coarse
    whole-song correlation: the real audio has a genuine silence-to-sound
    transition exactly where the shifted first onset lands. Confirmed on a
    real full-length song (see beats/detect.py's docstring/PROGRESS.md) that
    this lands far closer to the true offset than the coarse correlation
    alone, and reports high confidence rather than the coarse method's own
    (sometimes low) score margin.
    """
    sr = 22050
    true_offset = 1.253  # deliberately not a round number
    onsets_with_lead_in = [2.0, 2.3, 2.6, 5.0, 5.3, 6.0, 6.3, 7.1]
    song_audio = _impulse_track(
        [t + true_offset for t in onsets_with_lead_in], duration_sec=12.0, sr=sr,
    )

    offset, confidence = estimate_tab_offset(
        song_audio, sr, onsets_with_lead_in, search_range_sec=(-2.0, 10.0),
    )

    assert offset == pytest.approx(true_offset, abs=0.01), (
        f"Leading-silence refinement should land within one analysis frame of the true shift, got {offset}."
    )
    assert confidence >= 0.85, f"A clean silence-to-sound transition should report high confidence, got {confidence}."


def test_estimate_tab_offset_no_refinement_without_leading_rest():
    """The tab's first note here starts right away (no rest), same as the
    syncopated-pattern test above -- nothing for the leading-silence
    refinement to anchor on, so it must be a no-op and leave the ordinary
    coarse grid-search result and its own confidence untouched.
    """
    sr = 22050
    true_offset = 1.734
    song_audio = _impulse_track(
        [t + true_offset for t in _SYNCOPATED_PATTERN_SEC], duration_sec=12.0, sr=sr,
    )

    offset, confidence = estimate_tab_offset(
        song_audio, sr, _SYNCOPATED_PATTERN_SEC, search_range_sec=(-2.0, 10.0),
    )

    assert offset == pytest.approx(true_offset, abs=0.03)
    assert confidence > 0.3


def test_tab_click_mode_count_in_uses_count_in_bpm_override(click_track):
    """When a tab's first tempo differs from the detected BPM (e.g. a slow
    intro vs. a faster verse detection locked onto), the count-in should use
    the override so it matches the song's actual starting tempo.
    """
    path, true_bpm, true_times = click_track
    info = detect_beats(path)
    sr = 44100
    count_in_beats = 4
    override_bpm = 70.0
    dummy = np.zeros((sr * 20, 2), dtype=np.float32)

    result = build_backing_track(
        dummy, sr, info, click_mode="tab", count_in_beats=count_in_beats,
        tab_click_events=[], count_in_bpm=override_bpm,
    )

    override_interval = beat_interval(override_bpm)
    expected_downbeat_time = count_in_beats * override_interval

    assert result.downbeat_in_output == pytest.approx(expected_downbeat_time, abs=TOLERANCE_SEC)
