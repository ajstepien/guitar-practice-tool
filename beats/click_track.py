"""Metronome click track + count-in, combined with a mixed backing track.

Terminology: "old timeline" = the mixed audio's own clock (sample 0 = the
very start of that audio). "new timeline" = the final exported file's clock,
after prepending a count-in (and optionally trimming the song to start at a
later bar -- see `playback_start_sec`, used by --start-bar in Phase 1e).
"""

from dataclasses import dataclass

import numpy as np

from beats.detect import BeatInfo

CLICK_HZ = 1000.0
ACCENT_HZ = 1800.0
CLICK_LEN_SEC = 0.03
CLICK_VOLUME = 0.5
ACCENT_VOLUME = 0.7

# "tab": continuous click driven by a loaded Guitar Pro tab's own tempo map
# (see ui/tab_view -- UI-only, not available from the CLI) -- unlike "fixed"
# (one constant BPM) or "follow" (librosa's detected beats, which can miss
# sections the audio doesn't give it much to track), this switches tempo
# exactly where the tab's notation does, e.g. a slow intro into a faster verse.
CLICK_MODES = ("off", "fixed", "follow", "tab")


def beat_interval(bpm: float) -> float:
    return 60.0 / bpm


def _mark_downbeats(beat_times: list[float], first_downbeat: float, time_signature: int) -> list[bool]:
    if not beat_times:
        return []
    anchor = int(np.argmin(np.abs(np.array(beat_times) - first_downbeat)))
    return [(i - anchor) % time_signature == 0 for i in range(len(beat_times))]


def _click_waveform(sr: int, hz: float, length_sec: float = CLICK_LEN_SEC) -> np.ndarray:
    n = int(length_sec * sr)
    t = np.arange(n) / sr
    return (np.sin(2 * np.pi * hz * t) * np.exp(-t * 40)).astype(np.float32)


def render_clicks(events: list[tuple[float, bool]], sr: int, total_samples: int) -> np.ndarray:
    """events: (time_sec, is_accent) pairs, already in the output's own timeline."""
    out = np.zeros(total_samples, dtype=np.float32)
    normal = _click_waveform(sr, CLICK_HZ) * CLICK_VOLUME
    accent = _click_waveform(sr, ACCENT_HZ) * ACCENT_VOLUME
    for t, is_accent in events:
        wave = accent if is_accent else normal
        start = int(round(t * sr))
        if start < 0 or start >= total_samples:
            continue
        end = min(start + len(wave), total_samples)
        out[start:end] += wave[: end - start]
    return out


@dataclass
class _TimingPlan:
    samplerate: int
    new_song_start: float  # sec: where the (trimmed) song's sample 0 lands in the output
    total_duration: float
    total_samples: int
    click_events: list[tuple[float, bool]]
    downbeat_in_output: float


def _compute_timing(
    song_duration: float,
    samplerate: int,
    info: BeatInfo,
    click_mode: str,
    count_in_beats: int,
    playback_start_sec: float,
    downbeat_offset_sec: float,
    tab_click_events: list[tuple[float, bool]] | None = None,
    count_in_bpm: float | None = None,
) -> _TimingPlan:
    """`tab_click_events` (old-timeline seconds, is_downbeat pairs) drives
    the continuous click when `click_mode == "tab"` -- see `CLICK_MODES`'s
    module docstring note on why this exists instead of a single BPM.
    `count_in_bpm` overrides the count-in's own tempo (defaults to
    `info.bpm`) -- used in "tab" mode so the count-in matches the song's
    *actual* starting tempo (e.g. a slow intro) rather than whatever single
    BPM beat detection settled on, which can come from a different, later
    section entirely if detection couldn't track the intro.
    """
    interval = beat_interval(count_in_bpm if count_in_bpm is not None else info.bpm)

    if count_in_beats > 0:
        count_in_duration = count_in_beats * interval
        new_song_start = count_in_duration - downbeat_offset_sec
        if new_song_start < 0:
            # The song's own lead-in before the reference downbeat is longer
            # than the count-in itself. Clamping to 0 here used to place that
            # lead-in's audio starting at the same instant as the count-in's
            # first click, so the two played on top of each other for the
            # whole count-in (confirmed: a song whose detected first downbeat
            # sits a few seconds into its intro, with a short count-in,
            # audibly played that intro right under the clicks). Starting the
            # song only once the count-in's own clicks are done keeps them
            # from ever overlapping -- at the cost of the downbeat landing
            # later than "one beat after the last click" in this one case,
            # which is unavoidable without either cutting part of the song's
            # intro or letting it play under the count-in.
            new_song_start = count_in_duration
    else:
        new_song_start = 0.0

    total_duration = new_song_start + song_duration
    total_samples = int(round(total_duration * samplerate))

    click_events: list[tuple[float, bool]] = []
    for k in range(count_in_beats):
        click_events.append((k * interval, k % info.time_signature == 0))

    if click_mode == "fixed":
        song_interval = beat_interval(info.bpm)
        k = count_in_beats
        while True:
            new_t = (k - count_in_beats) * song_interval + new_song_start + downbeat_offset_sec
            if new_t > total_duration:
                break
            click_events.append((new_t, k % info.time_signature == 0))
            k += 1
    elif click_mode == "follow":
        accents = _mark_downbeats(info.beat_times, info.first_downbeat, info.time_signature)
        for t, is_accent in zip(info.beat_times, accents):
            old_t_relative = t - playback_start_sec
            if old_t_relative < 0:
                continue
            new_t = old_t_relative + new_song_start
            if new_t > total_duration:
                break
            click_events.append((new_t, is_accent))
    elif click_mode == "tab":
        if tab_click_events is None:
            raise ValueError("click_mode='tab' requires tab_click_events (load a Guitar Pro tab first).")
        for t, is_accent in tab_click_events:
            old_t_relative = t - playback_start_sec
            if old_t_relative < 0:
                continue
            new_t = old_t_relative + new_song_start
            if new_t > total_duration:
                break
            click_events.append((new_t, is_accent))

    return _TimingPlan(
        samplerate=samplerate,
        new_song_start=new_song_start,
        total_duration=total_duration,
        total_samples=total_samples,
        click_events=click_events,
        downbeat_in_output=new_song_start + downbeat_offset_sec,
    )


def _place_song(song: np.ndarray, plan: _TimingPlan) -> np.ndarray:
    channels = song.shape[1]
    out = np.zeros((plan.total_samples, channels), dtype=np.float32)
    song_start_sample = int(round(plan.new_song_start * plan.samplerate))
    end_sample = min(song_start_sample + len(song), plan.total_samples)
    out[song_start_sample:end_sample] += song[: end_sample - song_start_sample]
    return out


def _peak_limit(out: np.ndarray) -> tuple[np.ndarray, bool]:
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    clipped = peak > 1.0
    if clipped:
        out = out / peak * 0.98
    return out, clipped


@dataclass
class BackingTrackResult:
    audio: np.ndarray  # (T, C)
    samplerate: int
    count_in_beats: int
    click_mode: str
    downbeat_in_output: float  # seconds into the output where the reference downbeat lands
    clipped: bool


def build_backing_track(
    mix_array: np.ndarray,  # (T, C): summed/muted stems, un-shifted
    samplerate: int,
    info: BeatInfo,
    click_mode: str = "fixed",
    count_in_beats: int = 4,
    playback_start_sec: float = 0.0,
    downbeat_offset_sec: float | None = None,
    tab_click_events: list[tuple[float, bool]] | None = None,
    count_in_bpm: float | None = None,
) -> BackingTrackResult:
    """Prepend a count-in (optional) to `mix_array` (optionally trimmed to
    start at `playback_start_sec`), with an optional continuous click overlay.

    `downbeat_offset_sec` is how far into the *trimmed* song the reference
    downbeat sits -- the moment the count-in's last click should resolve
    into, one beat later. Defaults to the song's own detected first downbeat,
    which is correct for a whole-song export starting at sample 0. A
    bar-start export (Phase 1e) trims so the bar's downbeat IS sample 0, and
    would pass 0.0 here instead.

    `tab_click_events`/`count_in_bpm`: see `click_mode == "tab"` in
    `_compute_timing`.
    """
    if click_mode not in CLICK_MODES:
        raise ValueError(f"Unknown click mode: {click_mode!r}. Valid: {', '.join(CLICK_MODES)}")
    if downbeat_offset_sec is None:
        downbeat_offset_sec = info.first_downbeat

    start_sample = int(round(playback_start_sec * samplerate))
    song = mix_array[start_sample:]
    song_duration = len(song) / samplerate

    plan = _compute_timing(
        song_duration, samplerate, info, click_mode, count_in_beats,
        playback_start_sec, downbeat_offset_sec,
        tab_click_events=tab_click_events, count_in_bpm=count_in_bpm,
    )

    out = _place_song(song, plan)
    if plan.click_events:
        out += render_clicks(plan.click_events, samplerate, plan.total_samples)[:, None]

    out, clipped = _peak_limit(out)

    return BackingTrackResult(
        audio=out,
        samplerate=samplerate,
        count_in_beats=count_in_beats,
        click_mode=click_mode,
        downbeat_in_output=plan.downbeat_in_output,
        clipped=clipped,
    )


@dataclass
class SeparateTracksResult:
    tracks: dict[str, np.ndarray]  # stem name -> (T, C) audio, all the same length
    click_track: np.ndarray | None  # (T, C), or None if there are no clicks at all
    samplerate: int
    downbeat_in_output: float
    clipped_stems: list[str]


def build_separate_tracks(
    stems: dict[str, np.ndarray],  # name -> (T, C), un-shifted, all sharing the same timeline
    samplerate: int,
    info: BeatInfo,
    click_mode: str = "fixed",
    count_in_beats: int = 4,
    playback_start_sec: float = 0.0,
    downbeat_offset_sec: float | None = None,
    tab_click_events: list[tuple[float, bool]] | None = None,
    count_in_bpm: float | None = None,
) -> SeparateTracksResult:
    """Like `build_backing_track`, but keeps each stem as its own time-aligned
    track (plus one click-only track) instead of summing them into one mix --
    for loading each stem onto its own channel in a multi-track player.

    Uses the exact same timing computation as `build_backing_track`, so a
    separate-tracks export and a mixed export of the same stems always agree
    on where the count-in and downbeat land.
    """
    if click_mode not in CLICK_MODES:
        raise ValueError(f"Unknown click mode: {click_mode!r}. Valid: {', '.join(CLICK_MODES)}")
    if not stems:
        raise ValueError("No stems given to build_separate_tracks.")
    if downbeat_offset_sec is None:
        downbeat_offset_sec = info.first_downbeat

    start_sample = int(round(playback_start_sec * samplerate))
    trimmed = {name: arr[start_sample:] for name, arr in stems.items()}
    song_duration = max(len(arr) for arr in trimmed.values()) / samplerate

    plan = _compute_timing(
        song_duration, samplerate, info, click_mode, count_in_beats,
        playback_start_sec, downbeat_offset_sec,
        tab_click_events=tab_click_events, count_in_bpm=count_in_bpm,
    )

    tracks: dict[str, np.ndarray] = {}
    clipped_stems: list[str] = []
    for name, arr in trimmed.items():
        placed = _place_song(arr, plan)
        placed, clipped = _peak_limit(placed)
        tracks[name] = placed
        if clipped:
            clipped_stems.append(name)

    click_track = None
    if plan.click_events:
        channels = next(iter(stems.values())).shape[1]
        click_mono = render_clicks(plan.click_events, samplerate, plan.total_samples)
        click_track = np.tile(click_mono[:, None], (1, channels))

    return SeparateTracksResult(
        tracks=tracks,
        click_track=click_track,
        samplerate=samplerate,
        downbeat_in_output=plan.downbeat_in_output,
        clipped_stems=clipped_stems,
    )
