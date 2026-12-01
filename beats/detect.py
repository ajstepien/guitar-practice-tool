"""BPM and downbeat detection from a drums stem, with caching and manual overrides.

librosa's beat tracker finds beat *positions* well but doesn't identify which
beat is bar 1 (a "downbeat"). We approximate that with a simple heuristic:
among the first `time_signature` detected beats, pick whichever has the
strongest onset energy (the kick/snare accent most likely marking beat 1).
This is a best-effort guess, not a music-theory-correct downbeat detector --
--offset lets you correct it by ear.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

DEFAULT_TIME_SIGNATURE = 4
TEMPO_DRIFT_WARNING_THRESHOLD_PCT = 5.0


@dataclass
class BeatInfo:
    bpm: float
    first_downbeat: float  # seconds
    time_signature: int
    beat_times: list[float]
    tempo_drift_warning: str | None
    source: str  # "detected" or "manual"


def _refine_beat_times(
    y: np.ndarray, sr: int, beat_times: list[float], window_sec: float = 0.06, hop_length: int = 64
) -> list[float]:
    """Snap each beat_track time to the nearest precise onset.

    beat_track's dynamic-programming grid is robust on messy real drums but
    runs ~10ms late and quantized to its frame size. onset_detect(backtrack=True)
    with a small hop finds the actual attack point far more precisely, but is
    less robust alone on complex patterns (easily confused by hi-hats/ghost
    notes). Using beat_track for the grid and onset_detect to sharpen each
    beat's exact time gets the best of both.
    """
    if not beat_times:
        return beat_times
    onsets = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True, units="time", hop_length=hop_length)
    if len(onsets) == 0:
        return beat_times
    refined = []
    for t in beat_times:
        idx = int(np.argmin(np.abs(onsets - t)))
        refined.append(float(onsets[idx]) if abs(onsets[idx] - t) <= window_sec else t)
    return refined


def _pick_downbeat(y: np.ndarray, sr: int, beat_times: list[float], beats_per_bar: int) -> float:
    if not beat_times:
        return 0.0
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr)
    candidates = beat_times[:beats_per_bar]
    strengths = [onset_env[int(np.argmin(np.abs(onset_times - t)))] for t in candidates]
    return candidates[int(np.argmax(strengths))]


def _tempo_drift_warning(beat_times: list[float]) -> str | None:
    if len(beat_times) < 4:
        return None
    intervals = np.diff(beat_times)
    local_bpm = 60.0 / intervals
    mean_bpm = float(np.mean(local_bpm))
    std_bpm = float(np.std(local_bpm))
    if mean_bpm <= 0:
        return None
    pct = (std_bpm / mean_bpm) * 100
    if pct > TEMPO_DRIFT_WARNING_THRESHOLD_PCT:
        return (
            f"Tempo varies by ~{pct:.1f}% across the track (mean {mean_bpm:.1f} BPM) -- "
            f"detection may be unreliable here; consider --bpm/--offset overrides."
        )
    return None


def detect_beats(drums_path: Path, time_signature: int = DEFAULT_TIME_SIGNATURE) -> BeatInfo:
    y, sr = librosa.load(str(drums_path), sr=None, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    bpm = float(tempo) if np.ndim(tempo) == 0 else float(tempo[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    beat_times = _refine_beat_times(y, sr, beat_times)

    first_downbeat = _pick_downbeat(y, sr, beat_times, time_signature)
    warning = _tempo_drift_warning(beat_times)

    return BeatInfo(
        bpm=float(round(bpm)),  # real songs are tracked to a whole-number BPM
        first_downbeat=round(float(first_downbeat), 4),
        time_signature=time_signature,
        beat_times=[round(t, 4) for t in beat_times],
        tempo_drift_warning=warning,
        source="detected",
    )


def estimate_tab_offset(
    song_audio: np.ndarray,
    sr: int,
    tab_onset_times: list[float],
    search_range_sec: tuple[float, float] = (-5.0, 60.0),
    step_sec: float = 0.01,
) -> tuple[float, float]:
    """Estimate the "Manual offset" (seconds) that best lines up a Guitar Pro
    tab with this song's real audio, using the tab's own *played* note
    rhythm (rests included) rather than a steady beat grid.

    An earlier attempt (removed -- see PROGRESS.md) cross-correlated the
    tab's isochronous beat grid against the song's detected beat grid, and
    was unreliable: a steady grid is periodic, so shifting it by any
    multiple of a beat/measure interval scores about as well as the true
    offset. A real tab's note pattern usually isn't isochronous for long --
    rests and varying note density break that periodicity, which is what
    this approach leans on. It can still fail on a tab/section that *is*
    close to isochronous (e.g. a steady 8th-note riff with no rests) --
    `confidence` is there to flag that rather than hide it.

    `song_audio` should be the separated **guitar stem**, not the full mix --
    confirmed on a real full-length song that passing the full mix instead
    makes this fail badly (an onset envelope dominated by drums/bass/vocals
    has nothing to do with where the tab's specific guitar notes fall, and
    came back wildly wrong -- +58s on a song where the guitar stem itself
    gave +2.06s). `tab_onset_times` are the tab's own (raw, unshifted)
    note-start seconds, e.g. the "onsets" list extracted alongside the tab's
    per-beat metronome grid.

    Returns ``(offset_sec, confidence)``. `offset_sec` follows the same
    sign convention as the Manual offset field (tab_time + offset =
    song_time; positive delays the tab). `confidence` is 0..1 -- the best
    candidate's score margin over the next-best candidate found at least a
    second away; a value near 0 means multiple offsets scored about the
    same (an ambiguous/unreliable result) and near 1 means one offset
    stood out clearly. When the tab opens with a sustained rest, a second,
    independent check (`_refine_offset_via_leading_silence`) looks for the
    matching silence-to-sound transition in the real audio and, if found,
    overrides the coarse grid-search result with that more precise anchor --
    confirmed on real data to land tens of ms from the true value (1.30s)
    versus the coarse correlation's 2.06s, in a case where the correlation's
    confidence was itself low (0.09) because a distant, self-similar section
    of the song (a guitar solo) scored almost as well as the true region.
    """
    if len(tab_onset_times) < 2:
        raise ValueError("Need at least two tab note onsets to estimate an offset.")

    y = song_audio if song_audio.ndim == 1 else song_audio.mean(axis=1)
    y = np.ascontiguousarray(y, dtype=np.float32)
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    frame_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)
    if len(frame_times) == 0:
        raise ValueError("Song audio is too short to analyze.")

    env = onset_env - onset_env.mean()
    std = float(env.std())
    if std > 1e-9:
        env = env / std
    song_duration = float(frame_times[-1])

    onsets = np.asarray(tab_onset_times, dtype=np.float64)
    lo, hi = search_range_sec
    offsets = np.arange(lo, hi, step_sec)
    scores = np.full(len(offsets), -np.inf)
    for i, off in enumerate(offsets):
        sample_times = onsets + off
        valid = (sample_times >= 0) & (sample_times <= song_duration)
        if not np.any(valid):
            continue
        values = np.interp(sample_times[valid], frame_times, env)
        scores[i] = float(np.sum(values)) / int(np.count_nonzero(valid))

    if not np.any(np.isfinite(scores)):
        raise ValueError("No candidate offset in the search range overlaps the song.")

    best_idx = int(np.argmax(scores))
    best_offset = float(offsets[best_idx])
    best_score = float(scores[best_idx])

    far = np.abs(offsets - best_offset) >= 1.0
    far_scores = scores[far & np.isfinite(scores)]
    second_best = float(np.max(far_scores)) if far_scores.size > 0 else -np.inf

    if second_best == -np.inf or best_score <= 0:
        confidence = 1.0 if second_best == -np.inf else 0.0
    else:
        confidence = max(0.0, min(1.0, 1.0 - second_best / best_score))

    refined = _refine_offset_via_leading_silence(y, sr, tab_onset_times, best_offset)
    if refined is not None:
        best_offset = refined
        confidence = max(confidence, 0.85)

    return round(best_offset, 3), round(confidence, 3)


# How long the tab's own first note has to be delayed from its start before
# there's a worthwhile "lead-in" to look for a matching silence in the real
# audio -- below this, a tab that just starts playing immediately has no
# such signal to exploit.
_LEADING_SILENCE_MIN_SEC = 1.0
# How far from the coarse grid-search's own estimate to look for a precise
# silence-to-sound transition -- wide enough to catch the true transition
# even when the coarse correlation (averaged across the whole song) lands a
# second or two off, narrow enough to stay anchored to the right region
# rather than finding some unrelated quiet passage elsewhere in the song.
_LEADING_SILENCE_SEARCH_WINDOW_SEC = 2.5


def _refine_offset_via_leading_silence(
    song_audio_mono: np.ndarray,
    sr: int,
    tab_onset_times: list[float],
    coarse_offset: float,
) -> float | None:
    """A tab that opens with one or more full-bar rests (common for a slow
    pickup before the full band enters) gives a much sharper, less ambiguous
    alignment signal than the coarse whole-song correlation above: the real
    recording is very often genuinely silent for that same stretch, ending in
    one sharp, unmistakable attack -- confirmed on a real song where this
    found the song's actual silence-to-first-note transition to within one
    analysis frame (~5ms), while the coarse correlation (necessarily
    averaging over the whole song, verse/chorus/solo included) landed about
    0.75s off, right where a confidence of only 0.09 said something was
    off. Returns the refined offset, or None if the tab doesn't open with a
    rest, or no clean (quiet-then-loud) transition is found near where the
    coarse estimate already placed the tab's first note.
    """
    first_onset = float(min(tab_onset_times))
    if first_onset < _LEADING_SILENCE_MIN_SEC:
        return None

    win = max(1, int(0.01 * sr))
    hop = max(1, int(0.005 * sr))
    coarse_attack_time = first_onset + coarse_offset
    search_start = max(0.0, coarse_attack_time - _LEADING_SILENCE_SEARCH_WINDOW_SEC)
    search_end = coarse_attack_time + _LEADING_SILENCE_SEARCH_WINDOW_SEC
    start_sample = int(search_start * sr)
    end_sample = min(len(song_audio_mono), int(search_end * sr))
    frame_starts = list(range(start_sample, max(start_sample, end_sample - win), hop))
    if len(frame_starts) < 20:
        return None

    rms = np.array([float(np.sqrt(np.mean(song_audio_mono[i:i + win] ** 2))) for i in frame_starts])
    frame_times = np.array([i / sr for i in frame_starts])

    noise_floor = float(np.median(rms[: max(4, len(rms) // 10)]))
    threshold = max(noise_floor * 6, 0.005)
    above = rms > threshold
    if not np.any(above):
        return None
    attack_idx = int(np.argmax(above))
    if attack_idx == 0:
        return None  # already loud at the start of the search window -- no transition found, not a silent lead-in here

    # Require genuine, sustained quiet right before the attack (not just one
    # low frame) so a brief dip mid-phrase doesn't get mistaken for the
    # song's actual silent lead-in.
    lead_in = rms[max(0, attack_idx - 20):attack_idx]
    if len(lead_in) < 5 or float(np.median(lead_in)) > threshold * 0.5:
        return None

    attack_time = float(frame_times[attack_idx])
    return attack_time - first_onset


def _beats_json_path(song_cache_dir: Path) -> Path:
    return song_cache_dir / "beats.json"


def save_beats(info: BeatInfo, song_cache_dir: Path) -> Path:
    path = _beats_json_path(song_cache_dir)
    path.write_text(json.dumps(asdict(info), indent=2))
    return path


def load_beats(song_cache_dir: Path) -> BeatInfo | None:
    path = _beats_json_path(song_cache_dir)
    if not path.exists():
        return None
    return BeatInfo(**json.loads(path.read_text()))


def get_or_detect_beats(
    drums_path: Path,
    song_cache_dir: Path,
    time_signature: int = DEFAULT_TIME_SIGNATURE,
    bpm_override: float | None = None,
    offset_override: float | None = None,
) -> BeatInfo:
    """Return cached/detected beat info, applying any manual overrides.

    A manual override always wins over detection for that field, and the
    result (overridden or not) is (re)written to the cache so later commands
    (metronome, export) see the corrected values too.
    """
    if bpm_override is not None or offset_override is not None:
        base = load_beats(song_cache_dir) or detect_beats(drums_path, time_signature)
        info = BeatInfo(
            bpm=bpm_override if bpm_override is not None else base.bpm,
            first_downbeat=offset_override if offset_override is not None else base.first_downbeat,
            time_signature=time_signature,
            beat_times=base.beat_times,
            tempo_drift_warning=None,
            source="manual",
        )
        save_beats(info, song_cache_dir)
        return info

    cached = load_beats(song_cache_dir)
    if cached is not None and cached.time_signature == time_signature:
        return cached

    info = detect_beats(drums_path, time_signature)
    save_beats(info, song_cache_dir)
    return info


def render_click_preview(
    drums_path: Path, info: BeatInfo, output_path: Path,
    click_hz: float = 1000.0, accent_hz: float = 1800.0, click_len: float = 0.03,
) -> None:
    """Overlay an audible click at each detected beat on top of the drums stem,
    with a distinct accent click on the guessed first downbeat, so detection
    can be judged by ear rather than just trusting the printed numbers.
    """
    audio, sr = sf.read(drums_path, dtype="float32", always_2d=True)
    n_click = int(click_len * sr)
    t = np.arange(n_click) / sr
    envelope = np.exp(-t * 40)
    base_click = 0.5 * np.sin(2 * np.pi * click_hz * t) * envelope
    accent_click = 0.6 * np.sin(2 * np.pi * accent_hz * t) * envelope

    out = audio.copy()
    for beat_time in info.beat_times:
        click = accent_click if abs(beat_time - info.first_downbeat) < 1e-3 else base_click
        start = int(beat_time * sr)
        end = min(start + n_click, len(out))
        if start >= len(out):
            continue
        out[start:end] += click[: end - start, None]

    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out = out / peak * 0.98

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, out, sr, subtype="PCM_24")
