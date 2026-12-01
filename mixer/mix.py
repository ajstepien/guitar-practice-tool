"""Mix separated stems back down to a backing-track WAV.

Also acts as a sanity check on separation: summing *all* 6 stems should
reconstruct something close to the original mix. We report that diff
every run (regardless of what's muted) since it's a free signal that the
separation/export pipeline isn't silently corrupting audio.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from guitar_split.split import split_lead_rhythm
from separation.separate import STEM_NAMES, load_source_audio, separate

LEAD_RHYTHM_NAMES = ("lead_guitar", "rhythm_guitar")


def active_stem_names(split_guitar: bool) -> tuple[str, ...]:
    """The stem names valid for --mute, given whether --split-guitar is on.

    With the split on, "guitar" is replaced by "lead_guitar"/"rhythm_guitar"
    (see `guitar_split.split.split_lead_rhythm`) rather than being muteable
    as a single unit.
    """
    if not split_guitar:
        return STEM_NAMES
    return tuple(n for n in STEM_NAMES if n != "guitar") + LEAD_RHYTHM_NAMES


@dataclass
class ComputedMix:
    array: np.ndarray  # (T, C), float32, NOT peak-limited
    samplerate: int
    included_stems: list[str]
    muted_stems: list[str]
    reconstruction_diff_db: float


@dataclass
class MixResult:
    output_path: Path
    included_stems: list[str]
    muted_stems: list[str]
    reconstruction_diff_db: float
    clipped: bool


@dataclass
class LoadedStems:
    arrays: dict[str, np.ndarray]  # active stem name -> (T, C)
    samplerate: int
    reconstruction_diff_db: float


def _load_stem(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)  # (T, C)
    return data, sr


def load_stems(song_path: Path, cache_dir: Path, split_guitar: bool = False) -> LoadedStems:
    """Separate (or load from cache) and return every active stem's own
    array, individually -- for callers that need per-stem audio rather than
    a single summed mix (e.g. a separate-tracks export).
    """
    song_path = Path(song_path)
    sep = separate(song_path, cache_dir)

    raw: dict[str, np.ndarray] = {}
    sr = None
    for name in STEM_NAMES:
        data, file_sr = _load_stem(sep.stems[name])
        if sr is None:
            sr = file_sr
        elif file_sr != sr:
            raise ValueError(f"Sample rate mismatch in cached stem '{name}'")
        raw[name] = data

    # Reconstruction check against the original file, computed from the raw
    # 6 stems regardless of split_guitar (the split is lossless, so it
    # doesn't change this number).
    full_sum = sum(raw[n] for n in STEM_NAMES)
    channels = full_sum.shape[1]
    original = load_source_audio(song_path, samplerate=sr, channels=channels)
    n = min(len(full_sum), len(original))
    diff = full_sum[:n] - original[:n]
    diff_rms = float(np.sqrt(np.mean(diff**2)))
    orig_rms = float(np.sqrt(np.mean(original[:n] ** 2))) + 1e-12
    reconstruction_diff_db = 20 * np.log10((diff_rms + 1e-12) / orig_rms)

    arrays = dict(raw)
    if split_guitar:
        lead, rhythm = split_lead_rhythm(arrays.pop("guitar"))
        arrays["lead_guitar"] = lead
        arrays["rhythm_guitar"] = rhythm

    return LoadedStems(arrays=arrays, samplerate=sr, reconstruction_diff_db=reconstruction_diff_db)


def compute_mix(
    song_path: Path, mute: list[str], cache_dir: Path, split_guitar: bool = False
) -> ComputedMix:
    """Sum the non-muted stems for song_path. Does not write a file or apply
    peak limiting -- callers that write a file directly should use `mix()`;
    callers that need to add more audio first (e.g. a click track) should use
    this and handle peak limiting after their own additions.
    """
    valid_names = active_stem_names(split_guitar)
    mute_set = {m.lower() for m in mute}
    unknown = mute_set - set(valid_names)
    if unknown:
        raise ValueError(
            f"Unknown stem(s): {', '.join(sorted(unknown))}. Valid stems: {', '.join(valid_names)}"
        )

    loaded = load_stems(song_path, cache_dir, split_guitar=split_guitar)

    included = [n for n in valid_names if n not in mute_set]
    muted = [n for n in valid_names if n in mute_set]

    mix_arr = (
        sum(loaded.arrays[n] for n in included)
        if included
        else np.zeros_like(next(iter(loaded.arrays.values())))
    )

    return ComputedMix(
        array=mix_arr,
        samplerate=loaded.samplerate,
        included_stems=included,
        muted_stems=muted,
        reconstruction_diff_db=loaded.reconstruction_diff_db,
    )


def mix(
    song_path: Path, mute: list[str], output_path: Path, cache_dir: Path, split_guitar: bool = False
) -> MixResult:
    computed = compute_mix(song_path, mute, cache_dir, split_guitar=split_guitar)
    mix_arr = computed.array

    peak = float(np.max(np.abs(mix_arr))) if mix_arr.size else 0.0
    clipped = peak > 1.0
    if clipped:
        mix_arr = mix_arr / peak * 0.999

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, mix_arr, computed.samplerate, subtype="PCM_24")

    return MixResult(
        output_path=output_path,
        included_stems=computed.included_stems,
        muted_stems=computed.muted_stems,
        reconstruction_diff_db=computed.reconstruction_diff_db,
        clipped=clipped,
    )
