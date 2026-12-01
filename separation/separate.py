"""Stem separation via Demucs (htdemucs_6s: vocals, drums, bass, guitar, piano, other).

Results are cached by the source file's content hash, so a given song is only
ever separated once regardless of filename or location.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sphn
import torch
from demucs.api import Separator, save_audio
from demucs.audio import AudioFile, convert_audio

MODEL = "htdemucs_6s"
STEM_NAMES = ("vocals", "drums", "bass", "guitar", "piano", "other")


@dataclass
class SeparationResult:
    stems: dict[str, Path]
    cache_hit: bool
    elapsed_seconds: float
    device: str


def file_hash(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of the file's contents, so renamed/moved copies still hit the cache."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_audio(path: Path, samplerate: int, channels: int) -> np.ndarray:
    """Decode a source file the same way Demucs decodes it internally during
    separation (``sphn`` first, falling back to ffmpeg via ``AudioFile``).

    The two decoders handle an MP3's leading encoder delay differently, which
    shows up as a ~25ms misalignment if you decode the source one way and
    compare it against stems that were decoded the other way. Using this
    everywhere keeps comparisons against separated stems apples-to-apples.
    """
    try:
        data, sr = sphn.read(str(path))
        wav = convert_audio(torch.from_numpy(data), int(sr), samplerate, channels)
    except Exception:
        wav = AudioFile(path).read(streams=0, samplerate=samplerate, channels=channels)
    return wav.numpy().T  # (T, C)


def _stem_paths(song_cache_dir: Path) -> dict[str, Path]:
    return {name: song_cache_dir / f"{name}.wav" for name in STEM_NAMES}


def _cache_complete(song_cache_dir: Path) -> bool:
    paths = _stem_paths(song_cache_dir)
    return all(p.exists() for p in paths.values())


def separate(song_path: Path, cache_dir: Path, device: str | None = None) -> SeparationResult:
    song_path = Path(song_path)
    cache_dir = Path(cache_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    h = file_hash(song_path)
    song_cache_dir = cache_dir / h / MODEL
    song_cache_dir.mkdir(parents=True, exist_ok=True)

    if _cache_complete(song_cache_dir):
        return SeparationResult(
            stems=_stem_paths(song_cache_dir),
            cache_hit=True,
            elapsed_seconds=0.0,
            device=device,
        )

    start = time.time()
    separator = Separator(model=MODEL, device=device, progress=True)
    _, separated = separator.separate_audio_file(song_path)

    for name, wav in separated.items():
        save_audio(wav, song_cache_dir / f"{name}.wav", samplerate=separator.samplerate)

    elapsed = time.time() - start

    metadata = {
        "source_file": str(song_path),
        "source_hash": h,
        "model": MODEL,
        "device": device,
        "elapsed_seconds": elapsed,
        "samplerate": separator.samplerate,
    }
    (song_cache_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return SeparationResult(
        stems=_stem_paths(song_cache_dir),
        cache_hit=False,
        elapsed_seconds=elapsed,
        device=device,
    )
