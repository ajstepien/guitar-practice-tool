"""Guitar Practice Tool CLI."""

from pathlib import Path

import click
import numpy as np
import soundfile as sf

from beats.click_track import CLICK_MODES, beat_interval, build_backing_track, build_separate_tracks
from beats.detect import DEFAULT_TIME_SIGNATURE, get_or_detect_beats, render_click_preview
from mixer.mix import active_stem_names, load_stems, mix as run_mix
from separation.separate import STEM_NAMES, separate as run_separate

DEFAULT_CACHE_DIR = Path(__file__).parent / "cache"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "output"


@click.group()
def cli():
    """Guitar Practice Tool - split songs into stems, mix, and build practice tracks."""


@cli.command()
@click.argument("song", type=click.Path(exists=True, path_type=Path))
@click.option("--cache-dir", type=click.Path(path_type=Path), default=DEFAULT_CACHE_DIR,
              help="Directory to store/read cached stems.")
def separate(song: Path, cache_dir: Path):
    """Split SONG into 6 stems (vocals, drums, bass, guitar, piano, other)."""
    result = run_separate(song, cache_dir)

    if result.cache_hit:
        click.echo(f"Cache hit - using previously separated stems for {song.name}.")
    else:
        click.echo(
            f"Separated on {result.device.upper()} in {result.elapsed_seconds:.1f}s."
        )

    click.echo("Stems:")
    for name, path in result.stems.items():
        click.echo(f"  {name:8s} -> {path}")


def _split_mute(mute: tuple[str, ...]) -> list[str]:
    stems = []
    for value in mute:
        stems.extend(s.strip().lower() for s in value.split(",") if s.strip())
    return stems


@cli.command()
@click.argument("song", type=click.Path(exists=True, path_type=Path))
@click.option("--mute", multiple=True,
              help=f"Stem(s) to exclude from the mix. Repeatable or comma-separated. "
                   f"Valid: {', '.join(STEM_NAMES)} (or lead_guitar/rhythm_guitar instead of "
                   f"guitar, with --split-guitar).")
@click.option("--split-guitar", is_flag=True,
              help="Best-effort mid/side split of the guitar stem into 'lead_guitar' (centered) "
                   "and 'rhythm_guitar' (hard-panned) instead of one 'guitar' stem. Not true "
                   "separation -- quality depends on how the mix pans the two parts.")
@click.option("--output", type=click.Path(path_type=Path), default=None,
              help="Output WAV path (default: output/<song-name>_mix.wav).")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=DEFAULT_CACHE_DIR)
def mix(song: Path, mute: tuple[str, ...], split_guitar: bool, output: Path | None, cache_dir: Path):
    """Sum SONG's stems (minus any --mute'd ones) into a 24-bit WAV backing track."""
    mute_list = _split_mute(mute)
    if output is None:
        output = DEFAULT_OUTPUT_DIR / f"{song.stem}_mix.wav"

    try:
        result = run_mix(song, mute_list, output, cache_dir, split_guitar=split_guitar)
    except ValueError as exc:
        raise click.UsageError(str(exc))

    click.echo(f"Muted:    {', '.join(result.muted_stems) or '(none)'}")
    click.echo(f"Included: {', '.join(result.included_stems) or '(none)'}")
    click.echo(f"Exported -> {result.output_path}")
    click.echo(
        f"Reconstruction check (sum of all 6 stems vs. original): "
        f"{result.reconstruction_diff_db:.1f} dB"
    )
    if result.clipped:
        click.echo("Warning: mix exceeded 0 dBFS and was normalized down to avoid clipping.")


@cli.command()
@click.argument("song", type=click.Path(exists=True, path_type=Path))
@click.option("--bpm", type=float, default=None, help="Manual BPM override.")
@click.option("--offset", type=float, default=None,
              help="Manual first-downbeat offset override, in seconds.")
@click.option("--time-sig", type=int, default=DEFAULT_TIME_SIGNATURE, help="Beats per bar.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=DEFAULT_CACHE_DIR)
@click.option("--preview", is_flag=True,
              help="Also render a WAV with audible clicks over the drums stem, so "
                   "detection can be checked by ear (accent click = guessed downbeat).")
@click.option("--output", type=click.Path(path_type=Path), default=None,
              help="Preview WAV path (default: output/<song-name>_beats_preview.wav).")
def beats(song: Path, bpm: float | None, offset: float | None, time_sig: int, cache_dir: Path,
          preview: bool, output: Path | None):
    """Detect BPM and the first downbeat from SONG's drums stem."""
    sep = run_separate(song, cache_dir)
    song_cache_dir = sep.stems["drums"].parent

    info = get_or_detect_beats(
        sep.stems["drums"], song_cache_dir,
        time_signature=time_sig, bpm_override=bpm, offset_override=offset,
    )

    click.echo(f"BPM: {info.bpm:g}")
    click.echo(f"First downbeat: {info.first_downbeat:.3f}s")
    click.echo(f"Time signature: {info.time_signature}/4")
    click.echo(f"Source: {info.source}")
    if info.tempo_drift_warning:
        click.echo(f"Warning: {info.tempo_drift_warning}")

    if preview:
        if output is None:
            output = DEFAULT_OUTPUT_DIR / f"{song.stem}_beats_preview.wav"
        render_click_preview(sep.stems["drums"], info, output)
        click.echo(f"Preview -> {output} (accent click marks the guessed downbeat)")


@cli.command()
@click.argument("song", type=click.Path(exists=True, path_type=Path))
@click.option("--mute", multiple=True,
              help=f"Stem(s) to exclude from the mix. Repeatable or comma-separated. "
                   f"Valid: {', '.join(STEM_NAMES)} (or lead_guitar/rhythm_guitar instead of "
                   f"guitar, with --split-guitar).")
@click.option("--split-guitar", is_flag=True,
              help="Best-effort mid/side split of the guitar stem into 'lead_guitar' (centered) "
                   "and 'rhythm_guitar' (hard-panned) instead of one 'guitar' stem. Not true "
                   "separation -- quality depends on how the mix pans the two parts.")
@click.option("--mode", "export_mode", type=click.Choice(["mixed", "separate"]), default="mixed",
              help="'mixed': one WAV with the included stems summed together (default). "
                   "'separate': one WAV per included stem plus a click.wav, all sample-aligned, "
                   "for loading onto separate tracks in a multi-track player.")
@click.option("--click", "click_mode", type=click.Choice(CLICK_MODES), default="fixed",
              help="Continuous metronome click during the song: 'fixed' (even grid at one BPM), "
                   "'follow' (tracks the detected beat times), or 'off'.")
@click.option("--count-in", type=int, default=4,
              help="Beats of click count-in before the song starts (4-8 typical; 0 disables it).")
@click.option("--bpm", type=float, default=None, help="Manual BPM override.")
@click.option("--offset", type=float, default=None,
              help="Manual first-downbeat offset override, in seconds.")
@click.option("--time-sig", type=int, default=DEFAULT_TIME_SIGNATURE, help="Beats per bar.")
@click.option("--start-bar", type=int, default=None,
              help="Trim the song to start at bar N (bar 1 = the song's first downbeat, "
                   "i.e. no trim), with the count-in placed right before it.")
@click.option("--output", type=click.Path(path_type=Path), default=None,
              help="Output path: a WAV file for --mode mixed (default output/<song>_export.wav), "
                   "or a directory for --mode separate (default output/<song>_export/).")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=DEFAULT_CACHE_DIR)
def export(song: Path, mute: tuple[str, ...], split_guitar: bool, export_mode: str, click_mode: str,
           count_in: int, bpm: float | None, offset: float | None, time_sig: int,
           start_bar: int | None, output: Path | None, cache_dir: Path):
    """Build the final practice track: mixed stems + count-in + metronome click."""
    if count_in != 0 and not (4 <= count_in <= 8):
        raise click.UsageError("--count-in must be 0 (disabled) or between 4 and 8.")
    if start_bar is not None and start_bar < 1:
        raise click.UsageError("--start-bar must be 1 or greater (bar 1 = the song's start).")
    if click_mode == "tab":
        raise click.UsageError(
            "--click tab requires a loaded Guitar Pro tab's tempo map, which is only available "
            "in the desktop UI (it reads the tab via the embedded tab viewer) -- not from the CLI."
        )

    mute_list = _split_mute(mute)
    valid_names = active_stem_names(split_guitar)
    mute_set = {m.lower() for m in mute_list}
    unknown = mute_set - set(valid_names)
    if unknown:
        raise click.UsageError(
            f"Unknown stem(s): {', '.join(sorted(unknown))}. Valid stems: {', '.join(valid_names)}"
        )
    included = [n for n in valid_names if n not in mute_set]
    muted_names = [n for n in valid_names if n in mute_set]

    try:
        loaded = load_stems(song, cache_dir, split_guitar=split_guitar)
    except ValueError as exc:
        raise click.UsageError(str(exc))

    sep = run_separate(song, cache_dir)
    info = get_or_detect_beats(
        sep.stems["drums"], sep.stems["drums"].parent,
        time_signature=time_sig, bpm_override=bpm, offset_override=offset,
    )

    any_array = next(iter(loaded.arrays.values()))
    song_duration = len(any_array) / loaded.samplerate
    bar_duration = info.time_signature * beat_interval(info.bpm)

    if start_bar is None or start_bar == 1:
        playback_start_sec = 0.0
        downbeat_offset_sec = info.first_downbeat
    else:
        playback_start_sec = info.first_downbeat + (start_bar - 1) * bar_duration
        max_bar = int((song_duration - info.first_downbeat) / bar_duration) + 1
        if playback_start_sec >= song_duration:
            raise click.UsageError(
                f"--start-bar {start_bar} is at {playback_start_sec:.2f}s, past the end of "
                f"the song ({song_duration:.2f}s). This song has about {max_bar} bars."
            )
        downbeat_offset_sec = 0.0

    click.echo(f"Muted:    {', '.join(muted_names) or '(none)'}")
    click.echo(f"Included: {', '.join(included) or '(none)'}")
    click.echo(f"BPM: {info.bpm:g}  Time signature: {info.time_signature}/4  Source: {info.source}")
    click.echo(f"Count-in: {count_in} beats  Click: {click_mode}")
    if start_bar is not None and start_bar > 1:
        click.echo(f"Start bar: {start_bar} (song trimmed to start at {playback_start_sec:.3f}s)")

    if export_mode == "mixed":
        mix_arr = (
            sum(loaded.arrays[n] for n in included) if included else np.zeros_like(any_array)
        )
        result = build_backing_track(
            mix_arr, loaded.samplerate, info,
            click_mode=click_mode, count_in_beats=count_in,
            playback_start_sec=playback_start_sec, downbeat_offset_sec=downbeat_offset_sec,
        )

        if output is None:
            output = DEFAULT_OUTPUT_DIR / f"{song.stem}_export.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output, result.audio, result.samplerate, subtype="PCM_24")

        click.echo(f"Downbeat lands at {result.downbeat_in_output:.3f}s into the output.")
        click.echo(f"Exported -> {output}")
        if result.clipped:
            click.echo("Warning: output exceeded 0 dBFS and was normalized down to avoid clipping.")
    else:
        if not included:
            raise click.UsageError("All stems are muted -- nothing to export in --mode separate.")
        stems_to_export = {n: loaded.arrays[n] for n in included}
        sep_result = build_separate_tracks(
            stems_to_export, loaded.samplerate, info,
            click_mode=click_mode, count_in_beats=count_in,
            playback_start_sec=playback_start_sec, downbeat_offset_sec=downbeat_offset_sec,
        )

        if output is None:
            output = DEFAULT_OUTPUT_DIR / f"{song.stem}_export"
        output.mkdir(parents=True, exist_ok=True)
        for name, audio in sep_result.tracks.items():
            sf.write(output / f"{name}.wav", audio, sep_result.samplerate, subtype="PCM_24")
        if sep_result.click_track is not None:
            sf.write(output / "click.wav", sep_result.click_track, sep_result.samplerate, subtype="PCM_24")

        click.echo(f"Downbeat lands at {sep_result.downbeat_in_output:.3f}s into each track.")
        n_files = len(sep_result.tracks) + (1 if sep_result.click_track is not None else 0)
        click.echo(f"Exported {n_files} file(s) -> {output}")
        if sep_result.clipped_stems:
            click.echo(
                f"Warning: these stems exceeded 0 dBFS and were normalized down: "
                f"{', '.join(sep_result.clipped_stems)}"
            )

    if info.tempo_drift_warning:
        click.echo(f"Warning: {info.tempo_drift_warning}")


if __name__ == "__main__":
    cli()
