"""Guitar Practice Tool - desktop UI (Phase 2).

Thin PySide6 front-end over the same backend used by cli.py (separation,
mixer, beats, click_track) -- no pipeline logic lives here, only widgets,
threading glue, and wiring.
"""

import base64
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

if sys.platform.startswith("win") and not getattr(sys, "frozen", False):
    # A dev checkout's own .venv can sit anywhere on disk -- this project's
    # own folder has a comma in it, which some PySide6/Qt builds mis-parse
    # while self-locating their plugins directory, failing to start at all
    # ("Could not find the Qt platform plugin 'windows' in ''" -- confirmed
    # live: a bare QApplication([]) failed the same way until this was set,
    # and succeeded once it was). Pointing QT_PLUGIN_PATH at PySide6's own
    # bundled plugins directory explicitly sidesteps that self-detection
    # entirely. A PyInstaller build (sys.frozen) computes its own plugin
    # path via its own hook and must be left alone -- this project's build
    # venv is deliberately kept outside any comma-containing path anyway
    # (see PROGRESS.md), so frozen builds never hit this in the first place.
    # Windows-only (sys.platform check above): this is a Windows Qt-plugin-
    # loader quirk, not something seen on macOS/Linux, and the WebEngine
    # binary this points at is named *.exe only on Windows -- applying this
    # unconditionally would point QTWEBENGINEPROCESS_PATH at a file that
    # doesn't exist by that name on macOS/Linux, actively overriding Qt's
    # own (there, correct) auto-detection instead of just being a no-op.
    import PySide6
    os.environ.setdefault("QT_PLUGIN_PATH", str(Path(PySide6.__file__).parent / "plugins"))
    # QtWebEngine (used by the tab view's embedded web widget) has its own,
    # separate self-location logic for finding its sandboxed renderer
    # process -- hits the same comma-in-path mangling independently of
    # QT_PLUGIN_PATH above (confirmed live: the searched candidate paths in
    # the "could not find Qt WebEngine Process" error had "Claude Code,
    # TicTacToe" silently truncated to "Claude Code" mid-path, even though
    # the real file exists exactly where it should). QTWEBENGINEPROCESS_PATH
    # is the override QtWebEngine's own error message names for this.
    os.environ.setdefault(
        "QTWEBENGINEPROCESS_PATH",
        str(Path(PySide6.__file__).parent / "QtWebEngineProcess.exe"),
    )
    # Same comma-mangling, third Qt subsystem: QtWebEngine's resources dir
    # (icudtl.dat, the qtwebengine_resources*.pak files) self-location also
    # truncates "Claude Code, TicTacToe" down to "Claude Code" and looks in
    # the wrong place entirely -- override it the same way.
    os.environ.setdefault(
        "QTWEBENGINE_RESOURCES_PATH",
        str(Path(PySide6.__file__).parent / "resources"),
    )

import numpy as np
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
import soundfile as sf

from beats.click_track import CLICK_MODES, beat_interval, build_separate_tracks
from download.songsterr import fetch_songsterr_tab
from download.youtube import DEFAULT_DOWNLOAD_DIR, download_youtube_audio
from beats.detect import (
    BeatInfo,
    DEFAULT_TIME_SIGNATURE,
    detect_beats,
    estimate_tab_offset,
    get_or_detect_beats,
    save_beats,
)
from mixer.mix import active_stem_names, load_stems
from mixer.stretch import stretch_arrays_in_sync
from separation.separate import SeparationResult, separate as run_separate
from ui.live_mixer import LiveStemMixer
from ui.tab_view_widget import TabSyncView
from ui.theme import DEFAULT_THEME, THEMES, apply_theme, is_dark_theme
from ui.widgets import ToggleSwitch

DEFAULT_CACHE_DIR = Path(__file__).parent.parent / "cache"
DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / "output"

# Debounce window for auto-rebuilding the aligned tracks after a
# timeline-affecting setting changes (count-in, click mode, start bar,
# speed, split-guitar, tab offset) -- long enough that dragging a spin box
# or typing a few digits doesn't trigger a rebuild per keystroke, short
# enough to feel immediate once the user stops.
REBUILD_DEBOUNCE_MS = 400


@dataclass
class _AlignedBuild:
    """What a rebuild produces: every stem's own full-length, time-aligned
    (count-in prepended, start-bar trimmed, speed-stretched) array, ready to
    hand straight to the live mixer -- see StemMixerEngine/LiveStemMixer.
    """

    tracks: dict[str, np.ndarray]
    click_track: np.ndarray | None
    samplerate: int
    downbeat_in_output: float
    downbeat_offset_sec: float
    speed: float


class Worker(QThread):
    """Runs one backend call off the UI thread so the window doesn't freeze."""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def run(self):
        try:
            result = self._fn(*self._args, **self._kwargs)
        except Exception as exc:  # any backend failure becomes a UI message, not a crash
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(result)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Guitar Practice Tool")
        self.resize(880, 920)

        self.song_path: Path | None = None
        self.sep_result: SeparationResult | None = None
        self.song_cache_dir: Path | None = None
        self.beat_info: BeatInfo | None = None
        self.tab_path: Path | None = None
        # Where the *song's own* sample 0 lands in the built output, in
        # seconds -- this is what a Guitar Pro tab's own time-zero (the
        # start of its first measure) should line up with, not the
        # detected downbeat (which can be well into the song, e.g. past a
        # slower intro section beat-detection doesn't track).
        self._song_start_in_output_sec: float = 0.0
        # Raw (tab's own timeline, seconds) beat/accent pairs and the tab's
        # starting tempo, for the "tab" click mode -- see _tab_click_events_for_build.
        self._tab_metronome_beats: list[tuple[float, bool]] | None = None
        self._tab_first_tempo: float | None = None
        # Whether the tab-sync view is currently playing alphaTab's own
        # synthesized MIDI audio instead of the real song (see
        # _on_tab_audio_mode_toggled) -- while true, the real mixer stays
        # paused and the transport buttons/tick drive the tab view's own
        # play/pause/position instead of the mixer's.
        self._tab_audio_mode: bool = False
        self._tab_audio_playing: bool = False
        self._tab_audio_duration_ms: float = 0.0
        # (song_path, tab_path) auto-detect offset has already run for, so it
        # fires once per song+tab pairing on its own -- see
        # _maybe_auto_detect_offset -- rather than needing the user to find
        # and click "Auto-detect offset" themselves every time.
        self._auto_offset_triggered_for: tuple[Path | None, Path | None] | None = None
        # Whether the in-flight/last Auto-detect-offset run was the automatic
        # one (_maybe_auto_detect_offset) or an explicit button click -- see
        # _on_auto_offset_ready's confidence gating.
        self._auto_offset_is_automatic: bool = False
        # Raw (tab's own timeline, seconds) start time of every actually-played
        # note, rests excluded -- used only by _on_auto_detect_offset_clicked.
        self._tab_note_onsets_sec: list[float] | None = None
        # Speed baked into the currently-loaded aligned tracks -- set at
        # build time, read to keep the tab-sync view (and loop bounds)
        # consistent with what's actually playing.
        self._last_build_speed: float = 1.0
        # (start_ms, end_ms) in the real (possibly speed-stretched) output
        # timeline, or None when looping is off/unavailable -- see
        # _recompute_loop_bounds, applied to the mixer there too.
        self._loop_bounds_ms: tuple[int, int] | None = None
        self._worker: Worker | None = None
        # Whether "Hide setup options" was already checked before entering
        # tab fullscreen (see _on_fullscreen_tab_toggled) -- restored on exit
        # rather than always un-hiding, since the user may have wanted the
        # setup controls hidden anyway.
        self._settings_hidden_before_fullscreen: bool = False

        # Every stem's own full-length aligned array from the last rebuild
        # (see _build_aligned_tracks/_schedule_rebuild) -- the live mixer
        # plays these directly; muting is purely a playback-time gain on
        # top of them (self.mixer.set_muted), never a reason to rebuild.
        self._aligned_tracks: dict[str, np.ndarray] | None = None
        self._aligned_click: np.ndarray | None = None
        self._aligned_samplerate: int | None = None
        # Raw per-stem arrays read from disk, cached per split-guitar state
        # so a rebuild triggered by a non-stem-affecting setting (count-in,
        # click mode, start bar, speed, tab offset) doesn't re-read 6 WAV
        # files from disk every time -- only toggling split-guitar itself
        # (which changes which stems exist) needs a fresh read.
        self._loaded_stems_cache: dict[bool, object] = {}
        self._rebuild_worker: Worker | None = None

        self.mixer = LiveStemMixer()

        # Feeds the seek slider/time label/tab-sync view at a steady rate
        # while playing -- alphaTab's own docs recommend updates more often
        # than the gap between two notes, with 50ms shown to work well even
        # on fast songs.
        self._transport_timer = QTimer(self)
        self._transport_timer.setInterval(50)
        self._transport_timer.timeout.connect(self._on_transport_tick)

        # Debounces _schedule_rebuild -- see REBUILD_DEBOUNCE_MS.
        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(REBUILD_DEBOUNCE_MS)
        self._rebuild_timer.timeout.connect(self._start_rebuild_worker)

        # Click-a-note-to-seek and drag-to-select-a-loop-range (Songsterr-style
        # direct interaction with the tab, not just Play/Stop/the seek bar) are
        # both alphaTab built-ins (handler.seekTo / enablePlaybackRangeSelection
        # -- see ui/tab_view/index.html) -- this timer polls for a pending one
        # of either regardless of play state (unlike _tab_sync_timer above,
        # which only runs while playing), since clicking a note to seek should
        # work even while paused/stopped.
        self._tab_interaction_timer = QTimer(self)
        self._tab_interaction_timer.setInterval(150)
        self._tab_interaction_timer.timeout.connect(self._on_tab_interaction_tick)
        self._tab_interaction_timer.start()
        # alphaTab fires one harmless seekTo(~0) of its own right after a tab
        # finishes loading (confirmed empirically, not documented) -- ignoring
        # pending seeks for a moment after a Load Tab File click keeps that
        # startup artifact from yanking playback back to 0 if a song happens
        # to already be mid-playback when a (different) tab is loaded.
        self._tab_loaded_at: float = 0.0

        self._build_ui()
        self._set_song_loaded(False)

    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        load_row = QHBoxLayout()
        load_row.setSpacing(10)
        self.load_button = QPushButton("Load Song...")
        self.load_button.clicked.connect(self._on_load_clicked)
        self.load_youtube_button = QPushButton("Load from YouTube...")
        self.load_youtube_button.setToolTip(
            "Paste a YouTube (or other yt-dlp supported site) link -- downloads "
            "its audio and loads it as the song, same as picking a file."
        )
        self.load_youtube_button.clicked.connect(self._on_load_youtube_clicked)
        self.song_label = QLabel("No song loaded.")
        load_row.addWidget(self.load_button)
        load_row.addWidget(self.load_youtube_button)
        load_row.addWidget(self.song_label, stretch=1)
        load_row.addWidget(QLabel("Theme:"))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(list(THEMES.keys()))
        self.theme_combo.setCurrentText(DEFAULT_THEME)
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)
        load_row.addWidget(self.theme_combo)
        self.settings_toggle_button = QPushButton("Hide setup options")
        self.settings_toggle_button.setCheckable(True)
        self.settings_toggle_button.setToolTip(
            "Hides the stem/tempo/count-in setup controls below so the tab view "
            "has more room -- nothing you've set is lost, just out of sight."
        )
        self.settings_toggle_button.toggled.connect(self._on_settings_toggle)
        load_row.addWidget(self.settings_toggle_button)
        layout.addLayout(load_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate
        self.progress_bar.hide()
        self.status_label = QLabel("")
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)

        self.split_guitar_checkbox = ToggleSwitch(
            "Split guitar into lead/rhythm (experimental -- best-effort stereo split, "
            "quality depends on how the song is panned)"
        )
        self.split_guitar_checkbox.toggled.connect(self._on_split_guitar_toggled)
        self.split_guitar_checkbox.toggled.connect(self._schedule_rebuild)
        layout.addWidget(self.split_guitar_checkbox)

        self.stems_group = QGroupBox("Mute stems you'll play yourself")
        self.stems_layout = QHBoxLayout(self.stems_group)
        self.stems_layout.setSpacing(16)
        self.stem_checkboxes: dict[str, ToggleSwitch] = {}
        self._rebuild_stem_checkboxes()
        layout.addWidget(self.stems_group)

        self.beat_group = QGroupBox("Tempo / downbeat")
        beat_layout = QHBoxLayout(self.beat_group)
        beat_layout.setSpacing(10)
        beat_layout.addWidget(QLabel("BPM:"))
        self.bpm_spin = QDoubleSpinBox()
        self.bpm_spin.setRange(20.0, 300.0)
        self.bpm_spin.setDecimals(1)
        self.bpm_spin.valueChanged.connect(self._schedule_rebuild)
        beat_layout.addWidget(self.bpm_spin)
        beat_layout.addWidget(QLabel("Offset (s):"))
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(0.0, 600.0)
        self.offset_spin.setDecimals(3)
        self.offset_spin.setSingleStep(0.01)
        self.offset_spin.valueChanged.connect(self._schedule_rebuild)
        beat_layout.addWidget(self.offset_spin)
        beat_layout.addWidget(QLabel("Time sig:"))
        self.time_sig_spin = QSpinBox()
        self.time_sig_spin.setRange(2, 12)
        self.time_sig_spin.setValue(DEFAULT_TIME_SIGNATURE)
        self.time_sig_spin.valueChanged.connect(self._schedule_rebuild)
        beat_layout.addWidget(self.time_sig_spin)
        self.detect_button = QPushButton("Re-detect")
        self.detect_button.clicked.connect(self._on_detect_clicked)
        beat_layout.addWidget(self.detect_button)
        layout.addWidget(self.beat_group)

        self.export_group = QGroupBox("Count-in / click / bar")
        export_layout = QHBoxLayout(self.export_group)
        export_layout.setSpacing(10)
        export_layout.addWidget(QLabel("Count-in beats:"))
        self.count_in_spin = QSpinBox()
        self.count_in_spin.setRange(0, 8)
        self.count_in_spin.setValue(4)
        self.count_in_spin.valueChanged.connect(self._schedule_rebuild)
        export_layout.addWidget(self.count_in_spin)
        export_layout.addWidget(QLabel("Click:"))
        self.click_combo = QComboBox()
        self.click_combo.addItems(CLICK_MODES)
        self.click_combo.setCurrentText("fixed")
        self.click_combo.currentTextChanged.connect(self._schedule_rebuild)
        self.click_combo.currentTextChanged.connect(self._on_click_mode_changed)
        export_layout.addWidget(self.click_combo)
        export_layout.addWidget(QLabel("Start bar:"))
        self.start_bar_spin = QSpinBox()
        self.start_bar_spin.setRange(1, 9999)
        self.start_bar_spin.setValue(1)
        self.start_bar_spin.valueChanged.connect(self._schedule_rebuild)
        export_layout.addWidget(self.start_bar_spin)
        export_layout.addWidget(QLabel("Export as:"))
        self.export_mode_combo = QComboBox()
        self.export_mode_combo.addItems(["Single mixed file", "Separate tracks"])
        export_layout.addWidget(self.export_mode_combo)
        export_layout.addWidget(QLabel("Speed:"))
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.25, 1.5)
        self.speed_spin.setSingleStep(0.05)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSuffix("x")
        self.speed_spin.setToolTip(
            "Playback speed, pitch preserved (phase-vocoder time-stretch). The mix "
            "rebuilds itself shortly after you stop changing this -- no button to "
            "press. Quality degrades the further this is from 1.0x, most noticeably "
            "below ~0.5x."
        )
        self.speed_spin.valueChanged.connect(self._schedule_rebuild)
        export_layout.addWidget(self.speed_spin)
        layout.addWidget(self.export_group)

        self.action_row_widget = QWidget()
        action_row = QHBoxLayout(self.action_row_widget)
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(10)
        self.export_button = QPushButton("Export WAV...")
        self.export_button.clicked.connect(self._on_export_clicked)
        self.export_button.setProperty("accent", True)
        action_row.addWidget(self.export_button)
        layout.addWidget(self.action_row_widget)

        transport_group = QGroupBox("Playback")
        transport_layout = QVBoxLayout(transport_group)
        transport_layout.setSpacing(10)
        controls_row = QHBoxLayout()
        controls_row.setSpacing(10)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self._on_play_clicked)
        self.play_button.setProperty("accent", True)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._on_stop_clicked)
        self.time_label = QLabel("0:00 / 0:00")
        controls_row.addWidget(self.play_button)
        controls_row.addWidget(self.stop_button)
        controls_row.addWidget(self.time_label, stretch=1)
        controls_row.addWidget(QLabel("Volume:"))
        self.volume_slider = QSlider()
        self.volume_slider.setOrientation(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(80)
        self.volume_slider.setFixedWidth(100)
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        self.mixer.set_volume(0.8)
        controls_row.addWidget(self.volume_slider)
        transport_layout.addLayout(controls_row)

        self.seek_slider = QSlider()
        self.seek_slider.setOrientation(Qt.Orientation.Horizontal)
        self.seek_slider.sliderMoved.connect(self._on_seek_moved)
        transport_layout.addWidget(self.seek_slider)

        loop_row = QHBoxLayout()
        loop_row.setSpacing(10)
        self.loop_checkbox = ToggleSwitch("Loop measures")
        self.loop_checkbox.setEnabled(False)
        self.loop_checkbox.setToolTip(
            "Needs a loaded Guitar Pro tab -- bar numbers below match the tab's own "
            "measure numbers, not the Start bar field above."
        )
        self.loop_checkbox.toggled.connect(self._on_loop_settings_changed)
        loop_row.addWidget(self.loop_checkbox)
        loop_row.addWidget(QLabel("From:"))
        self.loop_from_spin = QSpinBox()
        self.loop_from_spin.setRange(1, 1)
        self.loop_from_spin.setEnabled(False)
        self.loop_from_spin.valueChanged.connect(self._on_loop_settings_changed)
        loop_row.addWidget(self.loop_from_spin)
        loop_row.addWidget(QLabel("to:"))
        self.loop_to_spin = QSpinBox()
        self.loop_to_spin.setRange(1, 1)
        self.loop_to_spin.setEnabled(False)
        self.loop_to_spin.valueChanged.connect(self._on_loop_settings_changed)
        loop_row.addWidget(self.loop_to_spin)
        loop_row.addStretch(1)
        transport_layout.addLayout(loop_row)

        layout.addWidget(transport_group)

        tab_group = QGroupBox("Tab sync (experimental -- Guitar Pro files only)")
        tab_layout = QVBoxLayout(tab_group)
        tab_layout.setSpacing(10)
        tab_load_row = QHBoxLayout()
        tab_load_row.setSpacing(10)
        self.load_tab_button = QPushButton("Load Tab File...")
        self.load_tab_button.clicked.connect(self._on_load_tab_clicked)
        self.load_songsterr_button = QPushButton("Load from Songsterr...")
        self.load_songsterr_button.setToolTip(
            "Paste a Songsterr tab page link -- fetches its note data and converts "
            "it to a Guitar Pro file, same as picking one from disk."
        )
        self.load_songsterr_button.clicked.connect(self._on_load_songsterr_clicked)
        self.tab_label = QLabel("No tab loaded.")
        tab_load_row.addWidget(self.load_tab_button)
        tab_load_row.addWidget(self.load_songsterr_button)
        tab_load_row.addWidget(self.tab_label, stretch=1)
        tab_load_row.addWidget(QLabel("Track:"))
        self.tab_track_combo = QComboBox()
        self.tab_track_combo.setEnabled(False)
        self.tab_track_combo.setToolTip(
            "A Guitar Pro file often transcribes every instrument as its own track "
            "(e.g. both guitars, bass, drums) -- only one is shown/played at a time."
        )
        self.tab_track_combo.currentIndexChanged.connect(self._on_tab_track_changed)
        tab_load_row.addWidget(self.tab_track_combo)
        tab_load_row.addWidget(QLabel("Manual offset (s):"))
        self.tab_offset_spin = QDoubleSpinBox()
        self.tab_offset_spin.setRange(-60.0, 60.0)
        self.tab_offset_spin.setDecimals(2)
        self.tab_offset_spin.setSingleStep(0.1)
        self.tab_offset_spin.setToolTip(
            "Nudge the tab if it's early or late relative to the song -- positive "
            "delays the tab, negative advances it. Needed when the tab's own "
            "notation doesn't start exactly at the song's first sound."
        )
        self.tab_offset_spin.valueChanged.connect(self._on_tab_offset_changed)
        self.tab_offset_spin.valueChanged.connect(self._schedule_rebuild)
        tab_load_row.addWidget(self.tab_offset_spin)
        self.auto_offset_button = QPushButton("Auto-detect offset")
        self.auto_offset_button.setProperty("accent", True)
        self.auto_offset_button.setToolTip(
            "Analyze the song's audio against the tab's own note rhythm to suggest "
            "a starting offset -- always double-check it by ear/eye afterward, "
            "especially on a part with a very steady, rest-free rhythm."
        )
        self.auto_offset_button.setEnabled(False)
        self.auto_offset_button.clicked.connect(self._on_auto_detect_offset_clicked)
        tab_load_row.addWidget(self.auto_offset_button)
        self.fullscreen_tab_button = QPushButton("⛶ Fullscreen tab")
        self.fullscreen_tab_button.setCheckable(True)
        self.fullscreen_tab_button.setToolTip(
            "Hide the setup controls and fill the window with the tab view -- "
            "press again (or Esc) to go back to normal."
        )
        self.fullscreen_tab_button.toggled.connect(self._on_fullscreen_tab_toggled)
        tab_load_row.addWidget(self.fullscreen_tab_button)
        tab_layout.addLayout(tab_load_row)

        self.tab_audio_toggle = ToggleSwitch("Play tab's MIDI audio (instead of the song)")
        self.tab_audio_toggle.setEnabled(False)
        self.tab_audio_toggle.setToolTip(
            "Hear the tab's own notated pitches, synthesized from the Guitar Pro file "
            "itself, instead of the separated song audio -- useful to check exact "
            "notes/timing without needing a clean stem. Pauses the song while on. "
            "Seek by clicking a note on the tab; the seek bar/loop controls above "
            "are not wired to this mode."
        )
        self.tab_audio_toggle.toggled.connect(self._on_tab_audio_mode_toggled)
        tab_layout.addWidget(self.tab_audio_toggle)

        self.tab_view = TabSyncView()
        self.tab_view.setMinimumHeight(260)
        tab_layout.addWidget(self.tab_view)
        layout.addWidget(tab_group, stretch=1)

        # Wrapped in a QScrollArea rather than set directly as the central
        # widget -- this window has a lot of stacked group boxes (and keeps
        # growing them), so on a smaller screen or a shrunk window the
        # content used to just get clipped with no way to reach the rest of
        # it. setWidgetResizable makes `root` fill the viewport's width and
        # grow vertically as needed, with a scrollbar appearing only once
        # it's taller than the visible area.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        self.setMinimumSize(560, 400)
        # tab_view's own initial dark/light sync happens on its loadFinished
        # (see ui/tab_view_widget.py::TabSyncView), not here -- its page
        # loads asynchronously, so calling set_dark_mode this early would be
        # a silent no-op.
        apply_theme(self, DEFAULT_THEME)

    def _on_theme_changed(self, theme_name: str):
        apply_theme(self, theme_name)
        self.tab_view.set_dark_mode(is_dark_theme(theme_name))

    # -- stem checkboxes ----------------------------------------------------

    def _rebuild_stem_checkboxes(self):
        """Rebuild the mute checkboxes for the current --split-guitar state.
        Resets any mute selection -- simpler than trying to carry a
        'guitar' choice over to 'lead_guitar'/'rhythm_guitar' or back.
        """
        for box in self.stem_checkboxes.values():
            self.stems_layout.removeWidget(box)
            box.deleteLater()
        self.stem_checkboxes.clear()

        song_loaded = self.beat_info is not None
        for name in active_stem_names(self.split_guitar_checkbox.isChecked()):
            box = ToggleSwitch(name.replace("_", " ").title())
            box.setEnabled(song_loaded)
            # Instant, no rebuild -- muting is purely a playback-time gain
            # on the already-aligned tracks the live mixer is holding.
            box.toggled.connect(lambda muted, n=name: self.mixer.set_muted(n, muted))
            self.stems_layout.addWidget(box)
            self.stem_checkboxes[name] = box

    def _on_split_guitar_toggled(self, _checked: bool):
        self._rebuild_stem_checkboxes()

    # -- tab sync -------------------------------------------------------

    def _on_load_tab_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Guitar Pro tab", "", "Guitar Pro files (*.gp *.gp3 *.gp4 *.gp5 *.gpx)"
        )
        if not path:
            return
        self._start_loading_tab(Path(path))

    def _on_load_songsterr_clicked(self):
        url, ok = QInputDialog.getText(
            self, "Load from Songsterr", "Songsterr tab page link:",
            QLineEdit.EchoMode.Normal, "",
        )
        url = url.strip()
        if not ok or not url:
            return
        self._run_worker(
            fetch_songsterr_tab, url,
            status="Fetching tab data from Songsterr...",
            on_success=self._on_songsterr_fetched,
        )

    def _on_songsterr_fetched(self, payload: dict):
        # The actual conversion (building a Guitar Pro score from this raw
        # data and exporting it) runs in the tab view's own page, not here --
        # see TabSyncView.convert_songsterr_to_gp7 for why.
        self.status_label.setText("Converting to Guitar Pro format...")
        meta = payload.get("meta") or {}
        self.tab_view.convert_songsterr_to_gp7(
            payload, lambda result_json: self._on_songsterr_converted(result_json, meta)
        )

    def _on_songsterr_converted(self, result_json, meta: dict):
        try:
            result = json.loads(result_json) if isinstance(result_json, str) else {}
        except ValueError:
            result = {}
        error = result.get("error")
        if error:
            QMessageBox.critical(self, "Error", f"Couldn't convert this Songsterr tab:\n{error}")
            self.status_label.setText("Error converting Songsterr tab.")
            return
        encoded = result.get("base64")
        if not encoded:
            QMessageBox.critical(self, "Error", "Songsterr conversion returned no data.")
            self.status_label.setText("Error converting Songsterr tab.")
            return
        DEFAULT_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        title = meta.get("title") or "songsterr-tab"
        name = f"{meta['artist']} - {title}" if meta.get("artist") else title
        out_path = DEFAULT_DOWNLOAD_DIR / f"{_sanitize_filename(name)}.gp"
        out_path.write_bytes(base64.b64decode(encoded))
        self._start_loading_tab(out_path)

    def _start_loading_tab(self, path: Path):
        """Shared tail of both load paths (a local file picked via
        _on_load_tab_clicked, or a .gp file just converted from a Songsterr
        link via _on_load_songsterr_clicked) -- from here on it makes no
        difference where the file came from.
        """
        self.tab_path = path
        self.tab_label.setText(self.tab_path.name)
        self._tab_metronome_beats = None
        self._tab_first_tempo = None
        self._tab_note_onsets_sec = None
        self.auto_offset_button.setEnabled(False)
        self.loop_checkbox.setEnabled(False)
        self.loop_checkbox.setChecked(False)
        self.loop_from_spin.setEnabled(False)
        self.loop_to_spin.setEnabled(False)
        self._loop_bounds_ms = None
        self.tab_audio_toggle.setEnabled(False)
        self.tab_audio_toggle.setChecked(False)
        self._auto_offset_triggered_for = None
        self.tab_track_combo.blockSignals(True)
        self.tab_track_combo.clear()
        self.tab_track_combo.blockSignals(False)
        self.tab_track_combo.setEnabled(False)
        self.tab_view.load_tab_file(self.tab_path)
        self._tab_loaded_at = time.monotonic()
        self._apply_tab_sync_offset()
        self.status_label.setText("Loading tab tempo data...")
        self.tab_view.compute_tab_metronome_data(self._on_tab_metronome_data_ready)

    def _apply_tab_metronome_data(self, data):
        """The part of a tab-metronome-data response that matters regardless
        of whether this is the tab's first load or a refresh after switching
        tracks (_on_tab_track_changed) -- the beat grid is score-wide and
        doesn't change per track, but onsets (and so note-snapping,
        click-mode "tab", and Auto-detect offset) are specific to whichever
        track is currently selected.
        """
        self._tab_metronome_beats = [(t / 1000.0, bool(is_downbeat)) for t, is_downbeat in data["beats"]]
        self._tab_first_tempo = float(data["firstTempo"]) if data.get("firstTempo") else None
        onsets = data.get("onsets") or []
        self._tab_note_onsets_sec = [t / 1000.0 for t in onsets]
        self.auto_offset_button.setEnabled(len(self._tab_note_onsets_sec) >= 2 and self.sep_result is not None)

    def _on_tab_track_changed(self, combo_index: int):
        """A Guitar Pro file routinely transcribes every instrument in the
        song as its own track (confirmed on real files: one had 6 -- two
        guitars, two solo parts, bass, drums; another had 8, including
        strings/choir/orchestra) -- user: "are all the instruments in the
        tab file for the midi?" (no, only whichever one's selected here is
        shown or played). Re-requests the tab's metronome data afterward so
        note-snapping/click-mode "tab"/a future Auto-detect offset run all
        reflect the newly selected track's own onsets, not the first
        track's -- but deliberately doesn't touch the loop-bar range or
        Click mode, since the underlying bar/beat grid is shared across
        every track in the file and switching tracks shouldn't reset those.
        """
        if combo_index < 0:
            return
        track_index = self.tab_track_combo.itemData(combo_index)
        if track_index is None:
            return
        self.tab_view.select_track(track_index)
        self.status_label.setText(f"Switched to track: {self.tab_track_combo.itemText(combo_index)}")
        self.tab_view.compute_tab_metronome_data(self._apply_tab_metronome_data)

    def _on_tab_metronome_data_ready(self, data):
        if not data:
            self.status_label.setText(
                "Couldn't read tempo data from the tab -- 'tab' click mode won't be available for it."
            )
            return
        self._apply_tab_metronome_data(data)

        tracks = data.get("tracks") or []
        self.tab_track_combo.blockSignals(True)
        self.tab_track_combo.clear()
        for t in tracks:
            self.tab_track_combo.addItem(t["name"], t["index"])
        if tracks:
            selected_index = data.get("selectedTrackIndex", 0)
            combo_pos = next(
                (i for i in range(self.tab_track_combo.count()) if self.tab_track_combo.itemData(i) == selected_index),
                0,
            )
            self.tab_track_combo.setCurrentIndex(combo_pos)
        self.tab_track_combo.blockSignals(False)
        self.tab_track_combo.setEnabled(len(tracks) > 1)

        num_bars = sum(1 for _t, is_downbeat in self._tab_metronome_beats if is_downbeat)
        if num_bars > 0:
            self.loop_checkbox.setEnabled(True)
            self.loop_from_spin.setEnabled(True)
            self.loop_to_spin.setEnabled(True)
            self.loop_from_spin.setRange(1, num_bars)
            self.loop_to_spin.setRange(1, num_bars)
            self.loop_to_spin.setValue(num_bars)
        self.tab_audio_toggle.setEnabled(True)
        # A tab gives us its own real tempo map (including tempo changes the
        # song-only detector can't see), so once one's loaded it's always the
        # better source for the metronome -- switch to it automatically
        # instead of leaving the user on "fixed"/"follow" by default.
        self.click_combo.setCurrentText("tab")
        self.status_label.setText(
            "Tab tempo data loaded -- Click set to 'tab' so the metronome follows the tab's own tempo."
        )
        self._maybe_auto_detect_offset()

    def _maybe_auto_detect_offset(self):
        """Runs the same estimate "Auto-detect offset" runs manually, but on
        its own -- once both the song's separated and the tab's note onsets
        are known -- so the Manual offset field is pre-filled without the
        user needing to find and press that button themselves. Fires once
        per (song, tab) pairing; re-loading either resets the guard in
        _on_load_clicked/_on_load_tab_clicked.
        """
        if self.sep_result is None or not self._tab_note_onsets_sec or len(self._tab_note_onsets_sec) < 2:
            return
        key = (self.song_path, self.tab_path)
        if self._auto_offset_triggered_for == key:
            return
        self._auto_offset_triggered_for = key
        self._auto_offset_is_automatic = True
        self._run_worker(
            _estimate_tab_offset_from_file, self.sep_result.stems["guitar"], self._tab_note_onsets_sec,
            status="Auto-aligning the tab to the song...",
            on_success=self._on_auto_offset_ready,
        )

    def _on_auto_detect_offset_clicked(self):
        if self.sep_result is None or not self._tab_note_onsets_sec:
            return
        self._auto_offset_triggered_for = (self.song_path, self.tab_path)
        self._auto_offset_is_automatic = False
        self._run_worker(
            _estimate_tab_offset_from_file, self.sep_result.stems["guitar"], self._tab_note_onsets_sec,
            status="Analyzing the separated guitar stem against the tab's rhythm...",
            on_success=self._on_auto_offset_ready,
        )

    # Below this, the automatic background run (_maybe_auto_detect_offset)
    # won't silently overwrite Manual offset -- confirmed on a real song
    # (a fast, steady palm-muted intro with no rests for a long stretch)
    # where the coarse whole-song correlation found essentially no real
    # signal at all (confidence 0.01, scores for every candidate offset
    # within noise of each other) and landed on +25.59s, nowhere near the
    # true alignment. A user who never asked for auto-detection shouldn't
    # have Manual offset silently jump to a number like that.
    _AUTO_APPLY_CONFIDENCE_MIN = 0.3

    def _on_auto_offset_ready(self, result: tuple[float, float]):
        offset, confidence = result
        if self._auto_offset_is_automatic and confidence < self._AUTO_APPLY_CONFIDENCE_MIN:
            self.status_label.setText(
                f"Couldn't confidently auto-align the tab to the song (confidence {confidence:.2f}) -- "
                "this section's rhythm may be too repetitive/steady to tell apart. Manual offset left "
                "as-is; set it by ear (watch the tab cursor against playback), or press 'Auto-detect "
                "offset' yourself to see its best guess anyway."
            )
            return
        self.tab_offset_spin.setValue(offset)
        if confidence >= 0.5:
            confidence_note = "looks like a confident match"
        elif confidence >= 0.2:
            confidence_note = "a plausible match, but check it by eye/ear"
        else:
            confidence_note = "low confidence -- this section may be too repetitive/steady to auto-align reliably"
        self.status_label.setText(
            f"Auto-detected offset {offset:+.2f}s ({confidence_note}, confidence {confidence:.2f})."
        )

    def _tab_click_events_for_build(self) -> list[tuple[float, bool]]:
        """Converts the tab's own (raw, unshifted) beat/accent pairs into the
        song's own old-timeline seconds, using the current Manual offset --
        see `_apply_tab_sync_offset` for the matching audio-side math.
        """
        if self._tab_metronome_beats is None:
            raise ValueError(
                "Click mode 'tab' needs a loaded Guitar Pro tab -- use Load Tab File first."
            )
        nudge_sec = self.tab_offset_spin.value()
        return [(t + nudge_sec, is_downbeat) for t, is_downbeat in self._tab_metronome_beats]

    def _tab_tempo_at(self, tab_click_events: list[tuple[float, bool]], playback_start_sec: float) -> float:
        """Local BPM at `playback_start_sec`'s position in the tab's own beat
        grid -- used for the count-in's tempo so it matches whichever section
        --start-bar actually lands in, rather than always the tab's very
        first bar (a different, possibly much slower/faster tempo entirely,
        on a song with real tempo changes -- confirmed on a real tab that
        alternates 215/115 BPM across its bars).
        """
        times = [t for t, _ in tab_click_events]
        if len(times) < 2:
            return self._tab_first_tempo or 120.0
        idx = next((i for i, t in enumerate(times) if t >= playback_start_sec), len(times) - 1)
        idx = min(idx, len(times) - 2)
        interval = times[idx + 1] - times[idx]
        return 60.0 / interval if interval > 0 else (self._tab_first_tempo or 120.0)

    def _tab_anchor_offset(
        self, tab_click_events: list[tuple[float, bool]], playback_start_sec: float, downbeat_offset_sec: float
    ) -> float:
        """For 'tab' click mode with no --start-bar trim, the count-in should
        resolve into the tab's own first beat, not the *detected* downbeat
        (which can sit many seconds later, e.g. past a slow intro detection
        couldn't track) -- otherwise the count-in duration is too short to
        reach that far-off point, clamps to start immediately, and ends up
        overlapping/"doubling up" with the song's own early tab clicks
        instead of playing cleanly before them.
        """
        if playback_start_sec <= 0.0 and tab_click_events:
            return tab_click_events[0][0]
        return downbeat_offset_sec

    def _apply_tab_sync_offset(self):
        """(song-start-in-output + manual nudge) is what the tab's own time
        zero should map to -- see `_song_start_in_output_sec` for why this
        isn't the detected downbeat.
        """
        base_ms = self._song_start_in_output_sec * 1000.0
        nudge_ms = self.tab_offset_spin.value() * 1000.0
        self.tab_view.set_sync_offset_ms(base_ms + nudge_ms)

    def _on_tab_offset_changed(self, _value: float):
        self._apply_tab_sync_offset()
        self._recompute_loop_bounds()

    def _on_tab_audio_mode_toggled(self, enabled: bool):
        """Switches the tab view between visualizing the real song (Python
        drives timing) and playing alphaTab's own synthesized MIDI audio
        (alphaTab drives its own timing) -- user: "can we intregrate midi
        audio for the tabs and have a toggle switch", confirmed as a
        replace-the-song-audio toggle. The two audio sources never play at
        once: entering this mode pauses the real mixer; leaving it pauses
        whatever alphaTab was doing.
        """
        self._tab_audio_mode = enabled
        self._tab_audio_playing = False
        self.play_button.setText("Play")
        self._transport_timer.stop()
        if enabled:
            self.mixer.pause()
            self.tab_view.set_tab_audio_mode(True)
            self.tab_view.set_tab_audio_volume(self.volume_slider.value() / 100.0)
            self.tab_view.get_tab_audio_duration_ms(self._on_tab_audio_duration)
        else:
            self.tab_view.tab_audio_stop()
            self.tab_view.set_tab_audio_mode(False)
            self.tab_view.set_playing(False)
        self._on_transport_tick()

    def _on_tab_audio_position(self, position_ms):
        position_ms = position_ms or 0.0
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(int(position_ms))
        self.seek_slider.blockSignals(False)
        self.time_label.setText(f"{_fmt_ms(int(position_ms))} / {_fmt_ms(int(self._tab_audio_duration_ms))}")
        # alphaTab pauses itself in place once the MIDI playback reaches the
        # end (see the playerFinished handler in ui/tab_view/index.html) --
        # this just keeps Python's own Play/Pause button and transport timer
        # in sync with that, the same way _on_song_finished does for the
        # real-song path.
        if (
            self._tab_audio_playing
            and self._tab_audio_duration_ms > 0
            and position_ms >= self._tab_audio_duration_ms
        ):
            self._tab_audio_playing = False
            self.play_button.setText("Play")
            self._transport_timer.stop()

    def _on_tab_audio_finished(self, finished):
        """Primary end-of-playback signal for tab-audio mode -- see
        TabSyncView.get_tab_audio_finished for why this, not the position/
        duration comparison in _on_tab_audio_position above, is the one
        that's actually reliable here.
        """
        if finished and self._tab_audio_playing:
            self._tab_audio_playing = False
            self.play_button.setText("Play")
            self._transport_timer.stop()

    def _on_tab_audio_duration(self, duration_ms):
        self._tab_audio_duration_ms = duration_ms or 0.0
        self.seek_slider.setRange(0, int(self._tab_audio_duration_ms))

    def _on_transport_tick(self):
        """Feeds the seek slider/time label/tab-sync view from whichever
        clock currently owns playback -- the live mixer's own position
        normally, or alphaTab's own MIDI player while _tab_audio_mode is on
        (see _on_tab_audio_mode_toggled). Runs while playing, and once more
        after any explicit seek/stop so the UI reflects it immediately.
        Looping is enforced sample-accurately inside the mixer itself (see
        StemMixerEngine.render_frames) and isn't available in tab-audio mode
        (alphaTab's own click-to-seek on a note is the way to jump around
        there instead).
        """
        if self._tab_audio_mode:
            self.tab_view.get_tab_audio_position_ms(self._on_tab_audio_position)
            self.tab_view.get_tab_audio_finished(self._on_tab_audio_finished)
            return
        position_ms = self.mixer.position_ms()
        duration_ms = self.mixer.duration_ms()
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(int(position_ms))
        self.seek_slider.blockSignals(False)
        self.time_label.setText(f"{_fmt_ms(int(position_ms))} / {_fmt_ms(int(duration_ms))}")
        self.tab_view.update_position_ms(position_ms)
        # The mixer has nothing left to render past the end (render_frames
        # just holds position there, outputting silence) -- left alone,
        # that meant playback stayed nominally "playing" forever in silence,
        # and the only way out was pressing Stop, which rewinds to 0. Pause
        # in place instead, once, the moment the real end is reached --
        # skipped while looping, since reaching the loop's own end there is
        # supposed to wrap, not stop.
        if (
            self.mixer.is_playing()
            and not self.loop_checkbox.isChecked()
            and duration_ms > 0
            and position_ms >= duration_ms
        ):
            self._on_song_finished()

    def _on_song_finished(self):
        self.mixer.pause()
        self.play_button.setText("Play")
        self._transport_timer.stop()
        self.tab_view.set_playing(False)

    # -- looping --------------------------------------------------------

    def _tab_bar_output_time_sec(self, bar_number: int) -> float:
        """Where the start of the tab's `bar_number`-th measure (1-based,
        matching the numbers printed above the tab view) lands in the real
        (possibly speed-stretched) output timeline -- the same tab-time ->
        output-time mapping `_apply_tab_sync_offset` uses for the visual
        cursor, just solved for a bar boundary instead of fed continuously.
        """
        downbeats = [t for t, is_downbeat in self._tab_metronome_beats if is_downbeat]
        tab_time = downbeats[bar_number - 1]
        return self._tab_time_sec_to_output_sec(tab_time)

    def _tab_time_sec_to_output_sec(self, tab_time_sec: float) -> float:
        """Same tab-time -> output-time mapping as `_tab_bar_output_time_sec`,
        generalized to an arbitrary tab-time instead of only a bar's own
        downbeat -- used for click-to-seek and drag-to-loop, where alphaTab
        hands back an arbitrary clicked/dragged position, not a bar number.
        """
        original_output_time = tab_time_sec + self.tab_offset_spin.value() + self._song_start_in_output_sec
        return original_output_time / self._last_build_speed

    def _on_tab_interaction_tick(self):
        """Polls for a pending click-to-seek or drag-to-loop-range request
        from the tab view (see TabSyncView.get_pending_seek_request_ms /
        get_pending_loop_range_ms) and applies it to the real player. Runs
        regardless of play state -- see the timer's own setup comment.
        """
        if self._tab_metronome_beats is None:
            return  # no tab loaded -- nothing to poll for yet
        self.tab_view.get_pending_seek_request_ms(self._on_pending_seek_request)
        self.tab_view.get_pending_loop_range_ms(self._on_pending_loop_range)

    def _on_pending_seek_request(self, tab_time_ms):
        if tab_time_ms is None:
            return
        if time.monotonic() - self._tab_loaded_at < 1.0:
            return  # alphaTab's own startup seekTo(~0) -- see _tab_loaded_at's comment
        output_sec = self._tab_time_sec_to_output_sec(tab_time_ms / 1000.0)
        output_ms = max(0, int(round(output_sec * 1000)))
        self.mixer.seek_ms(output_ms)
        self._on_transport_tick()

    def _on_pending_loop_range(self, range_ms):
        if range_ms is None:
            return
        start_sec = self._tab_time_sec_to_output_sec(range_ms["startGpMs"] / 1000.0)
        end_sec = self._tab_time_sec_to_output_sec(range_ms["endGpMs"] / 1000.0)
        start_ms = max(0, int(round(start_sec * 1000)))
        end_ms = max(start_ms + 1, int(round(end_sec * 1000)))
        if not self.loop_checkbox.isChecked():
            self.loop_checkbox.setChecked(True)  # may itself recompute _loop_bounds_ms from the (stale) bar spin boxes
        self._loop_bounds_ms = (start_ms, end_ms)  # the drag's own precise bounds always win over that recompute
        self.mixer.set_loop_bounds_ms(self._loop_bounds_ms)
        # The checkbox's own checked-fill doesn't redraw when toggled this way
        # (confirmed live: isChecked() reads True correctly on every later
        # poll, and the loop is genuinely enforced, but the drawn indicator
        # stays showing unchecked regardless -- tried unpolish/polish/update,
        # a deferred QTimer.singleShot repaint, and a full apply_theme()
        # reapplication, none of which fixed it; a real but unexplained
        # Qt/QSS quirk specific to toggling this one checkbox from inside a
        # runJavaScript callback, not a functional bug). Surfacing the loop
        # range here too, where a plain label update is guaranteed to
        # actually redraw, so the user has a reliable way to see a
        # drag-selection took effect either way.
        self.status_label.setText(
            f"Looping {start_ms / 1000:.2f}s-{end_ms / 1000:.2f}s (drag-selected on the tab)."
        )

    def _on_loop_settings_changed(self, *_args):
        if self.loop_from_spin.value() > self.loop_to_spin.value():
            self.loop_to_spin.setValue(self.loop_from_spin.value())
        self._recompute_loop_bounds()

    def _recompute_loop_bounds(self):
        if not self.loop_checkbox.isChecked() or not self._tab_metronome_beats:
            self._loop_bounds_ms = None
            self.mixer.set_loop_bounds_ms(None)
            return
        num_bars = sum(1 for _t, is_downbeat in self._tab_metronome_beats if is_downbeat)
        if num_bars == 0:
            self._loop_bounds_ms = None
            self.mixer.set_loop_bounds_ms(None)
            return
        from_bar = max(1, min(self.loop_from_spin.value(), num_bars))
        to_bar = max(from_bar, min(self.loop_to_spin.value(), num_bars))
        start_sec = self._tab_bar_output_time_sec(from_bar)
        if to_bar < num_bars:
            end_sec = self._tab_bar_output_time_sec(to_bar + 1)
        else:
            duration_ms = self.mixer.duration_ms()
            end_sec = duration_ms / 1000.0 if duration_ms > 0 else start_sec + 1.0
        start_ms = max(0, int(round(start_sec * 1000)))
        end_ms = max(start_ms + 1, int(round(end_sec * 1000)))
        self._loop_bounds_ms = (start_ms, end_ms)
        self.mixer.set_loop_bounds_ms(self._loop_bounds_ms)

    # -- loading / detection -------------------------------------------------

    def _on_load_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load song", "", "Audio files (*.mp3 *.wav *.flac *.m4a)"
        )
        if not path:
            return
        self._start_loading_song(Path(path))

    def _on_load_youtube_clicked(self):
        url, ok = QInputDialog.getText(
            self, "Load from YouTube", "YouTube (or other yt-dlp supported site) link:",
            QLineEdit.EchoMode.Normal, "",
        )
        url = url.strip()
        if not ok or not url:
            return
        self._run_worker(
            download_youtube_audio, url,
            status="Downloading audio from YouTube...",
            on_success=self._start_loading_song,
        )

    def _start_loading_song(self, path: Path):
        """Shared tail of both load paths (a local file picked via
        _on_load_clicked, or an MP3 yt-dlp just downloaded via
        _on_load_youtube_clicked) -- from here on it makes no difference
        where the audio came from.
        """
        self.song_path = path
        self.song_label.setText(self.song_path.name)
        self._loaded_stems_cache = {}
        self._aligned_tracks = None
        self._aligned_click = None
        self._aligned_samplerate = None
        self._auto_offset_triggered_for = None
        self._run_worker(
            run_separate, self.song_path, DEFAULT_CACHE_DIR,
            status="Separating stems (first run can take a minute)...",
            on_success=self._on_separated,
        )

    def _on_separated(self, result: SeparationResult):
        self.sep_result = result
        self.song_cache_dir = result.stems["drums"].parent
        if self._tab_note_onsets_sec is not None and len(self._tab_note_onsets_sec) >= 2:
            self.auto_offset_button.setEnabled(True)
        self._maybe_auto_detect_offset()
        self._run_worker(
            get_or_detect_beats, result.stems["drums"], self.song_cache_dir,
            time_signature=self.time_sig_spin.value(),
            status="Detecting tempo and downbeat...",
            on_success=self._on_beats_ready,
        )

    def _on_detect_clicked(self):
        if self.sep_result is None:
            return
        self._run_worker(
            detect_beats, self.sep_result.stems["drums"], self.time_sig_spin.value(),
            status="Re-detecting tempo and downbeat...",
            on_success=self._on_redetected,
        )

    def _on_redetected(self, info: BeatInfo):
        save_beats(info, self.song_cache_dir)
        self._on_beats_ready(info)

    def _on_beats_ready(self, info: BeatInfo):
        self.beat_info = info
        self.bpm_spin.setValue(info.bpm)
        self.offset_spin.setValue(info.first_downbeat)
        self.time_sig_spin.setValue(info.time_signature)
        for box in self.stem_checkboxes.values():
            box.setChecked(False)
        self._set_song_loaded(True)
        msg = f"Detected {info.bpm:g} BPM, downbeat at {info.first_downbeat:.3f}s."
        if info.tempo_drift_warning:
            msg += f" {info.tempo_drift_warning}"
        self.status_label.setText(msg)
        self._schedule_rebuild()  # first build -- stems are separated, ready to mix

    # -- build / preview / export ---------------------------------------------

    def _gather_mute_list(self) -> list[str]:
        return [name for name, box in self.stem_checkboxes.items() if box.isChecked()]

    def _detect_info(self) -> BeatInfo:
        return get_or_detect_beats(
            self.sep_result.stems["drums"], self.song_cache_dir,
            time_signature=self.time_sig_spin.value(),
            bpm_override=self.bpm_spin.value(),
            offset_override=self.offset_spin.value(),
        )

    def _timing_for(self, info: BeatInfo, song_duration: float) -> tuple[float, float]:
        """Returns (playback_start_sec, downbeat_offset_sec) for the current
        --start-bar setting, shared by both the mixed and separate-tracks
        build paths so they can never disagree on timing.

        When a tab is loaded, its own bar grid (see `_tab_metronome_beats`)
        gives every bar's real start time -- including across tempo changes
        a single detected/overridden BPM can't represent (confirmed on a
        real song that alternates 215/115 BPM throughout: a constant
        `bar_duration` guess is only ever right for the bars at that one
        tempo). That's strictly more accurate for bar navigation than the
        constant-bar-duration fallback below, regardless of which click
        mode is selected -- --start-bar picks a point in the song, which
        doesn't depend on what the click track sounds like.
        """
        start_bar = self.start_bar_spin.value()
        if start_bar <= 1:
            return 0.0, info.first_downbeat

        if self._tab_metronome_beats is not None:
            downbeats = [t for t, is_downbeat in self._tab_metronome_beats if is_downbeat]
            if start_bar > len(downbeats):
                raise ValueError(f"Start bar {start_bar} is past the tab's last bar ({len(downbeats)}).")
            playback_start_sec = downbeats[start_bar - 1] + self.tab_offset_spin.value()
        else:
            bar_duration = info.time_signature * beat_interval(info.bpm)
            playback_start_sec = info.first_downbeat + (start_bar - 1) * bar_duration

        if playback_start_sec >= song_duration:
            raise ValueError(
                f"Start bar {start_bar} is past the end of the song ({song_duration:.1f}s long)."
            )
        return playback_start_sec, 0.0

    def _build_aligned_tracks(self) -> _AlignedBuild:
        """Runs in a background worker (see _schedule_rebuild/_start_rebuild_worker)
        whenever a timeline-affecting setting changes. Produces every stem's
        own full-length aligned array -- muting never calls this, it's
        purely a playback-time gain on top of whatever this last produced
        (see LiveStemMixer.set_muted).
        """
        split_guitar = self.split_guitar_checkbox.isChecked()
        loaded = self._loaded_stems_cache.get(split_guitar)
        if loaded is None:
            loaded = load_stems(self.song_path, DEFAULT_CACHE_DIR, split_guitar=split_guitar)
            self._loaded_stems_cache[split_guitar] = loaded

        info = self._detect_info()
        any_array = next(iter(loaded.arrays.values()))
        song_duration = len(any_array) / loaded.samplerate
        playback_start_sec, downbeat_offset_sec = self._timing_for(info, song_duration)
        click_mode = self.click_combo.currentText()
        tab_click_events = self._tab_click_events_for_build() if click_mode == "tab" else None
        if click_mode == "tab":
            downbeat_offset_sec = self._tab_anchor_offset(tab_click_events, playback_start_sec, downbeat_offset_sec)

        result = build_separate_tracks(
            loaded.arrays, loaded.samplerate, info,
            click_mode=click_mode,
            count_in_beats=self.count_in_spin.value(),
            playback_start_sec=playback_start_sec,
            downbeat_offset_sec=downbeat_offset_sec,
            tab_click_events=tab_click_events,
            count_in_bpm=self._tab_tempo_at(tab_click_events, playback_start_sec) if click_mode == "tab" else None,
        )

        tracks = result.tracks
        click_track = result.click_track
        speed = self.speed_spin.value()
        if speed != 1.0:
            all_arrays = dict(tracks)
            if click_track is not None:
                all_arrays["__click__"] = click_track
            stretched = stretch_arrays_in_sync(all_arrays, speed)
            click_track = stretched.pop("__click__", None)
            tracks = stretched

        return _AlignedBuild(
            tracks=tracks,
            click_track=click_track,
            samplerate=result.samplerate,
            downbeat_in_output=result.downbeat_in_output,
            downbeat_offset_sec=downbeat_offset_sec,
            speed=speed,
        )

    def _on_settings_toggle(self, checked: bool):
        """Hides the setup group boxes (stems/tempo/count-in/export) so the
        tab view -- the only widget below them with stretch=1 in `layout` --
        expands to fill the freed space, without touching Playback or Tab
        sync (still useful while the rest is tucked away).
        """
        for widget in (
            self.split_guitar_checkbox, self.stems_group,
            self.beat_group, self.export_group, self.action_row_widget,
        ):
            widget.setVisible(not checked)
        self.settings_toggle_button.setText("Show setup options" if checked else "Hide setup options")

    def _on_fullscreen_tab_toggled(self, checked: bool):
        """Same hide as 'Hide setup options', plus taking over the whole
        screen -- Play/Stop, the seek bar, loop controls, and the tab's own
        load/track/offset controls stay visible since they're still useful
        mid-practice. Esc (see keyPressEvent) also exits this.
        """
        if checked:
            self._settings_hidden_before_fullscreen = self.settings_toggle_button.isChecked()
            self.settings_toggle_button.setChecked(True)
            self.settings_toggle_button.setEnabled(False)
            self.showFullScreen()
        else:
            self.showNormal()
            self.settings_toggle_button.setEnabled(True)
            self.settings_toggle_button.setChecked(self._settings_hidden_before_fullscreen)

    def _on_click_mode_changed(self, mode: str):
        """'tab' mode drives the metronome, export timing, and --start-bar
        entirely from the loaded tab's own tempo map (_tab_click_events_for_build,
        _timing_for) -- the BPM/Offset fields have no effect on any of that in
        this mode, so grey them out rather than leave a now-unused (and, for a
        song with real tempo changes a single BPM can't represent, possibly
        very wrong-looking) number on screen next to the tab's correct one.
        """
        in_tab_mode = mode == "tab"
        tooltip = (
            "Ignored in 'tab' click mode -- tempo and downbeat come from the loaded tab instead."
            if in_tab_mode else ""
        )
        for widget in (self.bpm_spin, self.offset_spin):
            widget.setEnabled(not in_tab_mode)
            widget.setToolTip(tooltip)

    def _schedule_rebuild(self, *_args):
        """Connected to every control that affects the aligned-tracks
        timeline (split-guitar, BPM/offset/time-sig, count-in, click mode,
        start bar, speed, tab offset) -- debounced so a drag or a few
        keystrokes only triggers one rebuild, not one per change.
        """
        if self.beat_info is None:
            return  # nothing separated yet -- _on_beats_ready schedules the first one
        self._rebuild_timer.start()

    def _start_rebuild_worker(self):
        if self._rebuild_worker is not None and self._rebuild_worker.isRunning():
            self._rebuild_timer.start()  # still busy -- try again shortly
            return
        self.status_label.setText("Updating mix...")
        self._rebuild_worker = Worker(self._build_aligned_tracks)
        self._rebuild_worker.succeeded.connect(self._on_aligned_tracks_ready)
        self._rebuild_worker.failed.connect(self._on_rebuild_failed)
        self._rebuild_worker.start()

    def _on_aligned_tracks_ready(self, build: _AlignedBuild):
        self._aligned_tracks = build.tracks
        self._aligned_click = build.click_track
        self._aligned_samplerate = build.samplerate
        self._song_start_in_output_sec = build.downbeat_in_output - build.downbeat_offset_sec
        self._last_build_speed = build.speed
        self.mixer.load(build.tracks, build.click_track, build.samplerate)
        for name, box in self.stem_checkboxes.items():
            self.mixer.set_muted(name, box.isChecked())
        self.seek_slider.setRange(0, int(self.mixer.duration_ms()))
        self._apply_tab_sync_offset()
        self.tab_view.set_playback_speed(self._last_build_speed)
        self._recompute_loop_bounds()
        self._on_transport_tick()
        self.status_label.setText("Ready.")

    def _on_rebuild_failed(self, message: str):
        self.status_label.setText(f"Couldn't update the mix: {message}")

    def _on_export_clicked(self):
        if self.song_path is None:
            return
        if self._aligned_tracks is None:
            QMessageBox.information(self, "Not ready", "Still building the mix -- try again in a moment.")
            return
        if self.export_mode_combo.currentText() == "Separate tracks":
            default_dir = str(DEFAULT_OUTPUT_DIR / f"{self.song_path.stem}_export")
            path = QFileDialog.getExistingDirectory(self, "Choose a folder for the separate tracks", default_dir)
            if not path:
                return
            self._run_worker(
                self._export_separate_tracks, Path(path),
                status="Exporting separate tracks...",
                on_success=self._on_exported,
            )
        else:
            default_path = DEFAULT_OUTPUT_DIR / f"{self.song_path.stem}_export.wav"
            path, _ = QFileDialog.getSaveFileName(self, "Export WAV", str(default_path), "WAV files (*.wav)")
            if not path:
                return
            self._run_worker(
                self._export_mixed_wav, Path(path),
                status="Exporting...",
                on_success=self._on_exported,
            )

    def _export_mixed_wav(self, output_path: Path) -> Path:
        """Sums the currently-unmuted aligned tracks -- the exact mix that's
        already playing -- rather than rebuilding from scratch, so an export
        always matches what you just heard.
        """
        mute_set = set(self._gather_mute_list())
        included = [name for name in self._aligned_tracks if name not in mute_set]
        if included:
            mix_arr = sum(self._aligned_tracks[name] for name in included)
        else:
            mix_arr = np.zeros_like(next(iter(self._aligned_tracks.values())))
        if self._aligned_click is not None:
            mix_arr = mix_arr + self._aligned_click
        peak = float(np.max(np.abs(mix_arr))) if mix_arr.size else 0.0
        if peak > 1.0:
            mix_arr = mix_arr / peak * 0.98
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, mix_arr, self._aligned_samplerate, subtype="PCM_24")
        return output_path

    def _export_separate_tracks(self, output_dir: Path) -> Path:
        mute_set = set(self._gather_mute_list())
        included = {name: arr for name, arr in self._aligned_tracks.items() if name not in mute_set}
        if not included:
            raise ValueError("All stems are muted -- nothing to export as separate tracks.")
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, audio in included.items():
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            out = audio / peak * 0.98 if peak > 1.0 else audio
            sf.write(output_dir / f"{name}.wav", out, self._aligned_samplerate, subtype="PCM_24")
        if self._aligned_click is not None:
            sf.write(output_dir / "click.wav", self._aligned_click, self._aligned_samplerate, subtype="PCM_24")
        return output_dir

    def _on_exported(self, path: Path):
        kind = "folder" if path.is_dir() else "file"
        self.status_label.setText(f"Exported -> {path}")
        QMessageBox.information(self, "Export complete", f"Saved to {kind}:\n{path}")

    # -- transport --------------------------------------------------------

    def _on_play_clicked(self):
        if self._tab_audio_mode:
            if self._tab_audio_playing:
                self.tab_view.tab_audio_pause()
                self._tab_audio_playing = False
                self.play_button.setText("Play")
                self._transport_timer.stop()
            else:
                self.tab_view.tab_audio_play()
                self._tab_audio_playing = True
                self.play_button.setText("Pause")
                self._transport_timer.start()
            return
        if self.mixer.is_playing():
            self.mixer.pause()
            self.play_button.setText("Play")
            self._transport_timer.stop()
            self.tab_view.set_playing(False)
        else:
            self.mixer.play()
            self.play_button.setText("Pause")
            self._transport_timer.start()
            self.tab_view.set_playing(True)

    def _on_stop_clicked(self):
        if self._tab_audio_mode:
            self.tab_view.tab_audio_stop()
            self._tab_audio_playing = False
            self.play_button.setText("Play")
            self._transport_timer.stop()
            self._on_transport_tick()
            return
        self.mixer.stop()
        self.play_button.setText("Play")
        self._transport_timer.stop()
        self.tab_view.set_playing(False)
        self._on_transport_tick()

    def _on_seek_moved(self, position_ms: int):
        if self._tab_audio_mode:
            return  # not wired for this mode -- click a note on the tab to seek instead
        self.mixer.seek_ms(position_ms)
        self._on_transport_tick()

    def _on_volume_changed(self, value: int):
        self.mixer.set_volume(value / 100.0)
        if self._tab_audio_mode:
            self.tab_view.set_tab_audio_volume(value / 100.0)

    # -- worker plumbing ----------------------------------------------------

    def _set_song_loaded(self, loaded: bool):
        for widget in (
            self.detect_button, self.export_button,
            self.bpm_spin, self.offset_spin, self.time_sig_spin,
            self.count_in_spin, self.click_combo, self.start_bar_spin,
            self.split_guitar_checkbox, self.export_mode_combo, self.tab_offset_spin,
        ):
            widget.setEnabled(loaded)
        for box in self.stem_checkboxes.values():
            box.setEnabled(loaded)

    def _set_busy(self, busy: bool, status: str = ""):
        self.progress_bar.setVisible(busy)
        self.load_button.setEnabled(not busy)
        self.load_youtube_button.setEnabled(not busy)
        self.load_songsterr_button.setEnabled(not busy)
        for widget in (self.detect_button, self.export_button):
            widget.setEnabled(not busy and self.beat_info is not None)
        if status:
            self.status_label.setText(status)

    def _run_worker(self, fn, *args, status: str, on_success, **kwargs):
        self._set_busy(True, status)
        self._worker = Worker(fn, *args, **kwargs)
        self._worker.succeeded.connect(lambda result: self._on_worker_success(result, on_success))
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_worker_success(self, result, on_success):
        self._set_busy(False)
        on_success(result)

    def _on_worker_failed(self, message: str):
        self._set_busy(False)
        QMessageBox.critical(self, "Error", message)
        self.status_label.setText(f"Error: {message}")

    def closeEvent(self, event):
        self.mixer.shutdown()
        self.tab_view.shutdown()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.fullscreen_tab_button.isChecked():
            self.fullscreen_tab_button.setChecked(False)
            return
        super().keyPressEvent(event)


def _estimate_tab_offset_from_file(guitar_stem_path: Path, tab_onset_times_sec: list[float]) -> tuple[float, float]:
    """Worker-thread entry point for "Auto-detect offset": reads the already-
    separated guitar stem (not the full mix) so the onset envelope being
    matched is specific to the guitar part the tab actually transcribes,
    not drowned out by drums/bass/vocals, then defers to
    estimate_tab_offset for the actual matching.
    """
    audio, sr = sf.read(guitar_stem_path, dtype="float32", always_2d=True)
    return estimate_tab_offset(audio[:, 0], sr, tab_onset_times_sec)


def _fmt_ms(ms: int) -> str:
    total_seconds = max(0, ms) // 1000
    return f"{total_seconds // 60}:{total_seconds % 60:02d}"


def _sanitize_filename(name: str) -> str:
    """A Songsterr title/artist can contain characters Windows filenames
    can't (e.g. a "?" in a song title) -- replace them instead of letting
    the write fail.
    """
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", name).strip()
    return cleaned or "songsterr-tab"


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
