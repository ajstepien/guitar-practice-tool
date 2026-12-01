"""App-wide Qt stylesheets (QSS).

Each theme is a "mode" (Dark/Light -- controls background/panel/text/border
colors) crossed with an "accent" (the color reserved for primary/action
buttons: Build/Preview, Export, Play, Auto-detect offset -- everything else,
sliders and other buttons, stays neutral gray on purpose, so the accent
doesn't end up everywhere). "Dark (Green)" is the original default look;
the rest are generated from the same template so every combination stays
visually consistent.

Previously "Light" was just an empty stylesheet (falling back to the native
OS look), which barely changed anything and wasn't a real second option --
it's now a proper, fully-styled light palette like the rest.

Qt's QSS is a real-but-limited CSS subset: no `text-transform`,
`letter-spacing`, `box-shadow`, or transitions, so the "modern" look below
leans on the properties it does support (background/border/radius/padding,
plus `:hover`/`:pressed`/`:focus` pseudo-states) rather than those.
"""

from PySide6.QtWidgets import QWidget


def _clamp(value: int) -> int:
    return max(0, min(255, value))


def _shade(hex_color: str, amount: float) -> str:
    """Lighten (amount > 0) or darken (amount < 0) a hex color, amount in -1..1."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    if amount >= 0:
        r = _clamp(int(r + (255 - r) * amount))
        g = _clamp(int(g + (255 - g) * amount))
        b = _clamp(int(b + (255 - b) * amount))
    else:
        r = _clamp(int(r * (1 + amount)))
        g = _clamp(int(g * (1 + amount)))
        b = _clamp(int(b * (1 + amount)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _luminance(hex_color: str) -> float:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# Mode palettes -- background/panel/text/border only. PANEL is always a bit
# lighter than BG (so group boxes read as cards that pop against the page),
# the same relationship in both modes.
_MODES = {
    "Dark": dict(
        bg="#17181a",
        panel="#26282c",
        border="#3a3d42",
        text="#e7e8ea",
        text_muted="#9a9ea3",
        section_title="#b7bbc1",
        neutral="#c6c8cb",
    ),
    "Light": dict(
        bg="#eef0f1",
        panel="#ffffff",
        border="#d7d9db",
        text="#1c1d1f",
        text_muted="#6b6f73",
        section_title="#3f4246",
        neutral="#53565a",
    ),
}

# Accent colors -- the only thing that changes per "color option". Text on
# an accent-colored button stays near-black in every case below since all
# of these are bright/mid-tone enough for it to read clearly.
_ACCENTS = {
    "Green": "#5bbd73",
    "Blue": "#4a90e2",
    "Purple": "#9b7bd8",
    "Amber": "#e0a84e",
}
_ACCENT_TEXT = "#0d1510"


def _build_stylesheet(mode: dict, accent: str) -> str:
    bg = mode["bg"]
    panel = mode["panel"]
    border = mode["border"]
    text = mode["text"]
    text_muted = mode["text_muted"]
    section_title = mode["section_title"]
    neutral = mode["neutral"]

    # Hovering a dark panel should lighten it (to stay visible against a
    # darker page); hovering a light (near-white) panel should darken it
    # instead -- lightening white further wouldn't show up at all.
    panel_hover = _shade(panel, 0.10) if _luminance(panel) < 128 else _shade(panel, -0.06)
    panel_pressed = _shade(panel, -0.10)
    accent_hover = _shade(accent, 0.12)
    accent_pressed = _shade(accent, -0.12)

    return f"""
QWidget {{
    background-color: {bg};
    color: {text};
    font-size: 13px;
}}
QGroupBox {{
    background-color: {panel};
    border: 1px solid {border};
    border-radius: 12px;
    margin-top: 14px;
    padding-top: 14px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    top: 2px;
    padding: 0 4px;
    color: {section_title};
    font-size: 13px;
    font-weight: 700;
}}
QLabel {{
    background: transparent;
}}
QScrollArea {{
    border: none;
}}
QScrollBar:vertical {{
    background: {bg};
    width: 12px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {border};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {neutral};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QPushButton {{
    background-color: {panel};
    color: {text};
    border: 1px solid {border};
    border-radius: 8px;
    padding: 7px 16px;
    font-weight: 500;
}}
QPushButton:hover {{
    border-color: {neutral};
    background-color: {panel_hover};
}}
QPushButton:pressed {{
    background-color: {panel_pressed};
}}
QPushButton:disabled {{
    color: {text_muted};
    border-color: {border};
    background-color: {panel};
}}
QPushButton[accent="true"] {{
    background-color: {accent};
    color: {_ACCENT_TEXT};
    border: none;
    font-weight: 700;
    padding: 8px 16px;
}}
QPushButton[accent="true"]:hover {{
    background-color: {accent_hover};
}}
QPushButton[accent="true"]:pressed {{
    background-color: {accent_pressed};
}}
QPushButton[accent="true"]:disabled {{
    background-color: {border};
    color: {text_muted};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {bg};
    color: {text};
    border: 1px solid {border};
    border-radius: 7px;
    padding: 4px 8px;
    selection-background-color: {accent};
    selection-color: {_ACCENT_TEXT};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {accent};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 16px;
    border: none;
    border-top-right-radius: 7px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 16px;
    border: none;
    border-bottom-right-radius: 7px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {border};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {text_muted};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {text_muted};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox::down-arrow {{
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {text_muted};
    margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background-color: {panel};
    color: {text};
    border: 1px solid {border};
    border-radius: 7px;
    selection-background-color: {accent};
    selection-color: {_ACCENT_TEXT};
    outline: none;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {border};
    border-radius: 4px;
    background-color: {bg};
}}
QCheckBox::indicator:checked {{
    background-color: {accent};
    border-color: {accent};
}}
QCheckBox:disabled {{
    color: {text_muted};
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {border};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 15px;
    height: 15px;
    margin: -6px 0;
    border-radius: 7px;
    background: {text};
    border: 2px solid {accent};
}}
QSlider::handle:horizontal:hover {{
    background: {accent_hover};
}}
QSlider::sub-page:horizontal {{
    background: {accent};
    border-radius: 2px;
}}
QProgressBar {{
    background-color: {bg};
    border: 1px solid {border};
    border-radius: 7px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {accent};
    border-radius: 7px;
}}
QToolTip {{
    background-color: {panel};
    color: {text};
    border: 1px solid {border};
    padding: 4px 6px;
}}
"""


def _palette_dict(mode: dict, accent: str) -> dict:
    """Raw colors (no QSS) for custom-painted widgets QSS can't reach, e.g.
    ToggleSwitch -- see ui/widgets.py."""
    return {
        **mode,
        "accent": accent,
        "accent_hover": _shade(accent, 0.12),
        "accent_pressed": _shade(accent, -0.12),
        "accent_text": _ACCENT_TEXT,
    }


THEMES = {
    f"{mode_name} ({accent_name})": _build_stylesheet(mode, accent)
    for mode_name, mode in _MODES.items()
    for accent_name, accent in _ACCENTS.items()
}
PALETTES = {
    f"{mode_name} ({accent_name})": _palette_dict(mode, accent)
    for mode_name, mode in _MODES.items()
    for accent_name, accent in _ACCENTS.items()
}
DEFAULT_THEME = "Dark (Green)"
_current_theme_name = DEFAULT_THEME


def is_dark_theme(theme_name: str) -> bool:
    """Whether `theme_name` is one of the Dark-mode variants -- used to keep
    the tab-sync web view's own colors (which Qt's stylesheet can't reach)
    in sync. See ui/tab_view_widget.py::set_dark_mode.
    """
    return theme_name.startswith("Dark")


def current_theme_name() -> str:
    return _current_theme_name


def current_palette() -> dict:
    """Raw colors for the theme last passed to `apply_theme` -- for
    custom-painted widgets that can't pick colors up from QSS. See
    ui/widgets.py::ToggleSwitch.
    """
    return PALETTES[_current_theme_name]


def apply_theme(widget: QWidget, theme_name: str) -> None:
    global _current_theme_name
    _current_theme_name = theme_name if theme_name in THEMES else DEFAULT_THEME
    widget.setStyleSheet(THEMES[_current_theme_name])
