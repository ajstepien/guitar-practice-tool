"""App-wide Qt stylesheets (QSS). Palette mirrors the "Dark + Green Buttons"
mockup the user picked: a neutral dark gray theme where green is reserved for
primary/action buttons (Build/Preview, Export, Play, Auto-detect offset) --
everything else (sliders, other buttons) stays neutral gray, on purpose, so
green doesn't end up everywhere.

Primary buttons are marked with `button.setProperty("accent", True)` (done
once, in MainWindow._build_ui) rather than guessed by button text, so the
QSS selector `QPushButton[accent="true"]` only ever matches buttons this
project deliberately chose to call out.

Qt's QSS is a real-but-limited CSS subset: no `text-transform`,
`letter-spacing`, `box-shadow`, or transitions, so the "modern" look below
leans on the properties it does support (background/border/radius/padding,
plus `:hover`/`:pressed`/`:focus` pseudo-states) rather than those.
"""

from PySide6.QtWidgets import QWidget

BG = "#17181a"
PANEL = "#26282c"  # was #202224 -- too close to BG to read as a distinct card at a glance
BORDER = "#3a3d42"
TEXT = "#e7e8ea"
TEXT_MUTED = "#9a9ea3"
SECTION_TITLE = "#b7bbc1"  # brighter than TEXT_MUTED -- group titles are headings, not disabled-looking text
ACCENT = "#5bbd73"
ACCENT_HOVER = "#6cc983"
ACCENT_PRESSED = "#4ea868"
ACCENT_TEXT = "#0d1510"
NEUTRAL = "#c6c8cb"

DARK_STYLESHEET = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-size: 13px;
}}
QGroupBox {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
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
    color: {SECTION_TITLE};
    font-size: 13px;
    font-weight: 700;
}}
QLabel {{
    background: transparent;
}}
QPushButton {{
    background-color: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 16px;
    font-weight: 500;
}}
QPushButton:hover {{
    border-color: {NEUTRAL};
    background-color: #2d3034;
}}
QPushButton:pressed {{
    background-color: #202327;
}}
QPushButton:disabled {{
    color: {TEXT_MUTED};
    border-color: {BORDER};
    background-color: {PANEL};
}}
QPushButton[accent="true"] {{
    background-color: {ACCENT};
    color: {ACCENT_TEXT};
    border: none;
    font-weight: 700;
    padding: 8px 16px;
}}
QPushButton[accent="true"]:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton[accent="true"]:pressed {{
    background-color: {ACCENT_PRESSED};
}}
QPushButton[accent="true"]:disabled {{
    background-color: {BORDER};
    color: {TEXT_MUTED};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 4px 8px;
    selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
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
    background-color: {BORDER};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {TEXT_MUTED};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_MUTED};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox::down-arrow {{
    width: 0; height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_MUTED};
    margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background-color: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT};
    outline: none;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {BORDER};
    border-radius: 4px;
    background-color: {BG};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}
QCheckBox:disabled {{
    color: {TEXT_MUTED};
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 15px;
    height: 15px;
    margin: -6px 0;
    border-radius: 7px;
    background: {TEXT};
    border: 2px solid {ACCENT};
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QProgressBar {{
    background-color: {BG};
    border: 1px solid {BORDER};
    border-radius: 7px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 7px;
}}
QToolTip {{
    background-color: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 4px 6px;
}}
"""

# "Light" just means the native OS look -- an empty stylesheet restores it.
LIGHT_STYLESHEET = ""

THEMES = {"Dark": DARK_STYLESHEET, "Light": LIGHT_STYLESHEET}
DEFAULT_THEME = "Dark"


def apply_theme(widget: QWidget, theme_name: str) -> None:
    widget.setStyleSheet(THEMES.get(theme_name, LIGHT_STYLESHEET))
