"""Colours and the Qt stylesheet for the human player console."""

BG = "#17120e"
PANEL = "#211a14"
PANEL_2 = "#2b221a"
BORDER = "#3d3024"
TEXT = "#efe4cf"
MUTED = "#a39479"
ACCENT = "#f0a53a"
GOOD = "#6ccf7f"
BAD = "#f0685c"
MAP_BG = "#120e0b"
MAP_LAND = "#2a2017"

# One colour per house, assigned by sorted house name so every client agrees.
TEAM_COLORS = ["#f0a53a", "#4fb7e0", "#e8648a", "#7fcf6e", "#b592ee", "#f37d4e",
               "#3fc9ad", "#dcd455", "#8ea6ff", "#ff9fce", "#c0c8d2", "#b9783f"]
ZONE_COLORS = ["#617dd1", "#99d161", "#61d1d1", "#d161b5", "#61d17d", "#d16161", "#d1b561", "#9961d1"]

STYLESHEET = f"""
* {{ font-size: 10pt; }}
QWidget {{ background: {BG}; color: {TEXT}; }}
QToolTip {{ background: {PANEL_2}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; }}
QFrame#card, QFrame#header {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#card QLabel, QFrame#header QLabel, QFrame#card QCheckBox {{ background: transparent; }}
QLabel#title {{ color: {ACCENT}; font-weight: 700; font-size: 9pt; letter-spacing: 1px; }}
QLabel#house {{ font-size: 15pt; font-weight: 700; }}
QLabel#stat {{ font-size: 13pt; font-weight: 600; }}
QLabel#statLabel {{ color: {MUTED}; font-size: 8pt; letter-spacing: 1px; }}
QFrame#header QLabel#phase {{ background: {ACCENT}; color: #1b130a; font-weight: 800; border-radius: 11px; padding: 3px 14px; }}
QWidget QLabel#banner {{ background: {PANEL_2}; color: {TEXT}; border-radius: 8px; padding: 7px 12px; }}
QWidget QLabel#bannerWarn {{ background: #5a2620; color: #ffd9d3; border-radius: 8px; padding: 7px 12px; font-weight: 600; }}
QLabel#hint {{ color: {MUTED}; font-size: 9pt; }}
QLabel#countdown {{ color: {ACCENT}; font-size: 26pt; font-weight: 800; }}
QLabel#big {{ font-size: 13pt; font-weight: 700; }}
QPushButton {{ background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled {{ color: #6f6351; border-color: {PANEL_2}; }}
QPushButton#primary {{ background: {ACCENT}; color: #1b130a; font-weight: 700; border: none; }}
QPushButton#primary:hover {{ background: #ffbb57; }}
QPushButton#primary:disabled {{ background: #6b5330; color: #2c2216; }}
QPushButton#danger {{ color: {BAD}; }}
QPushButton#quick {{ padding: 6px 4px; }}
QLineEdit, QComboBox, QSpinBox {{ background: {MAP_BG}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {ACCENT}; selection-color: #1b130a; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL_2}; border: 1px solid {BORDER}; selection-background-color: {ACCENT};
    selection-color: #1b130a; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QTableWidget, QListWidget, QPlainTextEdit, QTextEdit {{ background: {MAP_BG}; alternate-background-color: #18130f;
    border: 1px solid {BORDER}; border-radius: 6px; gridline-color: transparent; }}
QTableWidget::item {{ padding: 3px 6px; border: none; }}
QTableWidget::item:selected, QListWidget::item:selected {{ background: #5b4320; color: {TEXT}; }}
QHeaderView::section {{ background: {PANEL_2}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
    padding: 5px 6px; font-size: 8pt; font-weight: 700; }}
QTableCornerButton::section {{ background: {PANEL_2}; border: none; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 10px; background: {PANEL}; top: -1px; }}
QTabWidget::pane > QWidget {{ background: {PANEL}; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 18px; font-weight: 700; border: none;
    border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QCheckBox {{ spacing: 7px; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 5px; min-width: 24px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QSplitter::handle {{ background: transparent; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {PANEL_2}; color: {ACCENT}; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px; }}
QDialog {{ background: {BG}; }}
"""
