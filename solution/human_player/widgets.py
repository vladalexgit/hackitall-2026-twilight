"""Small reusable Qt pieces: a keyed table, cards, and the worker-thread bridge."""

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)


class Bridge(QObject):
    """Carries a callable from a worker thread to the UI thread."""

    fire = Signal(object)

    def __init__(self):
        super().__init__()
        self.fire.connect(self._run, Qt.QueuedConnection)

    def _run(self, fn):
        fn()


class Table(QTableWidget):
    """A read-only table whose rows are identified by a key, so refreshes keep the selection.

    columns: [(heading, alignment 'l'/'r', width or None to stretch)]
    """

    picked = Signal(object)  # the selected row's key, on user selection

    def __init__(self, columns, rows_visible=5):
        super().__init__(0, len(columns))
        self.setHorizontalHeaderLabels([c[0] for c in columns])
        self.aligns = [Qt.AlignRight | Qt.AlignVCenter if c[1] == "r" else Qt.AlignLeft | Qt.AlignVCenter for c in columns]
        header = self.horizontalHeader()
        header.setHighlightSections(False)
        for i, (_, align, width) in enumerate(columns):
            if width is None:
                header.setSectionResizeMode(i, QHeaderView.Stretch)
            else:
                header.setSectionResizeMode(i, QHeaderView.Interactive)
                self.setColumnWidth(i, width)
            self.horizontalHeaderItem(i).setTextAlignment(self.aligns[i])
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(26)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumHeight(30 + 26 * min(rows_visible, 3))
        self.keys = []
        self.itemSelectionChanged.connect(self._changed)

    def _changed(self):
        key = self.selected_key()
        if key is not None:
            self.picked.emit(key)

    def selected_key(self):
        rows = self.selectionModel().selectedRows()
        if rows and rows[0].row() < len(self.keys):
            return self.keys[rows[0].row()]
        return None

    def select_key(self, key):
        self.blockSignals(True)
        if key in self.keys:
            self.selectRow(self.keys.index(key))
        else:
            self.clearSelection()
        self.blockSignals(False)

    def set_rows(self, rows):
        """rows: [(key, [cell, ...], row_colour or None)]; a cell is text or (text, colour)."""
        keep = self.selected_key()
        self.blockSignals(True)
        self.setRowCount(len(rows))
        self.keys = [r[0] for r in rows]
        for r, (_, cells, row_color) in enumerate(rows):
            for c, cell in enumerate(cells):
                text, color = cell if isinstance(cell, tuple) else (cell, row_color)
                item = self.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    item.setTextAlignment(self.aligns[c])
                    self.setItem(r, c, item)
                text = "" if text is None else str(text)
                if item.text() != text:
                    item.setText(text)
                    item.setToolTip(text if len(text) > 12 else "")
                item.setForeground(QColor(color) if color else QColor("#efe4cf"))
        if keep in self.keys:
            self.selectRow(self.keys.index(keep))
        else:
            self.clearSelection()
        self.blockSignals(False)


def card(title=None):
    """A rounded panel; returns (frame, layout)."""
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 12)
    layout.setSpacing(8)
    if title:
        layout.addWidget(label(title, "title"))
    return frame, layout


def label(text="", name=None, wrap=False):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def restyle(widget, name):
    """Change a widget's object name and re-apply the stylesheet to it."""
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
