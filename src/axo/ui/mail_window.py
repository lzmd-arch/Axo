"""「千岁的信」窗口：看她说的，给她写信。**只读文件，不走网络。**

设计上的两条：
1. **原样显示，不翻译**：她的话是符号串（如 `41555145`）。翻译在数字层面是**可还原**的
   （见 BioSNN-Plug 的 `scripts/symbol_decode.py`），但任何自然语言润色都是我们编的，
   所以这个窗口只给原文 + 时间；要不要翻译由外部决定，且必须标注。
2. **读不到就说读不到**：她没跑、或没开 `--bridge`，窗口显示"没有信"，而不是假装有。
"""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import qiansui_mail

__all__ = ["MailWindow"]


class MailWindow(QDialog):
    """她的信。每 2 秒刷一次；寄出即写文件（她下一纪元读）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("千岁的信")
        self.resize(560, 420)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("她说的（原样，未翻译）："))
        self._log = QPlainTextEdit(self)
        self._log.setReadOnly(True)
        root.addWidget(self._log, 1)
        row = QHBoxLayout()
        self._input = QLineEdit(self)
        self._input.setPlaceholderText("写给她的一句话（她下一个纪元会读到）")
        self._send = QPushButton("寄出", self)
        row.addWidget(self._input, 1)
        row.addWidget(self._send)
        root.addLayout(row)
        self._status = QLabel("", self)
        root.addWidget(self._status)
        self._send.clicked.connect(self._on_send)
        self._input.returnPressed.connect(self._on_send)
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self._seen = -1
        self.refresh()

    def refresh(self) -> None:
        rows = qiansui_mail.tail(200)
        if not qiansui_mail.exists():
            self._status.setText("没有信箱：她还没跑过，或没开 --bridge 1")
            return
        if len(rows) == self._seen:
            return
        self._seen = len(rows)
        lines = []
        for r in rows:
            ep = r.get("epoch", "?")
            kind = r.get("kind", "")
            lines.append(f"[{ep}] ({kind}) {r.get('text', '')}")
        self._log.setPlainText("\n".join(lines))
        bar = self._log.verticalScrollBar()
        bar.setValue(bar.maximum())
        self._status.setText(f"共 {len(rows)} 句（每 2 秒刷新）")

    def _on_send(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        try:
            p = qiansui_mail.send(text)
        except Exception as e:  # 写不进去要说出来，不许静默
            self._status.setText(f"寄出失败：{type(e).__name__}: {e}")
            return
        self._status.setText(f"已寄出：{p.name}")
        self._input.clear()
