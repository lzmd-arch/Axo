"""冒烟：信件窗口能开、能读 outbox、能手写投递、能收掉（不留下顶层窗口）。"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "src")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from axo.ui.mail_window import MailWindow  # noqa: E402


def main() -> int:
    app = QApplication([])
    w = MailWindow()
    w.refresh()
    print("状态：", w._status.text())
    print("显示行数：", len(w._log.toPlainText().splitlines()))
    w._input.setText("冒烟：你好，千岁。")
    w._on_send()
    print("寄出后：", w._status.text())
    w.close()
    w.deleteLater()
    app.processEvents()
    app.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
