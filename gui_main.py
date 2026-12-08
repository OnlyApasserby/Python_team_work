from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from MainWindow import MainWindow
from app_controller import AppController

__all__ = ["main"]


def main() -> None:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.controller = AppController(win)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
