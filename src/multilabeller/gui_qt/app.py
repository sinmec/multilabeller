from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from ..core.config import load_config
from .main_window import MainWindow


def main(argv=None):
    parser = argparse.ArgumentParser(description="multilabeller: contour annotation tool")
    parser.add_argument("path", nargs="?", help="images folder or .h5 file to open")
    parser.add_argument("--config", help="YAML file merged over the bundled config.yml")
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("multilabeller")
    window = MainWindow(load_config(args.config))
    window.show()
    if args.path:
        window.open_path(args.path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
