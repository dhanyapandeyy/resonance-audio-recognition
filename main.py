"""
main.py
───────
Résonance — entry point.
Run this to launch the application:

    python3 main.py
"""

import sys
from PyQt5.QtWidgets import QApplication
from src.app import ResonanceWindow


def main():
    app    = QApplication(sys.argv)
    window = ResonanceWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
