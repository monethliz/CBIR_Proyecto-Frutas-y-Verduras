"""
Punto de entrada principal del proyecto: Clasificador CBIR de Frutas y Verduras.

Interfaz gráfica de escritorio (PyQt6 + Matplotlib):
  python main.py

Uso alternativo por consola (CLI):
  python main.py eda   --dataset "<ruta_dataset>" --k 6
  python main.py train --dataset "<ruta_dataset>" --auto-k 6 --epochs 8
  python main.py index --dataset "<ruta_dataset>"
  python main.py query --image   "<ruta_imagen>"
"""

from __future__ import annotations

import os
import sys


def _prepare_runtime_environment() -> None:
    """Ajusta directorio de trabajo y flujos estándar cuando corre como .exe windowed."""
    from Modelo.paths import get_app_dir

    if getattr(sys, "frozen", False):
        os.chdir(get_app_dir())
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")


def launch_gui() -> None:
    _prepare_runtime_environment()
    from PyQt6.QtWidgets import QApplication

    from Controlador.app_controller import AppController
    from Vista.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Clasificador CBIR de Frutas y Verduras")
    controller = AppController()
    window = MainWindow(controller)
    window.show()
    sys.exit(app.exec())


def main() -> None:
    if len(sys.argv) < 2:
        launch_gui()
        return

    if sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return

    cmd = sys.argv[1].lower()
    sys.argv = [f"main.py {cmd}"] + sys.argv[2:]

    if cmd == "gui":
        launch_gui()
    elif cmd == "eda":
        from Modelo.eda import main as eda_main

        eda_main()
    elif cmd == "train":
        from Modelo.trainer import main as train_main

        train_main()
    elif cmd == "index":
        from Modelo.cbir_index import main as index_main

        sys.argv = [sys.argv[0], "build"] + sys.argv[1:]
        index_main()
    elif cmd == "query":
        from Modelo.cbir_index import main as index_main

        sys.argv = [sys.argv[0], "query"] + sys.argv[1:]
        index_main()
    else:
        print(f"Subcomando desconocido: '{cmd}'")
        print(__doc__.strip())
        sys.exit(1)


if __name__ == "__main__":
    main()
