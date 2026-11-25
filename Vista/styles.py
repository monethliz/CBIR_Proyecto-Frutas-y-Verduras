"""Hoja de estilos QSS moderna para la aplicación PyQt6."""

APP_STYLESHEET = """
QMainWindow {
    background-color: #f4f6f9;
}

QWidget {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
    color: #1f2937;
}

QTabWidget::pane {
    border: 1px solid #d1d5db;
    border-radius: 8px;
    background-color: #ffffff;
    top: -1px;
}

QTabBar::tab {
    background-color: #e5e7eb;
    color: #374151;
    padding: 10px 20px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #ffffff;
    color: #0f766e;
    border: 1px solid #d1d5db;
    border-bottom: 2px solid #0f766e;
}

QGroupBox {
    font-weight: 600;
    color: #0f172a;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    background-color: #ffffff;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QPushButton {
    background-color: #0f766e;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #0d9488;
}

QPushButton:disabled {
    background-color: #cbd5e1;
    color: #64748b;
}

QPushButton[secondary="true"] {
    background-color: #e2e8f0;
    color: #1e293b;
}

QPushButton[secondary="true"]:hover {
    background-color: #cbd5e1;
}

QPushButton[danger="true"] {
    background-color: #dc2626;
    color: #ffffff;
}

QPushButton[danger="true"]:hover {
    background-color: #ef4444;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #0f766e;
}

QTextEdit, QListWidget {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
}

QScrollArea {
    background-color: #ffffff;
    border: none;
}

QScrollArea > QWidget > QWidget {
    background-color: #ffffff;
}

QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    text-align: center;
    background-color: #f1f5f9;
    color: #0f172a;
    font-weight: 600;
    height: 22px;
}

QProgressBar::chunk {
    background-color: #14b8a6;
    border-radius: 5px;
}

QFrame#CardFrame {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
}

QLabel#DropZone {
    background-color: #f8fafc;
    border: 2px dashed #94a3b8;
    border-radius: 10px;
    color: #475569;
    padding: 12px;
}

QLabel#BadgeRecognized {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13pt;
    font-weight: 700;
}

QLabel#BadgeOOD {
    background-color: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13pt;
    font-weight: 700;
}

QLabel#BadgeNeutral {
    background-color: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 11pt;
    font-weight: 600;
}

QStatusBar {
    background-color: #ffffff;
    border-top: 1px solid #e2e8f0;
    color: #334155;
}
"""
