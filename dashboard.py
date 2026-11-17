# Project AEGIS v2.2 - Real-time Control & Telemetry Dashboard
"""
Independent PySide6 Dashboard Process
Reads shared state from 'aegis_state.json' generated asynchronously by aeigs.py.
Executes out-of-process to avoid blocking the main OpenCV HUD / detection loop.
"""

import sys
import os
import json
import time
from PySide6 import QtCore, QtGui, QtWidgets

STATE_FILE = "aegis_state.json"

class AegisDashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Project AEGIS v2.2 — Real-time Security Control & Telemetry")
        self.resize(900, 600)
        self.setStyleSheet("""
            QMainWindow { background-color: #0f172a; }
            QLabel { color: #f8fafc; font-family: 'Segoe UI', sans-serif; }
            QGroupBox { color: #38bdf8; font-weight: bold; border: 1px solid #334155; border-radius: 8px; margin-top: 10px; font-size: 13px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QTableWidget { background-color: #1e293b; color: #f8fafc; gridline-color: #334155; border-radius: 6px; }
            QHeaderView::section { background-color: #334155; color: #38bdf8; font-weight: bold; border: none; }
            QProgressBar { text-align: center; border-radius: 5px; background-color: #334155; color: #ffffff; font-weight: bold; }
            QProgressBar::chunk { background-color: #ef4444; border-radius: 5px; }
        """)

        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)
        main_layout.setSpacing(12)
        main_layout.setContentsMargins(16, 16, 16, 16)

        # Header Title
        title_label = QtWidgets.QLabel("PROJECT AEGIS v2.2 — SECURITY TELEMETRY DASHBOARD")
        title_label.setFont(QtGui.QFont("Segoe UI", 16, QtGui.QFont.Bold))
        title_label.setStyleSheet("color: #38bdf8; letter-spacing: 1px;")
        main_layout.addWidget(title_label)

        # Top Summary Widgets
        summary_group = QtWidgets.QGroupBox("SYSTEM METRICS & SENSOR TELEMETRY")
        summary_layout = QtWidgets.QHBoxLayout(summary_group)
        
        self.lbl_fps = QtWidgets.QLabel("FPS: --")
        self.lbl_fps.setFont(QtGui.QFont("Segoe UI", 11, QtGui.QFont.Bold))
        self.lbl_rms = QtWidgets.QLabel("RMS Audio: --")
        self.lbl_rms.setFont(QtGui.QFont("Segoe UI", 11, QtGui.QFont.Bold))
        self.lbl_nodes = QtWidgets.QLabel("Biometric Nodes: --")
        self.lbl_nodes.setFont(QtGui.QFont("Segoe UI", 11, QtGui.QFont.Bold))
        self.lbl_status = QtWidgets.QLabel("Status: INITIALIZING")
        self.lbl_status.setFont(QtGui.QFont("Segoe UI", 11, QtGui.QFont.Bold))
        self.lbl_status.setStyleSheet("color: #22c55e;")

        summary_layout.addWidget(self.lbl_fps)
        summary_layout.addWidget(self.lbl_rms)
        summary_layout.addWidget(self.lbl_nodes)
        summary_layout.addWidget(self.lbl_status)
        main_layout.addWidget(summary_group)

        # Audio Event & Violence Classifier Metrics
        classifiers_group = QtWidgets.QGroupBox("AI EVENT & ACTION CLASSIFICATION")
        classifiers_layout = QtWidgets.QHBoxLayout(classifiers_group)

        self.lbl_audio_event = QtWidgets.QLabel("Acoustic Classifier (YAMNet): NORMAL")
        self.lbl_audio_event.setFont(QtGui.QFont("Segoe UI", 11))
        
        self.lbl_violence = QtWidgets.QLabel("Violence Classifier (MoViNet): NORMAL (0%)")
        self.lbl_violence.setFont(QtGui.QFont("Segoe UI", 11))

        classifiers_layout.addWidget(self.lbl_audio_event)
        classifiers_layout.addWidget(self.lbl_violence)
        main_layout.addWidget(classifiers_group)

        # Active Threat Targets Table
        targets_group = QtWidgets.QGroupBox("MULTI-TARGET BIOMETRIC THREAT MATRIX")
        targets_layout = QtWidgets.QVBoxLayout(targets_group)

        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Target ID", "Threat Level", "Expression", "Detected Weapon / Trigger", "Target Type"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        targets_layout.addWidget(self.table)
        main_layout.addWidget(targets_group)

        # State Polling Timer (Runs at 5 Hz out-of-process)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_telemetry)
        self.timer.start(200)

    def update_telemetry(self):
        if not os.path.exists(STATE_FILE):
            self.lbl_status.setText("Status: WAITING FOR AEGIS PROCESS")
            self.lbl_status.setStyleSheet("color: #f59e0b;")
            return

        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)

            fps = data.get("fps", 0.0)
            rms = data.get("audio_rms", 0.0)
            nodes = data.get("node_count", 0)
            audio_event = data.get("audio_event_label", "NORMAL")
            violence_label = data.get("violence_label", "NORMAL")
            violence_score = data.get("violence_score", 0.0)
            sos_active = data.get("sos_active", False)
            kinetic = data.get("global_kinetic_assault", False)
            targets = data.get("active_targets", [])

            self.lbl_fps.setText(f"FPS: {fps:.1f}")
            self.lbl_rms.setText(f"RMS Audio: {rms:.3f}")
            self.lbl_nodes.setText(f"Biometric Nodes: {nodes}")

            if sos_active:
                self.lbl_status.setText("Status: 🚨 SOS CRITICAL ALERT")
                self.lbl_status.setStyleSheet("color: #ef4444; font-weight: bold;")
            elif kinetic:
                self.lbl_status.setText("Status: ⚠️ KINETIC ASSAULT DETECTED")
                self.lbl_status.setStyleSheet("color: #ef4444; font-weight: bold;")
            else:
                self.lbl_status.setText("Status: ONLINE — MONITORING")
                self.lbl_status.setStyleSheet("color: #22c55e;")

            self.lbl_audio_event.setText(f"Acoustic Classifier (YAMNet): {audio_event.upper()}")
            self.lbl_violence.setText(f"Violence Classifier (MoViNet): {violence_label} ({int(violence_score)}%)")

            # Update Targets Table
            self.table.setRowCount(len(targets))
            for row, target in enumerate(targets):
                p_id = str(target.get("p_id", "N/A"))
                threat = target.get("threat", 0)
                emotion = target.get("emotion", "NEUTRAL")
                weapon = str(target.get("weapon", "none")).upper()
                ttype = "Person" if target.get("is_person", True) else "Object"

                self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(f"Target #{p_id}"))
                self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(f"{threat}%"))
                self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(emotion))
                self.table.setItem(row, 3, QtWidgets.QTableWidgetItem(weapon))
                self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(ttype))

        except Exception as e:
            pass

def main():
    app = QtWidgets.QApplication(sys.argv)
    window = AegisDashboard()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
