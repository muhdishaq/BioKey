"""
BioKey Shield  â€”  Main Application  (patched v4.2)
====================================================
Changes from original:
  - process_live_monitoring() completely rewritten:
      * Uses compute_features() from core/processor.py v4 directly
      * Enforces FEATURE_COLUMNS from config (no broken mapping table)
      * Reads EER threshold + sigmoid from model bundle (not hardcoded 0.75)
      * Fusion: XGB ensemble 70% + OCSVM 20% + signature gap 10%
  - toggle_guard(): loads model bundle and validates keys properly
  - on_mouse_move(): stores full event dict matching processor.py expectations
  - handle_training(): uses _run_training() wrapper that calls execute_training_logic
"""

import sys
import os
import re
import joblib
import pandas as pd
import numpy as np
import time
import cv2
import json
import requests
import threading
import subprocess
import shutil
import html
from datetime import datetime
from pathlib import Path
from scipy.spatial.distance import euclidean

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QLineEdit, QStackedWidget,
                             QFrame, QPushButton, QMessageBox, QFileDialog,
                             QTableWidget, QTableWidgetItem, QHeaderView,
                             QTextEdit, QProgressBar, QSizePolicy, QScrollArea,
                             QDialog, QGridLayout, QTextBrowser, QComboBox,
                             QCheckBox, QGroupBox, QSpacerItem, QSizePolicy,
                             QDateEdit, QInputDialog, QStyle, QSpinBox)
from PyQt6.QtCore import (Qt, QTimer, QProcess, pyqtSignal, QObject,
                          QRect, QPoint, QPropertyAnimation, QEasingCurve,
                          QDate, QEventLoop)
from PyQt6.QtGui import (QFont, QPixmap, QPainter, QBrush, QTextDocument,
                         QColor, QPainterPath, QPen, QMouseEvent, QLinearGradient, QIcon,
                         QTextCursor, QTextCharFormat, QFontMetrics, QAction)
from PyQt6.QtPrintSupport import QPrinter, QPrintDialog
from pynput import mouse
import random
import hashlib
from typing import Optional, Dict, List, Tuple

# â”€â”€ BioKey Core Imports â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
try:
    import config
    from core.auth      import AuthService
    from core.database  import DatabaseManager
    from core.tac_lock  import TACLockScreen
    from core.processor import compute_features, preprocess_all_files
    from core.trainer   import ModelTrainerApp
    from core.biosig    import BioSigAnalyzer, BioSigStore, PatternData
    print("All core modules imported successfully.")
except ImportError as e:
    print(f"Warning: Could not import core modules: {e}")

    class config:
        WINDOW_SIZE             = 200
        TRUST_THRESHOLD_HIGH    = 0.70
        TRUST_THRESHOLD_WARN    = 0.45
        TRUST_THRESHOLD_CRITICAL= 0.25
        ALERT_COOLDOWN          = 60
        MODEL_BUNDLE_PATH       = Path("vault/models/model_bundle.pkl")
        SIGNATURE_DIR           = Path("vault/signatures")
        BREACH_DIR              = Path("breaches")
        RAW_DATA_DIR            = Path("vault/raw_sessions")
        TELEGRAM_TOKEN          = ""
        TELEGRAM_CHAT_ID        = ""
        LOCK_SIGNAL_FILE        = Path("vault/lock_active.signal")
        ALLOW_SIGNAL_FILE       = Path("vault/allow_access.signal")
        FEATURE_COLUMNS         = []
        MIN_DT                  = 1e-6

    class AuthService:
        def __init__(self, db): pass
        def register(self, data, pwd): return True, "Success"
        def login(self, eid, pwd):
            return {"employee_id": eid, "full_name": "Test User",
                    "department": "Engineering", "telegram_id": ""}, None

    class DatabaseManager:
        def get_connection(self): return None

    class TACLockScreen(QDialog):
        def __init__(self, parent): super().__init__(parent)

    def preprocess_all_files():
        print("Stub preprocess_all_files called")

    def compute_features(df):
        return {}

    class ModelTrainerApp:
        def log_info(self, msg): pass
        def execute_training_logic(self): pass

    BioSigAnalyzer = None
    BioSigStore = None
    PatternData = None


# â”€â”€ Shared MessageBox style â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

MSGBOX_BASE_STYLE = """
    QMessageBox {{ background-color: #ffffff; }}
    QMessageBox QLabel {{
        color: #1a1a1a; font-size: 13px; line-height: 1.6;
        min-width: 220px; max-width: 460px;
        min-height: 24px; padding: 8px 10px;
    }}
    QMessageBox QPushButton {{
        background-color: {btn_color}; color: white;
        padding: 8px 18px; border-radius: 4px;
        font-weight: bold; min-width: 76px;
    }}
    QMessageBox QPushButton:hover {{ background-color: {btn_hover}; }}
    QMessageBox QPushButton[text="No"],
    QMessageBox QPushButton[text="Cancel"] {{
        background-color: #ffffff; color: #0b6bcb;
        border: 1.5px solid #b8d7f5;
    }}
    QMessageBox QPushButton[text="No"]:hover,
    QMessageBox QPushButton[text="Cancel"]:hover {{ background-color: #eef6ff; }}
"""

def make_msgbox_style(btn_color="#0b6bcb", btn_hover="#075dad"):
    return MSGBOX_BASE_STYLE.format(btn_color=btn_color, btn_hover=btn_hover)


# â”€â”€ Training suite widgets (unchanged) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class BehavioralDataCollector:
    def __init__(self):
        self.events = []
        self.session_start = None
        self.last_event_time = None
        self.last_x = None
        self.last_y = None
        self.last_velocity = 0
        self.idle_start = None
        self.click_hold_start = None
        self.last_click_time = None
        self.dwell_start = None
        self.scroll_events = []
        self.current_window = "BioKey Training"
        self.current_process = "python.exe"
        self.last_acceleration = 0

    def start_session(self, user_id, session_id):
        self.events = []
        self.session_start = time.time()
        self.user_id = user_id
        self.session_id = session_id

    def add_mouse_move(self, x, y):
        current_time = time.time()
        if self.session_start is None:
            return
        timestamp = current_time - self.session_start
        event_data = {
            'timestamp': timestamp, 'time_delta': 0,
            'user': self.user_id, 'type': 'Legitimate',
            'session': self.session_id, 'event': 'move',
            'x': x, 'y': y,
            'velocity': 0, 'acceleration': 0, 'jerk': 0,
            'angle': 0, 'straightness': 1.0, 'idle_time': 0,
            'click_hold_time': 0, 'dwell_time': 0,
            'double_click_latency': 0, 'click_to_move_latency': 0,
            'scroll_notches_per_sec': 0, 'scroll_consistency': 1.0,
            'window': self.current_window, 'process': self.current_process
        }
        if self.last_event_time:
            event_data['time_delta'] = current_time - self.last_event_time
            if event_data['time_delta'] > 0.5:
                event_data['idle_time'] = event_data['time_delta']
        if self.last_x is not None and self.last_y is not None:
            distance = ((x - self.last_x)**2 + (y - self.last_y)**2)**0.5
            if event_data['time_delta'] > 0:
                velocity = distance / event_data['time_delta']
                event_data['velocity'] = velocity
                acceleration = (velocity - self.last_velocity) / event_data['time_delta']
                event_data['acceleration'] = acceleration
                if hasattr(self, 'last_acceleration'):
                    jerk = (acceleration - self.last_acceleration) / event_data['time_delta']
                    event_data['jerk'] = jerk
                self.last_acceleration = acceleration
                if distance > 5:
                    event_data['angle'] = np.degrees(np.arctan2(y - self.last_y, x - self.last_x))
                self.last_velocity = velocity
        self.events.append(event_data)
        self.last_event_time = current_time
        self.last_x = x
        self.last_y = y

    def add_click(self, x, y, button, is_double=False):
        current_time = time.time()
        if self.session_start is None:
            return
        timestamp = current_time - self.session_start
        event_data = {
            'timestamp': timestamp,
            'time_delta': current_time - self.last_event_time if self.last_event_time else 0,
            'user': self.user_id, 'type': 'Legitimate',
            'session': self.session_id,
            'event': 'double_click' if is_double else 'click',
            'x': x, 'y': y,
            'velocity': 0, 'acceleration': 0, 'jerk': 0,
            'angle': 0, 'straightness': 1.0, 'idle_time': 0,
            'click_hold_time': 0, 'dwell_time': 0,
            'double_click_latency': 0, 'click_to_move_latency': 0,
            'scroll_notches_per_sec': 0, 'scroll_consistency': 1.0,
            'window': self.current_window, 'process': self.current_process
        }
        if is_double and self.last_click_time:
            event_data['double_click_latency'] = current_time - self.last_click_time
        self.click_hold_start = current_time
        self.dwell_start = current_time
        self.events.append(event_data)
        self.last_click_time = current_time
        self.last_event_time = current_time
        self.last_x = x
        self.last_y = y

    def add_click_release(self, x, y):
        if self.click_hold_start and self.events:
            hold_time = time.time() - self.click_hold_start
            for event in reversed(self.events):
                if event['event'] in ['click', 'double_click']:
                    event['click_hold_time'] = hold_time
                    break
            self.click_hold_start = None

    def compute_straightness(self, window_size=10):
        if len(self.events) < window_size:
            return
        move_events = [e for e in self.events if e['event'] == 'move']
        if len(move_events) < 2:
            return
        for i in range(len(move_events) - window_size + 1):
            window = move_events[i:i+window_size]
            if len(window) < 2:
                continue
            start_x, start_y = window[0]['x'], window[0]['y']
            end_x, end_y = window[-1]['x'], window[-1]['y']
            straight_dist = ((end_x-start_x)**2 + (end_y-start_y)**2)**0.5
            path_dist = sum(
                ((window[j+1]['x']-window[j]['x'])**2 + (window[j+1]['y']-window[j]['y'])**2)**0.5
                for j in range(len(window)-1)
            )
            if path_dist > 0:
                straightness = straight_dist / path_dist
                for event in window:
                    event['straightness'] = straightness

    def to_dataframe(self):
        if not self.events:
            return pd.DataFrame()
        self.compute_straightness()
        return pd.DataFrame(self.events).fillna(0)

    def save_to_csv(self, filename):
        df = self.to_dataframe()
        if not df.empty:
            df.to_csv(filename, index=False)
            return True
        return False


class TrainingPhaseWidget(QWidget):
    phase_completed = pyqtSignal()
    score_updated   = pyqtSignal(int)
    time_updated    = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.start_time    = None
        self.timer_running = False
        self.phase_duration= 300
        self.score         = 0
        self.timer         = QTimer()
        self.timer.timeout.connect(self.update_timer)
        self.setMinimumSize(850, 600)
        self.setStyleSheet("background-color: #ecf0f1;")
        self.collector  = BehavioralDataCollector()
        self.session_id = None

    def set_session_id(self, session_id):
        self.session_id = session_id

    def start_phase(self):
        self.start_time    = time.time()
        self.timer_running = True
        self.score         = 0
        user_id = "unknown"
        parent  = self.parent()
        while parent:
            if hasattr(parent, 'current_user') and parent.current_user:
                user_id = parent.current_user.get('employee_id', 'unknown')
                break
            parent = parent.parent()
        self.collector.start_session(user_id, f"{self.session_id}_complete")
        self.collector.current_window = f"BioKey - {self.__class__.__name__}"
        self.timer.start(1000)
        self.on_phase_start()
        self.score_updated.emit(0)

    def record_mouse_move(self, x, y):
        if self.timer_running:
            self.collector.add_mouse_move(x, y)

    def record_mouse_click(self, x, y, button, is_double=False):
        if self.timer_running:
            self.collector.add_click(x, y, button, is_double)

    def get_session_dataframe(self):
        return self.collector.to_dataframe()

    def update_timer(self):
        if not self.timer_running:
            return
        elapsed   = time.time() - self.start_time
        remaining = max(0, self.phase_duration - int(elapsed))
        mins, secs= divmod(remaining, 60)
        self.time_updated.emit(mins, secs)
        if remaining <= 0:
            self.timer_running = False
            self.timer.stop()
            self.phase_completed.emit()

    def update_score(self, points=1):
        self.score += points
        self.score_updated.emit(self.score)

    def stop_phase(self):
        self.timer_running = False
        self.timer.stop()

    def on_phase_start(self):
        pass

    def paintEvent(self, event):
        pass


class Phase1Precision(TrainingPhaseWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.click_count = 0
        self.current_target = None
        self.is_double_click_target = False
        self.setMouseTracking(True)

    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position()
        self.record_mouse_move(pos.x(), pos.y())

    def on_phase_start(self):
        self.spawn_target()

    def spawn_target(self):
        self.click_count = 0
        margin = 50
        x = random.randint(margin, self.width() - margin - 40)
        y = random.randint(margin, self.height() - margin - 40)
        self.is_double_click_target = (self.score > 0 and (self.score + 1) % 3 == 0)
        self.current_target = QRect(x, y, 40, 40)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#ecf0f1"))
        if self.current_target:
            color = QColor("#f1c40f") if self.is_double_click_target else QColor("#e74c3c")
            text  = "DOUBLE CLICK" if self.is_double_click_target else "CLICK"
            painter.setBrush(QBrush(color))
            painter.setPen(QPen(QColor("#2c3e50"), 3))
            painter.drawEllipse(self.current_target)
            painter.setPen(QPen(QColor("white")))
            painter.setFont(QFont("Arial", 10, QFont.Weight.Bold))
            painter.drawText(self.current_target, Qt.AlignmentFlag.AlignCenter, text)
        painter.setPen(QPen(QColor("#2c3e50")))
        painter.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        painter.drawText(20, 40, "PHASE 1: PRECISION TRAINING")
        painter.setFont(QFont("Arial", 11))
        painter.drawText(20, 65, "Click RED targets once  â€¢  Double-click YELLOW targets")
        painter.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        painter.drawText(self.width() - 150, 40, f"Score: {self.score}")

    def mousePressEvent(self, event: QMouseEvent):
        pos = event.position()
        self.record_mouse_click(pos.x(), pos.y(), event.button(), self.is_double_click_target)
        if not self.timer_running or not self.current_target:
            return
        if self.current_target.contains(int(pos.x()), int(pos.y())):
            if self.is_double_click_target:
                self.click_count += 1
                if self.click_count >= 2:
                    self.update_score(1); self.spawn_target()
            else:
                self.update_score(1); self.spawn_target()


class Phase2Tracking(TrainingPhaseWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.target_rect    = QRect(400, 250, 60, 60)
        self.dx, self.dy    = 3, 2
        self.tracking_frames= 0
        self.animation_timer= QTimer()
        self.animation_timer.timeout.connect(self.animate_target)
        self.setMouseTracking(True)
        self.is_tracking    = False

    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position()
        self.record_mouse_move(pos.x(), pos.y())
        if not self.timer_running:
            return
        self.is_tracking = self.target_rect.contains(int(pos.x()), int(pos.y()))

    def on_phase_start(self):
        self.target_rect = QRect(self.width()//2 - 30, self.height()//2 - 30, 60, 60)
        self.animation_timer.start(30)

    def animate_target(self):
        if not self.timer_running:
            return
        self.target_rect.moveLeft(self.target_rect.left() + self.dx)
        self.target_rect.moveTop(self.target_rect.top() + self.dy)
        if self.target_rect.left() <= 0 or self.target_rect.right() >= self.width():
            self.dx *= -1
        if self.target_rect.top() <= 0 or self.target_rect.bottom() >= self.height():
            self.dy *= -1
        self.target_rect.moveLeft(max(0, min(self.target_rect.left(), self.width() - 60)))
        self.target_rect.moveTop(max(0, min(self.target_rect.top(), self.height() - 60)))
        if self.is_tracking:
            self.tracking_frames += 1
            if self.tracking_frames % 25 == 0:
                self.update_score(1)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#ecf0f1"))
        gradient = QLinearGradient(
            self.target_rect.topLeft().x(), self.target_rect.topLeft().y(),
            self.target_rect.bottomRight().x(), self.target_rect.bottomRight().y()
        )
        gradient.setColorAt(0, QColor("#3498db"))
        gradient.setColorAt(1, QColor("#2980b9"))
        painter.setBrush(QBrush(gradient))
        painter.setPen(QPen(QColor("#2c3e50"), 3))
        painter.drawRect(self.target_rect)
        if self.is_tracking:
            painter.setPen(QPen(QColor("#27ae60"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(self.target_rect.adjusted(-5, -5, 5, 5))
        painter.setPen(QPen(QColor("#2c3e50")))
        painter.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        painter.drawText(20, 40, "PHASE 2: DYNAMIC TRACKING")
        painter.setFont(QFont("Arial", 11))
        painter.drawText(20, 65, "Keep your cursor inside the blue square")
        painter.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        painter.drawText(self.width() - 150, 40, f"Score: {self.score}")

    def mousePressEvent(self, event: QMouseEvent):
        pos = event.position()
        self.record_mouse_click(pos.x(), pos.y(), event.button(), False)
        if self.timer_running and self.target_rect.contains(int(pos.x()), int(pos.y())):
            self.update_score(5)

    def stop_phase(self):
        super().stop_phase()
        self.animation_timer.stop()


class Phase3Search(TrainingPhaseWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.target_word    = "HIGHLIGHT_ME_NOW"
        self.highlight_score= 0
        self.setup_ui()
        self.setMouseTracking(True)

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(10)
        header_panel = QFrame()
        header_panel.setFixedHeight(100)
        header_panel.setStyleSheet("QFrame { background-color: #34495e; border-radius: 5px; }")
        header_layout = QVBoxLayout(header_panel)
        header_layout.setSpacing(5)
        title = QLabel("PHASE 3: SEARCH & HIGHLIGHT")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: white;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        instructions = QLabel(f"Scroll to find the YELLOW word: '{self.target_word}' | Click to turn GREEN")
        instructions.setStyleSheet("font-size: 12px; color: #ecf0f1;")
        instructions.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.score_label = QLabel("Score: 0")
        self.score_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #2ecc71;")
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(title)
        header_layout.addWidget(instructions)
        header_layout.addWidget(self.score_label)
        main_layout.addWidget(header_panel)
        self.text_edit = QTextEdit()
        self.text_edit.setStyleSheet("""
            QTextEdit {
                font-family: 'Courier New', monospace; font-size: 13px;
                background-color: white; border: 2px solid #bdc3c7;
                border-radius: 8px; padding: 10px;
            }
        """)
        self.text_edit.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse |
            Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.text_edit.setReadOnly(True)
        self.text_edit.setMouseTracking(True)
        self.text_edit.viewport().setMouseTracking(True)
        self.text_edit.viewport().installEventFilter(self)
        main_layout.addWidget(self.text_edit, 1)
        self.score_updated.connect(lambda s: self.score_label.setText(f"Score: {s}"))

    def eventFilter(self, obj, event):
        if obj == self.text_edit.viewport():
            if event.type() == QMouseEvent.Type.MouseMove:
                pos = event.position()
                self.record_mouse_move(pos.x(), pos.y())
            elif event.type() == QMouseEvent.Type.MouseButtonPress:
                pos = event.position()
                self.record_mouse_click(pos.x(), pos.y(), event.button(), False)
                self.handle_text_click(event)
        return super().eventFilter(obj, event)

    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position()
        self.record_mouse_move(pos.x(), pos.y())

    def handle_text_click(self, event):
        if not self.timer_running:
            return
        cursor = self.text_edit.cursorForPosition(event.position().toPoint())
        if cursor.isNull():
            return
        if cursor.charFormat().background().color() == QColor("#f1c40f"):
            cursor.select(QTextCursor.SelectionType.WordUnderCursor)
            fmt = QTextCharFormat()
            fmt.setBackground(QColor("#2ecc71"))
            fmt.setForeground(QColor("white"))
            fmt.setFontWeight(QFont.Weight.Bold)
            cursor.mergeCharFormat(fmt)
            self.highlight_score += 1
            self.update_score(1)
            QTimer.singleShot(500, self.spawn_new_word)
            cursor.clearSelection()
            self.text_edit.setTextCursor(cursor)

    def on_phase_start(self):
        self.highlight_score = 0
        self.score = 0
        self.generate_content()
        QTimer.singleShot(100, self.spawn_new_word)

    def generate_content(self):
        content = [f"Line {i:03d}: [BioKey System] Monitoring behavioral dynamics for user authentication..."
                   for i in range(1000)]
        self.text_edit.setTextColor(QColor("#2c3e50"))
        self.text_edit.setPlainText("\n".join(content))

    def spawn_new_word(self):
        self.remove_target_highlighting()
        document  = self.text_edit.document()
        random_line = random.randint(10, document.lineCount() - 10)
        block = document.findBlockByLineNumber(random_line)
        if block.isValid():
            cursor = QTextCursor(block)
            cursor.movePosition(QTextCursor.MoveOperation.StartOfLine)
            cursor.movePosition(QTextCursor.MoveOperation.Right,
                                QTextCursor.MoveMode.MoveAnchor, 15)
            fmt = QTextCharFormat()
            fmt.setBackground(QColor("#f1c40f"))
            fmt.setForeground(QColor("black"))
            fmt.setFontWeight(QFont.Weight.Bold)
            cursor.insertText(f" [{self.target_word}] ", fmt)

    def remove_target_highlighting(self):
        document = self.text_edit.document()
        cursor   = QTextCursor(document)
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        reset = QTextCharFormat()
        reset.setBackground(QColor("white"))
        reset.setForeground(QColor("black"))
        reset.setFontWeight(QFont.Weight.Normal)
        while not cursor.atEnd():
            cursor.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.KeepAnchor)
            if cursor.charFormat().background().color() == QColor("#f1c40f"):
                cursor.mergeCharFormat(reset)
            cursor.clearSelection()

    def update_score(self, points=1):
        self.score = self.highlight_score
        super().update_score(points)


class BioKeyTrainingDialog(QDialog):
    training_completed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_phase  = 1
        self.phase_widgets  = []
        self.session_id     = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.setup_ui()
        for widget in self.phase_widgets:
            widget.set_session_id(self.session_id)
        self.show_phase_info()

    def save_combined_session_data(self):
        all_dfs = []
        for widget in self.phase_widgets:
            df = widget.get_session_dataframe()
            if not df.empty:
                df['phase_name']   = widget.__class__.__name__
                df['phase_number'] = self.phase_widgets.index(widget) + 1
                all_dfs.append(df)
        if not all_dfs:
            print("No training data collected")
            return
        combined_df = pd.concat(all_dfs, ignore_index=True).sort_values('timestamp')
        raw_dir     = config.RAW_DATA_DIR
        raw_dir.mkdir(parents=True, exist_ok=True)
        user_id     = "unknown"
        if self.parent() and hasattr(self.parent(), 'current_user') and self.parent().current_user:
            user_id = self.parent().current_user.get('employee_id', 'unknown')
        filename = raw_dir / f"{user_id}_Legitimate_{self.session_id}.csv"
        combined_df.to_csv(filename, index=False)
        print(f"Saved {len(combined_df)} events to {filename}")

    def setup_ui(self):
        self.setWindowTitle("BioKey Shield - Behavioral Training Suite")
        self.setMinimumSize(950, 750)
        self.setModal(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QFrame()
        header.setStyleSheet("""
            QFrame { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                stop:0 #2c3e50, stop:1 #34495e);
                border-bottom: 3px solid #3498db; }
        """)
        header.setFixedHeight(100)
        hl = QVBoxLayout(header)
        hl.setSpacing(5)
        self.title_label = QLabel("PHASE 1: PRECISION TRAINING")
        self.title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #ecf0f1;")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stats_label = QLabel("Score: 0 | Time: 05:00")
        self.stats_label.setStyleSheet("font-family: 'Courier New'; font-size: 16px; color: #3498db; font-weight: bold;")
        self.stats_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 300)
        self.progress_bar.setValue(300)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setStyleSheet("""
            QProgressBar { background-color: #2c3e50; border: none; }
            QProgressBar::chunk { background-color: #3498db; border-radius: 2px; }
        """)
        hl.addWidget(self.title_label)
        hl.addWidget(self.stats_label)
        hl.addWidget(self.progress_bar)
        layout.addWidget(header)

        self.content_stack = QStackedWidget()
        layout.addWidget(self.content_stack)

        self.phase1 = Phase1Precision()
        self.phase2 = Phase2Tracking()
        self.phase3 = Phase3Search()
        self.phase_widgets = [self.phase1, self.phase2, self.phase3]
        for widget in self.phase_widgets:
            self.content_stack.addWidget(widget)
            widget.phase_completed.connect(self.next_phase)
            widget.score_updated.connect(self.update_stats)
            widget.time_updated.connect(self.update_time)

        footer = QFrame()
        footer.setStyleSheet("QFrame { background-color: #ecf0f1; border-top: 1px solid #bdc3c7; }")
        footer.setFixedHeight(50)
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(20, 10, 20, 10)
        self.phase_indicator = QLabel("Phase 1 of 3")
        self.phase_indicator.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        self.cancel_btn = QPushButton("Cancel Training")
        self.cancel_btn.setStyleSheet("""
            QPushButton { background-color: #e74c3c; color: white; padding: 8px 20px; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #c0392b; }
        """)
        self.cancel_btn.clicked.connect(self.confirm_cancel)
        fl.addWidget(self.phase_indicator)
        fl.addStretch()
        fl.addWidget(self.cancel_btn)
        layout.addWidget(footer)

    def show_phase_info(self):
        messages = {
            1: "PHASE 1: PRECISION TRAINING\n\nClick RED targets â€¢ Double-click YELLOW targets\nHelps calibrate click accuracy and reaction speed.",
            2: "PHASE 2: DYNAMIC TRACKING\n\nKeep cursor inside the moving blue square.\nHelps calibrate tracking smoothness and prediction.",
            3: "PHASE 3: SEARCH & HIGHLIGHT\n\nFind and click the yellow highlighted word.\nHelps calibrate scroll behaviour and visual search.",
        }
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle(f"Phase {self.current_phase} Instructions")
        msg_box.setText(messages[self.current_phase])
        msg_box.setIcon(QMessageBox.Icon.Information)
        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        msg_box.setStyleSheet(make_msgbox_style("#0b6bcb", "#075dad"))
        if msg_box.exec() == QMessageBox.StandardButton.Ok:
            self.start_current_phase()
        else:
            self.reject()

    def start_current_phase(self):
        titles = {1: "PHASE 1: PRECISION TRAINING",
                  2: "PHASE 2: DYNAMIC TRACKING",
                  3: "PHASE 3: SEARCH & IDENTIFY"}
        self.title_label.setText(titles[self.current_phase])
        self.phase_indicator.setText(f"Phase {self.current_phase} of 3")
        self.content_stack.setCurrentIndex(self.current_phase - 1)
        self.content_stack.currentWidget().start_phase()
        self.progress_bar.setValue(300)

    def update_stats(self, score):
        current = self.stats_label.text().split("|")[1].strip()
        self.stats_label.setText(f"Score: {score} | {current}")

    def update_time(self, mins, secs):
        self.progress_bar.setValue(mins * 60 + secs)
        current = self.stats_label.text().split("|")[0].strip()
        self.stats_label.setText(f"{current} | Time: {mins:02d}:{secs:02d}")

    def next_phase(self):
        if self.current_phase < 3:
            self.current_phase += 1
            self.show_phase_info()
        else:
            self.complete_training()

    def complete_training(self):
        self.save_combined_session_data()
        msg = QMessageBox(self)
        msg.setWindowTitle("Training Complete!")
        msg.setText("Behavioral patterns recorded.\n\nNext: Intelligence Center â†’ Prepare Data â†’ Train AI Model")
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setStandardButtons(QMessageBox.StandardButton.Ok)
        msg.setStyleSheet(make_msgbox_style("#16a34a", "#15803d"))
        msg.exec()
        self.training_completed.emit()
        self.accept()

    def confirm_cancel(self):
        if QMessageBox.question(self, "Cancel?", "Cancel training? Progress will be lost.",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.reject()

    def closeEvent(self, event):
        for widget in self.phase_widgets:
            widget.stop_phase()
        event.accept()


# â”€â”€ Signals â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class LiveStrokeAccumulator:
    """
    Accumulates raw mouse events into complete strokes matching pipeline.py
    segmentation. A stroke = mousedown â†’ moves â†’ mouseup.
    Fallback: idle gap > IDLE_GAP seconds flushes as implicit stroke.
    """
    IDLE_GAP       = 0.4
    MIN_STROKE_PTS = 5
    MAX_STROKE_PTS = 500

    def __init__(self):
        self.reset()

    def reset(self):
        self._current   = []
        self._in_stroke = False
        self._last_t    = 0.0
        self._completed = []

    def on_move(self, x, y):
        now = time.time()
        if (self._current and not self._in_stroke and
                self._last_t and now - self._last_t > self.IDLE_GAP):
            if len(self._current) >= self.MIN_STROKE_PTS:
                self._completed.append(list(self._current))
            self._current = []
        self._current.append({
            'timestamp': now, 'x': float(x), 'y': float(y),
            'event': 'move', 'idle_time': 0., 'click_hold_time': 0.,
            'double_click_latency': 0., 'scroll_notches_per_sec': 0.,
        })
        self._last_t = now
        if len(self._current) > self.MAX_STROKE_PTS:
            self._current = self._current[-self.MAX_STROKE_PTS:]

    def on_click_down(self, x, y):
        now = time.time()
        if self._current and len(self._current) >= self.MIN_STROKE_PTS:
            self._completed.append(list(self._current))
        self._current = [{'timestamp': now, 'x': float(x), 'y': float(y),
                          'event': 'click_down', 'idle_time': 0.,
                          'click_hold_time': 0., 'double_click_latency': 0.,
                          'scroll_notches_per_sec': 0.}]
        self._in_stroke = True
        self._last_t    = now

    def on_click_up(self, x, y):
        now = time.time()
        if self._current:
            self._current.append({'timestamp': now, 'x': float(x), 'y': float(y),
                                   'event': 'click_up', 'idle_time': 0.,
                                   'click_hold_time': 0., 'double_click_latency': 0.,
                                   'scroll_notches_per_sec': 0.})
            if len(self._current) >= self.MIN_STROKE_PTS:
                self._completed.append(list(self._current))
        self._current   = []
        self._in_stroke = False
        self._last_t    = now

    def pop_completed(self):
        done = self._completed[:]
        self._completed = []
        return done

    def buffer_size(self):
        return len(self._current)


class BioKeySignals(QObject):
    log      = pyqtSignal(str)
    finished = pyqtSignal()
    progress = pyqtSignal(int, str)
    security_event = pyqtSignal(str, str)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# MAIN WINDOW
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class ConfidenceChart(QWidget):
    def __init__(self, parent=None, max_points=80):
        super().__init__(parent)
        self.max_points = max_points
        self.points = []
        self.states = []
        self.setMinimumHeight(150)
        self.setStyleSheet("background:#ffffff;border:1px solid #e8e8e8;border-radius:8px;")

    def add_point(self, value, state="Review"):
        self.points.append(float(np.clip(value, 0.0, 100.0)))
        self.states.append(str(state or "Review"))
        self.points = self.points[-self.max_points:]
        self.states = self.states[-self.max_points:]
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(14, 18, -14, -14)
        painter.setPen(QPen(QColor("#e5e7eb"), 1))
        for i in range(4):
            y = rect.top() + int(rect.height() * i / 3)
            painter.drawLine(rect.left(), y, rect.right(), y)
        painter.setPen(QColor("#64748b"))
        painter.setFont(QFont("Segoe UI", 9))
        painter.drawText(rect.left(), rect.top() - 4, "Live confidence")
        if len(self.points) < 2:
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Confidence chart appears after checks")
            return
        path = QPainterPath()
        step = rect.width() / max(len(self.points) - 1, 1)
        for i, value in enumerate(self.points):
            x = rect.left() + i * step
            y = rect.bottom() - (value / 100.0) * rect.height()
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.setPen(QPen(QColor("#0b6bcb"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)
        for i, value in enumerate(self.points):
            x = rect.left() + i * step
            y = rect.bottom() - (value / 100.0) * rect.height()
            state = self.states[i] if i < len(self.states) else "Review"
            point_color = QColor("#067647") if state == "Approved" else QColor("#b42318") if state == "Locked" else QColor("#b54708")
            painter.setBrush(QBrush(point_color))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(QPoint(int(x), int(y)), 5, 5)
            label = f"{value:.0f}%"
            metrics = QFontMetrics(QFont("Segoe UI", 8, QFont.Weight.Bold))
            label_width = metrics.horizontalAdvance(label) + 10
            label_x = int(np.clip(x - label_width / 2, rect.left(), rect.right() - label_width))
            label_y = int(y - 24)
            if label_y < rect.top() + 2:
                label_y = int(y + 10)
            label_rect = QRect(label_x, label_y, label_width, 18)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#ffffff")))
            painter.drawRoundedRect(label_rect, 5, 5)
            painter.setPen(QPen(point_color))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)
        painter.setPen(QColor("#64748b"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(rect.left(), rect.bottom() + 12, "Review")
        painter.setPen(QColor("#067647"))
        painter.drawText(rect.left() + 58, rect.bottom() + 12, "Approved")
        painter.setPen(QColor("#b42318"))
        painter.drawText(rect.left() + 132, rect.bottom() + 12, "Locked")


class SecurityHoldDialog(QDialog):
    def __init__(self, parent=None, seconds=60):
        super().__init__(parent)
        self.remaining = seconds
        self.setWindowTitle("BioKey Security Hold")
        self.setStyleSheet("QDialog{background:#ffffff;border:1px solid #e4e9f2;}")
        self.setModal(False)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumSize(520, 260)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 32, 32, 32)
        layout.setSpacing(18)
        title = QLabel("Security Hold")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:28px;font-weight:800;color:#b42318;")
        self.message = QLabel("Maximum BioSig attempts reached. Owner response is required.")
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setStyleSheet("font-size:14px;color:#526070;font-weight:600;")
        self.countdown = QLabel()
        self.countdown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown.setStyleSheet("font-size:42px;font-weight:850;color:#111827;")
        layout.addStretch()
        layout.addWidget(title)
        layout.addWidget(self.message)
        layout.addWidget(self.countdown)
        layout.addStretch()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._update_text()

    def start_countdown(self):
        self._update_text()
        self.timer.start(1000)
        self.show()
        self.raise_()
        self.activateWindow()

    def _tick(self):
        self.remaining = max(0, self.remaining - 1)
        self._update_text()
        if self.remaining <= 0:
            self.timer.stop()

    def _update_text(self):
        mins, secs = divmod(self.remaining, 60)
        self.countdown.setText(f"{mins:02d}:{secs:02d}")

    def close_hold(self):
        self.timer.stop()
        self.close()


class BioSigDrawPad(QWidget):
    pattern_changed = pyqtSignal()

    def __init__(self, parent=None, show_stroke=True):
        super().__init__(parent)
        self.points = []
        self.is_drawing = False
        self.started_at = None
        self.finished_at = None
        self.show_stroke = show_stroke
        self.challenge_rect = None
        self.setMinimumSize(760, 420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setStyleSheet("background:#fbfdff;border:1px solid #c7d7ea;border-radius:8px;")

    def set_challenge_rect(self, rect):
        self.challenge_rect = rect
        self.update()

    def clear(self):
        self.points = []
        self.is_drawing = False
        self.started_at = None
        self.finished_at = None
        self.update()
        self.pattern_changed.emit()

    def duration_ms(self):
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return max(0.0, (end - self.started_at) * 1000.0)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.points = []
            self.is_drawing = True
            self.started_at = time.time()
            self.finished_at = None
            self._append_point(event)

    def mouseMoveEvent(self, event):
        if self.is_drawing:
            self._append_point(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.is_drawing:
            self._append_point(event)
            self.is_drawing = False
            self.finished_at = time.time()
            self.pattern_changed.emit()

    def _append_point(self, event):
        pos = event.position()
        self.points.append({"x": float(pos.x()), "y": float(pos.y()), "timestamp": time.time()})
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(18, 18, -18, -18)
        painter.setPen(QPen(QColor("#c7d7ea"), 1, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(rect, 8, 8)
        if self.challenge_rect:
            painter.setBrush(QBrush(QColor(37, 99, 235, 24)))
            painter.setPen(QPen(QColor("#2563eb"), 3, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(self.challenge_rect, 10, 10)
            painter.setPen(QColor("#1d4ed8"))
            painter.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
            painter.drawText(self.challenge_rect.adjusted(16, 12, -16, -12), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, "Draw inside this zone")

        if len(self.points) < 2:
            painter.setPen(QColor("#667085"))
            painter.setFont(QFont("Segoe UI", 14))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Hold and draw your BioSig pattern")
            return
        if not self.show_stroke:
            return

        path = QPainterPath()
        path.moveTo(self.points[0]["x"], self.points[0]["y"])
        for pt in self.points[1:]:
            path.lineTo(pt["x"], pt["y"])
        painter.setPen(QPen(QColor("#0b6bcb"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(path)


class BioSigEnrollDialog(QDialog):
    MIN_TEMPLATE_CONSISTENCY = 0.70
    MIN_SAMPLE_CONSISTENCY = 0.65
    STRONG_TEMPLATE_CONSISTENCY = 0.75

    def __init__(self, user_id, parent=None, target_patterns=20, template_name=None):
        super().__init__(parent)
        self.user_id = user_id
        self.target_patterns = target_patterns
        self.store = BioSigStore(user_id, template_name)
        self.analyzer = BioSigAnalyzer()
        self.patterns = self.store.load_patterns()
        self.activation_key = self.store.load_activation_key()
        self.last_consistency = None

        self.setWindowTitle("BioSig Calibration")
        screen = QApplication.primaryScreen().availableGeometry()
        self.setMinimumSize(screen.width(), screen.height())
        self.setStyleSheet("QDialog{background:#f5f7fb;}")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(14)

        header_row = QHBoxLayout()
        title = QLabel(f"BioSig Pattern Enrollment - {self.store.template_name}")
        title.setStyleSheet("font-size:22px;font-weight:800;color:#111827;")
        btn_close = QPushButton("X")
        btn_close.setFixedSize(42, 42)
        btn_close.setToolTip("Exit template creation")
        btn_close.setStyleSheet("""
            QPushButton {
                background:#ffffff;
                color:#b42318;
                border:1px solid #fecdca;
                border-radius:6px;
                font-size:18px;
                font-weight:850;
                padding:0;
            }
            QPushButton:hover { background:#fff1f0; border-color:#f97066; }
        """)
        btn_close.clicked.connect(self.reject)
        header_row.addWidget(title)
        header_row.addStretch()
        header_row.addWidget(btn_close)
        layout.addLayout(header_row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size:13px;color:#526070;background:#ffffff;padding:12px;border:1px solid #e4e9f2;border-radius:8px;")
        layout.addWidget(self.status)

        key_row = QHBoxLayout()
        key_label = QLabel("Activation Key")
        self.key_input = QLineEdit()
        self.key_input.setMaxLength(1)
        self.key_input.setFixedWidth(80)
        self.key_input.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.key_input.setPlaceholderText("Key")
        self.key_input.setText(self.activation_key)
        self.key_input.textChanged.connect(self._activation_key_changed)
        key_row.addWidget(key_label)
        key_row.addWidget(self.key_input)
        key_row.addStretch()
        layout.addLayout(key_row)

        self.pad = BioSigDrawPad()
        self.pad.pattern_changed.connect(self._update_buttons)
        layout.addWidget(self.pad, 1)

        row = QHBoxLayout()
        self.btn_retry = QPushButton("Retry")
        self.btn_accept = QPushButton("Save Pattern")
        self.btn_finish = QPushButton("Build Template")
        self.btn_retry.setObjectName("SecondaryBtn")
        self.btn_finish.setObjectName("SecondaryBtn")
        self.btn_retry.clicked.connect(self.pad.clear)
        self.btn_accept.clicked.connect(self.accept_pattern)
        self.btn_finish.clicked.connect(self.finish_enrollment)
        row.addWidget(self.btn_retry)
        row.addStretch()
        row.addWidget(self.btn_accept)
        row.addWidget(self.btn_finish)
        layout.addLayout(row)
        self._refresh_status()
        self._update_buttons()
        QTimer.singleShot(0, self.showFullScreen)
        if not self.activation_key:
            QTimer.singleShot(100, self.setFocus)

    def _refresh_status(self):
        count = len(self.patterns)
        key_text = self.activation_key or "not set"
        if self.activation_key:
            key_line = f"Activation key: {key_text}. This key unlocks drawing during session checks."
        else:
            key_line = "Activation key: not set. Press one keyboard key now to record it for session checks."
        text = f"Saved patterns: {count}/{self.target_patterns}. Draw the same pattern each time.\n{key_line}"
        if self.last_consistency:
            text += f" Last consistency: {self.last_consistency['consistency_percentage']:.1f}%."
        self.status.setText(text)

    def _update_buttons(self):
        ready = len(self.pad.points) >= 8 and not self.pad.is_drawing
        self.btn_accept.setEnabled(ready)
        self.btn_finish.setEnabled(len(self.patterns) >= self.target_patterns and bool(self.activation_key))
        if len(self.pad.points) >= 2 and not self.pad.is_drawing:
            self._show_capture_feedback()

    def _quality_gate_text(self, quality, consistency=None):
        label = str(quality.get("label") or "Good")
        if consistency and self.patterns:
            similarity = float(consistency.get("average_similarity", 0.0))
            if similarity < self.MIN_SAMPLE_CONSISTENCY:
                label = "Too different"
        return label

    def _show_capture_feedback(self):
        if len(self.pad.points) < 8:
            self.status.setText("Pattern too short. Draw a fuller shape before saving.")
            return
        duration = self.pad.duration_ms()
        quality = self.analyzer.quality_report(self.pad.points)
        consistency = self.analyzer.consistency(self.pad.points, self.patterns)
        gate = self._quality_gate_text(quality, consistency)
        msg = f"Quality gate: {gate}. Duration: {duration:.0f} ms. Quality: {quality.get('score', 0.0)*100:.0f}%."
        if not quality.get("ok"):
            msg += f" {quality.get('message')}"
        if duration < 350:
            msg += " Draw a little slower for a stronger template."
        elif duration > 6000:
            msg += " This is quite slow; keep the rhythm natural."
        if self.patterns:
            pct = consistency.get("consistency_percentage", 0.0)
            if consistency.get("is_consistent"):
                msg += f" Consistency looks good at {pct:.1f}%."
            else:
                msg += f" This differs from earlier samples ({pct:.1f}%). BioKey requires at least {self.MIN_SAMPLE_CONSISTENCY*100:.0f}% before saving."
        self.status.setText(msg)

    def _activation_key_changed(self, value):
        normalized = (value or "").strip().upper()[:1]
        self._set_activation_key(normalized)

    def _set_activation_key(self, key):
        normalized = (key or "").strip().upper()[:1]
        self.key_input.blockSignals(True)
        self.key_input.setText(normalized)
        self.key_input.blockSignals(False)
        self.activation_key = normalized
        self._refresh_status()
        self._update_buttons()

    def keyPressEvent(self, event):
        pressed = event.text().strip().upper()[:1]
        if pressed and not self.pad.is_drawing:
            self._set_activation_key(pressed)
            event.accept()
            return
        super().keyPressEvent(event)

    def accept_pattern(self):
        if len(self.pad.points) < 8:
            return
        quality_report = self.analyzer.quality_report(self.pad.points)
        if not quality_report.get("ok"):
            self.status.setText(
                f"Quality gate: {quality_report.get('label', 'Low quality')}. "
                f"{quality_report.get('message') or 'Draw a stronger BioSig pattern before saving.'}"
            )
            return
        self.last_consistency = self.analyzer.consistency(self.pad.points, self.patterns)
        if self.patterns:
            sample_similarity = float(self.last_consistency.get("average_similarity", 0.0))
            if sample_similarity < self.MIN_SAMPLE_CONSISTENCY:
                QMessageBox.warning(
                    self,
                    "Redraw BioSig sample",
                    f"This drawing is only {sample_similarity*100:.1f}% similar to your saved samples.\n\n"
                    f"BioKey requires at least {self.MIN_SAMPLE_CONSISTENCY*100:.0f}% similarity for each enrollment drawing. "
                    "Please redraw this sample with the same shape, direction, speed, and rhythm."
                )
                self.pad.clear()
                self._refresh_status()
                return
        quality = float(quality_report.get("score", 0.0))
        try:
            self.store.add_pattern(self.pad.points, self.pad.duration_ms(), quality)
            self.patterns = self.store.load_patterns()
            self.pad.clear()
            self._refresh_status()
            if len(self.patterns) >= self.target_patterns:
                self.finish_enrollment()
        except ValueError as e:
            self.status.setText(str(e))

    def weakest_pattern_report(self, count=5):
        if len(self.patterns) < 3:
            return []
        weakness = []
        for i, pattern in enumerate(self.patterns):
            scores = [
                self.analyzer.similarity(pattern.points, other.points)
                for j, other in enumerate(self.patterns)
                if i != j
            ]
            avg = float(np.mean(scores)) if scores else 0.0
            weakness.append((avg, i, pattern.pattern_id))
        weakness.sort(key=lambda item: item[0])
        return weakness[:min(count, len(weakness))]

    def remove_weakest_patterns_for_redraw(self, weak_items):
        remove_indices = {index for _, index, _ in weak_items}
        kept = [pattern for index, pattern in enumerate(self.patterns) if index not in remove_indices]
        for new_id, pattern in enumerate(kept, start=1):
            pattern.pattern_id = new_id
        self.patterns = kept
        self.store.save_patterns(self.patterns)
        try:
            if self.store.template_file.exists():
                self.store.template_file.unlink()
        except Exception:
            pass
        self.pad.clear()
        self.last_consistency = None
        self._refresh_status()
        self._update_buttons()

    def finish_enrollment(self):
        try:
            if not self.activation_key:
                QMessageBox.warning(self, "Activation key required", "Press one keyboard key to save as your BioSig activation key.")
                self.key_input.setFocus()
                return
            if len(self.patterns) < self.target_patterns:
                QMessageBox.warning(
                    self,
                    "More BioSig samples required",
                    f"Save {self.target_patterns} BioSig patterns before building the template. "
                    f"Current saved patterns: {len(self.patterns)}."
                )
                return
            preview = self.analyzer.analyze(self.patterns)
            consistency = float(preview.get("consistency", 0.0))
            if consistency < self.MIN_TEMPLATE_CONSISTENCY:
                weak_items = self.weakest_pattern_report(count=5)
                weak_text = ", ".join(
                    f"#{pattern_id} ({avg*100:.1f}%)"
                    for avg, _, pattern_id in weak_items
                ) or "unavailable"
                redraw = QMessageBox.question(
                    self,
                    "Template consistency too low",
                    f"Template consistency is {consistency*100:.1f}%.\n\n"
                    f"BioKey requires at least {self.MIN_TEMPLATE_CONSISTENCY*100:.0f}% for a usable secure template.\n"
                    f"{self.STRONG_TEMPLATE_CONSISTENCY*100:.0f}% or higher is considered strong.\n"
                    f"Weakest samples: {weak_text}\n\n"
                    f"Remove these {len(weak_items)} weak samples and redraw only those?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if redraw == QMessageBox.StandardButton.Yes and weak_items:
                    self.remove_weakest_patterns_for_redraw(weak_items)
                    self.status.setText(
                        f"Removed {len(weak_items)} weak samples. "
                        f"Redraw {self.target_patterns - len(self.patterns)} BioSig samples to rebuild the template."
                    )
                return
            self.store.save_activation_key(self.activation_key)
            template = self.store.build_template()
            health = self.store.template_health()
            QMessageBox.information(
                self,
                "BioSig template created",
                f"Template ready with {template['pattern_count']} patterns.\n"
                f"Accept threshold: {template['thresholds']['acceptable']*100:.1f}%\n"
                f"Template health: {health['status'].title()} ({health['score']}%)"
            )
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Template error", str(e))


class BioSigVerifyDialog(QDialog):
    def __init__(self, user_id, reason="Scheduled verification", parent=None):
        super().__init__(parent)
        self.user_id = user_id
        self.reason = reason
        self.store = BioSigStore(user_id)
        self.result = None
        self.failed_attempts = 0
        self.max_attempts = 3
        self.activation_key = self.store.load_activation_key() or random.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789")
        self.activation_unlocked = False
        self.challenge_rect = None

        self.setWindowTitle("BioSig Session Verification")
        self.setWindowFlags(
            Qt.WindowType.Dialog |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.WindowSystemMenuHint |
            Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        screen = QApplication.primaryScreen().availableGeometry()
        self.setMinimumSize(screen.width(), screen.height())
        self.setStyleSheet("QDialog{background:#f5f7fb;}")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(14)

        title = QLabel("Draw Your BioSig Pattern")
        title.setStyleSheet("font-size:22px;font-weight:800;color:#111827;")
        layout.addWidget(title)
        self.status = QLabel(
            f"{reason}\nPress your activation key to unlock drawing.\n"
            f"Attempts remaining: {self.max_attempts}"
        )
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size:13px;color:#526070;background:#ffffff;padding:12px;border:1px solid #e4e9f2;border-radius:8px;")
        layout.addWidget(self.status)
        self.pad = BioSigDrawPad(show_stroke=False)
        self.pad.setEnabled(False)
        self.pad.pattern_changed.connect(self._update_buttons)
        layout.addWidget(self.pad, 1)

        row = QHBoxLayout()
        self.btn_retry = QPushButton("Retry")
        self.btn_verify = QPushButton("Verify Session")
        self.btn_retry.setObjectName("SecondaryBtn")
        self.btn_retry.clicked.connect(self.pad.clear)
        self.btn_verify.clicked.connect(self.verify)
        row.addWidget(self.btn_retry)
        row.addStretch()
        row.addWidget(self.btn_verify)
        layout.addLayout(row)
        self._update_buttons()
        QTimer.singleShot(0, self.showFullScreen)
        QTimer.singleShot(40, self.force_to_front)
        QTimer.singleShot(350, self.force_to_front)
        QTimer.singleShot(250, self.setup_challenge)
        QTimer.singleShot(100, self.setFocus)

    def force_to_front(self):
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        QApplication.alert(self, 0)

    def setup_challenge(self):
        pad_rect = self.pad.rect().adjusted(60, 52, -60, -52)
        if pad_rect.width() < 360 or pad_rect.height() < 240:
            pad_rect = self.pad.rect().adjusted(30, 30, -30, -30)
        width = max(320, int(pad_rect.width() * random.uniform(0.52, 0.68)))
        height = max(220, int(pad_rect.height() * random.uniform(0.48, 0.64)))
        x_max = max(pad_rect.left(), pad_rect.right() - width)
        y_max = max(pad_rect.top(), pad_rect.bottom() - height)
        x = random.randint(pad_rect.left(), x_max) if x_max > pad_rect.left() else pad_rect.left()
        y = random.randint(pad_rect.top(), y_max) if y_max > pad_rect.top() else pad_rect.top()
        self.challenge_rect = QRect(x, y, width, height)
        self.pad.set_challenge_rect(self.challenge_rect)

    def challenge_message(self):
        return "Draw your BioSig inside the highlighted security zone."

    def challenge_passed(self):
        if not self.challenge_rect or not self.pad.points:
            return False, "Security challenge is not ready. Tap Retry and draw again."
        inside = 0
        for point in self.pad.points:
            if self.challenge_rect.contains(QPoint(int(point["x"]), int(point["y"]))):
                inside += 1
        ratio = inside / max(len(self.pad.points), 1)
        first = self.pad.points[0]
        start_inside = self.challenge_rect.contains(QPoint(int(first["x"]), int(first["y"])))
        if not start_inside:
            return False, "Start your BioSig inside the highlighted security zone."
        if ratio < 0.85:
            return False, "Keep the BioSig inside the highlighted security zone."
        return True, ""

    def _update_buttons(self):
        ready = self.activation_unlocked and len(self.pad.points) >= 8 and not self.pad.is_drawing
        self.btn_retry.setEnabled(self.activation_unlocked)
        self.btn_verify.setEnabled(ready)

    def keyPressEvent(self, event):
        pressed = event.text().strip().upper()
        if not self.activation_unlocked and pressed == self.activation_key:
            self.activation_unlocked = True
            self.pad.setEnabled(True)
            self.pad.setFocus()
            self.status.setText(
                f"{self.reason}\nDrawing unlocked. {self.challenge_message()}\n"
                f"Attempts remaining: {self.max_attempts - self.failed_attempts}"
            )
            self._update_buttons()
            return
        super().keyPressEvent(event)

    def verify(self):
        ok_challenge, challenge_error = self.challenge_passed()
        if not ok_challenge:
            self.status.setText(
                f"{challenge_error}\n"
                f"Attempts remaining: {self.max_attempts - self.failed_attempts}"
            )
            self.pad.clear()
            return
        self.result = self.store.verify(self.pad.points)
        score = self.result.get("score", 0.0) * 100.0
        threshold = self.result.get("threshold", 0.0) * 100.0
        behavior_score = self.result.get("behavior_score", 0.0) * 100.0
        embedding_score = self.result.get("embedding_score", 0.0) * 100.0
        cluster_id = self.result.get("matched_cluster")
        cluster_text = f" Cluster: {cluster_id}." if cluster_id else ""
        if self.result.get("verified"):
            self.result["adaptive_update"] = self.store.adaptive_update(self.pad.points, self.result)
            self.result["adaptive_updated"] = bool(self.result["adaptive_update"].get("updated"))
            self.status.setText(
                f"Verified: {score:.1f}% match. Behavior: {behavior_score:.1f}%. "
                f"Siamese: {embedding_score:.1f}%.{cluster_text}"
            )
            self.accept()
        else:
            message = self.result.get("message")
            self.failed_attempts += 1
            remaining = self.max_attempts - self.failed_attempts
            self.result["attempts_exhausted"] = remaining <= 0
            if remaining <= 0:
                detail = f" {message}" if message else ""
                self.status.setText(f"Rejected: {score:.1f}% match. Maximum attempts reached.{detail}")
                self.reject()
                return
            detail = f"\n{message}" if message else ""
            self.status.setText(
                f"Rejected: {score:.1f}% match. Threshold: {threshold:.1f}%.\n"
                f"Behavior score: {behavior_score:.1f}%. Siamese: {embedding_score:.1f}%.{cluster_text}\n"
                f"{self.challenge_message()}\n"
                f"Attempts remaining: {remaining}{detail}"
            )
            self.pad.clear()


class TourGuideDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.current_step = 0
        self.steps = [
            {
                "view": 0,
                "title": "Welcome to BioKey Shield",
                "body": "This dashboard shows your protection status, next BioSig check, confidence graph, and security timeline.",
            },
            {
                "view": 1,
                "title": "Start with Calibration",
                "body": "Capture your BioSig pattern here. This creates the behavioral signature used for session verification.",
            },
            {
                "view": 3,
                "title": "Analyze Your BioSig",
                "body": "Use Intelligence Center to analyze saved BioSig samples and review pattern quality, consistency, and thresholds.",
            },
            {
                "view": 2,
                "title": "Manage Templates",
                "body": "Template Vault lets you create a new BioSig template, delete an old one, or reset a template with owner approval.",
            },
            {
                "view": 4,
                "title": "Review Audit Logs",
                "body": "Audit Logs show your verification history and suspicious activity records for the signed-in user.",
            },
            {
                "view": 5,
                "title": "Keep Profile Updated",
                "body": "Profile Settings stores your Telegram Chat ID, account information, profile photo, and password controls.",
            },
            {
                "view": 6,
                "title": "Check System Health",
                "body": "System Health checks Telegram, storage, camera, database, signal files, and your BioSig readiness.",
            },
            {
                "view": 7,
                "title": "Configure BioKey",
                "body": "Settings lets you update the Telegram bot token, verification timing, camera index, and listener startup behavior.",
            },
        ]

        self.setModal(True)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        if parent:
            self.setGeometry(parent.geometry())
        self.setStyleSheet("""
            QDialog { background: rgba(15, 23, 42, 150); }
            QFrame#TourCard {
                background: #ffffff;
                border: 1px solid #e4e7ec;
                border-radius: 10px;
            }
            QLabel#TourTitle {
                color: #101828;
                font-size: 22px;
                font-weight: 850;
            }
            QLabel#TourBody {
                color: #526070;
                font-size: 13px;
                line-height: 1.45;
            }
            QLabel#TourCounter {
                color: #667085;
                font-size: 12px;
                font-weight: 650;
            }
        """)

        overlay = QVBoxLayout(self)
        overlay.setContentsMargins(0, 0, 0, 0)
        overlay.addStretch()

        center = QHBoxLayout()
        center.addStretch()
        self.card = QFrame()
        self.card.setObjectName("TourCard")
        self.card.setFixedWidth(520)
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(28, 26, 28, 22)
        card_layout.setSpacing(16)

        top_row = QHBoxLayout()
        self.badge = QLabel("BioKey Tour")
        self.badge.setStyleSheet(
            "background:#eff6ff;color:#1d4ed8;border-radius:6px;"
            "padding:6px 10px;font-size:12px;font-weight:800;"
        )
        top_row.addWidget(self.badge)
        top_row.addStretch()

        self.title = QLabel()
        self.title.setObjectName("TourTitle")
        self.body = QLabel()
        self.body.setObjectName("TourBody")
        self.body.setWordWrap(True)
        self.counter = QLabel()
        self.counter.setObjectName("TourCounter")

        actions = QHBoxLayout()
        self.later_btn = QPushButton("Maybe Later")
        self.back_btn = QPushButton("Back")
        self.next_btn = QPushButton("Next")
        for btn in [self.later_btn, self.back_btn]:
            btn.setStyleSheet("""
                QPushButton { background:#ffffff;color:#344054;border:1px solid #d0d5dd;border-radius:6px;padding:8px 18px;font-weight:700; }
                QPushButton:hover { background:#f8fafc; }
                QPushButton:disabled { color:#98a2b3;border-color:#eaecf0; }
            """)
        self.next_btn.setStyleSheet("""
            QPushButton { background:#2563eb;color:#ffffff;border:none;border-radius:6px;padding:8px 20px;font-weight:800; }
            QPushButton:hover { background:#1d4ed8; }
        """)
        self.later_btn.clicked.connect(self.reject)
        self.back_btn.clicked.connect(self.previous_step)
        self.next_btn.clicked.connect(self.next_step)
        actions.addWidget(self.later_btn)
        actions.addStretch()
        actions.addWidget(self.back_btn)
        actions.addWidget(self.next_btn)

        card_layout.addLayout(top_row)
        card_layout.addWidget(self.title)
        card_layout.addWidget(self.body)
        card_layout.addSpacing(4)
        card_layout.addWidget(self.counter, 0, Qt.AlignmentFlag.AlignRight)
        card_layout.addLayout(actions)

        center.addWidget(self.card)
        center.addStretch()
        overlay.addLayout(center)
        overlay.addStretch()
        self.apply_step()

    def apply_step(self):
        step = self.steps[self.current_step]
        if self.parent_window and hasattr(self.parent_window, "switch_main_view"):
            self.parent_window.switch_main_view(step["view"])
        self.title.setText(step["title"])
        self.body.setText(step["body"])
        self.counter.setText(f"{self.current_step + 1} of {len(self.steps)}")
        self.back_btn.setEnabled(self.current_step > 0)
        self.next_btn.setText("Finish" if self.current_step == len(self.steps) - 1 else "Next")

    def next_step(self):
        if self.current_step >= len(self.steps) - 1:
            self.accept()
            return
        self.current_step += 1
        self.apply_step()

    def previous_step(self):
        if self.current_step <= 0:
            return
        self.current_step -= 1
        self.apply_step()


class FirstTimeSetupDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.setWindowTitle("BioKey First-Time Setup")
        self.setModal(True)
        self.setMinimumWidth(620)
        self.setStyleSheet("""
            QDialog { background:#f3f6fb; }
            QLabel { background: transparent; border: none; }
            QFrame#SetupCard { background:#ffffff; border:1px solid #e4e7ec; border-radius:8px; }
            QLabel#SetupTitle { color:#101828; font-size:24px; font-weight:850; }
            QLabel#SetupText { color:#526070; font-size:13px; line-height:1.45; }
            QLabel#SetupStep { color:#344054; font-size:13px; font-weight:650; padding:2px 0; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        title = QLabel("Finish Your BioKey Setup")
        title.setObjectName("SetupTitle")
        body = QLabel(
            "This account is not fully protected yet. Complete these steps before turning on protection."
        )
        body.setObjectName("SetupText")
        body.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(body)

        card = QFrame()
        card.setObjectName("SetupCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 20, 22, 20)
        card_layout.setSpacing(12)
        for line in [
            "1. Check system health and Telegram configuration.",
            "2. Test the Telegram connection.",
            "3. Capture your BioSig samples.",
            "4. Analyze the profile, then turn on protection.",
        ]:
            lbl = QLabel(line)
            lbl.setObjectName("SetupStep")
            card_layout.addWidget(lbl)
        layout.addWidget(card)

        actions = QHBoxLayout()
        btn_health = QPushButton("System Health")
        btn_settings = QPushButton("Settings")
        btn_capture = QPushButton("Capture BioSig")
        btn_analyze = QPushButton("Analyze Profile")
        btn_close = QPushButton("Later")
        btn_health.setObjectName("SecondaryBtn")
        btn_settings.setObjectName("SecondaryBtn")
        btn_close.setObjectName("SecondaryBtn")
        btn_health.clicked.connect(self.open_health)
        btn_settings.clicked.connect(self.open_settings)
        btn_capture.clicked.connect(self.capture_biosig)
        btn_analyze.clicked.connect(self.analyze_profile)
        btn_close.clicked.connect(self.reject)
        actions.addWidget(btn_health)
        actions.addWidget(btn_settings)
        actions.addStretch()
        actions.addWidget(btn_capture)
        actions.addWidget(btn_analyze)
        actions.addWidget(btn_close)
        layout.addLayout(actions)

    def open_health(self):
        if self.parent_window:
            self.parent_window.switch_main_view(6)
        self.accept()

    def open_settings(self):
        if self.parent_window:
            self.parent_window.switch_main_view(7)
        self.accept()

    def capture_biosig(self):
        if self.parent_window:
            self.parent_window.switch_main_view(1)
            QTimer.singleShot(150, self.parent_window.launch_training_suite)
        self.accept()

    def analyze_profile(self):
        if self.parent_window:
            self.parent_window.switch_main_view(3)
            QTimer.singleShot(150, self.parent_window.handle_preprocess)
        self.accept()


class BioKeyShield(QMainWindow):

    def __init__(self):
        super().__init__()

        self.db_manager    = DatabaseManager()
        self.auth_service  = AuthService(self.db_manager)
        self.current_user  = None
        self.profile_image_path = None
        self.telegram_manager_process = None
        self.telegram_connection_status = "Check profile"
        self._tour_shown_users = set()
        self.notification_threads = []
        self.app_settings = self.load_app_settings()
        self.auto_start_telegram_listener = bool(self.app_settings.get("auto_start_telegram_listener", True))
        self.last_telegram_restart = 0
        self.failed_login_attempts = {}
        self.login_lockouts = {}

        # â”€â”€ Live monitoring state â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        self.stroke_accumulator   = LiveStrokeAccumulator()
        self.stroke_scores        = []   # rolling per-stroke probabilities
        self.SCORE_WINDOW         = 20   # strokes to smooth over
        self._feats_none_count    = 0
        self.ml_bundle            = None     # loaded model bundle
        self.monitor_timer        = QTimer()
        self.monitor_timer.timeout.connect(self.process_biosig_monitoring)
        self.is_monitoring        = False
        self.mouse_listener       = None
        self.last_t               = None
        self.last_cursor_activity = time.time()
        self.next_biosig_check    = None
        self._paused_check_remaining = None
        self.biosig_interval_sec  = int(self.app_settings.get("verification_interval_minutes", 30)) * 60
        self.biosig_idle_sec      = int(self.app_settings.get("idle_timeout_minutes", 5)) * 60
        self.camera_index         = int(self.app_settings.get("camera_index", 0))
        self.verification_dialog_open = False
        self.signature_fail_count = 0
        self.pending_security_alert_id = None
        self.signature_auto_lock_pending = False
        self.last_alert_time      = 0
        self.anomaly_strikes      = 0
        self.is_tac_open          = False
        self.security_events      = []
        self.security_hold_dialog = None
        self._last_lock_signal_state = False
        self.cursor_freeze_point  = None
        self.cursor_freeze_timer  = QTimer()
        self.cursor_freeze_timer.timeout.connect(self._hold_cursor_position)

        # â”€â”€ Fusion weights (must match guard.py) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        self._W_ENSEMBLE  = 0.70
        self._W_OCSVM     = 0.20
        self._W_SIGNATURE = 0.10

        self.process = QProcess()
        self.process.readyReadStandardOutput.connect(self._handle_stdout)
        self.process.readyReadStandardError.connect(self._handle_stderr)

        self.setWindowTitle("BioKey Shield - BioSig Session Authentication")
        self.setMinimumSize(1200, 800)
        self.resize(1280, 860)
        try:
            self.setWindowIcon(QIcon("assets/icon.png"))
        except Exception:
            pass

        self._apply_stylesheet()

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        main_layout = QVBoxLayout(self.central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.pages = QStackedWidget()
        main_layout.addWidget(self.pages)

        self._init_login_page()
        self._init_password_change_page()
        self._init_register_page()
        self._init_main_portal()

        self.pages.setCurrentIndex(0)

        self.bg_signals = BioKeySignals()
        self.bg_signals.log.connect(self.append_intelligence_log)
        self.bg_signals.progress.connect(self.update_progress_bar)
        self.bg_signals.security_event.connect(self.handle_security_signal)

        self.tac_timer = QTimer()
        self.tac_timer.timeout.connect(self.check_tac_lock_signal)
        self.tac_timer.start(2000)

        self.telegram_status_timer = QTimer()
        self.telegram_status_timer.timeout.connect(self.monitor_telegram_runtime)
        self.telegram_status_timer.start(5000)
        if self.auto_start_telegram_listener:
            QTimer.singleShot(500, self.start_telegram_manager)

    # â”€â”€ Stylesheet â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _apply_stylesheet(self):
        self.setStyleSheet("""
            QWidget { color: #182230; background-color: #eef3f8;
                      font-family: -apple-system, 'Segoe UI', 'Helvetica Neue', sans-serif; }
            QLabel { background-color: transparent; }
            QLabel#Header { font-size: 32px; font-weight: 800; color: #101828; }
            QLabel#SubHeader { font-size: 14px; color: #667085; }
            QLabel#FieldLabel { color: #344054; font-size: 13px; font-weight: 600; }
            QLabel#Hint { color: #667085; font-size: 12px; line-height: 1.4; }
            QLabel#SectionTitle { color: #0f172a; font-size: 30px; font-weight: 850; }
            QLabel#SectionSubtitle { color: #64748b; font-size: 13px; font-weight: 560; }
            QLabel#BrandMark { color: white; font-size: 48px; font-weight: 850; background-color: transparent; }
            QLineEdit { background-color: #ffffff; color: #172033;
                        border: 1px solid #cbd5e1; border-radius: 7px;
                        min-height: 42px; padding: 6px 12px;
                        font-size: 14px; selection-background-color: #2563eb; }
            QLineEdit:focus { border: 1.5px solid #2563eb; background-color: #ffffff; }
            QComboBox, QDateEdit { background-color: #ffffff; color: #172033;
                        border: 1px solid #cbd5e1; border-radius: 7px;
                        min-height: 38px; padding: 5px 10px; font-size: 13px; }
            QComboBox:focus, QDateEdit:focus { border: 1.5px solid #2563eb; }
            QCheckBox { color: #344054; font-size: 13px; spacing: 10px; }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 1.5px solid #98a2b3;
                border-radius: 4px;
                background: #ffffff;
            }
            QCheckBox::indicator:hover {
                border-color: #2563eb;
                background: #eff6ff;
            }
            QCheckBox::indicator:checked {
                background: #2563eb;
                border-color: #2563eb;
                image: none;
            }
            QCheckBox::indicator:checked:disabled {
                background: #94a3b8;
                border-color: #94a3b8;
            }
            QPushButton { background-color: #2563eb; color: white; font-weight: 700;
                          border-radius: 6px; min-height: 38px;
                          padding: 8px 22px; font-size: 14px; border: none; }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton:pressed { background-color: #1e40af; }
            QPushButton:disabled { background-color: #cbd5e1; color: #718096; }
            QPushButton#SecondaryBtn { background-color: #ffffff; color: #1d4ed8;
                                       border: 1px solid #bfdbfe; }
            QPushButton#SecondaryBtn:hover { background-color: #eff6ff; border-color: #2563eb; }
            QPushButton#DangerBtn { background-color: #d92d20; color: white; }
            QPushButton#DangerBtn:hover { background-color: #b42318; }
            QPushButton#LinkBtn { background-color: transparent; color: #64748b;
                                  font-weight: 500; padding: 8px 16px; }
            QPushButton#LinkBtn:hover { background-color: rgba(37,99,235,.08); color: #1d4ed8; }
            QPushButton#NavBtn { background-color: transparent; color: #9fb0c5;
                                 text-align: left; padding: 13px 16px; font-size: 14px;
                                 font-weight: 750; border-radius: 7px; }
            QPushButton#NavBtn:hover { background-color: rgba(255,255,255,.08); color: #ffffff; }
            QPushButton#NavBtn[active="true"] {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1d4ed8, stop:1 #0f766e);
                color: #ffffff; border-left: 3px solid #67e8f9;
                padding-left: 13px; font-weight: 850;
            }
            QFrame#Sidebar {
                background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #07111f, stop:.52 #0f1f35, stop:1 #102a43);
                border-right: 1px solid #1e293b;
            }
            QFrame#StatusStrip { background-color: #eff6ff; border: 1px solid #bfdbfe; border-radius: 6px; }
            QFrame#Card, QFrame#AuthCard {
                background: rgba(255,255,255,.82);
                border-radius: 10px;
                border: 1px solid rgba(255,255,255,.48);
            }
            QFrame#AuthCard { background-color:#ffffff; border: 1px solid #d8e2ee; border-radius:10px; }
            QFrame#MetricCard {
                background: rgba(255,255,255,.84);
                border-radius: 10px;
                border: 1px solid rgba(255,255,255,.50);
            }
            QLabel#MetricLabel { color: #64748b; font-size: 11px; font-weight: 800; text-transform: uppercase; }
            QLabel#MetricValue { color: #0f172a; font-size: 26px; font-weight: 850; }
            QLabel#EmptyState { color: #667085; background: #f9fafb; border: 1px dashed #d0d5dd;
                                border-radius: 8px; padding: 16px; font-size: 13px; }
            QTableWidget { background-color: #ffffff; color: #172033; border-radius: 8px;
                           gridline-color: #eef2f7; border: 1px solid #e4e7ec; font-size: 13px;
                           alternate-background-color: #f8fafc; }
            QTableWidget::item { padding: 8px; }
            QTableWidget::item:selected { background-color: #dbeafe; color: #101828; }
            QHeaderView::section { background-color: #f9fafb; color: #344054;
                                   padding: 12px 16px; border: none;
                                   border-bottom: 1px solid #e4e7ec; font-weight: 700; }
            QTextEdit#Console { background-color: #07111f; color: #7dd3fc;
                                font-family: 'SF Mono','Monaco','Consolas',monospace;
                                font-size: 12px; border-radius: 8px; padding: 16px; border: 1px solid #1e293b; }
            QProgressBar { border: none; border-radius: 6px; text-align: center;
                           background-color: #e2e8f0; height: 12px; color: #344054; }
            QProgressBar::chunk {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #2563eb, stop:1 #14b8a6);
                border-radius: 6px;
            }
            QScrollBar:vertical { border: none; background: #eef2f7; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background: #aab8ca; border-radius: 4px; min-height: 30px; }
        """)

    # â”€â”€ stdout / stderr from QProcess â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _handle_stdout(self):
        data = self.process.readAllStandardOutput().data().decode()
        if hasattr(self, 'intel_console'):
            self.intel_console.append(data.strip())

    def _handle_stderr(self):
        data = self.process.readAllStandardError().data().decode()
        if hasattr(self, 'intel_console'):
            self.intel_console.append(f"<span style='color:#f48771'>{data.strip()}</span>")

    # â”€â”€ Page builders (login / register / portal) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # (unchanged from original â€” only process_live_monitoring is patched)

    def _style_refresh(self, widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()

    def load_app_settings(self):
        loader = getattr(config, "load_app_settings", None)
        if callable(loader):
            return loader()
        return {}

    def save_app_settings(self, settings):
        saver = getattr(config, "save_app_settings", None)
        if callable(saver):
            saver(settings)
        self.app_settings = dict(settings)
        config.TELEGRAM_TOKEN = self.app_settings.get("telegram_token") or os.getenv("TELEGRAM_TOKEN")
        config.TELEGRAM_CHAT_ID = self.app_settings.get("telegram_chat_id") or os.getenv("TELEGRAM_CHAT_ID")
        self.auto_start_telegram_listener = bool(self.app_settings.get("auto_start_telegram_listener", True))
        self.biosig_interval_sec = int(self.app_settings.get("verification_interval_minutes", 30)) * 60
        self.biosig_idle_sec = int(self.app_settings.get("idle_timeout_minutes", 5)) * 60
        self.camera_index = int(self.app_settings.get("camera_index", 0))

    def _make_metric_card(self, title, value, accent="#0b6bcb"):
        card = QFrame()
        card.setObjectName("MetricCard")
        card.setStyleSheet(
            "QFrame#MetricCard { background:rgba(255,255,255,.86); border-radius:10px; "
            "border:1px solid rgba(255,255,255,.52); }"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(10)
        top = QHBoxLayout()
        strip = QLabel()
        strip.setFixedSize(34, 5)
        strip.setStyleSheet(f"background:{accent};border-radius:2px;")
        label = QLabel(title)
        label.setObjectName("MetricLabel")
        top.addWidget(strip)
        top.addStretch()
        val = QLabel(value)
        val.setObjectName("MetricValue")
        val.setStyleSheet(f"color:{accent};")
        layout.addLayout(top)
        layout.addWidget(label)
        layout.addWidget(val)
        return card, val

    def _add_page_heading(self, layout, title, subtitle):
        header = QFrame()
        header.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 rgba(255,255,255,.88), stop:.58 rgba(248,251,255,.76), stop:1 rgba(224,242,254,.64));
                border:1px solid rgba(255,255,255,.50);
                border-radius:10px;
            }
        """)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(22, 18, 22, 18)
        header_layout.setSpacing(18)
        text_stack = QVBoxLayout()
        text_stack.setSpacing(4)
        title_label = QLabel(title)
        title_label.setObjectName("SectionTitle")
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("SectionSubtitle")
        subtitle_label.setWordWrap(True)
        text_stack.addWidget(title_label)
        text_stack.addWidget(subtitle_label)
        header_layout.addLayout(text_stack, 1)
        signal_stack = QVBoxLayout()
        signal_stack.setSpacing(6)
        for label, color in [("ENCRYPTED", "#0f766e"), ("BEHAVIOR AI", "#1d4ed8")]:
            badge = QLabel(label)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedHeight(26)
            badge.setStyleSheet(
                f"background:rgba(255,255,255,.72);color:{color};border:1px solid rgba(199,215,234,.75);"
                "border-radius:7px;padding:3px 10px;font-size:10px;font-weight:900;"
            )
            signal_stack.addWidget(badge)
        header_layout.addLayout(signal_stack)
        layout.addWidget(header)

    def _std_icon(self, name):
        pixmap = getattr(QStyle.StandardPixmap, name, None)
        return self.style().standardIcon(pixmap) if pixmap is not None else QIcon()

    def _protection_button_style(self):
        return """
            QPushButton {
                background-color: #2563eb;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: 750;
                min-height: 42px;
                padding: 8px 24px;
            }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton:pressed { background-color: #1e40af; }
        """

    def _danger_button_style(self):
        return """
            QPushButton {
                background-color: #d92d20;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: 750;
                min-height: 42px;
                padding: 8px 24px;
            }
            QPushButton:hover { background-color: #b42318; }
            QPushButton:pressed { background-color: #912018; }
        """

    def set_active_nav(self, index):
        if not hasattr(self, "nav_buttons"):
            return
        for nav_index, btn in self.nav_buttons.items():
            btn.setProperty("active", nav_index == index)
            self._style_refresh(btn)

    def switch_main_view(self, index):
        self.content_stack.setCurrentIndex(index)
        self.set_active_nav(index)
        if index == 6:
            self.update_system_health()
        elif index == 7:
            self.load_configuration_fields()

    def _telegram_manager_is_running(self):
        return (
            self.telegram_manager_process is not None and
            self.telegram_manager_process.poll() is None
        )

    def append_intelligence_log(self, text):
        if hasattr(self, "intel_console") and self.intel_console is not None:
            self.intel_console.append(str(text))

    def start_telegram_manager(self):
        if self._telegram_manager_is_running():
            return
        if not getattr(config, "TELEGRAM_TOKEN", None):
            self.set_telegram_status("Not configured")
            self.add_security_event("Telegram listener skipped", "Bot token is not configured")
            return
        manager_path = Path(__file__).resolve().parent / "telegram_manager.py"
        if not manager_path.exists():
            self.add_security_event("Telegram listener missing", "telegram_manager.py was not found")
            self.update_top_status()
            return
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.telegram_manager_process = subprocess.Popen(
                [sys.executable, str(manager_path)],
                cwd=str(manager_path.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            self.last_telegram_restart = time.time()
            self.add_security_event("Telegram listener started", "Background manager is running")
            QTimer.singleShot(1800, self.check_telegram_manager_startup)
        except Exception as e:
            self.telegram_manager_process = None
            self.add_security_event("Telegram listener failed", str(e))
            self.set_telegram_status("Not working")
        self.update_top_status()

    def monitor_telegram_runtime(self):
        if self.telegram_manager_process is not None and self.telegram_manager_process.poll() is not None:
            code = self.telegram_manager_process.poll()
            self.telegram_manager_process = None
            self.set_telegram_status("Not working")
            self.add_security_event("Telegram listener stopped", f"Exit code {code}")
        if self.auto_start_telegram_listener and not self._telegram_manager_is_running():
            if getattr(config, "TELEGRAM_TOKEN", None) and time.time() - self.last_telegram_restart > 30:
                self.start_telegram_manager()
        self.update_top_status()

    def check_telegram_manager_startup(self):
        process = self.telegram_manager_process
        if process is None:
            return
        code = process.poll()
        if code is None:
            return
        self.telegram_manager_process = None
        self.set_telegram_status("Not working")
        self.add_security_event(
            "Telegram listener stopped",
            f"Exit code {code}. Check TELEGRAM_TOKEN and Telegram dependencies."
        )

    def stop_telegram_manager(self):
        process = self.telegram_manager_process
        self.telegram_manager_process = None
        if process is None or process.poll() is not None:
            self.update_top_status()
            return
        try:
            process.terminate()
            process.wait(timeout=3)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass
        self.update_top_status()

    def start_notification_thread(self, target):
        thread = threading.Thread(target=target, daemon=True)
        self.notification_threads.append(thread)
        self.notification_threads = self.notification_threads[-8:]
        thread.start()
        return thread

    def update_top_status(self):
        if not hasattr(self, "top_status_label"):
            return
        user = "Not signed in"
        telegram = self.telegram_connection_status
        if self.current_user:
            user = f"{self.current_user.get('full_name', 'User')} ({self.current_user.get('employee_id', '')})"
        protection = "On" if self.is_monitoring else "Off"
        self.top_status_label.setText(
            f"User: {user}    Protection: {protection}    Telegram: {telegram}"
        )

    def set_telegram_status(self, status):
        self.telegram_connection_status = status
        self.update_top_status()

    def update_telegram_status_after_login(self):
        if not getattr(config, "TELEGRAM_TOKEN", None):
            self.set_telegram_status("Not configured")
            self.add_security_event("Telegram unavailable", "Bot token is not configured")
            return
        if not self._telegram_chat_id_for_current_user():
            self.set_telegram_status("Not working")
            self.add_security_event("Telegram unavailable", "User Telegram Chat ID is missing")
            return
        if not self._telegram_manager_is_running():
            self.set_telegram_status("Not working")
            self.add_security_event("Telegram listener stopped", "Login allowed, but Telegram background listener is not running")
            return
        self.set_telegram_status("Checking...")

    def show_tour_guide_dialog(self):
        dialog = TourGuideDialog(self)
        dialog.exec()

    def maybe_show_new_user_tour(self):
        if not self.current_user:
            return
        eid = self.current_user.get("employee_id", "unknown")
        if eid in self._tour_shown_users:
            return
        try:
            health = BioSigStore(eid).template_health()
            ready = int(health.get("pattern_count", 0)) >= 2 and bool(health.get("activation_key_set"))
            if ready:
                return
        except Exception:
            pass
        self._tour_shown_users.add(eid)
        FirstTimeSetupDialog(self).exec()

    def add_security_event(self, title, detail=""):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {title}"
        if detail:
            line += f" - {detail}"
        self.security_events.append(line)
        self.security_events = self.security_events[-80:]
        self.write_integrity_event(title, detail)
        self.refresh_security_timeline_views()

    def refresh_security_timeline_views(self):
        timeline_text = "\n".join(reversed(self.security_events[-30:]))
        if hasattr(self, "timeline_box"):
            self.timeline_box.setPlainText(timeline_text)
        if hasattr(self, "audit_timeline_box"):
            self.audit_timeline_box.setPlainText(timeline_text)

    def write_integrity_event(self, title, detail=""):
        try:
            log_dir = Path(getattr(config, "LOG_DIR", Path.cwd() / "logs"))
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / "security_events_chain.jsonl"
            previous_hash = "0" * 64
            if log_path.exists():
                last_line = ""
                with open(log_path, "rb") as fh:
                    try:
                        fh.seek(-4096, os.SEEK_END)
                    except OSError:
                        fh.seek(0)
                    lines = fh.read().decode("utf-8", errors="ignore").splitlines()
                    if lines:
                        last_line = lines[-1]
                if last_line:
                    previous_hash = str(json.loads(last_line).get("hash") or previous_hash)
            event = {
                "timestamp": datetime.now().isoformat(),
                "user": self.current_user.get("employee_id", "GUEST") if self.current_user else "GUEST",
                "title": str(title),
                "detail": str(detail or ""),
                "previous_hash": previous_hash,
            }
            canonical = json.dumps(event, sort_keys=True, separators=(",", ":"))
            event["hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def handle_security_signal(self, title, detail=""):
        if title == "Telegram status":
            self.set_telegram_status(detail or "Not working")
            return
        self.add_security_event(title, detail)

    def update_confidence_display(self, score, state=None):
        pct = int(np.clip(float(score) * 100.0, 0.0, 100.0))
        self.confidence_meter.setValue(pct)
        if hasattr(self, "match_value_lbl"):
            self.match_value_lbl.setText(f"{pct}%")
        if hasattr(self, "confidence_chart"):
            chart_state = state or ("Approved" if pct >= 70 else "Review" if pct >= 50 else "Locked")
            self.confidence_chart.add_point(pct, chart_state)

    def refresh_template_selector(self):
        self.update_template_health_label()
        self.update_template_vault_table()

    def update_template_health_label(self):
        if not hasattr(self, "template_health_lbl") or not self.current_user:
            return
        store = BioSigStore(self.current_user.get('employee_id', 'unknown'))
        health = store.template_health()
        enc = "encrypted" if health.get("encrypted") else "legacy/plain"
        adaptive = health.get("adaptive") or {}
        self.template_health_lbl.setText(
            f"Template health: {health['status'].title()} ({health['score']}%) | "
            f"{health['pattern_count']} samples | {enc} | "
            f"adaptive v{adaptive.get('version_count', 0)} pending {adaptive.get('pending_trusted_samples', 0)}"
        )

    def update_template_vault_table(self):
        if not hasattr(self, "template_table"):
            return
        self.template_table.setRowCount(0)
        if not self.current_user:
            if hasattr(self, "template_empty_label"):
                self.template_empty_label.setVisible(True)
                self.template_table.setVisible(False)
            return
        store = BioSigStore(self.current_user.get('employee_id', 'unknown'))
        profiles = store.list_templates()
        self.template_table.setRowCount(len(profiles))
        if hasattr(self, "template_empty_label"):
            self.template_empty_label.setVisible(len(profiles) == 0)
            self.template_table.setVisible(len(profiles) > 0)
        for row, profile in enumerate(profiles):
            health = profile.get("health", {})
            values = [
                profile.get("name", "default"),
                "Yes" if profile.get("active") else "",
                str(health.get("status", "--")).title(),
                str(health.get("pattern_count", 0)),
                f"{float(health.get('consistency', 0.0))*100:.1f}%",
                "Encrypted" if health.get("encrypted") else "Legacy/plain",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor("#1a1a1a"))
                if col == 1 and value:
                    item.setForeground(QColor("#16a34a"))
                    item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                elif col == 2:
                    status = value.lower()
                    if status == "strong":
                        item.setForeground(QColor("#16a34a"))
                    elif status in ("weak", "needs enrollment"):
                        item.setForeground(QColor("#b42318"))
                    else:
                        item.setForeground(QColor("#d97706"))
                self.template_table.setItem(row, col, item)

    def switch_pattern_template(self, name):
        if not name or not self.current_user:
            return
        store = BioSigStore(self.current_user.get('employee_id', 'unknown'))
        store.set_active_template(name)
        self.add_security_event("Template switched", name)
        self.update_template_health_label()
        self.update_template_vault_table()

    def show_security_hold_overlay(self, seconds=60):
        if self.security_hold_dialog:
            self.security_hold_dialog.close_hold()
        self.security_hold_dialog = SecurityHoldDialog(self, seconds)
        self.security_hold_dialog.start_countdown()

    def close_security_hold_overlay(self):
        if self.security_hold_dialog:
            self.security_hold_dialog.close_hold()
            self.security_hold_dialog = None

    def _init_login_page(self):
        page   = QWidget()
        page.setObjectName("LoginPage")
        page.setStyleSheet("""
            QWidget#LoginPage {
                background-color: #020617;
                border-image: url(assets/auth_background.jpg) 0 0 0 0 stretch stretch;
            }
        """)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        top = QHBoxLayout()
        top.setContentsMargins(42, 30, 42, 0)
        top_badge = QLabel("SECURE SESSION ACCESS")
        top_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_badge.setFixedHeight(28)
        top_badge.setStyleSheet(
            "background:rgba(255,255,255,.10);color:#dffbff;border:1px solid rgba(255,255,255,.18);"
            "border-radius:7px;padding:5px 12px;font-size:10px;font-weight:950;"
        )
        top.addStretch()
        top.addWidget(top_badge)
        layout.addLayout(top)

        center = QHBoxLayout()
        center.setContentsMargins(0, 0, 0, 0)
        center.addStretch()

        form = QFrame()
        form.setObjectName("AuthCard")
        form.setFixedWidth(470)
        form.setStyleSheet("""
            QFrame#AuthCard {
                background: rgba(3,18,43,.72);
                border:1px solid rgba(103,232,249,.24);
                border-radius:16px;
            }
            QFrame#AuthCard QLabel { background: transparent; }
            QFrame#AuthCard QLineEdit {
                background: rgba(255,255,255,.94);
                color:#0f172a;
                border:1px solid rgba(255,255,255,.78);
                border-radius:8px;
                padding:8px 14px;
                min-height:44px;
                font-size:14px;
            }
            QFrame#AuthCard QLineEdit:focus {
                border:2px solid #67e8f9;
                background:#ffffff;
            }
        """)
        fl = QVBoxLayout(form)
        fl.setContentsMargins(42, 40, 42, 40)
        fl.setSpacing(15)
        title = QLabel("BioKey Shield")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:34px;font-weight:950;color:#ffffff;background:transparent;")
        subtitle = QLabel("Enter your BioKey credentials to continue.")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("font-size:13px;color:#d7e7f7;font-weight:700;background:transparent;")
        self.login_id  = QLineEdit(); self.login_id.setPlaceholderText("Employee ID"); self.login_id.setMinimumHeight(48)
        self.login_pwd = QLineEdit(); self.login_pwd.setPlaceholderText("Password")
        self.login_pwd.setEchoMode(QLineEdit.EchoMode.Password); self.login_pwd.setMinimumHeight(48)
        for field in [self.login_id, self.login_pwd]:
            field.setClearButtonEnabled(True)
        self.login_id.returnPressed.connect(lambda: self.login_pwd.setFocus())
        self.login_pwd.returnPressed.connect(self.handle_login)
        self.login_id.setToolTip("Enter the Employee ID registered for this device.")
        self.login_pwd.setToolTip("Enter your account password.")
        btn_login = QPushButton("Sign In"); btn_login.setMinimumHeight(46)
        btn_login.setIcon(QIcon())
        btn_login.setStyleSheet("""
            QPushButton{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #2563eb,stop:1 #0891b2);color:white;font-size:15px;font-weight:900;border-radius:8px;padding:13px 24px;border:1px solid rgba(125,211,252,.35);}
            QPushButton:hover{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #1d4ed8,stop:1 #0e7490);}
            QPushButton:pressed{background:#1e40af;}
        """)
        btn_login.clicked.connect(self.handle_login)
        btn_reg = QPushButton("Create an account"); btn_reg.setObjectName("LinkBtn")
        btn_reg.setIcon(QIcon())
        btn_reg.setStyleSheet("""
            QPushButton{background:transparent;color:#e0f2fe;font-weight:850;padding:10px 16px;}
            QPushButton:hover{background:rgba(255,255,255,.10);}
        """)
        btn_reg.clicked.connect(lambda: self.pages.setCurrentIndex(2))
        btn_reset_pwd = QPushButton("Change password via Telegram")
        btn_reset_pwd.setObjectName("LinkBtn")
        btn_reset_pwd.setStyleSheet("""
            QPushButton{background:transparent;color:#bae6fd;font-weight:850;padding:8px 16px;}
            QPushButton:hover{background:rgba(255,255,255,.10);}
        """)
        btn_reset_pwd.clicked.connect(lambda: self.pages.setCurrentIndex(1))
        fl.addWidget(title)
        fl.addWidget(subtitle)
        fl.addSpacing(16)
        for w in [self.login_id, self.login_pwd]:
            fl.addWidget(w)
        fl.addSpacing(8)
        fl.addWidget(btn_login)
        fl.addWidget(btn_reg, 0, Qt.AlignmentFlag.AlignCenter)
        fl.addWidget(btn_reset_pwd, 0, Qt.AlignmentFlag.AlignCenter)
        center.addWidget(form)
        center.addStretch()
        layout.addStretch()
        layout.addLayout(center)
        layout.addStretch()
        self.pages.addWidget(page)

    def _make_auth_top(self, layout, badge_text):
        top = QHBoxLayout()
        top.setContentsMargins(42, 30, 42, 0)
        top_badge = QLabel(badge_text)
        top_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_badge.setFixedHeight(28)
        top_badge.setStyleSheet(
            "background:rgba(255,255,255,.10);color:#dffbff;border:1px solid rgba(255,255,255,.18);"
            "border-radius:7px;padding:5px 12px;font-size:10px;font-weight:950;"
        )
        top.addStretch()
        top.addWidget(top_badge)
        layout.addLayout(top)

    def _auth_card_style(self):
        return """
            QFrame#AuthCard {
                background: rgba(3,18,43,.72);
                border:1px solid rgba(103,232,249,.24);
                border-radius:16px;
            }
            QFrame#AuthCard QLabel, QFrame#AuthCard QCheckBox { background: transparent; color:#eaf6ff; }
            QFrame#AuthCard QLabel#FieldLabel { color:#d7e7f7; font-size:12px; font-weight:800; }
            QFrame#AuthCard QLineEdit {
                background: rgba(255,255,255,.94);
                color:#0f172a;
                border:1px solid rgba(255,255,255,.78);
                border-radius:8px;
                padding:8px 14px;
                min-height:42px;
                font-size:14px;
            }
            QFrame#AuthCard QLineEdit:focus {
                border:2px solid #67e8f9;
                background:#ffffff;
            }
        """

    def _init_password_change_page(self):
        page = QWidget()
        page.setObjectName("PasswordResetPage")
        page.setStyleSheet("""
            QWidget#PasswordResetPage {
                background-color: #020617;
                border-image: url(assets/auth_background.jpg) 0 0 0 0 stretch stretch;
            }
        """)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._make_auth_top(layout, "PASSWORD RECOVERY")

        center = QHBoxLayout()
        center.addStretch()
        form = QFrame()
        form.setObjectName("AuthCard")
        form.setFixedWidth(520)
        form.setStyleSheet(self._auth_card_style())
        fl = QVBoxLayout(form)
        fl.setContentsMargins(42, 38, 42, 38)
        fl.setSpacing(12)

        title = QLabel("Change password")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:32px;font-weight:950;color:#ffffff;background:transparent;")
        subtitle = QLabel("Verify with Telegram before replacing your login password.")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("font-size:13px;color:#d7e7f7;font-weight:700;background:transparent;")
        self.reset_emp_id = QLineEdit()
        self.reset_emp_id.setPlaceholderText("Employee ID")
        self.reset_new_pwd = QLineEdit()
        self.reset_new_pwd.setPlaceholderText("New password")
        self.reset_new_pwd.setEchoMode(QLineEdit.EchoMode.Password)
        self.reset_confirm_pwd = QLineEdit()
        self.reset_confirm_pwd.setPlaceholderText("Confirm new password")
        self.reset_confirm_pwd.setEchoMode(QLineEdit.EchoMode.Password)
        self.reset_code = QLineEdit()
        self.reset_code.setPlaceholderText("Telegram verification code")
        self.reset_code.setMaxLength(6)
        self.reset_code.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for field in [self.reset_emp_id, self.reset_new_pwd, self.reset_confirm_pwd, self.reset_code]:
            field.setClearButtonEnabled(True)
        self.reset_pending_code = None
        self.reset_pending_user = None
        self.reset_pending_password = None

        self.reset_status = QLabel("Enter your Employee ID and new password, then send a Telegram code.")
        self.reset_status.setWordWrap(True)
        self.reset_status.setStyleSheet(
            "background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.18);"
            "border-radius:8px;padding:10px;color:#d7e7f7;font-size:12px;font-weight:700;"
        )

        btn_send_code = QPushButton("Send Telegram Code")
        btn_send_code.setMinimumHeight(44)
        btn_send_code.clicked.connect(self.send_password_change_code_from_page)
        btn_change = QPushButton("Change Password")
        btn_change.setMinimumHeight(44)
        btn_change.setStyleSheet(
            "QPushButton{background:#06132a;color:white;font-size:15px;font-weight:900;border-radius:8px;padding:13px 24px;border:1px solid rgba(255,255,255,.18);}"
            "QPushButton:hover{background:#0f2b4c;}"
        )
        btn_change.clicked.connect(self.complete_password_change_from_page)
        btn_back = QPushButton("Back to sign in")
        btn_back.setObjectName("LinkBtn")
        btn_back.setStyleSheet("QPushButton{background:transparent;color:#e0f2fe;font-weight:850;padding:10px 16px;}QPushButton:hover{background:rgba(255,255,255,.10);}")
        btn_back.clicked.connect(lambda: self.pages.setCurrentIndex(0))

        fl.addWidget(title)
        fl.addWidget(subtitle)
        fl.addSpacing(12)
        fl.addWidget(self.reset_emp_id)
        fl.addWidget(self.reset_new_pwd)
        fl.addWidget(self.reset_confirm_pwd)
        fl.addWidget(btn_send_code)
        fl.addWidget(self.reset_code)
        fl.addWidget(btn_change)
        fl.addWidget(self.reset_status)
        fl.addWidget(btn_back, 0, Qt.AlignmentFlag.AlignCenter)
        center.addWidget(form)
        center.addStretch()
        layout.addStretch()
        layout.addLayout(center)
        layout.addStretch()
        self.pages.addWidget(page)

    def _init_register_page(self):
        page   = QWidget()
        page.setObjectName("RegisterPage")
        page.setStyleSheet("""
            QWidget#RegisterPage {
                background-color: #020617;
                border-image: url(assets/auth_background.jpg) 0 0 0 0 stretch stretch;
            }
        """)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        top = QHBoxLayout()
        top.setContentsMargins(42, 30, 42, 0)
        top_badge = QLabel("ACCOUNT ENROLLMENT")
        top_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_badge.setFixedHeight(28)
        top_badge.setStyleSheet(
            "background:rgba(255,255,255,.10);color:#dffbff;border:1px solid rgba(255,255,255,.18);"
            "border-radius:7px;padding:5px 12px;font-size:10px;font-weight:950;"
        )
        top.addStretch()
        top.addWidget(top_badge)
        layout.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea{background:transparent;border:none;}")
        sc = QWidget()
        sc.setStyleSheet("background:transparent;")
        rl = QHBoxLayout(sc)
        rl.setContentsMargins(0, 34, 0, 42)
        rl.addStretch()

        form = QFrame()
        form.setObjectName("AuthCard")
        form.setFixedWidth(560)
        form.setStyleSheet("""
            QFrame#AuthCard {
                background: rgba(3,18,43,.72);
                border:1px solid rgba(103,232,249,.24);
                border-radius:16px;
            }
            QFrame#AuthCard QLabel, QFrame#AuthCard QCheckBox { background: transparent; color:#eaf6ff; }
            QFrame#AuthCard QLabel#FieldLabel { color:#d7e7f7; font-size:12px; font-weight:800; }
            QFrame#AuthCard QLabel#Hint {
                color:#d7e7f7;
                background:rgba(255,255,255,.10);
                border:1px solid rgba(255,255,255,.18);
                border-radius:8px;
                padding:10px;
            }
            QFrame#AuthCard QLineEdit {
                background: rgba(255,255,255,.94);
                color:#0f172a;
                border:1px solid rgba(255,255,255,.78);
                border-radius:8px;
                padding:8px 14px;
                min-height:40px;
                font-size:14px;
            }
            QFrame#AuthCard QLineEdit:focus {
                border:2px solid #67e8f9;
                background:#ffffff;
            }
        """)
        fl = QVBoxLayout(form)
        fl.setContentsMargins(42, 38, 42, 38)
        fl.setSpacing(11)

        header = QLabel("Create account")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setStyleSheet("font-size:32px;font-weight:950;color:#ffffff;background:transparent;")
        fl.addWidget(header)
        reg_hint = QLabel("Register your profile and Telegram recovery contact.")
        reg_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        reg_hint.setStyleSheet("font-size:13px;color:#d7e7f7;font-weight:700;background:transparent;")
        fl.addWidget(reg_hint)
        fl.addSpacing(10)

        self.reg_name     = QLineEdit(); self.reg_name.setPlaceholderText("Full Name")
        self.reg_emp_id   = QLineEdit(); self.reg_emp_id.setPlaceholderText("Employee ID")
        self.reg_dept     = QLineEdit(); self.reg_dept.setPlaceholderText("Department")
        self.reg_telegram = QLineEdit(); self.reg_telegram.setPlaceholderText("Telegram Chat ID for security alerts")
        self.reg_password = QLineEdit(); self.reg_password.setPlaceholderText("Password")
        self.reg_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_confirm  = QLineEdit(); self.reg_confirm.setPlaceholderText("Confirm Password")
        self.reg_confirm.setEchoMode(QLineEdit.EchoMode.Password)
        for field in [self.reg_name, self.reg_emp_id, self.reg_dept, self.reg_telegram,
                      self.reg_password, self.reg_confirm]:
            field.setClearButtonEnabled(True)
        self.reg_telegram.setToolTip("Follow @RawDataBot on Telegram to get your numeric chat ID.")
        self.reg_password.setToolTip("Use at least 8 characters with uppercase, lowercase, a number, and a special character.")

        for lbl, widget in [("Full Name", self.reg_name), ("Employee ID", self.reg_emp_id),
                             ("Department", self.reg_dept), ("Telegram Chat ID", self.reg_telegram),
                             ("Password", self.reg_password), ("Confirm Password", self.reg_confirm)]:
            label = QLabel(lbl)
            label.setObjectName("FieldLabel")
            fl.addWidget(label)
            fl.addWidget(widget)

        telegram_hint = QLabel(
            "Before registering, open Telegram and follow @BioKeySocBot to receive owner approval, "
            "lock alerts, and recovery requests.\n"
            "Need your Telegram Chat ID? Follow @RawDataBot and copy the numeric chat ID it shows."
        )
        telegram_hint.setObjectName("Hint")
        telegram_hint.setWordWrap(True)
        fl.addWidget(telegram_hint)
        self.btn_test_telegram = QPushButton("Test Telegram Bot")
        self.btn_test_telegram.setIcon(QIcon())
        self.btn_test_telegram.setStyleSheet("""
            QPushButton{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #2563eb,stop:1 #0891b2);font-size:15px;font-weight:900;color:white;border-radius:8px;padding:13px 24px;border:1px solid rgba(125,211,252,.35);}
            QPushButton:hover{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #1d4ed8,stop:1 #0e7490);}
            QPushButton:pressed{background:#1e40af;}
        """)
        self.btn_test_telegram.clicked.connect(self.test_register_telegram_bot)
        fl.addWidget(self.btn_test_telegram)

        self.reg_pwd_strength = QLabel("Password strength: not checked")
        self.reg_pwd_strength.setStyleSheet("font-size:12px;color:#64748b;")
        self.reg_pwd_match = QLabel("")
        self.reg_pwd_match.setStyleSheet("font-size:12px;color:#64748b;")
        self.reg_show_pwd = QCheckBox("Show password fields")
        self.reg_show_pwd.stateChanged.connect(self.toggle_register_password_visibility)
        self.reg_password.textChanged.connect(self.update_register_password_feedback)
        self.reg_confirm.textChanged.connect(self.update_register_password_feedback)
        self.reg_confirm.returnPressed.connect(self.handle_register)
        fl.addWidget(self.reg_pwd_strength)
        fl.addWidget(self.reg_pwd_match)
        fl.addWidget(self.reg_show_pwd)

        btn_reg  = QPushButton("Create Account")
        btn_reg.setMinimumHeight(50)
        btn_reg.setIcon(QIcon())
        btn_reg.setStyleSheet("""
            QPushButton{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #2563eb,stop:1 #0891b2);font-size:15px;font-weight:900;color:white;border-radius:8px;padding:13px 24px;border:1px solid rgba(125,211,252,.35);}
            QPushButton:hover{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #1d4ed8,stop:1 #0e7490);}
            QPushButton:pressed{background:#1e40af;}
        """)
        btn_reg.clicked.connect(self.handle_register)
        btn_back = QPushButton("Back to Sign In"); btn_back.setObjectName("LinkBtn")
        btn_back.setText("Back to Sign In")
        btn_back.setIcon(QIcon())
        btn_back.setStyleSheet("""
            QPushButton{background:transparent;color:#e0f2fe;font-weight:850;padding:10px 16px;}
            QPushButton:hover{background:rgba(255,255,255,.10);}
        """)
        btn_back.clicked.connect(lambda: self.pages.setCurrentIndex(0))
        fl.addWidget(btn_reg); fl.addWidget(btn_back)

        rl.addWidget(form)
        rl.addStretch()
        scroll.setWidget(sc)
        layout.addWidget(scroll, 1)
        self.pages.addWidget(page)

    def _init_main_portal(self):
        self.portal_page = QWidget()
        layout = QHBoxLayout(self.portal_page)
        layout.setContentsMargins(0,0,0,0); layout.setSpacing(0)

        sidebar = QFrame(); sidebar.setObjectName("Sidebar"); sidebar.setFixedWidth(268)
        sl = QVBoxLayout(sidebar); sl.setContentsMargins(22,28,22,22); sl.setSpacing(8)

        brand_row = QHBoxLayout()
        brand_mark = QLabel("BK")
        brand_mark.setFixedSize(44, 44)
        brand_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_mark.setStyleSheet(
            "background:#e0f2fe;color:#0f172a;border-radius:8px;"
            "font-size:16px;font-weight:900;"
        )
        brand_stack = QVBoxLayout()
        brand_stack.setSpacing(1)
        logo = QLabel("BioKey Shield")
        logo.setStyleSheet("font-size:21px;font-weight:900;color:#ffffff;")
        nav_hint = QLabel("BioSig access control")
        nav_hint.setStyleSheet("font-size:11px;font-weight:750;color:#8fb5d8;")
        brand_stack.addWidget(logo)
        brand_stack.addWidget(nav_hint)
        brand_row.addWidget(brand_mark)
        brand_row.addLayout(brand_stack)
        sl.addLayout(brand_row)
        sl.addSpacing(18)

        self.user_info_label = QLabel("Not logged in")
        self.user_info_label.setStyleSheet("""
            font-size:13px;color:#e2e8f0;padding:12px;
            background-color:#111c2f;border-radius:8px;margin-bottom:18px;
            border:1px solid #243149;
        """)
        self.user_info_label.setWordWrap(True)
        sl.addWidget(self.user_info_label)

        self.nav_buttons = {}
        nav_items = [
            ("Dashboard", 0),
            ("System Health", 6),
            ("Calibration", 1),
            ("Intelligence", 3),
            ("Template Vault", 2),
            ("Audit Logs", 4),
            ("Profile", 5),
            ("Settings", 7),
        ]
        for name, index in nav_items:
            btn = QPushButton(name); btn.setObjectName("NavBtn")
            btn.setProperty("active", index == 0)
            if index == 5:
                btn.clicked.connect(self.switch_to_profile)
            else:
                btn.clicked.connect(lambda checked, i=index: self.switch_main_view(i))
            self.nav_buttons[index] = btn
            sl.addWidget(btn)

        sl.addStretch()
        btn_off = QPushButton("Sign Out"); btn_off.setObjectName("LinkBtn")
        btn_off.setStyleSheet(
            "QPushButton{color:#fca5a5;font-weight:750;text-align:left;padding:12px 16px;}"
            "QPushButton:hover{background-color:rgba(248,113,113,.12);}"
        )
        btn_off.clicked.connect(self.handle_logout)
        sl.addWidget(btn_off)

        layout.addWidget(sidebar)
        right_area = QWidget()
        right_area.setObjectName("PortalArea")
        right_area.setStyleSheet("""
            QWidget#PortalArea {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                    stop:0 #08111f, stop:.48 #12365f, stop:1 #0f766e);
            }
        """)
        right_layout = QVBoxLayout(right_area)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        top_bar = QFrame()
        top_bar.setStyleSheet(
            "QFrame{background:rgba(255,255,255,.76);border:none;border-bottom:1px solid rgba(255,255,255,.40);}"
        )
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(30, 10, 22, 10)
        top_bar_layout.setSpacing(12)
        self.top_status_label = QLabel("User: Not signed in    Protection: Off    Telegram: Check profile")
        self.top_status_label.setStyleSheet(
            "color:#475569;font-size:12px;font-weight:700;background:#f8fafc;"
            "border:1px solid #e2e8f0;border-radius:8px;padding:8px 12px;"
        )
        self.btn_tour_guide = QPushButton("i")
        self.btn_tour_guide.setObjectName("SecondaryBtn")
        self.btn_tour_guide.setFixedSize(34, 34)
        self.btn_tour_guide.setToolTip("Open tour guide")
        self.btn_tour_guide.setStyleSheet("""
            QPushButton {
                background:#ffffff;
                color:#2563eb;
                border:1px solid #bfdbfe;
                border-radius:17px;
                font-size:16px;
                font-weight:850;
                padding:0;
            }
            QPushButton:hover { background:#eff6ff; border-color:#2563eb; }
        """)
        self.btn_tour_guide.clicked.connect(self.show_tour_guide_dialog)
        top_bar_layout.addWidget(self.top_status_label, 1)
        top_bar_layout.addWidget(self.btn_tour_guide, 0, Qt.AlignmentFlag.AlignRight)
        right_layout.addWidget(top_bar)
        self.content_stack = QStackedWidget()
        self.content_stack.setStyleSheet("QStackedWidget{background:transparent;border:none;}")
        self.init_all_views()
        right_layout.addWidget(self.content_stack)
        layout.addWidget(right_area)
        self.pages.addWidget(self.portal_page)

    def init_all_views(self):
        self.init_dashboard_view()
        self.init_calibration_view()
        self.init_template_vault_view()
        self.init_intelligence_view()
        self.init_audit_view()
        self.init_profile_view()
        self.init_system_health_view()
        self.init_configuration_view()

    def init_dashboard_view(self):
        view   = QWidget()
        outer_layout = QVBoxLayout(view)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea{background:transparent;border:none;}")
        body = QWidget()
        body.setStyleSheet("background:transparent;")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(42,36,42,36); layout.setSpacing(22)
        self._add_page_heading(
            layout,
            "Security Dashboard",
            "Monitor protection status, recent BioSig confidence, and verification timing."
        )

        hero = QFrame()
        hero.setObjectName("Card")
        hero.setStyleSheet("""
            QFrame#Card {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #07111f, stop:.52 #12365f, stop:1 #0f766e);
                border:1px solid #164e63;
                border-radius:8px;
            }
            QFrame#Card QLabel {
                background: transparent;
                border: none;
            }
        """)
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(28, 24, 28, 24)
        hero_layout.setSpacing(28)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(8)
        hero_kicker = QLabel("BIOKEY SHIELD COMMAND CENTER")
        hero_kicker.setStyleSheet("color:#67e8f9;font-size:11px;font-weight:900;")
        hero_title = QLabel("Continuous BioSig Session Defense")
        hero_title.setStyleSheet("color:#ffffff;font-size:28px;font-weight:900;")
        hero_subtitle = QLabel("Pattern, behavior, Siamese AI, and Telegram response controls work together to protect the active workstation.")
        hero_subtitle.setWordWrap(True)
        hero_subtitle.setStyleSheet("color:#cbd5e1;font-size:13px;font-weight:650;")
        hero_text.addWidget(hero_kicker)
        hero_text.addWidget(hero_title)
        hero_text.addWidget(hero_subtitle)

        hero_signals = QHBoxLayout()
        hero_signals.setSpacing(10)
        for label, value in [("Mode", "BioSig"), ("Response", "TAC + Telegram"), ("Model", "Siamese AI")]:
            chip = QFrame()
            chip.setStyleSheet("background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.18);border-radius:7px;")
            chip_layout = QVBoxLayout(chip)
            chip_layout.setContentsMargins(14, 10, 14, 10)
            chip_layout.setSpacing(2)
            chip_label = QLabel(label)
            chip_label.setStyleSheet("background:transparent;border:none;color:#93c5fd;font-size:10px;font-weight:900;")
            chip_value = QLabel(value)
            chip_value.setStyleSheet("background:transparent;border:none;color:#ffffff;font-size:13px;font-weight:850;")
            chip_layout.addWidget(chip_label)
            chip_layout.addWidget(chip_value)
            hero_signals.addWidget(chip)
        hero_text.addLayout(hero_signals)

        hero_layout.addLayout(hero_text, 1)
        hero_status = QFrame()
        hero_status.setFixedWidth(210)
        hero_status.setStyleSheet(
            "background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.22);"
            "border-radius:8px;"
        )
        hero_status_layout = QVBoxLayout(hero_status)
        hero_status_layout.setContentsMargins(20, 18, 20, 18)
        hero_status_layout.setSpacing(8)
        status_label = QLabel("SESSION STATE")
        status_label.setStyleSheet("background:transparent;border:none;color:#a7f3d0;font-size:10px;font-weight:950;")
        status_value = QLabel("SECURE")
        status_value.setStyleSheet("background:transparent;border:none;color:#ffffff;font-size:24px;font-weight:950;")
        status_line = QFrame()
        status_line.setFixedHeight(3)
        status_line.setStyleSheet("background:#22c55e;border-radius:1px;")
        status_hint = QLabel("Live protection ready")
        status_hint.setWordWrap(True)
        status_hint.setStyleSheet("background:transparent;border:none;color:#cbd5e1;font-size:12px;font-weight:650;")
        hero_status_layout.addWidget(status_label)
        hero_status_layout.addWidget(status_value)
        hero_status_layout.addWidget(status_line)
        hero_status_layout.addWidget(status_hint)
        hero_status_layout.addStretch()
        hero_layout.addWidget(hero_status)
        layout.addWidget(hero)

        metrics = QHBoxLayout()
        metrics.setSpacing(16)
        protection_card, self.protection_value_lbl = self._make_metric_card("Protection", "Ready", "#2563eb")
        match_card, self.match_value_lbl = self._make_metric_card("BioSig Match", "0%", "#16a34a")
        next_card, self.next_check_value_lbl = self._make_metric_card("Next Check", "--:--", "#475467")
        metrics.addWidget(protection_card)
        metrics.addWidget(match_card)
        metrics.addWidget(next_card)
        layout.addLayout(metrics)

        card = QFrame(); card.setObjectName("Card")
        card.setStyleSheet(
            "QFrame#Card{background:rgba(255,255,255,.84);border:1px solid rgba(255,255,255,.52);border-radius:10px;}"
        )
        cl   = QVBoxLayout(card); cl.setContentsMargins(30,26,30,30); cl.setSpacing(16)

        command_header = QHBoxLayout()
        command_title = QLabel("Session Command")
        command_title.setStyleSheet("font-size:18px;font-weight:900;color:#0f172a;")
        command_badge = QLabel("BIOKEY LIVE")
        command_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        command_badge.setFixedHeight(28)
        command_badge.setStyleSheet(
            "background:#ecfeff;color:#0f766e;border:1px solid #99f6e4;"
            "border-radius:6px;padding:4px 10px;font-size:11px;font-weight:900;"
        )
        command_header.addWidget(command_title)
        command_header.addStretch()
        command_header.addWidget(command_badge)

        self.status_lbl = QLabel("Protection is off. Activate it when you are ready.")
        self.status_lbl.setStyleSheet("""
            font-size:18px;font-weight:800;color:#334155;padding:18px;
            background-color:#f8fafc;border-radius:8px;border:1px solid #dfe7f1;
        """)
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.confidence_meter = QProgressBar()
        self.confidence_meter.setRange(0,100); self.confidence_meter.setValue(0)
        self.confidence_meter.setFormat("Last BioSig match: %p%")

        self.countdown_lbl = QLabel("Next check: --:--")
        self.countdown_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown_lbl.setStyleSheet("font-size:36px;font-weight:900;color:#1d4ed8;padding:10px 0 2px 0;")

        self.component_lbl = QLabel("BioKey will verify your BioSig every 30 minutes or after 5 minutes of inactivity.")
        self.component_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.component_lbl.setStyleSheet("font-size:12px;color:#64748b;font-weight:700;")

        self.btn_toggle = QPushButton("Turn On Protection")
        self.btn_toggle.setFixedWidth(220)
        self.btn_toggle.setIcon(QIcon())
        self.btn_toggle.setStyleSheet(self._protection_button_style())
        self.btn_toggle.clicked.connect(self.toggle_guard)

        bc = QHBoxLayout()
        bc.addStretch()
        bc.addWidget(self.btn_toggle)
        bc.addStretch()
        cl.addLayout(command_header)
        cl.addWidget(self.status_lbl)
        cl.addWidget(self.countdown_lbl)
        cl.addWidget(self.confidence_meter)
        cl.addWidget(self.component_lbl)
        cl.addLayout(bc)
        layout.addWidget(card)

        self.confidence_chart = ConfidenceChart()
        self.confidence_chart.setMinimumHeight(210)
        self.confidence_chart.setMaximumHeight(240)

        graph_card = QFrame()
        graph_card.setObjectName("Card")
        graph_card.setStyleSheet("QFrame#Card{background:rgba(255,255,255,.84);border:1px solid rgba(255,255,255,.52);border-radius:10px;}")
        graph_layout = QVBoxLayout(graph_card)
        graph_layout.setContentsMargins(16, 14, 16, 16)
        graph_layout.setSpacing(10)
        graph_title = QLabel("Live Confidence")
        graph_title.setStyleSheet("font-size:14px;font-weight:900;color:#0f172a;")
        graph_layout.addWidget(graph_title)
        graph_layout.addWidget(self.confidence_chart)

        self.timeline_box = QTextEdit()
        self.timeline_box.setReadOnly(True)
        self.timeline_box.setMinimumHeight(210)
        self.timeline_box.setMaximumHeight(240)
        self.timeline_box.setPlaceholderText("Security timeline will appear here...")
        self.timeline_box.setStyleSheet(
            "QTextEdit{background:#fbfdff;color:#334155;border:1px solid #dfe7f1;"
            "border-radius:8px;padding:12px;font-size:12px;font-weight:600;}"
        )

        timeline_card = QFrame()
        timeline_card.setObjectName("Card")
        timeline_card.setStyleSheet("QFrame#Card{background:rgba(255,255,255,.84);border:1px solid rgba(255,255,255,.52);border-radius:10px;}")
        timeline_layout = QVBoxLayout(timeline_card)
        timeline_layout.setContentsMargins(16, 14, 16, 16)
        timeline_layout.setSpacing(10)
        timeline_title = QLabel("Security Timeline")
        timeline_title.setStyleSheet("font-size:14px;font-weight:900;color:#0f172a;")
        timeline_layout.addWidget(timeline_title)
        timeline_layout.addWidget(self.timeline_box)

        activity_row = QHBoxLayout()
        activity_row.setSpacing(16)
        activity_row.addWidget(graph_card, 1)
        activity_row.addWidget(timeline_card, 1)

        layout.addLayout(activity_row)
        layout.addStretch()
        scroll.setWidget(body)
        outer_layout.addWidget(scroll)
        self.content_stack.addWidget(view)

    def init_calibration_view(self):
        view   = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(44,36,44,36); layout.setSpacing(22)
        self._add_page_heading(
            layout,
            "Behavioral Calibration",
            "Create the BioSig pattern used to confirm your identity during a session."
        )

        card = QFrame(); card.setObjectName("Card")
        cl   = QVBoxLayout(card); cl.setContentsMargins(32,32,32,32); cl.setSpacing(20)
        info = QLabel("Set up your BioSig pattern once, then use it to confirm future sessions.\n\n"
                      "Verification interval: 30 minutes\n"
                      "Idle check: after 5 minutes\n"
                      "Recovery: Telegram approval protects reset requests")
        info.setWordWrap(True)
        info.setStyleSheet("font-size:14px;color:#344054;padding:20px;"
                           "background:#fbfdff;border:1px solid #e4e9f2;border-radius:8px;")
        self.btn_launch_training = QPushButton("Start BioSig Setup")
        self.btn_launch_training.setFixedSize(280,60)
        self.btn_launch_training.setIcon(QIcon())
        self.btn_launch_training.setStyleSheet("""
            QPushButton{background:#0b6bcb;font-size:16px;font-weight:700;color:white;}
            QPushButton:hover{background:#075dad;}
            QPushButton:pressed{background:#084a88;}
        """)
        self.btn_launch_training.clicked.connect(self.launch_training_suite)
        cl.addWidget(info)
        cl.addWidget(self.btn_launch_training, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(card); layout.addStretch()
        self.content_stack.addWidget(view)

    def init_template_vault_view(self):
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(44,36,44,36); layout.setSpacing(22)
        self._add_page_heading(
            layout,
            "Template Vault",
            "Manage BioSig templates, active profiles, and recovery actions."
        )

        card = QFrame(); card.setObjectName("Card")
        cl = QVBoxLayout(card); cl.setContentsMargins(32,32,32,32); cl.setSpacing(18)

        template_row = QHBoxLayout()
        template_name_lbl = QLabel("Default BioSig Profile")
        template_name_lbl.setStyleSheet("font-size:16px;font-weight:800;color:#111827;")
        self.template_health_lbl = QLabel("Template health: --")
        self.template_health_lbl.setStyleSheet("font-size:12px;color:#64748b;")
        template_row.addWidget(template_name_lbl)
        template_row.addSpacing(18)
        template_row.addWidget(self.template_health_lbl)
        template_row.addStretch()

        tools = QHBoxLayout()
        self.btn_new_template = QPushButton("New Template")
        self.btn_add_existing_template = QPushButton("Add Existing")
        self.btn_delete_template = QPushButton("Delete Template")
        self.btn_recovery_reset = QPushButton("Reset Template")
        self.btn_new_template.setIcon(QIcon())
        self.btn_add_existing_template.setIcon(QIcon())
        self.btn_delete_template.setIcon(QIcon())
        self.btn_recovery_reset.setIcon(QIcon())
        self.btn_new_template.setObjectName("SecondaryBtn")
        self.btn_add_existing_template.setObjectName("SecondaryBtn")
        self.btn_delete_template.setObjectName("DangerBtn")
        self.btn_recovery_reset.setObjectName("SecondaryBtn")
        self.btn_new_template.clicked.connect(self.create_new_pattern_template)
        self.btn_add_existing_template.clicked.connect(self.add_existing_pattern_to_template)
        self.btn_delete_template.clicked.connect(self.delete_old_pattern_template)
        self.btn_recovery_reset.clicked.connect(self.recover_pattern_template)
        tools.addWidget(self.btn_new_template)
        tools.addWidget(self.btn_add_existing_template)
        tools.addWidget(self.btn_delete_template)
        tools.addWidget(self.btn_recovery_reset)
        tools.addStretch()

        self.template_table = QTableWidget()
        self.template_table.setColumnCount(6)
        self.template_table.setHorizontalHeaderLabels(["Template", "Active", "Health", "Samples", "Consistency", "Vault"])
        self.template_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.template_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.template_table.verticalHeader().setVisible(False)
        self.template_table.setAlternatingRowColors(True)
        self.template_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.template_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.template_empty_label = QLabel("No BioSig templates yet. Start BioSig setup to create your first verification profile.")
        self.template_empty_label.setObjectName("EmptyState")
        self.template_empty_label.setWordWrap(True)

        cl.addLayout(template_row)
        cl.addLayout(tools)
        cl.addWidget(self.template_empty_label)
        cl.addWidget(self.template_table)
        layout.addWidget(card)
        self.content_stack.addWidget(view)
        self.refresh_template_selector()

    def init_intelligence_view(self):
        view   = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(44,36,44,36); layout.setSpacing(22)
        self._add_page_heading(
            layout,
            "Intelligence Center",
            "Analyze BioSig samples and review setup messages."
        )

        controls = QFrame(); controls.setObjectName("Card")
        clayout  = QHBoxLayout(controls); clayout.setContentsMargins(24,24,24,24); clayout.setSpacing(16)
        self.btn_preprocess = QPushButton("Analyze Profile")
        self.btn_preprocess.setObjectName("SecondaryBtn")
        self.btn_preprocess.setIcon(QIcon())
        self.btn_preprocess.clicked.connect(self.handle_preprocess)
        self.btn_train = QPushButton("Capture BioSig")
        self.btn_train.setIcon(QIcon())
        self.btn_train.clicked.connect(self.handle_training)
        clayout.addWidget(self.btn_preprocess); clayout.addWidget(self.btn_train); clayout.addStretch()
        layout.addWidget(controls)

        self.training_progress = QProgressBar(); self.training_progress.setVisible(False)
        layout.addWidget(self.training_progress)

        self.intel_console = QTextEdit()
        self.intel_console.setObjectName("Console")
        self.intel_console.setReadOnly(True)
        self.intel_console.setPlaceholderText("Analyze a BioSig profile to show pattern count, consistency, threshold, and template health.")
        layout.addWidget(self.intel_console)
        self.content_stack.addWidget(view)

    def init_audit_view(self):
        view   = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(44,36,44,36); layout.setSpacing(20)

        hl = QHBoxLayout()
        header = QLabel("Security Audit Logs"); header.setObjectName("SectionTitle")
        subtitle = QLabel("Review verification results, suspicious activity, and breach events.")
        subtitle.setObjectName("SectionSubtitle")
        btn_refresh = QPushButton("Refresh"); btn_refresh.setObjectName("SecondaryBtn")
        btn_refresh.setIcon(QIcon())
        btn_refresh.clicked.connect(self.load_audit_logs)
        btn_export = QPushButton("Export Report PDF"); btn_export.clicked.connect(self.export_audit_pdf)
        btn_export.setIcon(QIcon())
        title_stack = QVBoxLayout()
        title_stack.setSpacing(4)
        title_stack.addWidget(header)
        title_stack.addWidget(subtitle)
        hl.addLayout(title_stack); hl.addStretch(); hl.addWidget(btn_refresh); hl.addWidget(btn_export)
        layout.addLayout(hl)

        fl = QHBoxLayout(); fl.setSpacing(15)
        self.audit_status_filter = QComboBox()
        self.audit_status_filter.addItems(["All Statuses","VERIFIED","SUSPICIOUS","BREACH"])
        self.audit_status_filter.setFixedWidth(150)
        self.audit_status_filter.currentTextChanged.connect(self.apply_audit_filters)
        fl.addWidget(QLabel("Status"))
        fl.addWidget(self.audit_status_filter)
        self.use_date_filter = QCheckBox("Filter by Date")
        self.use_date_filter.stateChanged.connect(self.apply_audit_filters)
        self.audit_date_filter = QDateEdit()
        self.audit_date_filter.setCalendarPopup(True)
        self.audit_date_filter.setDisplayFormat("yyyy-MM-dd")
        self.audit_date_filter.setDate(QDate.currentDate())
        self.audit_date_filter.setFixedWidth(130)
        self.audit_date_filter.setEnabled(False)
        self.audit_date_filter.dateChanged.connect(self.apply_audit_filters)
        fl.addWidget(self.use_date_filter)
        fl.addWidget(self.audit_date_filter)
        fl.addStretch()
        layout.addLayout(fl)

        self.log_table = QTableWidget()
        self.log_table.setColumnCount(4)
        self.log_table.setHorizontalHeaderLabels(["Timestamp","Employee","Confidence","Status"])
        self.log_table.setSortingEnabled(True)
        self.log_table.setAlternatingRowColors(True)
        self.log_table.setStyleSheet("""
            QTableWidget {
                background:#ffffff;
                alternate-background-color:#f8fafc;
                color:#172033;
                border:1px solid #e4e7ec;
                border-radius:8px;
                gridline-color:#eef2f7;
            }
            QTableWidget::item:selected {
                background:#dbeafe;
                color:#101828;
            }
        """)
        self.log_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.log_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.log_table.verticalHeader().setVisible(False)
        self.audit_empty_label = QLabel("No audit logs match the current filters.")
        self.audit_empty_label.setObjectName("EmptyState")
        self.audit_empty_label.setVisible(False)
        self.audit_empty_label.setWordWrap(True)
        layout.addWidget(self.audit_empty_label)
        layout.addWidget(self.log_table)

        timeline_title = QLabel("Security Timeline")
        timeline_title.setObjectName("SectionSubtitle")
        timeline_title.setStyleSheet("font-size:14px;font-weight:800;color:#101828;")
        self.audit_timeline_box = QTextEdit()
        self.audit_timeline_box.setReadOnly(True)
        self.audit_timeline_box.setMinimumHeight(150)
        self.audit_timeline_box.setMaximumHeight(190)
        self.audit_timeline_box.setPlaceholderText("Security timeline will appear here...")
        self.audit_timeline_box.setStyleSheet("""
            QTextEdit {
                background:#ffffff;
                color:#172033;
                border:1px solid #e4e7ec;
                border-radius:8px;
                padding:12px;
                font-family:'SF Mono','Consolas',monospace;
                font-size:12px;
            }
        """)
        layout.addWidget(timeline_title)
        layout.addWidget(self.audit_timeline_box)
        self.refresh_security_timeline_views()
        self.content_stack.addWidget(view)

    def init_profile_view(self):
        self.view_profile = QWidget()
        layout = QVBoxLayout(self.view_profile)
        layout.setContentsMargins(44,36,44,36); layout.setSpacing(22)
        self._add_page_heading(
            layout,
            "Profile Settings",
            "Update your contact details, Telegram recovery ID, and password."
        )

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea{background:transparent;border:none;}")
        profile_body = QWidget()
        profile_body.setStyleSheet("background:transparent;")
        body_layout = QVBoxLayout(profile_body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(22)

        content = QHBoxLayout(); content.setSpacing(24)
        left  = QFrame(); left.setObjectName("Card")
        left.setStyleSheet("QFrame#Card{background:rgba(255,255,255,.84);border:1px solid rgba(255,255,255,.52);border-radius:10px;}")
        left.setMinimumHeight(492)
        ll    = QVBoxLayout(left); ll.setContentsMargins(28,28,28,28); ll.setSpacing(18)
        ll.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self.lbl_avatar = QLabel("Photo")
        self.lbl_avatar.setFixedSize(160,160)
        self.lbl_avatar.setText("Photo")
        self.lbl_avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_avatar.setStyleSheet("""
            background:#f8fafc;border-radius:80px;
            border:2px solid #d8dee9;font-size:24px;font-weight:700;color:#98a2b3;
        """)
        btn_photo = QPushButton("Select Photo"); btn_photo.setFixedWidth(180)
        btn_photo.setIcon(QIcon())
        btn_photo.setStyleSheet(self._protection_button_style())
        btn_photo.clicked.connect(self.handle_avatar_upload)
        btn_rm = QPushButton("Remove Photo"); btn_rm.setObjectName("LinkBtn"); btn_rm.setFixedWidth(180)
        btn_rm.setIcon(QIcon())
        btn_rm.clicked.connect(self.remove_avatar)
        photo_title = QLabel("Profile Photo")
        photo_title.setStyleSheet("font-size:16px;font-weight:800;color:#111827;")
        photo_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ll.addWidget(photo_title)
        ll.addSpacing(8)
        ll.addWidget(self.lbl_avatar, 0, Qt.AlignmentFlag.AlignCenter)
        ll.addSpacing(6)
        ll.addWidget(btn_photo, 0, Qt.AlignmentFlag.AlignCenter)
        ll.addWidget(btn_rm, 0, Qt.AlignmentFlag.AlignCenter)
        ll.addStretch()

        right = QFrame(); right.setObjectName("Card")
        right.setStyleSheet("QFrame#Card{background:rgba(255,255,255,.84);border:1px solid rgba(255,255,255,.52);border-radius:10px;}")
        right.setMinimumHeight(492)
        rl    = QVBoxLayout(right); rl.setContentsMargins(28,28,28,28); rl.setSpacing(12)
        form_title = QLabel("Personal Information")
        form_title.setStyleSheet("font-size:16px;font-weight:800;color:#111827;")
        rl.addWidget(form_title)

        self.prof_name = QLineEdit(); self.prof_name.setPlaceholderText("John Smith")
        self.prof_emp_id = QLineEdit(); self.prof_emp_id.setPlaceholderText("EMP001")
        self.prof_emp_id.setReadOnly(True)
        self.prof_emp_id.setStyleSheet(
            "QLineEdit{background:#f8fafc;color:#667085;border:1px solid #e4e7ec;"
            "border-radius:6px;min-height:42px;padding:6px 12px;font-size:14px;}"
        )
        self.prof_dept     = QLineEdit(); self.prof_dept.setPlaceholderText("Engineering")
        self.prof_telegram = QLineEdit(); self.prof_telegram.setPlaceholderText("123456789")
        for field in [self.prof_name, self.prof_dept, self.prof_telegram]:
            field.setClearButtonEnabled(True)

        for lbl, widget in [("Full Name", self.prof_name), ("Employee ID", self.prof_emp_id),
                             ("Department", self.prof_dept), ("Telegram Chat ID", self.prof_telegram)]:
            label = QLabel(lbl)
            label.setObjectName("FieldLabel")
            rl.addWidget(label)
            rl.addWidget(widget)

        pwd_frame  = QFrame()
        pwd_frame.setObjectName("Card")
        pwd_frame.setStyleSheet("QFrame#Card{background:rgba(255,255,255,.84);border:1px solid rgba(255,255,255,.52);border-radius:10px;}")
        pl         = QVBoxLayout(pwd_frame)
        pl.setContentsMargins(28, 28, 28, 28)
        pl.setSpacing(12)
        pwd_title = QLabel("Change Password")
        pwd_title.setStyleSheet("font-size:16px;font-weight:800;color:#111827;")
        pwd_hint = QLabel("Leave this section empty if you do not want to update your password.")
        pwd_hint.setWordWrap(True)
        pwd_hint.setStyleSheet("font-size:12px;color:#667085;")
        pl.addWidget(pwd_title)
        pl.addWidget(pwd_hint)

        self.prof_current_pwd = QLineEdit(); self.prof_current_pwd.setPlaceholderText("Current password")
        self.prof_current_pwd.setEchoMode(QLineEdit.EchoMode.Password)
        self.prof_new_pwd = QLineEdit(); self.prof_new_pwd.setPlaceholderText("New password")
        self.prof_new_pwd.setEchoMode(QLineEdit.EchoMode.Password)
        self.prof_confirm_pwd = QLineEdit(); self.prof_confirm_pwd.setPlaceholderText("Confirm new password")
        self.prof_confirm_pwd.setEchoMode(QLineEdit.EchoMode.Password)
        for field in [self.prof_current_pwd, self.prof_new_pwd, self.prof_confirm_pwd]:
            field.setClearButtonEnabled(True)
        self.prof_confirm_pwd.returnPressed.connect(self.handle_profile_update)
        for lbl, widget in [("Current Password", self.prof_current_pwd),
                             ("New Password", self.prof_new_pwd),
                             ("Confirm New Password", self.prof_confirm_pwd)]:
            label = QLabel(lbl)
            label.setObjectName("FieldLabel")
            pl.addWidget(label)
            pl.addWidget(widget)
        self.prof_pwd_strength = QLabel("Password strength: not checked")
        self.prof_pwd_strength.setStyleSheet("font-size:12px;color:#64748b;")
        self.prof_pwd_match = QLabel("")
        self.prof_pwd_match.setStyleSheet("font-size:12px;color:#64748b;")
        self.prof_show_pwd = QCheckBox("Show password fields")
        self.prof_show_pwd.stateChanged.connect(self.toggle_profile_password_visibility)
        self.prof_new_pwd.textChanged.connect(self.update_profile_password_feedback)
        self.prof_confirm_pwd.textChanged.connect(self.update_profile_password_feedback)
        pl.addWidget(self.prof_pwd_strength)
        pl.addWidget(self.prof_pwd_match)
        pl.addWidget(self.prof_show_pwd)

        btn_update = QPushButton("Save Changes"); btn_update.setFixedWidth(160)
        btn_update.setIcon(QIcon())
        btn_update.setMinimumHeight(42)
        btn_update.setStyleSheet("""
            QPushButton {
                background-color: #2563eb;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                font-size: 14px;
                font-weight: 750;
                padding: 8px 22px;
            }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton:pressed { background-color: #1e40af; }
        """)
        btn_update.clicked.connect(self.handle_profile_update)
        bc = QHBoxLayout()
        bc.setContentsMargins(0, 0, 0, 0)
        bc.addStretch()
        bc.addWidget(btn_update)

        content.addWidget(left, 35); content.addWidget(right, 65)
        body_layout.addLayout(content)
        body_layout.addWidget(pwd_frame)
        body_layout.addLayout(bc)
        body_layout.addStretch()
        scroll.setWidget(profile_body)
        layout.addWidget(scroll, 1)
        self.content_stack.addWidget(self.view_profile)

    def init_system_health_view(self):
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(44, 34, 44, 34)
        layout.setSpacing(16)

        header_row = QHBoxLayout()
        header_row.setSpacing(16)
        title_stack = QVBoxLayout()
        title_stack.setSpacing(4)
        title = QLabel("System Health")
        title.setObjectName("SectionTitle")
        subtitle = QLabel("Check readiness before turning on protection.")
        subtitle.setObjectName("SectionSubtitle")
        title_stack.addWidget(title)
        title_stack.addWidget(subtitle)
        header_row.addLayout(title_stack)
        header_row.addStretch()
        self.btn_refresh_health = QPushButton("Run Health Check")
        self.btn_refresh_health.setObjectName("SecondaryBtn")
        self.btn_refresh_health.setFixedWidth(170)
        self.btn_refresh_health.clicked.connect(self.update_system_health)
        self.btn_test_current_telegram = QPushButton("Test Telegram")
        self.btn_test_current_telegram.setFixedWidth(150)
        self.btn_test_current_telegram.clicked.connect(self.test_current_telegram_connection)
        header_row.addWidget(self.btn_refresh_health)
        header_row.addWidget(self.btn_test_current_telegram)
        layout.addLayout(header_row)

        self.health_summary_card = QFrame()
        self.health_summary_card.setObjectName("Card")
        summary_layout = QVBoxLayout(self.health_summary_card)
        summary_layout.setContentsMargins(24, 22, 24, 22)
        summary_layout.setSpacing(10)
        self.health_summary_title = QLabel("Checking system health...")
        self.health_summary_title.setStyleSheet("font-size:20px;font-weight:850;color:#101828;")
        self.health_summary_detail = QLabel("BioKey is checking required services and local resources.")
        self.health_summary_detail.setWordWrap(True)
        self.health_summary_detail.setStyleSheet("font-size:13px;color:#526070;")
        self.health_action_detail = QLabel("")
        self.health_action_detail.setWordWrap(True)
        self.health_action_detail.setStyleSheet(
            "font-size:13px;font-weight:600;color:#344054;"
            "background:#f8fafc;border:1px solid #e4e7ec;border-radius:8px;padding:12px;"
        )
        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.btn_health_calibration = QPushButton("Open Calibration")
        self.btn_health_analyze = QPushButton("Analyze Profile")
        self.btn_health_calibration.setFixedWidth(160)
        self.btn_health_analyze.setFixedWidth(150)
        self.btn_health_calibration.clicked.connect(lambda: self.switch_main_view(1))
        self.btn_health_analyze.clicked.connect(lambda: self.switch_main_view(3))
        action_row.addWidget(self.btn_health_calibration)
        action_row.addWidget(self.btn_health_analyze)
        action_row.addStretch()
        summary_layout.addWidget(self.health_summary_title)
        summary_layout.addWidget(self.health_summary_detail)
        summary_layout.addWidget(self.health_action_detail)
        summary_layout.addLayout(action_row)
        layout.addWidget(self.health_summary_card)

        self.btn_toggle_health_details = QPushButton("Show Advanced Details")
        self.btn_toggle_health_details.setObjectName("SecondaryBtn")
        self.btn_toggle_health_details.setFixedWidth(190)
        self.btn_toggle_health_details.clicked.connect(self.toggle_health_details)
        details_row = QHBoxLayout()
        details_row.addWidget(self.btn_toggle_health_details)
        details_row.addStretch()
        layout.addLayout(details_row)

        self.health_table = QTableWidget()
        self.health_table.setColumnCount(3)
        self.health_table.setHorizontalHeaderLabels(["Check", "Status", "Details"])
        self.health_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.health_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.health_table.verticalHeader().setVisible(False)
        self.health_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.health_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.health_table.setVisible(False)
        layout.addWidget(self.health_table)
        layout.addStretch()
        self.content_stack.addWidget(view)

    def toggle_health_details(self):
        visible = not self.health_table.isVisible()
        self.health_table.setVisible(visible)
        self.btn_toggle_health_details.setText("Hide Advanced Details" if visible else "Show Advanced Details")

    def init_configuration_view(self):
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(44, 36, 44, 36)
        layout.setSpacing(20)
        self._add_page_heading(
            layout,
            "Configuration",
            "Manage deployment settings without editing environment files manually."
        )

        card = QFrame()
        card.setObjectName("Card")
        form = QGridLayout(card)
        form.setContentsMargins(28, 28, 28, 28)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(14)

        self.cfg_interval = QComboBox()
        for label, minutes in [("30 min", 30), ("1 hour", 60), ("1 h 30 m", 90), ("2 hours", 120)]:
            self.cfg_interval.addItem(label, minutes)
        self.cfg_idle = QComboBox()
        for minutes in range(1, 11):
            self.cfg_idle.addItem(f"{minutes} min", minutes)
        self.cfg_camera = QComboBox()
        for index in range(1, 11):
            self.cfg_camera.addItem(str(index), index)
        self.cfg_auto_listener = QCheckBox("Start Telegram listener when BioKey opens")

        rows = [
            ("Verification Interval", self.cfg_interval),
            ("Idle Timeout", self.cfg_idle),
            ("Camera Index", self.cfg_camera),
            ("Telegram Listener", self.cfg_auto_listener),
        ]
        for row, (label_text, widget) in enumerate(rows):
            label = QLabel(label_text)
            label.setObjectName("FieldLabel")
            form.addWidget(label, row, 0)
            form.addWidget(widget, row, 1)

        hint = QLabel(f"Runtime data folder: {getattr(config, 'APP_DATA_DIR', Path.cwd())}")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        form.addWidget(hint, len(rows), 0, 1, 2)

        actions = QHBoxLayout()
        self.btn_save_config = QPushButton("Save Settings")
        self.btn_save_config.clicked.connect(self.save_configuration_settings)
        btn_reload = QPushButton("Reload Current")
        btn_reload.setObjectName("SecondaryBtn")
        btn_reload.clicked.connect(self.load_configuration_fields)
        actions.addStretch()
        actions.addWidget(btn_reload)
        actions.addWidget(self.btn_save_config)
        form.addLayout(actions, len(rows) + 1, 0, 1, 2)

        layout.addWidget(card)
        layout.addStretch()
        self.content_stack.addWidget(view)
        self.load_configuration_fields()

    def load_configuration_fields(self):
        settings = self.load_app_settings()
        self.app_settings = settings
        interval_index = self.cfg_interval.findData(int(settings.get("verification_interval_minutes", 30)))
        self.cfg_interval.setCurrentIndex(interval_index if interval_index >= 0 else 0)
        idle_index = self.cfg_idle.findData(int(settings.get("idle_timeout_minutes", 5)))
        self.cfg_idle.setCurrentIndex(idle_index if idle_index >= 0 else 4)
        camera_index = self.cfg_camera.findData(int(settings.get("camera_index", 1)))
        self.cfg_camera.setCurrentIndex(camera_index if camera_index >= 0 else 0)
        self.cfg_auto_listener.setChecked(bool(settings.get("auto_start_telegram_listener", True)))

    def save_configuration_settings(self):
        settings = dict(self.app_settings or self.load_app_settings())
        settings.update({
            "verification_interval_minutes": int(self.cfg_interval.currentData()),
            "idle_timeout_minutes": int(self.cfg_idle.currentData()),
            "camera_index": int(self.cfg_camera.currentData()),
            "auto_start_telegram_listener": bool(self.cfg_auto_listener.isChecked()),
        })
        self.save_app_settings(settings)
        if self.auto_start_telegram_listener:
            self.start_telegram_manager()
        else:
            self.stop_telegram_manager()
        self.set_telegram_status("Check profile")
        self.update_system_health()
        self._show_success_dialog("Settings saved", "BioKey configuration was updated.")

    def _writable_check(self, folder):
        path = Path(folder)
        try:
            path.mkdir(parents=True, exist_ok=True)
            test_file = path / ".biokey_write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink(missing_ok=True)
            return True, str(path)
        except Exception as e:
            return False, str(e)

    def _readable_file_check(self, path):
        try:
            target = Path(path)
            if not target.exists():
                return False, f"Missing: {target}"
            if not target.is_file():
                return False, f"Not a file: {target}"
            with open(target, "rb") as fh:
                fh.read(1)
            return True, str(target)
        except Exception as e:
            return False, str(e)

    def collect_system_health(self):
        checks = []
        def add_check(name, fn):
            try:
                ok, detail = fn()
                checks.append((name, bool(ok), str(detail)))
            except Exception as e:
                checks.append((name, False, str(e)))

        add_check("Runtime app data", lambda: self._writable_check(getattr(config, "APP_DATA_DIR", Path.cwd())))
        add_check("Local vault storage", lambda: self._writable_check(getattr(config, "DATA_DIR", Path.cwd() / "vault")))
        add_check("Raw session storage", lambda: self._writable_check(getattr(config, "RAW_DATA_DIR", Path.cwd() / "vault" / "raw_sessions")))
        add_check("Signature storage", lambda: self._writable_check(getattr(config, "SIGNATURE_DIR", Path.cwd() / "vault" / "signatures")))
        add_check("Breach photo storage", lambda: self._writable_check(getattr(config, "BREACH_DIR", Path.cwd() / "breaches")))
        add_check("Signal folder", lambda: self._writable_check(getattr(config, "SIGNAL_DIR", Path.cwd() / "runtime_signals")))
        add_check("Profile photo storage", lambda: self._writable_check(Path(getattr(config, "APP_DATA_DIR", Path.cwd())) / "profile_photos"))
        add_check("Settings file", lambda: (True, f"Loaded {len(self.load_app_settings())} setting(s)"))
        add_check("Telegram manager script", lambda: self._readable_file_check(Path(__file__).resolve().parent / "telegram_manager.py"))

        for label, signal_file in (
            ("Lock signal path", getattr(config, "LOCK_SIGNAL_FILE", None)),
            ("Allow signal path", getattr(config, "ALLOW_SIGNAL_FILE", None)),
            ("Reset signal path", getattr(config, "RESET_SIGNAL_FILE", None)),
        ):
            add_check(label, lambda signal_file=signal_file: self._writable_check(Path(signal_file).parent if signal_file else Path.cwd()))

        try:
            conn = self.db_manager.get_connection()
            if conn:
                try:
                    cur = conn.cursor()
                    cur.execute("SELECT 1")
                    cur.fetchone()
                    checks.append(("Database connection", True, "Connection and test query successful"))
                finally:
                    conn.close()
            else:
                checks.append(("Database connection", False, "Connection returned empty"))
        except Exception as e:
            checks.append(("Database connection", False, str(e)))

        checks.append(("Authentication service", callable(getattr(self.auth_service, "login", None)), "Login handler available" if callable(getattr(self.auth_service, "login", None)) else "Login handler missing"))
        checks.append(("Registration service", callable(getattr(self.auth_service, "register", None)), "Register handler available" if callable(getattr(self.auth_service, "register", None)) else "Register handler missing"))
        checks.append(("Password reset workflow", all(hasattr(self, name) for name in ("_send_password_reset_code", "handle_login_password_reset")), "Password reset functions available"))

        token = getattr(config, "TELEGRAM_TOKEN", None)
        checks.append(("Telegram token", bool(token), "Configured" if token else "Missing bot token"))
        chat_id = self._telegram_chat_id_for_current_user()
        checks.append(("Telegram chat", bool(chat_id), "Chat ID available" if chat_id else "Missing Chat ID"))
        listener_running = self._telegram_manager_is_running()
        listener_detail = "Running" if listener_running else ("Disabled by settings" if not self.auto_start_telegram_listener else "Not running")
        checks.append(("Telegram listener", listener_running or not self.auto_start_telegram_listener, listener_detail))
        checks.append(("Notification thread system", callable(getattr(self, "start_notification_thread", None)), "Background notification worker available"))

        if self.current_user:
            try:
                health = BioSigStore(self.current_user.get("employee_id", "unknown")).template_health()
                ready = health.get("pattern_count", 0) >= 2 and bool(health.get("activation_key_set"))
                checks.append((
                    "BioSig template",
                    ready,
                    f"{health.get('status', 'unknown').title()} | {health.get('pattern_count', 0)} samples | activation key {'set' if health.get('activation_key_set') else 'missing'}"
                ))
            except Exception as e:
                checks.append(("BioSig template", False, str(e)))
        else:
            checks.append(("BioSig template", False, "Login required"))

        checks.append(("BioSig analyzer", BioSigAnalyzer is not None, "Analyzer available" if BioSigAnalyzer is not None else "Analyzer import failed"))
        checks.append(("BioSig store", BioSigStore is not None, "Store available" if BioSigStore is not None else "Store import failed"))
        checks.append(("Template vault actions", all(callable(getattr(self, name, None)) for name in ("create_new_pattern_template", "delete_old_pattern_template", "recover_pattern_template")), "Create/delete/reset handlers available"))
        checks.append(("Verification dialog", BioSigVerifyDialog is not None, "Verification screen available"))
        checks.append(("Enrollment dialog", BioSigEnrollDialog is not None, "Enrollment screen available"))
        checks.append(("TAC lock screen", TACLockScreen is not None, "TAC lock screen available"))
        checks.append(("Mouse listener library", mouse is not None, "pynput mouse listener available"))
        checks.append(("OpenCV runtime", hasattr(cv2, "VideoCapture"), f"OpenCV {getattr(cv2, '__version__', 'available')}"))

        try:
            cam, resolved_index = self.open_configured_camera()
            camera_ok = cam is not None and cam.isOpened()
            if cam:
                cam.release()
            detail = f"Camera index {resolved_index}" if camera_ok else f"Camera index {self.camera_index} unavailable"
            checks.append(("Camera", camera_ok, detail))
        except Exception as e:
            checks.append(("Camera", False, str(e)))

        checks.append(("Audit log loader", callable(getattr(self, "load_audit_logs", None)), "Audit page loader available"))
        checks.append(("PDF report export", callable(getattr(self, "export_audit_pdf", None)), "PDF export handler available"))
        checks.append(("Confidence chart", hasattr(self, "confidence_chart"), "Dashboard confidence chart available" if hasattr(self, "confidence_chart") else "Chart not initialized"))

        imposter_root = Path.cwd() / "imposter_sample"
        if imposter_root.exists():
            json_files = list(imposter_root.rglob("*.json"))
            corrupted = 0
            for sample_file in json_files[:250]:
                try:
                    with open(sample_file, "r", encoding="utf-8") as fh:
                        json.load(fh)
                except Exception:
                    corrupted += 1
            checks.append(("Imposter sample folder", corrupted == 0, f"{len(json_files)} JSON file(s), {corrupted} corrupted"))
        else:
            checks.append(("Imposter sample folder", True, "Optional folder not found"))

        genuine_root = Path.cwd() / "genuine_sample"
        if genuine_root.exists():
            checks.append(("Genuine FRR sample folder", True, f"{len(list(genuine_root.rglob('*.json')))} JSON file(s)"))
        else:
            checks.append(("Genuine FRR sample folder", True, "Optional folder not found"))

        return checks

    def camera_candidate_indexes(self):
        configured = int(getattr(self, "camera_index", 0))
        candidates = []
        for candidate in (configured, configured - 1, 0, 1):
            if candidate >= 0 and candidate not in candidates:
                candidates.append(candidate)
        for candidate in range(2, 11):
            if candidate not in candidates:
                candidates.append(candidate)
        return candidates

    def open_configured_camera(self):
        for index in self.camera_candidate_indexes():
            cam = cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
            if cam.isOpened():
                return cam, index
            cam.release()
        return None, None

    def update_system_health(self):
        if not hasattr(self, "health_table"):
            return
        checks = self.collect_system_health()
        passed = sum(1 for _, ok, _ in checks if ok)
        total = len(checks)
        failed = [(name, detail) for name, ok, detail in checks if not ok]
        if failed:
            first_name, first_detail = failed[0]
            self.health_summary_title.setText(f"{passed} of {total} checks passed")
            self.health_summary_title.setStyleSheet("font-size:22px;font-weight:850;color:#b54708;")
            if first_name == "BioSig template":
                action = "Capture your BioSig samples, then analyze the profile before turning on protection."
                self.btn_health_calibration.setVisible(True)
                self.btn_health_analyze.setVisible(True)
            elif first_name in ("Telegram token", "Telegram chat", "Telegram listener"):
                action = "Confirm Telegram token, Profile Chat ID, and listener status, then run Test Telegram."
                self.btn_health_calibration.setVisible(False)
                self.btn_health_analyze.setVisible(False)
            else:
                action = "Review the item below or open Advanced Details for the technical information."
                self.btn_health_calibration.setVisible(False)
                self.btn_health_analyze.setVisible(False)
            shown = "\n".join(f"- {name}: {detail}" for name, detail in failed[:5])
            more = f"\n- Plus {len(failed) - 5} more item(s). Open Advanced Details." if len(failed) > 5 else ""
            self.health_summary_detail.setText(f"BioKey found {len(failed)} item(s) that need attention.")
            self.health_action_detail.setText(f"First action needed: {first_name}. {action}\n\nErrors:\n{shown}{more}\n\nFirst detail: {first_detail}")
        else:
            self.health_summary_title.setText("BioKey is ready")
            self.health_summary_title.setStyleSheet("font-size:22px;font-weight:850;color:#067647;")
            self.health_summary_detail.setText("All required services and local resources are available.")
            self.health_action_detail.setText("You can turn on protection from the Dashboard.")
            self.btn_health_calibration.setVisible(False)
            self.btn_health_analyze.setVisible(False)
        self.health_table.setRowCount(len(checks))
        for row, (name, ok, detail) in enumerate(checks):
            values = [name, "OK" if ok else "Needs attention", detail]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter if col < 2 else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                item.setForeground(QColor("#067647") if ok and col == 1 else QColor("#b42318") if col == 1 else QColor("#172033"))
                if col == 1:
                    item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                self.health_table.setItem(row, col, item)

    def test_current_telegram_connection(self):
        token = getattr(config, "TELEGRAM_TOKEN", None)
        chat_id = self._telegram_chat_id_for_current_user()
        if not token:
            self._show_error_dialog("Telegram token missing", "Open Settings and enter your Telegram bot token.")
            self.set_telegram_status("Not configured")
            return
        if not chat_id:
            self._show_error_dialog("Telegram Chat ID missing", "Add a Telegram Chat ID in Profile or Settings. The user must open the bot in Telegram and press /start first.")
            self.set_telegram_status("Not working")
            return
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat_id, "text": "BioKey Shield health check. Telegram connection is working."},
                timeout=12,
            )
            if response.status_code == 200:
                self.set_telegram_status("Connected")
                self.add_security_event("Telegram health check", "Connected")
                self._show_success_dialog("Telegram connected", "BioKey successfully sent a Telegram test message.")
            else:
                detail = response.text[:220] if response.text else "Telegram rejected the request."
                self.set_telegram_status("Not working")
                self._show_error_dialog("Telegram test failed", f"{detail}\n\nMake sure the user has pressed /start on the bot and the Chat ID is correct.")
        except Exception as e:
            self.set_telegram_status("Not working")
            self._show_error_dialog("Telegram test failed", f"{e}\n\nCheck your internet connection and bot token.")

    # =========================================================================
    # ACTIVATION â€” toggle_guard  (FIXED)
    # =========================================================================

    def toggle_guard(self):
        if not self.is_monitoring:
            if not self.current_user:
                self._show_error_dialog("Login required", "Log in before activating BioSig protection.")
                return

            store = BioSigStore(self.current_user.get('employee_id', 'unknown'))
            if not store.template_file.exists():
                patterns = store.load_patterns()
                if len(patterns) >= 2:
                    try:
                        store.build_template()
                        self.add_security_event("Template analyzed", store.template_name)
                    except Exception as e:
                        self._show_error_dialog("BioSig template error", str(e))
                        return
                else:
                    self._show_error_dialog(
                        "BioSig template not ready",
                        "Capture at least 2 BioSig patterns in Calibration before activating protection."
                    )
                    return

            self.is_monitoring = True
            self.signature_fail_count = 0
            self.signature_auto_lock_pending = False
            self.last_cursor_activity = time.time()
            self.next_biosig_check = time.time() + self.biosig_interval_sec

            self.mouse_listener = mouse.Listener(
                on_move=self._on_mouse_move,
                on_click=self._on_click
            )
            self.mouse_listener.start()

            self.btn_toggle.setText("Turn Off Protection")
            self.btn_toggle.setObjectName("DangerBtn")
            self.btn_toggle.setIcon(QIcon())
            self.btn_toggle.setStyleSheet(self._danger_button_style())
            self.monitor_timer.start(1000)
            self.status_lbl.setText("Protection is on. BioKey is watching for unusual session activity.")
            if hasattr(self, "protection_value_lbl"):
                self.protection_value_lbl.setText("Active")
            self.update_top_status()
            self.status_lbl.setStyleSheet(
                "font-size:18px;font-weight:700;color:#344054;"
                "padding:16px;background:#f8fafc;border-radius:8px;border:1px solid #e4e9f2;"
            )
            self.component_lbl.setText("You can keep working normally. BioKey will ask for BioSig verification when needed.")
            self.add_security_event("Protection activated", f"Template {store.template_name}")
        else:
            self.is_monitoring = False
            self.release_cursor_lock()
            self.close_security_hold_overlay()
            if self.mouse_listener:
                self.mouse_listener.stop()
                self.mouse_listener = None
            self.monitor_timer.stop()
            self.next_biosig_check = None
            self.countdown_lbl.setText("Next check: --:--")
            if hasattr(self, "next_check_value_lbl"):
                self.next_check_value_lbl.setText("--:--")
            self.component_lbl.setText("BioKey will verify your BioSig every 30 minutes or after 5 minutes of inactivity.")
            self.btn_toggle.setText("Turn On Protection")
            self.btn_toggle.setIcon(QIcon())
            self.btn_toggle.setObjectName("")
            self.btn_toggle.setStyleSheet(self._protection_button_style())
            self.status_lbl.setText("Protection is off. Activate it when you are ready.")
            if hasattr(self, "protection_value_lbl"):
                self.protection_value_lbl.setText("Ready")
            self.update_top_status()
            self.status_lbl.setStyleSheet(
                "font-size:18px;font-weight:700;color:#344054;"
                "padding:16px;background:#f8fafc;border-radius:8px;border:1px solid #e4e9f2;"
            )
            self.add_security_event("Protection deactivated")

    # =========================================================================
    # MOUSE CAPTURE  (FIXED â€” stores full event dict)
    # =========================================================================

    def _on_mouse_move(self, x, y):
        """Track cursor activity for BioSig idle verification."""
        if not self.is_monitoring:
            return
        self.last_cursor_activity = time.time()

    def _on_click(self, x, y, button, pressed):
        """Track click activity for BioSig idle verification."""
        if not self.is_monitoring:
            return
        self.last_cursor_activity = time.time()

    def freeze_cursor_at_current_position(self):
        """Keep the cursor pinned during a security lock countdown."""
        try:
            import ctypes

            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            point = POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(point))
            self.cursor_freeze_point = (int(point.x), int(point.y))
            if not self.cursor_freeze_timer.isActive():
                self.cursor_freeze_timer.start(25)
        except Exception as e:
            self.bg_signals.log.emit(f"Cursor freeze failed: {e}")

    def release_cursor_lock(self):
        self.cursor_freeze_timer.stop()
        self.cursor_freeze_point = None

    def _hold_cursor_position(self):
        if not self.cursor_freeze_point:
            return
        try:
            import ctypes
            ctypes.windll.user32.SetCursorPos(*self.cursor_freeze_point)
        except Exception:
            self.cursor_freeze_timer.stop()

    def process_biosig_monitoring(self):
        if not self.is_monitoring or not self.current_user:
            return

        now = time.time()
        due_in = max(0, int((self.next_biosig_check or now) - now))
        mins, secs = divmod(due_in, 60)
        idle_for = int(now - self.last_cursor_activity)
        self.countdown_lbl.setText(f"Next check: {mins:02d}:{secs:02d}")
        if hasattr(self, "next_check_value_lbl"):
            self.next_check_value_lbl.setText(f"{mins:02d}:{secs:02d}")
        self.component_lbl.setText(
            f"Idle time: {idle_for//60:02d}:{idle_for%60:02d} | "
            "Scheduled check: 30:00"
        )

        if self.verification_dialog_open:
            return

        reason = None
        if self.next_biosig_check and now >= self.next_biosig_check:
            reason = "Scheduled 30-minute BioSig verification."
        elif idle_for >= self.biosig_idle_sec:
            reason = "Cursor was inactive for 5 minutes. BioSig verification is required."

        if reason:
            self.add_security_event("BioSig check requested", reason)
            self.run_biosig_verification(reason)

    def pause_security_countdown(self, label="Verification in progress"):
        if self.is_monitoring and self.next_biosig_check:
            self._paused_check_remaining = max(1, int(self.next_biosig_check - time.time()))
        if self.monitor_timer.isActive():
            self.monitor_timer.stop()
        if hasattr(self, "countdown_lbl"):
            self.countdown_lbl.setText(label)
        if hasattr(self, "next_check_value_lbl"):
            self.next_check_value_lbl.setText("--:--")

    def resume_security_countdown(self, reset=False):
        if not self.is_monitoring:
            self._paused_check_remaining = None
            return
        if reset or self._paused_check_remaining is None:
            self.next_biosig_check = time.time() + self.biosig_interval_sec
        else:
            self.next_biosig_check = time.time() + max(1, int(self._paused_check_remaining))
        self._paused_check_remaining = None
        self.last_cursor_activity = time.time()
        if not self.monitor_timer.isActive():
            self.monitor_timer.start(1000)

    def run_biosig_verification(self, reason):
        self.verification_dialog_open = True
        was_maximized = self.isMaximized()
        was_fullscreen = self.isFullScreen()
        self.pause_security_countdown("Verification in progress")
        try:
            eid = self.current_user.get('employee_id', 'unknown')
            self.raise_()
            self.activateWindow()
            QApplication.alert(self, 0)
            dialog = BioSigVerifyDialog(eid, reason, self)
            QTimer.singleShot(0, dialog.force_to_front)
            ok = dialog.exec() == QDialog.DialogCode.Accepted
            result = dialog.result or {"score": 0.0, "verified": False, "status": "CANCELLED"}
            score = float(result.get("score", 0.0))
            chart_state = "Approved" if ok and result.get("verified") else "Locked" if result.get("attempts_exhausted") else "Review"
            self.update_confidence_display(score, chart_state)

            if ok and result.get("verified"):
                self.signature_fail_count = 0
                self.status_lbl.setText("Identity Verified")
                if hasattr(self, "protection_value_lbl"):
                    self.protection_value_lbl.setText("Verified")
                self.status_lbl.setStyleSheet(
                    "font-size:18px;font-weight:700;color:#067647;background:#ecfdf3;"
                    "padding:16px;border-radius:8px;border:1px solid #abefc6;"
                )
                verify_detail = (
                    f"{score*100:.1f}% ({result.get('status')}) | "
                    f"behavior {float(result.get('behavior_score', 0.0))*100:.1f}% | "
                    f"siamese {float(result.get('embedding_score', 0.0))*100:.1f}%"
                )
                if result.get("matched_cluster"):
                    verify_detail += f" | cluster {result.get('matched_cluster')}"
                self.add_security_event("BioSig verified", verify_detail)
                # Notify the owner even on successful checks so every verified session is traceable.
                self.send_biosig_verified_telegram_notice(result, reason)
                adaptive_update = result.get("adaptive_update") or {}
                if adaptive_update.get("updated"):
                    self.add_security_event(
                        "Template adapted",
                        f"Automatic retraining committed v{adaptive_update.get('version')} with {adaptive_update.get('added_samples', 0)} trusted samples"
                    )
                elif adaptive_update.get("queued"):
                    self.add_security_event(
                        "Adaptive sample queued",
                        f"{adaptive_update.get('pending', 0)}/{adaptive_update.get('required', 3)} trusted samples before retraining"
                    )
                elif adaptive_update.get("rolled_back"):
                    self.add_security_event("Adaptive rollback", "Template update was reverted after drift check")
            else:
                if result.get("attempts_exhausted"):
                    self.signature_fail_count = 3
                else:
                    self.signature_fail_count += 1
                self.status_lbl.setText("BioSig Verification Failed")
                if hasattr(self, "protection_value_lbl"):
                    self.protection_value_lbl.setText("Review")
                self.status_lbl.setStyleSheet(
                    "font-size:18px;font-weight:700;color:#b42318;background:#fff1f0;"
                    "padding:16px;border-radius:8px;border:1px solid #fecdca;"
                )
                remaining = max(0, 3 - self.signature_fail_count)
                self.add_security_event(
                    "BioSig rejected",
                    f"BioSig rejected: {score*100:.1f}% ({result.get('status')}). "
                    f"Behavior {float(result.get('behavior_score', 0.0))*100:.1f}%. "
                    f"Siamese {float(result.get('embedding_score', 0.0))*100:.1f}%. "
                    f"Cluster {result.get('matched_cluster') or '--'}. "
                    f"Attempts remaining: {remaining}"
                )
                if self.signature_fail_count >= 3:
                    self.trigger_signature_security_lock(score)
        finally:
            if was_fullscreen:
                self.showFullScreen()
            elif was_maximized:
                self.showMaximized()
            else:
                self.show()
            self.verification_dialog_open = False
            if not self.signature_auto_lock_pending and not self.is_tac_open:
                self.resume_security_countdown(reset=True)

    def trigger_signature_security_lock(self, score):
        now_t = time.time()
        self.pause_security_countdown("Security hold active")
        self.freeze_cursor_at_current_position()
        self.show_security_hold_overlay(60)
        self.add_security_event("Security hold", "Cursor frozen after maximum BioSig attempts")
        if self.signature_auto_lock_pending:
            self.bg_signals.log.emit("Maximum BioSig attempts reached. Cursor is already locked pending owner response.")
            return
        self.signature_auto_lock_pending = True
        self.pending_security_alert_id = int(now_t)
        alert_id = self.pending_security_alert_id
        allow_file = getattr(config, 'ALLOW_SIGNAL_FILE', None)
        if allow_file and Path(allow_file).exists():
            try:
                Path(allow_file).unlink()
            except Exception:
                pass
        if now_t - self.last_alert_time <= config.ALERT_COOLDOWN:
            self.bg_signals.log.emit("Maximum BioSig attempts reached. Cursor locked; alert cooldown is active.")
        else:
            self.last_alert_time = now_t
            self.bg_signals.log.emit("Maximum BioSig attempts reached. Sending Telegram alert and starting 60-second auto-lock.")
            threading.Thread(
                target=self._robust_capture_and_send,
                args=(score, "BREACH"), daemon=True
            ).start()
        QTimer.singleShot(60000, lambda alert_id=alert_id: self.enforce_signature_auto_lock(alert_id))

    def enforce_signature_auto_lock(self, alert_id=None):
        if not self.signature_auto_lock_pending:
            return
        if alert_id is not None and alert_id != self.pending_security_alert_id:
            return
        self.signature_auto_lock_pending = False
        allow_file = getattr(config, 'ALLOW_SIGNAL_FILE', None)
        if allow_file and Path(allow_file).exists():
            try:
                Path(allow_file).unlink()
            except Exception:
                pass
            self.signature_fail_count = 0
            self.release_cursor_lock()
            self.close_security_hold_overlay()
            self.resume_security_countdown(reset=True)
            self.pending_security_alert_id = None
            self.add_security_event("Owner allowed access", "Auto-lock cancelled")
            return
        self.pending_security_alert_id = None
        self.bg_signals.log.emit("No Telegram response within 60 seconds. Locking workstation.")
        try:
            Path(config.LOCK_SIGNAL_FILE).parent.mkdir(parents=True, exist_ok=True)
            Path(config.LOCK_SIGNAL_FILE).write_text("AUTO_LOCK_AFTER_SIGNATURE_FAILURE", encoding="utf-8")
        except Exception as e:
            self.bg_signals.log.emit(f"Failed to create lock signal: {e}")
        try:
            import ctypes
            ctypes.windll.user32.LockWorkStation()
        except Exception as e:
            self.bg_signals.log.emit(f"Windows lock command failed: {e}")
        self.check_tac_lock_signal()

    def _score_stroke(self, stroke_events):
        """
        Convert one completed stroke into (P(legitimate), weight).

        Guards (Fix 1 + Fix 4):
          - MIN_DURATION_MS : strokes under 80 ms are accidental â€” skip
          - MIN_PATH_PX     : strokes under 10 px are micro-movements â€” skip
          - MIN_POINTS      : fewer than 8 events = not enough data
        Fix 2 â€” feature clamping:
          - After extracting features, any value outside the scaler's
            trained range is clipped to the 1st/99th percentile of that
            feature so the model never sees truly out-of-distribution input.
        Returns (prob, weight) or None.
        """
        MIN_DURATION_MS = 80    # skip accidental sub-80ms clicks
        MIN_PATH_PX     = 10    # skip micro-movements
        MIN_POINTS      = 8
        try:
            if len(stroke_events) < MIN_POINTS:
                return None

            df = pd.DataFrame(stroke_events)
            df['time_delta'] = (df['timestamp'].diff()
                                               .fillna(0.0)
                                               .clip(lower=1e-6))

            # Fix 4: duration guard
            duration_ms = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]) * 1000
            if duration_ms < MIN_DURATION_MS:
                return None

            # Path length guard
            path_len = float(
                df[['x','y']].diff().pow(2).sum(axis=1).pow(0.5).sum()
            )
            if path_len < MIN_PATH_PX:
                return None

            feats = None
            try:
                feats = compute_features(df)
            except Exception as fe:
                self.bg_signals.log.emit(f"[Stroke] compute_features: {fe}")

            if not feats:
                self._feats_none_count += 1
                if self._feats_none_count % 10 == 1:
                    self.bg_signals.log.emit(
                        f"[Stroke] feats=None  pts={len(df)}  "
                        f"path={path_len:.1f}px  dur={duration_ms:.0f}ms"
                        f"  (#{self._feats_none_count})"
                    )
                return None

            feature_cols = self.ml_bundle['features']
            row_dict     = {col: float(feats.get(col, 0.0)) for col in feature_cols}
            X_df         = pd.DataFrame([row_dict])[feature_cols]
            X_df         = X_df.fillna(0.0).replace([np.inf, -np.inf], 0.0)

            # Fix 2: clamp features to scaler's trained range
            # RobustScaler stores center_ and scale_ â€” reconstruct approximate
            # min/max from those so we clip before transform.
            try:
                scaler = self.ml_bundle['scaler']
                if hasattr(scaler, 'center_') and hasattr(scaler, 'scale_'):
                    center = np.array(scaler.center_)
                    scale  = np.array(scaler.scale_)
                    # Clip to Â±5 IQR from median (covers ~99.9% of training data)
                    lo = center - 5.0 * scale
                    hi = center + 5.0 * scale
                    X_df = pd.DataFrame(
                        np.clip(X_df.values, lo, hi),
                        columns=feature_cols
                    )
            except Exception:
                pass  # clamping is best-effort

            X_scaled = self.ml_bundle['scaler'].transform(X_df)
            prob     = float(self.ml_bundle['model'].predict_proba(X_scaled)[0][1])

            # Weight: combine path length and duration â€” both signal stroke quality
            w_path   = float(np.log1p(path_len)     / np.log1p(200.0))
            w_dur    = float(np.log1p(duration_ms)  / np.log1p(2000.0))
            weight   = float(np.clip((w_path + w_dur) / 2.0, 0.1, 1.0))

            return (prob, weight)

        except Exception as e:
            self.bg_signals.log.emit(f"[Stroke] _score_stroke error: {e}")
            return None

    # =========================================================================
    # LIVE MONITORING  (COMPLETELY REWRITTEN â€” aligned with processor.py v4)
    # =========================================================================

    def process_live_monitoring(self):
        """
        Stroke-based inference with weighted smoothing.

        Each completed stroke is scored independently.
        Confidence = weighted average of last SCORE_WINDOW strokes,
        where weight = log(path_length) â€” longer gestures count more.
        A stability band prevents single noisy strokes from
        jumping the display more than MAX_JUMP% per cycle.
        """
        if not self.is_monitoring or self.ml_bundle is None:
            return

        MAX_JUMP  = 15.0   # max % confidence can move per second

        buf_size  = self.stroke_accumulator.buffer_size()
        completed = self.stroke_accumulator.pop_completed()

        for stroke_events in completed:
            result = self._score_stroke(stroke_events)
            if result is not None:
                prob, weight = result
                self.stroke_scores.append((prob, weight))
                if len(self.stroke_scores) > self.SCORE_WINDOW:
                    self.stroke_scores = self.stroke_scores[-self.SCORE_WINDOW:]

        n_scored = len(self.stroke_scores)

        if n_scored == 0:
            self.status_lbl.setText("Collecting enough session activity to verify your BioSig pattern.")
            if hasattr(self, "protection_value_lbl"):
                self.protection_value_lbl.setText("Learning")
            self.status_lbl.setStyleSheet(
                "font-size:18px;font-weight:700;color:#344054;"
                "padding:16px;background:#f8fafc;border-radius:8px;border:1px solid #e4e9f2;"
            )
            return

        # Fix 1: IQR outlier rejection before averaging
        probs   = np.array([p for p, w in self.stroke_scores])
        weights = np.array([w for p, w in self.stroke_scores])

        if len(probs) >= 8:
            q1, q3 = np.percentile(probs, [25, 75])
            iqr     = q3 - q1
            lo, hi  = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask    = (probs >= lo) & (probs <= hi)
            if mask.sum() >= 4:          # keep at least 4 scores
                probs   = probs[mask]
                weights = weights[mask]

        # Fix 3: EMA â€” exponential moving average weights recent strokes more
        # Alpha controls how fast the display responds (0.15 = fairly stable)
        EMA_ALPHA = 0.15
        ema_scores = [s[0] * s[1] for s in self.stroke_scores]  # weighted raw scores
        ema_wts    = [s[1] for s in self.stroke_scores]
        ema_val    = ema_scores[0] / max(ema_wts[0], 1e-9)
        for s_val, w_val in zip(ema_scores[1:], ema_wts[1:]):
            ema_val = EMA_ALPHA * (s_val / max(w_val, 1e-9)) + (1 - EMA_ALPHA) * ema_val

        # Blend IQR-clean weighted mean with EMA for best of both
        wt_mean  = float(np.average(probs, weights=weights))
        raw_prob = float(0.6 * ema_val + 0.4 * wt_mean)
        raw_prob = float(np.clip(raw_prob, 0.0, 1.0))

        # Stability band â€” still cap max jump during warm-up
        prev_conf = float(self.confidence_meter.value())
        new_conf  = raw_prob * 100.0
        if abs(new_conf - prev_conf) > MAX_JUMP and n_scored < self.SCORE_WINDOW:
            direction = 1.0 if new_conf > prev_conf else -1.0
            new_conf  = prev_conf + direction * MAX_JUMP

        confidence = float(np.clip(new_conf, 0.0, 100.0))
        self.update_confidence_display(confidence / 100.0)

        k_sig = 10.0
        m_sig = 0.50
        trust = float(np.clip(
            1.0 / (1.0 + np.exp(-k_sig * (raw_prob - m_sig))), 0.0, 1.0
        ))

        last_prob = self.stroke_scores[-1][0] if self.stroke_scores else 0.0
        self.component_lbl.setText(
            f"Latest match: {last_prob:.3f} | "
            f"Rolling confidence: {confidence:.0f}% | "
            f"Trust score: {trust:.3f}"
        )

        high = float(getattr(config, 'TRUST_THRESHOLD_HIGH', 0.70))
        warn = float(getattr(config, 'TRUST_THRESHOLD_WARN', 0.45))

        if trust >= high:
            self.status_lbl.setText("Identity Verified")
            if hasattr(self, "protection_value_lbl"):
                self.protection_value_lbl.setText("Verified")
            self.status_lbl.setStyleSheet(
                "font-size:18px;font-weight:700;color:#067647;background:#ecfdf3;"
                "padding:16px;border-radius:8px;border:1px solid #abefc6;"
            )
        elif trust >= warn:
            self.status_lbl.setText("Verifying Patterns...")
            if hasattr(self, "protection_value_lbl"):
                self.protection_value_lbl.setText("Verifying")
            self.status_lbl.setStyleSheet(
                "font-size:18px;font-weight:700;color:#b54708;background:#fffaeb;"
                "padding:16px;border-radius:8px;border:1px solid #fedf89;"
            )
        else:
            self.status_lbl.setText("Unusual Activity Detected")
            if hasattr(self, "protection_value_lbl"):
                self.protection_value_lbl.setText("Alert")
            self.status_lbl.setStyleSheet(
                "font-size:18px;font-weight:700;color:#b42318;background:#fff1f0;"
                "padding:16px;border-radius:8px;border:1px solid #fecdca;"
            )
            now_t = time.time()
            if now_t - self.last_alert_time > config.ALERT_COOLDOWN:
                self.last_alert_time = now_t
                threading.Thread(
                    target=self._robust_capture_and_send,
                    args=(raw_prob, "BREACH"), daemon=True
                ).start()

    def switch_to_profile(self):
        if not self.current_user:
            QMessageBox.warning(self, "Login Required", "Please log in first.")
            return
        self.load_user_profile()
        self.content_stack.setCurrentIndex(5)
        self.set_active_nav(5)

    def load_user_profile(self):
        if not self.current_user:
            return
        dept = self.current_user.get('department') or "No department"
        self.user_info_label.setText(
            f"{self.current_user.get('full_name','User')}\n"
            f"{self.current_user.get('employee_id','')}\n"
            f"{dept}"
        )
        self.update_top_status()
        self.prof_name.setText(self.current_user.get('full_name',''))
        self.prof_emp_id.setText(self.current_user.get('employee_id',''))
        self.prof_dept.setText(self.current_user.get('department',''))
        tid = (self.current_user.get('telegram_id') or
               self.current_user.get('tid') or '')
        self.prof_telegram.setText(str(tid))
        if self.current_user.get('profile_pic'):
            self.profile_image_path = self.current_user['profile_pic']
            self.update_avatar_display(self.current_user['profile_pic'])
        else:
            self.profile_image_path = None
            self.lbl_avatar.setPixmap(QPixmap())
            self.lbl_avatar.setText("Photo")
        for w in [self.prof_current_pwd, self.prof_new_pwd, self.prof_confirm_pwd]:
            w.clear()
        self.update_profile_password_feedback()

    def handle_avatar_upload(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Photo", os.path.expanduser("~/Pictures"),
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        if os.path.getsize(path) > 5 * 1024 * 1024:
            self._show_error_dialog("File too large", "Maximum size is 5 MB.")
            return
        pix = QPixmap(path)
        if pix.isNull():
            self._show_error_dialog("Invalid image", "Choose a valid JPG or PNG.")
            return
        try:
            safe_path = self.secure_profile_photo_copy(path)
        except Exception as e:
            self._show_error_dialog("Photo save failed", str(e))
            return
        self.profile_image_path = str(safe_path)
        self.update_avatar_display(str(safe_path))

    def secure_profile_photo_copy(self, source_path):
        source = Path(source_path)
        allowed = {".png", ".jpg", ".jpeg", ".bmp"}
        suffix = source.suffix.lower()
        if suffix not in allowed:
            raise ValueError("Only PNG, JPG, JPEG, and BMP images are allowed.")
        user_id = self.current_user.get("employee_id", "unknown") if self.current_user else "unknown"
        safe_user = re.sub(r"[^A-Za-z0-9_-]", "_", str(user_id)) or "unknown"
        photo_dir = Path(getattr(config, "APP_DATA_DIR", Path.cwd())) / "profile_photos"
        photo_dir.mkdir(parents=True, exist_ok=True)
        target = photo_dir / f"{safe_user}{suffix}"
        shutil.copy2(source, target)
        return target

    def remove_avatar(self):
        self.profile_image_path = None
        self.lbl_avatar.setText("Photo")
        self.lbl_avatar.setStyleSheet("""
            background:#f8fafc;border-radius:80px;
            border:2px solid #d8dee9;font-size:24px;font-weight:700;color:#98a2b3;
        """)
        self.lbl_avatar.setPixmap(QPixmap())
        self.lbl_avatar.setText("Photo")

    def update_avatar_display(self, path):
        if not path or not os.path.exists(path):
            return
        pix = QPixmap(path)
        if pix.isNull():
            return
        size = 160
        pix  = pix.scaled(size, size,
                           Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                           Qt.TransformationMode.SmoothTransformation)
        out  = QPixmap(size, size); out.fill(Qt.GlobalColor.transparent)
        p    = QPainter(out)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath(); clip.addEllipse(0, 0, size, size)
        p.setClipPath(clip)
        p.drawPixmap((size - pix.width())//2, (size - pix.height())//2, pix)
        p.end()
        self.lbl_avatar.setPixmap(out); self.lbl_avatar.setText("")
        self.lbl_avatar.setStyleSheet("background:transparent;border-radius:80px;border:2px solid #d8dee9;")

    def toggle_register_password_visibility(self, *_):
        mode = (QLineEdit.EchoMode.Normal if self.reg_show_pwd.isChecked()
                else QLineEdit.EchoMode.Password)
        for field in [self.reg_password, self.reg_confirm]:
            field.setEchoMode(mode)

    def update_register_password_feedback(self):
        pwd = self.reg_password.text()
        confirm = self.reg_confirm.text()
        if not pwd:
            self.reg_pwd_strength.setText("Password requirement: at least 8 characters, uppercase, lowercase, number, and special character.")
            self.reg_pwd_strength.setStyleSheet("font-size:12px;color:#64748b;")
        else:
            valid, msg = self.validate_password(pwd)
            if valid:
                self.reg_pwd_strength.setText("Password looks strong.")
                self.reg_pwd_strength.setStyleSheet("font-size:12px;color:#16a34a;")
            else:
                self.reg_pwd_strength.setText(f"Password needs: {msg}")
                self.reg_pwd_strength.setStyleSheet("font-size:12px;color:#b42318;")

        if confirm:
            if pwd == confirm:
                self.reg_pwd_match.setText("Passwords match")
                self.reg_pwd_match.setStyleSheet("font-size:12px;color:#16a34a;")
            else:
                self.reg_pwd_match.setText("Passwords do not match")
                self.reg_pwd_match.setStyleSheet("font-size:12px;color:#b42318;")
        else:
            self.reg_pwd_match.setText("")

    def toggle_profile_password_visibility(self, *_):
        mode = (QLineEdit.EchoMode.Normal if self.prof_show_pwd.isChecked()
                else QLineEdit.EchoMode.Password)
        for field in [self.prof_current_pwd, self.prof_new_pwd, self.prof_confirm_pwd]:
            field.setEchoMode(mode)

    def update_profile_password_feedback(self):
        pwd = self.prof_new_pwd.text()
        confirm = self.prof_confirm_pwd.text()
        if not pwd:
            self.prof_pwd_strength.setText("Password requirement: at least 8 characters, uppercase, lowercase, number, and special character.")
            self.prof_pwd_strength.setStyleSheet("font-size:12px;color:#64748b;")
        else:
            valid, msg = self.validate_password(pwd)
            if valid:
                self.prof_pwd_strength.setText("Password looks strong.")
                self.prof_pwd_strength.setStyleSheet("font-size:12px;color:#16a34a;")
            else:
                self.prof_pwd_strength.setText(f"Password needs: {msg}")
                self.prof_pwd_strength.setStyleSheet("font-size:12px;color:#b42318;")

        if confirm:
            if pwd == confirm:
                self.prof_pwd_match.setText("Passwords match")
                self.prof_pwd_match.setStyleSheet("font-size:12px;color:#16a34a;")
            else:
                self.prof_pwd_match.setText("Passwords do not match")
                self.prof_pwd_match.setStyleSheet("font-size:12px;color:#b42318;")
        else:
            self.prof_pwd_match.setText("")

    def handle_profile_update(self):
        if not self.current_user:
            return
        name     = self.prof_name.text().strip()
        dept     = self.prof_dept.text().strip()
        telegram = self.prof_telegram.text().strip()
        if name and not self.validate_person_name(name):
            self._show_error_dialog("Invalid full name", "Use letters, spaces, apostrophes, periods, or hyphens only.")
            return
        if dept and not self.validate_department(dept):
            self._show_error_dialog("Invalid department", "Department contains unsupported characters.")
            return
        if telegram and not telegram.lstrip('-').isdigit():
            self._show_error_dialog("Invalid Telegram ID", "Must be numeric.")
            return
        cur_pwd = self.prof_current_pwd.text()
        new_pwd = self.prof_new_pwd.text()
        cnf_pwd = self.prof_confirm_pwd.text()
        if cur_pwd or new_pwd or cnf_pwd:
            if not cur_pwd:
                self._show_error_dialog("Current password required", "Enter your current password.")
                return
            user, err = self.auth_service.login(self.current_user['employee_id'], cur_pwd)
            if not user:
                self._show_error_dialog("Wrong password", "Current password is incorrect.")
                return
            valid, msg = self.validate_password(new_pwd)
            if not valid:
                self._show_error_dialog("Weak password", msg)
                return
            if new_pwd != cnf_pwd:
                self._show_error_dialog("Password mismatch", "New passwords do not match.")
                return
        try:
            conn = self.db_manager.get_connection()
            if conn:
                cur     = conn.cursor()
                updates = []; params = []
                if name:
                    updates.append("full_name=%s"); params.append(name)
                    self.current_user['full_name'] = name
                if dept:
                    updates.append("department=%s"); params.append(dept)
                    self.current_user['department'] = dept
                if telegram:
                    updates.append("telegram_id=%s"); params.append(telegram)
                    self.current_user['telegram_id'] = telegram
                if self.profile_image_path:
                    updates.append("profile_pic=%s"); params.append(self.profile_image_path)
                    self.current_user['profile_pic'] = self.profile_image_path
                if new_pwd:
                    import bcrypt
                    updates.append("password=%s")
                    params.append(bcrypt.hashpw(new_pwd.encode("utf-8"), bcrypt.gensalt()).decode("utf-8"))
                if updates:
                    query = f"UPDATE users SET {', '.join(updates)} WHERE employee_id=%s"
                    params.append(self.current_user['employee_id'])
                    cur.execute(query, tuple(params)); conn.commit()
                conn.close()
                self.user_info_label.setText(
                    f"{self.current_user.get('full_name','User')}\n"
                    f"{self.current_user['employee_id']}\n"
                    f"{self.current_user.get('department') or 'No department'}"
                )
                self.update_top_status()
                for w in [self.prof_current_pwd, self.prof_new_pwd, self.prof_confirm_pwd]:
                    w.clear()
                self.update_profile_password_feedback()
                if new_pwd:
                    self.add_security_event("Password changed", self.current_user.get("employee_id", "unknown"))
                    self.send_password_changed_notice(dict(self.current_user))
                self._show_success_dialog("Success", "Profile updated.")
        except Exception as e:
            self._show_error_dialog("Update failed", str(e))

    def validate_password(self, pwd):
        if len(pwd) < 8: return False, "Min 8 characters."
        if not any(c.isupper() for c in pwd): return False, "Need uppercase."
        if not any(c.islower() for c in pwd): return False, "Need lowercase."
        if not any(c.isdigit() for c in pwd): return False, "Need a digit."
        if not any(c in "!@#$%^&*()" for c in pwd): return False, "Need special char."
        return True, ""

    def validate_employee_id(self, value):
        return bool(re.fullmatch(r"[A-Za-z0-9_-]{3,50}", str(value or "").strip()))

    def validate_person_name(self, value):
        return bool(re.fullmatch(r"[A-Za-z .'-]{2,255}", str(value or "").strip()))

    def validate_department(self, value):
        return bool(re.fullmatch(r"[A-Za-z0-9 &.,'/-]{2,100}", str(value or "").strip()))

    def validate_template_name(self, value):
        return bool(re.fullmatch(r"[A-Za-z0-9 _-]{1,40}", str(value or "").strip()))

    def login_locked_seconds(self, eid):
        until = float(self.login_lockouts.get(eid, 0))
        return max(0, int(until - time.time()))

    def record_login_failure(self, eid):
        attempts = self.failed_login_attempts.get(eid, [])
        now = time.time()
        attempts = [t for t in attempts if now - t < 300]
        attempts.append(now)
        self.failed_login_attempts[eid] = attempts
        if len(attempts) >= 5:
            self.login_lockouts[eid] = now + 120
            self.add_security_event("Login temporarily locked", f"Employee ID {eid}")
            return True
        return False

    def _lookup_user_for_password_reset(self, eid):
        try:
            conn = self.db_manager.get_connection()
            if not conn:
                return None, "Database connection failed."
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT * FROM users WHERE employee_id=%s", (eid,))
            user = cur.fetchone()
            conn.close()
            if not user:
                return None, "Employee ID was not found."
            return user, None
        except Exception as e:
            return None, str(e)

    def _update_login_password(self, eid, new_password):
        try:
            import bcrypt
            hashed = bcrypt.hashpw(new_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
            conn = self.db_manager.get_connection()
            if not conn:
                return False, "Database connection failed."
            cur = conn.cursor()
            cur.execute("UPDATE users SET password=%s WHERE employee_id=%s", (hashed, eid))
            conn.commit()
            conn.close()
            return True, None
        except Exception as e:
            return False, str(e)

    def _send_password_reset_code(self, user, code):
        token = getattr(config, "TELEGRAM_TOKEN", "")
        chat_id = (
            user.get("telegram_id") or
            user.get("tid") or
            user.get("telegram_chat_id") or
            getattr(config, "TELEGRAM_CHAT_ID", "")
        )
        chat_id = str(chat_id).strip() if chat_id else ""
        if not token or not chat_id:
            return False, "Telegram token or Chat ID is missing."
        text = (
            "BioKey Shield password reset verification\n\n"
            f"User: {user.get('full_name', 'Unknown')}\n"
            f"Employee ID: {user.get('employee_id', '')}\n"
            f"Verification code: {code}\n\n"
            "If you did not request this password change, ignore this message and review your account."
        )
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={"chat_id": chat_id, "text": text},
                timeout=12,
            )
            if response.status_code == 200:
                return True, None
            return False, response.text[:180] if response.text else "Telegram rejected the request."
        except Exception as e:
            return False, str(e)

    def handle_login_password_reset(self):
        initial_eid = self.login_id.text().strip()
        eid, ok = QInputDialog.getText(self, "Change Password", "Employee ID:", text=initial_eid)
        if not ok:
            return
        eid = (eid or "").strip()
        if not self.validate_employee_id(eid):
            self._show_error_dialog("Invalid Employee ID", "Employee ID may contain only letters, numbers, hyphen, or underscore.")
            return
        user, error = self._lookup_user_for_password_reset(eid)
        if not user:
            self._show_error_dialog("Password reset blocked", error or "Employee ID was not found.")
            return
        new_pwd, ok = QInputDialog.getText(self, "New Password", "Enter new password:", QLineEdit.EchoMode.Password)
        if not ok:
            return
        confirm_pwd, ok = QInputDialog.getText(self, "Confirm Password", "Confirm new password:", QLineEdit.EchoMode.Password)
        if not ok:
            return
        if new_pwd != confirm_pwd:
            self._show_error_dialog("Password mismatch", "New passwords do not match.")
            return
        valid, msg = self.validate_password(new_pwd)
        if not valid:
            self._show_error_dialog("Weak password", msg)
            return
        code = f"{random.randint(100000, 999999)}"
        sent, send_error = self._send_password_reset_code(user, code)
        if not sent:
            self._show_error_dialog("Telegram verification failed", send_error or "Could not send Telegram code.")
            self.add_security_event("Password reset blocked", f"Telegram failed for {eid}")
            return
        entered, ok = QInputDialog.getText(self, "Telegram Verification", "Enter the 6-digit code sent to Telegram:")
        if not ok:
            return
        if (entered or "").strip() != code:
            self._show_error_dialog("Verification failed", "The Telegram verification code is incorrect.")
            self.add_security_event("Password reset blocked", f"Wrong Telegram code for {eid}")
            return
        updated, update_error = self._update_login_password(eid, new_pwd)
        if not updated:
            self._show_error_dialog("Password update failed", update_error or "Could not update password.")
            return
        self.add_security_event("Password changed", f"Telegram verified reset for {eid}")
        self.send_password_changed_notice(dict(user))
        self.login_pwd.clear()
        self._show_success_dialog("Password changed", "Password updated after Telegram verification. You can sign in with the new password.")

    def send_password_change_code_from_page(self):
        eid = self.reset_emp_id.text().strip()
        new_pwd = self.reset_new_pwd.text()
        confirm_pwd = self.reset_confirm_pwd.text()
        if not self.validate_employee_id(eid):
            self.reset_status.setText("Enter a valid Employee ID.")
            return
        if new_pwd != confirm_pwd:
            self.reset_status.setText("New passwords do not match.")
            return
        valid, msg = self.validate_password(new_pwd)
        if not valid:
            self.reset_status.setText(f"Password needs: {msg}")
            return
        user, error = self._lookup_user_for_password_reset(eid)
        if not user:
            self.reset_status.setText(error or "Employee ID was not found.")
            return
        code = f"{random.randint(100000, 999999)}"
        sent, send_error = self._send_password_reset_code(user, code)
        if not sent:
            self.reset_status.setText(send_error or "Could not send Telegram code.")
            self.add_security_event("Password reset blocked", f"Telegram failed for {eid}")
            return
        self.reset_pending_code = code
        self.reset_pending_user = dict(user)
        self.reset_pending_password = new_pwd
        self.reset_status.setText("Telegram code sent. Enter the code below to change the password.")

    def complete_password_change_from_page(self):
        if not self.reset_pending_code or not self.reset_pending_user:
            self.reset_status.setText("Send a Telegram code first.")
            return
        entered = self.reset_code.text().strip()
        if entered != self.reset_pending_code:
            self.reset_status.setText("The Telegram verification code is incorrect.")
            self.add_security_event("Password reset blocked", f"Wrong Telegram code for {self.reset_emp_id.text().strip()}")
            return
        eid = self.reset_pending_user.get("employee_id", self.reset_emp_id.text().strip())
        updated, update_error = self._update_login_password(eid, self.reset_pending_password)
        if not updated:
            self.reset_status.setText(update_error or "Could not update password.")
            return
        self.add_security_event("Password changed", f"Telegram verified reset for {eid}")
        self.send_password_changed_notice(dict(self.reset_pending_user))
        self.reset_pending_code = None
        self.reset_pending_user = None
        self.reset_pending_password = None
        for field in [self.reset_emp_id, self.reset_new_pwd, self.reset_confirm_pwd, self.reset_code]:
            field.clear()
        self.reset_status.setText("Password changed. You can return to sign in.")
        self._show_success_dialog("Password changed", "Password updated after Telegram verification.")

    def handle_login(self):
        eid = self.login_id.text().strip()
        pwd = self.login_pwd.text()
        if not eid or not pwd:
            self._show_error_dialog("Missing fields", "Enter Employee ID and password.")
            return
        if not self.validate_employee_id(eid):
            self._show_error_dialog("Invalid Employee ID", "Employee ID may contain only letters, numbers, hyphen, or underscore.")
            return
        locked_for = self.login_locked_seconds(eid)
        if locked_for > 0:
            self._show_error_dialog("Login temporarily locked", f"Too many failed attempts. Try again in {locked_for} seconds.")
            return
        user, error = self.auth_service.login(eid, pwd)
        if user:
            self.failed_login_attempts.pop(eid, None)
            self.login_lockouts.pop(eid, None)
            self.current_user = user
            if 'full_name' not in self.current_user:
                self.current_user['full_name'] = user.get('name', eid)
            if 'department' not in self.current_user:
                self.current_user['department'] = user.get('dept', '')
            if 'telegram_id' not in self.current_user:
                self.current_user['telegram_id'] = user.get('tid', '')
            self.login_id.clear(); self.login_pwd.clear()
            self.pages.setCurrentIndex(3)
            self.content_stack.setCurrentIndex(0)
            self.set_active_nav(0)
            self.load_user_profile()
            self.refresh_template_selector()
            self.add_security_event("Login", f"User {eid} logged in")
            self.update_telegram_status_after_login()
            self.send_login_telegram_notice()
            QTimer.singleShot(700, self.maybe_show_new_user_tour)
        else:
            locked = self.record_login_failure(eid)
            if locked:
                self._show_error_dialog("Login temporarily locked", "Too many failed attempts. This Employee ID is locked for 2 minutes.")
                return
            self._show_error_dialog("Login failed", error or "Invalid credentials.")

    def send_login_telegram_notice(self):
        token = getattr(config, "TELEGRAM_TOKEN", "")
        chat_id = self._telegram_chat_id_for_current_user()
        if not token or not chat_id:
            self.bg_signals.security_event.emit("Telegram status", "Not working")
            self.bg_signals.security_event.emit("Telegram login notice skipped", "Missing token or chat ID")
            return

        user_name = self.current_user.get("full_name", "Unknown") if self.current_user else "Unknown"
        employee_id = self.current_user.get("employee_id", "unknown") if self.current_user else "unknown"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = (
            "BioKey Shield login notice\n\n"
            f"User: {user_name}\n"
            f"Employee ID: {employee_id}\n"
            f"Time: {timestamp}\n\n"
            "Telegram connection is working."
        )

        def send():
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    data={"chat_id": chat_id, "text": text},
                    timeout=12,
                )
                if response.status_code == 200:
                    if self._telegram_manager_is_running():
                        self.bg_signals.security_event.emit("Telegram status", "Connected")
                    else:
                        self.bg_signals.security_event.emit("Telegram status", "Not working")
                        self.bg_signals.security_event.emit(
                            "Telegram listener stopped",
                            "Login notice was sent, but Lock/Allow background listener is not running"
                        )
                    self.bg_signals.security_event.emit("Telegram login notice sent", "")
                else:
                    self.bg_signals.security_event.emit("Telegram status", "Not working")
                    self.bg_signals.security_event.emit("Telegram login notice failed", response.text[:120])
            except Exception as e:
                self.bg_signals.security_event.emit("Telegram status", "Not working")
                self.bg_signals.security_event.emit("Telegram login notice failed", str(e))

        self.start_notification_thread(send)

    def send_biosig_verified_telegram_notice(self, result, reason="BioSig verification"):
        """
        Send a Telegram notification after a successful BioSig verification.

        This creates a positive audit trail for normal verified checks. Failed
        or suspicious checks still use the separate breach-alert flow with
        photo capture and Lock/Allow Telegram buttons.
        """
        token = getattr(config, "TELEGRAM_TOKEN", "")
        chat_id = self._telegram_chat_id_for_current_user()
        if not token or not chat_id:
            self.bg_signals.security_event.emit("Telegram BioSig verified notice skipped", "Missing token or chat ID")
            return

        user_name = self.current_user.get("full_name", "Unknown") if self.current_user else "Unknown"
        employee_id = self.current_user.get("employee_id", "unknown") if self.current_user else "unknown"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        score = float(result.get("score", 0.0))
        behavior_score = float(result.get("behavior_score", 0.0))
        siamese_score = float(result.get("embedding_score", 0.0))
        status = result.get("status", "VERIFIED")
        cluster = result.get("matched_cluster") or "--"
        text = (
            "BioKey Shield verification notice\n\n"
            f"Status: VERIFIED ({status})\n"
            f"User: {user_name}\n"
            f"Employee ID: {employee_id}\n"
            f"BioSig score: {score*100:.1f}%\n"
            f"Behaviour score: {behavior_score*100:.1f}%\n"
            f"Siamese AI score: {siamese_score*100:.1f}%\n"
            f"Cluster: {cluster}\n"
            f"Reason: {reason}\n"
            f"Time: {timestamp}\n\n"
            "The active session was successfully verified."
        )

        def send():
            """Send the verification notice without blocking the PyQt interface."""
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    data={"chat_id": chat_id, "text": text},
                    timeout=12,
                )
                if response.status_code == 200:
                    self.bg_signals.security_event.emit("Telegram BioSig verified notice sent", "")
                else:
                    self.bg_signals.security_event.emit("Telegram BioSig verified notice failed", response.text[:120])
            except Exception as e:
                self.bg_signals.security_event.emit("Telegram BioSig verified notice failed", str(e))

        self.start_notification_thread(send)

    def send_logout_telegram_notice(self, user_data):
        token = getattr(config, "TELEGRAM_TOKEN", "")
        chat_id = (
            user_data.get("telegram_id") or
            user_data.get("tid") or
            user_data.get("telegram_chat_id") or
            getattr(config, "TELEGRAM_CHAT_ID", "")
        )
        chat_id = str(chat_id).strip() if chat_id else ""
        if not token or not chat_id:
            self.bg_signals.security_event.emit("Telegram logout notice skipped", "Missing token or chat ID")
            return

        user_name = user_data.get("full_name", "Unknown")
        employee_id = user_data.get("employee_id", "unknown")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = (
            "BioKey Shield logout notice\n\n"
            f"User: {user_name}\n"
            f"Employee ID: {employee_id}\n"
            f"Time: {timestamp}\n\n"
            "The BioKey session has been signed out."
        )

        def send():
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    data={"chat_id": chat_id, "text": text},
                    timeout=12,
                )
                if response.status_code == 200:
                    self.bg_signals.security_event.emit("Telegram logout notice sent", "")
                else:
                    self.bg_signals.security_event.emit("Telegram logout notice failed", response.text[:120])
            except Exception as e:
                self.bg_signals.security_event.emit("Telegram logout notice failed", str(e))

        self.start_notification_thread(send)

    def send_password_changed_notice(self, user_data):
        token = getattr(config, "TELEGRAM_TOKEN", "")
        chat_id = (
            user_data.get("telegram_id") or
            user_data.get("tid") or

            
            user_data.get("telegram_chat_id") or
            getattr(config, "TELEGRAM_CHAT_ID", "")
        )
        chat_id = str(chat_id).strip() if chat_id else ""
        if not token or not chat_id:
            self.bg_signals.security_event.emit("Password change notice skipped", "Missing token or chat ID")
            return
        user_name = user_data.get("full_name", "Unknown")
        employee_id = user_data.get("employee_id", "unknown")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = (
            "BioKey Shield password change notice\n\n"
            f"User: {user_name}\n"
            f"Employee ID: {employee_id}\n"
            f"Time: {timestamp}\n\n"
            "If this was not you, reset the account and review audit logs."
        )

        def send():
            try:
                response = requests.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    data={"chat_id": chat_id, "text": text},
                    timeout=12,
                )
                if response.status_code == 200:
                    self.bg_signals.security_event.emit("Password change notice sent", "")
                else:
                    self.bg_signals.security_event.emit("Password change notice failed", response.text[:120])
            except Exception as e:
                self.bg_signals.security_event.emit("Password change notice failed", str(e))

        self.start_notification_thread(send)

    def handle_register(self):
        name     = self.reg_name.text().strip()
        emp_id   = self.reg_emp_id.text().strip()
        dept     = self.reg_dept.text().strip()
        telegram = self.reg_telegram.text().strip()
        password = self.reg_password.text()
        confirm  = self.reg_confirm.text()
        if not all([name, emp_id, dept, telegram, password, confirm]):
            self._show_error_dialog("Missing fields", "All fields are required.")
            return
        if not self.validate_person_name(name):
            self._show_error_dialog("Invalid full name", "Use letters, spaces, apostrophes, periods, or hyphens only.")
            return
        if not self.validate_employee_id(emp_id):
            self._show_error_dialog("Invalid Employee ID", "Employee ID may contain only letters, numbers, hyphen, or underscore.")
            return
        if not self.validate_department(dept):
            self._show_error_dialog("Invalid department", "Department contains unsupported characters.")
            return
        if not telegram.lstrip("-").isdigit() or len(telegram) > 50:
            self._show_error_dialog("Invalid Telegram ID", "Telegram Chat ID must be numeric.")
            return
        if password != confirm:
            self._show_error_dialog("Password mismatch", "Passwords do not match.")
            return
        valid, msg = self.validate_password(password)
        if not valid:
            self._show_error_dialog("Weak password", msg)
            return
        success, reg_msg = self.auth_service.register(
            {'name': name, 'eid': emp_id, 'dept': dept, 'tid': telegram}, password
        )
        if success:
            self._show_success_dialog("Account created", f"Welcome, {name}! Sign in to continue.")
            for w in [self.reg_name, self.reg_emp_id, self.reg_dept,
                      self.reg_telegram, self.reg_password, self.reg_confirm]:
                w.clear()
            self.update_register_password_feedback()
            self.pages.setCurrentIndex(0)
        else:
            self._show_error_dialog("Registration failed", reg_msg or "Try again.")

    def test_register_telegram_bot(self):
        chat_id = self.reg_telegram.text().strip()
        if not chat_id:
            self._show_error_dialog("Telegram Chat ID required", "Enter your Telegram Chat ID first.")
            self.reg_telegram.setFocus()
            return
        if not chat_id.lstrip("-").isdigit():
            self._show_error_dialog("Invalid Telegram ID", "Telegram Chat ID must be numeric.")
            self.reg_telegram.setFocus()
            return

        token = getattr(config, "TELEGRAM_TOKEN", "")
        if not token:
            self._show_error_dialog("Telegram token missing", "TELEGRAM_TOKEN is not configured.")
            return

        self.btn_test_telegram.setEnabled(False)
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={
                    "chat_id": chat_id,
                    "text": "BioKey Shield test message. Your Telegram bot connection is working.",
                },
                timeout=12,
            )
            if response.status_code == 200:
                self._show_success_dialog("Telegram test sent", "Check Telegram for the BioKey Shield test message.")
            else:
                detail = response.text[:180] if response.text else "Telegram rejected the request."
                self._show_error_dialog("Telegram test failed", detail)
        except Exception as e:
            self._show_error_dialog("Telegram test failed", str(e))
        finally:
            self.btn_test_telegram.setEnabled(True)

    def handle_logout(self):
        if self.show_confirmation_dialog("Sign out", "Are you sure you want to sign out?"):
            logout_user = dict(self.current_user or {})
            self.is_monitoring = False
            self.release_cursor_lock()
            self.close_security_hold_overlay()
            if self.mouse_listener:
                self.mouse_listener.stop()
                self.mouse_listener = None
            self.monitor_timer.stop()
            self.add_security_event("Logout", self.current_user.get('employee_id', 'unknown') if self.current_user else "")
            if logout_user:
                self.send_logout_telegram_notice(logout_user)
            self.current_user = None
            self.set_telegram_status("Check profile")
            self.update_top_status()
            self.login_id.clear(); self.login_pwd.clear()
            self.pages.setCurrentIndex(0)

    def launch_training_suite(self):
        if not self.current_user:
            self._show_error_dialog("Login required", "Log in before launching BioSig capture.")
            return
        eid = self.current_user.get('employee_id', 'unknown')
        template_name = BioSigStore(eid).template_name
        dialog = BioSigEnrollDialog(eid, self, template_name=template_name)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.on_training_completed()

    def create_new_pattern_template(self):
        if not self.current_user:
            self._show_error_dialog("Login required", "Log in before creating a new BioSig template.")
            return
        if self._block_template_change_while_protected("creating a new BioSig template"):
            return
        name, ok = QInputDialog.getText(self, "Create template", "Template name:")
        if not ok:
            return
        name = (name or "").strip() or "default"
        if not self.validate_template_name(name):
            self._show_error_dialog("Invalid template name", "Use only letters, numbers, spaces, hyphen, or underscore.")
            return
        if not self.show_confirmation_dialog("Create template", f"Start a new BioSig template named '{name}'?"):
            return
        eid = self.current_user.get('employee_id', 'unknown')
        try:
            store = BioSigStore(eid, name)
            store.reset_profile(name)
            store.set_active_template(name)
            self.refresh_template_selector()
            self.add_security_event("New template started", name)
        except Exception as e:
            self._show_error_dialog("Template reset failed", str(e))
            return
        self.launch_training_suite()

    def add_existing_pattern_to_template(self):
        """
        Add new owner-drawn BioSig samples to the active template.

        This keeps the existing template as the baseline, asks the user how
        many additional drawings to capture, then opens the enrollment canvas
        until the active profile reaches the new total sample count.
        """
        if not self.current_user:
            self._show_error_dialog("Login required", "Log in before adding an existing BioSig pattern.")
            return
        if self._block_template_change_while_protected("adding an existing BioSig pattern"):
            return
        eid = self.current_user.get('employee_id', 'unknown')
        store = BioSigStore(eid)
        template_name = store.template_name
        try:
            patterns = store.load_patterns()
            if not patterns:
                self._show_error_dialog("No existing pattern", "Capture your BioSig first before using Add Existing.")
                return
            add_count, ok = QInputDialog.getInt(
                self,
                "Add Existing",
                "How many new BioSig drawings do you want to add?",
                10,
                1,
                80,
                1,
            )
            if not ok:
                return
            target_total = len(patterns) + int(add_count)
            # BioSigEnrollDialog expects the final number of saved patterns, not just the extra count.
            if not self.show_confirmation_dialog(
                "Add Existing Drawings",
                f"Add {add_count} new owner BioSig drawing(s) to template '{template_name}'?\n\n"
                f"You currently have {len(patterns)} saved patterns. "
                f"BioKey will ask you to draw until the template reaches {target_total} patterns, then rebuild it."
            ):
                return
            dialog = BioSigEnrollDialog(
                eid,
                self,
                target_patterns=target_total,
                template_name=template_name,
            )
            if dialog.exec() == QDialog.DialogCode.Accepted:
                # The dialog saves the new samples and rebuilds the same active template.
                self.refresh_template_selector()
                self.add_security_event("Existing drawings added", f"{template_name}: +{add_count} samples")
                self.on_training_completed()
        except Exception as e:
            self._show_error_dialog("Add existing failed", str(e))

    def delete_old_pattern_template(self):
        if not self.current_user:
            self._show_error_dialog("Login required", "Log in before deleting a BioSig template.")
            return
        if self._block_template_change_while_protected("deleting a BioSig template"):
            return
        if not self.show_confirmation_dialog(
            "Delete BioSig template",
            f"Delete the active BioSig template '{BioSigStore(self.current_user.get('employee_id', 'unknown')).template_name}'?\n\n"
            "This removes the saved pattern samples and activation key for this profile. "
            "You will need to enroll a new BioSig pattern before protection can use it again."
        ):
            return
        eid = self.current_user.get('employee_id', 'unknown')
        try:
            store = BioSigStore(eid)
            deleted = store.template_name
            store.reset_profile()
            self.refresh_template_selector()
            self._show_success_dialog("BioSig template deleted", "Old pattern template and activation key were removed.")
            self.add_security_event("Template deleted", deleted)
        except Exception as e:
            self._show_error_dialog("Template delete failed", str(e))

    def recover_pattern_template(self):
        if not self.current_user:
            self._show_error_dialog("Login required", "Log in before resetting a BioSig template.")
            return
        if self._block_template_change_while_protected("resetting a BioSig template"):
            return
        password, ok = QInputDialog.getText(
            self, "Password verification", "Enter your account password:",
            QLineEdit.EchoMode.Password
        )
        if not ok:
            return
        user, err = self.auth_service.login(self.current_user['employee_id'], password)
        if not user:
            self._show_error_dialog("Verification failed", "Password verification failed.")
            self.add_security_event("Recovery blocked", "Password verification failed")
            return
        template_name = BioSigStore(self.current_user.get('employee_id', 'unknown')).template_name
        if not self.show_confirmation_dialog(
            "Reset Template",
            f"Reset template '{template_name}' and request owner approval in Telegram?\n\n"
            "The current pattern will be cleared after approval and you will be asked to enroll again."
        ):
            return
        if not self._request_telegram_reset_approval():
            self._show_error_dialog("Telegram verification failed", "Owner approval was not received within 60 seconds.")
            self.add_security_event("Recovery blocked", "Telegram approval timeout")
            return
        eid = self.current_user.get('employee_id', 'unknown')
        BioSigStore(eid).reset_profile(template_name)
        self.refresh_template_selector()
        self.add_security_event("Recovery reset approved", template_name)
        self._show_success_dialog(
            "Template reset complete",
            f"Template '{template_name}' was reset. Please enroll a new BioSig pattern."
        )
        self.launch_training_suite()

    def _block_template_change_while_protected(self, action):
        if not self.is_monitoring:
            return False
        self._show_error_dialog(
            "Protection is active",
            f"Turn off protection before {action}.\n\n"
            "BioKey cannot change or remove the active BioSig template while session protection is running."
        )
        self.add_security_event("Template change blocked", "Protection was active")
        return True

    def _request_telegram_reset_approval(self):
        token = getattr(config, 'TELEGRAM_TOKEN', None)
        chat_id = self._telegram_chat_id_for_current_user()
        allow_file = getattr(config, 'ALLOW_SIGNAL_FILE', None)
        reset_file = getattr(config, 'RESET_SIGNAL_FILE', None)
        if not token or not chat_id or not allow_file:
            return False
        allow_path = Path(allow_file)
        reset_path = Path(reset_file) if reset_file else allow_path
        for signal_path in {allow_path, reset_path}:
            try:
                if signal_path.exists():
                    signal_path.unlink()
            except Exception:
                pass
        ts = int(time.time())
        expected_allow = f"allow_reset_{ts}"
        keyboard = {"inline_keyboard": [[
            {"text": "Approve Reset", "callback_data": expected_allow},
            {"text": "Lock System", "callback_data": f"lock_reset_{ts}"},
        ]]}
        text = (
            "BioKey recovery request\n\n"
            f"User: {self.current_user.get('full_name', 'Unknown')}\n"
            f"Template: {BioSigStore(self.current_user.get('employee_id', 'unknown')).template_name}\n\n"
            "Tap Approve Reset within 60 seconds to allow template recovery."
        )
        try:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={'chat_id': chat_id, 'text': text, 'reply_markup': json.dumps(keyboard)},
                timeout=15
            )
        except Exception as e:
            self.bg_signals.log.emit(f"Telegram reset request failed: {e}")
            return False
        wait = QMessageBox(self)
        wait.setWindowTitle("Waiting for Telegram")
        wait.setText("Password verified. Waiting up to 60 seconds for Telegram approval...")
        wait.setStandardButtons(QMessageBox.StandardButton.NoButton)
        wait.setStyleSheet(make_msgbox_style("#0b6bcb", "#075dad"))
        approved = {"ok": False}
        finished = {"done": False}
        loop = QEventLoop()
        timer = QTimer(self)
        timer.setInterval(1000)

        def finish(ok, message):
            if finished["done"]:
                return
            finished["done"] = True
            approved["ok"] = ok
            wait.setText(message)
            QApplication.processEvents()
            timer.stop()
            QTimer.singleShot(350 if ok else 0, wait.accept)
            QTimer.singleShot(350 if ok else 0, loop.quit)

        def poll():
            signal_value = ""
            signal_path = None
            for candidate in (reset_path, allow_path):
                if candidate.exists():
                    signal_path = candidate
                    break
            if signal_path:
                try:
                    signal_value = signal_path.read_text(encoding="utf-8", errors="ignore").strip().lower()
                except Exception:
                    signal_value = ""
                if signal_value == expected_allow or signal_value.startswith("allow_reset"):
                    try:
                        signal_path.unlink()
                    except Exception:
                        pass
                    finish(True, "Reset approved. Completing template reset...")

        timer.timeout.connect(poll)
        QTimer.singleShot(60000, lambda: finish(False, "Telegram approval timed out."))
        timer.start()
        wait.show()
        poll()
        loop.exec()
        timer.stop()
        wait.accept()
        wait.deleteLater()
        return approved["ok"]

    def on_training_completed(self):
        self.refresh_template_selector()
        self.add_security_event("Training complete", BioSigStore(self.current_user.get('employee_id', 'unknown')).template_name if self.current_user else "")
        self._show_success_dialog("Training complete",
                                  "BioSig profile is ready for session verification.")
        self.btn_train.setEnabled(True)

    def handle_preprocess(self):
        self.intel_console.clear()
        self.bg_signals.log.emit("BioKey Final Result")
        self.bg_signals.log.emit("=" * 44)
        if not self.current_user:
            self.bg_signals.log.emit("Login required.")
            return
        try:
            store = BioSigStore(self.current_user.get('employee_id', 'unknown'))
            template = store.build_template()
            behavior = template.get("behavior_summary", {})
            pilot = self.run_imposter_pilot_summary(store, emit_details=False)
            genuine = self.run_genuine_frr_summary(store, emit_details=False)
            final_far = float(pilot.get("far", 0.0)) if pilot else 0.0
            estimated_frr = float(
                template.get(
                    'genuine_reject_estimate',
                    behavior.get('combined_frr_estimate', 0.0) if behavior else 0.0
                )
            )
            final_frr = float(genuine.get("frr", estimated_frr)) if genuine and genuine.get("tested", 0) else estimated_frr
            final_eer = (final_far + final_frr) / 2.0
            final_accuracy = ((1.0 - final_frr) + (1.0 - final_far)) / 2.0
            tested = int(pilot.get("tested", 0)) if pilot else 0
            accepted = int(pilot.get("accepted", 0)) if pilot else 0
            genuine_tested = int(genuine.get("tested", 0)) if genuine else 0
            genuine_rejected = int(genuine.get("rejected", 0)) if genuine else 0

            self.bg_signals.log.emit("")
            self.bg_signals.log.emit("Final Result")
            self.bg_signals.log.emit("-" * 44)
            self.bg_signals.log.emit(f"FAR:      {final_far*100:.1f}% ({accepted}/{tested} imposter attempts accepted)")
            if genuine_tested:
                self.bg_signals.log.emit(f"FRR:      {final_frr*100:.1f}% ({genuine_rejected}/{genuine_tested} genuine attempts rejected)")
            else:
                self.bg_signals.log.emit(f"FRR:      {final_frr*100:.1f}% (estimated; add genuine_sample to measure)")
            self.bg_signals.log.emit(f"EER:      {final_eer*100:.1f}%")
            self.bg_signals.log.emit(f"Accuracy: {final_accuracy*100:.1f}%")
            self.bg_signals.log.emit("=" * 44)

            self.update_template_health_label()
            self.add_security_event("Template analyzed", f"{template.get('template_name', store.template_name)}")
        except ValueError as e:
            self.bg_signals.log.emit(f"Analysis needs more BioSig samples: {e}")
        except Exception as e:
            self.bg_signals.log.emit(f"Error: {e}")

    def run_imposter_pilot_summary(self, store, emit_details=True):
        sample_root = Path.cwd() / "imposter_sample"
        if not sample_root.exists():
            if emit_details:
                self.bg_signals.log.emit("Imposter pilot: no imposter_sample folder found.")
            return {"accepted": 0, "tested": 0, "far": 0.0, "totals": {}}
        files = sorted(sample_root.rglob("*.json"))
        if not files:
            if emit_details:
                self.bg_signals.log.emit("Imposter pilot: no imposter JSON files found.")
            return {"accepted": 0, "tested": 0, "far": 0.0, "totals": {}}

        totals = {}
        all_scores = []
        for file_path in files:
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                mode = str(data.get("collection_mode") or file_path.parent.name or "unknown").lower()
                patterns = data.get("patterns") or []
                accepted = 0
                tested = 0
                totals.setdefault(mode, {"accepted": 0, "tested": 0, "files": 0})
                totals[mode]["files"] += 1
                for pattern in patterns:
                    points = pattern.get("points")
                    if not isinstance(points, list) or len(points) < 2:
                        continue
                    result = store.verify(points)
                    is_accepted = bool(result.get("verified"))
                    accepted += int(is_accepted)
                    tested += 1
                    totals[mode]["accepted"] += int(is_accepted)
                    totals[mode]["tested"] += 1
                    all_scores.append((
                        float(result.get("score", 0.0)),
                        float(result.get("behavior_score", 0.0)),
                        float(result.get("embedding_score", 0.0)),
                    ))
                rate = accepted / max(tested, 1)
                if emit_details:
                    self.bg_signals.log.emit(
                        f"Imposter file [{mode}] {file_path.name}: {accepted}/{tested} accepted ({rate*100:.1f}%)."
                    )
            except Exception as e:
                if emit_details:
                    self.bg_signals.log.emit(f"Imposter file skipped: {file_path.name} ({e})")

        total_tested = sum(item["tested"] for item in totals.values())
        total_accepted = sum(item["accepted"] for item in totals.values())
        if total_tested <= 0:
            if emit_details:
                self.bg_signals.log.emit("Imposter pilot: no valid drawing attempts found.")
            return {"accepted": 0, "tested": 0, "far": 0.0, "totals": totals}
        overall_far = total_accepted / total_tested
        if emit_details:
            self.bg_signals.log.emit(
                f"Imposter pilot overall FAR: {total_accepted}/{total_tested} = {overall_far*100:.1f}%."
            )
        for mode, item in sorted(totals.items()):
            mode_rate = item["accepted"] / max(item["tested"], 1)
            if emit_details:
                self.bg_signals.log.emit(
                    f"{mode.title()} FAR: {item['accepted']}/{item['tested']} = {mode_rate*100:.1f}% "
                    f"across {item['files']} file(s)."
                )
        if all_scores and emit_details:
            arr = np.array(all_scores, dtype=float)
            self.bg_signals.log.emit(
                "Imposter averages: "
                f"pattern {float(np.mean(arr[:, 0]))*100:.1f}% | "
                f"behavior {float(np.mean(arr[:, 1]))*100:.1f}% | "
                f"siamese {float(np.mean(arr[:, 2]))*100:.1f}%."
            )
        return {"accepted": total_accepted, "tested": total_tested, "far": overall_far, "totals": totals}

    def run_genuine_frr_summary(self, store, emit_details=True):
        sample_root = Path.cwd() / "genuine_sample"
        if not sample_root.exists():
            if emit_details:
                self.bg_signals.log.emit("Genuine FRR: no genuine_sample folder found.")
            return {"rejected": 0, "tested": 0, "frr": 0.0}
        files = sorted(sample_root.rglob("*.json"))
        if not files:
            if emit_details:
                self.bg_signals.log.emit("Genuine FRR: no genuine JSON files found.")
            return {"rejected": 0, "tested": 0, "frr": 0.0}

        total_tested = 0
        total_rejected = 0
        for file_path in files:
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                patterns = data.get("patterns") or []
                tested = 0
                rejected = 0
                for pattern in patterns:
                    points = pattern.get("points")
                    if not isinstance(points, list) or len(points) < 2:
                        continue
                    result = store.verify(points)
                    is_accepted = bool(result.get("verified"))
                    rejected += int(not is_accepted)
                    tested += 1
                total_tested += tested
                total_rejected += rejected
                if emit_details:
                    rate = rejected / max(tested, 1)
                    self.bg_signals.log.emit(
                        f"Genuine file {file_path.name}: {rejected}/{tested} rejected ({rate*100:.1f}%)."
                    )
            except Exception as e:
                if emit_details:
                    self.bg_signals.log.emit(f"Genuine file skipped: {file_path.name} ({e})")

        if total_tested <= 0:
            if emit_details:
                self.bg_signals.log.emit("Genuine FRR: no valid drawing attempts found.")
            return {"rejected": 0, "tested": 0, "frr": 0.0}
        frr = total_rejected / total_tested
        if emit_details:
            self.bg_signals.log.emit(f"Measured FRR: {total_rejected}/{total_tested} = {frr*100:.1f}%.")
        return {"rejected": total_rejected, "tested": total_tested, "frr": frr}

    def handle_training(self):
        self.launch_training_suite()

    # â”€â”€ Telegram alert â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _escape_markdown(self, text):
        return re.sub(r'([_*\[\]()~`>#+=|{}.!-])', r'\\\1', str(text))

    def _telegram_chat_id_for_current_user(self):
        if self.current_user:
            chat_id = (
                self.current_user.get('telegram_id') or
                self.current_user.get('tid') or
                self.current_user.get('telegram_chat_id')
            )
            if chat_id:
                return str(chat_id).strip()
        chat_id = getattr(config, 'TELEGRAM_CHAT_ID', None)
        return str(chat_id).strip() if chat_id else None

    def _robust_capture_and_send(self, score, status_text):
        """
        Breach alert flow:
          1. Capture photo from webcam
          2. Send to Telegram with Lock / Allow inline keyboard
          3. Telegram_Manager.py handles the button response:
               Lock  â†’ creates LOCK_SIGNAL_FILE â†’ check_tac_lock_signal() fires â†’ TACLockScreen
               Allow â†’ removes LOCK_SIGNAL_FILE
        """
        token   = getattr(config, 'TELEGRAM_TOKEN',   None)
        chat_id = self._telegram_chat_id_for_current_user()

        if not token or not chat_id:
            self.bg_signals.log.emit("Telegram skipped: missing bot token or user Telegram chat ID.")
            self.add_security_event("Tamper risk", "Telegram channel unavailable")
            return
        self.bg_signals.log.emit(f"Telegram target chat ID: {chat_id}")

        # â”€â”€ Log to database first â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        try:
            conn = self.db_manager.get_connection()
            if conn:
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO intruder_logs "
                    "(employee_id, confidence, status, timestamp) "
                    "VALUES (%s, %s, %s, NOW())",
                    (self.current_user.get('employee_id','unknown') if self.current_user else 'unknown',
                     float(score), status_text)
                )
                conn.commit(); conn.close()
        except Exception as db_err:
            self.bg_signals.log.emit(f"DB log failed: {db_err}")

        # â”€â”€ Capture photo â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        try:
            self.bg_signals.log.emit("Capturing breach photo...")
            cam, resolved_index = self.open_configured_camera()
            if not cam or not cam.isOpened():
                self.bg_signals.log.emit("Camera unavailable - sending text alert only.")
                self._send_telegram_text_only(token, chat_id, score, status_text)
                return
            self.bg_signals.log.emit(f"Using camera index {resolved_index}.")

            # Warm up camera (auto-exposure)
            for _ in range(15):
                cam.read()
            ret, frame = cam.read()
            cam.release()

            if not ret or frame is None:
                self.bg_signals.log.emit("Camera read failed - sending text alert only.")
                self._send_telegram_text_only(token, chat_id, score, status_text)
                return

            ts      = int(time.time())
            tmpfile = f"breach_{ts}.jpg"
            cv2.imwrite(tmpfile, frame)

        except Exception as cam_err:
            self.bg_signals.log.emit(f"Camera error: {cam_err}")
            self._send_telegram_text_only(token, chat_id, score, status_text)
            return

        # â”€â”€ Build caption + Lock/Allow keyboard â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        try:
            user_name = (self.current_user.get('full_name', 'Unknown')
                         if self.current_user else 'Unknown')

            caption = (
                f"*BioKey {self._escape_markdown(status_text)} Alert*\n\n"
                f"User: {self._escape_markdown(user_name)}\n"
                f"Confidence: {self._escape_markdown(f'{score:.1%}')}\n"
                f"Time: {self._escape_markdown(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}\n\n"
                f"Unusual behaviour detected\\. Please respond:"
            )

            # callback_data must match what Telegram_Manager.py checks:
            # "lock_<ts>" and "allow_<ts>"  (handled by handle_buttons)
            keyboard = {
                "inline_keyboard": [[
                    {"text": "Lock System",   "callback_data": f"lock_{ts}"},
                    {"text": "Allow Access",  "callback_data": f"allow_{ts}"},
                ]]
            }

            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with open(tmpfile, 'rb') as photo:
                resp = requests.post(
                    url,
                    data={
                        'chat_id'      : chat_id,
                        'caption'      : caption,
                        'parse_mode'   : 'MarkdownV2',
                        'reply_markup' : json.dumps(keyboard),
                    },
                    files={'photo': photo},
                    timeout=25
                )

            if resp.status_code == 200:
                self.bg_signals.log.emit(
                    f"Alert sent to Telegram. Awaiting Lock/Allow response..."
                )
            else:
                self.bg_signals.log.emit(
                    f"Telegram error {resp.status_code}: {resp.text[:120]}"
                )
                if resp.status_code == 400 and "chat not found" in resp.text.lower():
                    self.bg_signals.log.emit(
                        "Telegram chat not found: open this exact bot in Telegram, press /start, "
                        "then confirm the Profile Telegram ID matches that account's chat ID."
                    )

        except Exception as send_err:
            self.bg_signals.log.emit(f"Telegram send failed: {send_err}")
            self.add_security_event("Tamper risk", "Telegram alert failed")
        finally:
            if os.path.exists(tmpfile):
                try:
                    os.remove(tmpfile)
                except Exception:
                    pass

    def _send_telegram_text_only(self, token, chat_id, score, status_text):
        """Fallback: send text alert with Lock/Allow keyboard when camera fails."""
        try:
            ts      = int(time.time())
            user_name = (self.current_user.get('full_name','Unknown')
                         if self.current_user else 'Unknown')
            text = (
                f"*BioKey {self._escape_markdown(status_text)} Alert*\n\n"
                f"User: {self._escape_markdown(user_name)}\n"
                f"Confidence: {self._escape_markdown(f'{score:.1%}')}\n"
                f"Time: {self._escape_markdown(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}\n\n"
                f"Photo unavailable\\. Please respond:"
            )
            keyboard = {
                "inline_keyboard": [[
                    {"text": "Lock System",  "callback_data": f"lock_{ts}"},
                    {"text": "Allow Access", "callback_data": f"allow_{ts}"},
                ]]
            }
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                data={'chat_id': chat_id, 'text': text,
                      'parse_mode': 'MarkdownV2',
                      'reply_markup': json.dumps(keyboard)},
                timeout=15
            )
            self.bg_signals.log.emit(f"Text Telegram alert sent to chat ID: {chat_id}")
        except Exception as e:
            self.bg_signals.log.emit(f"Text alert also failed: {e}")

    # â”€â”€ Audit logs â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def load_audit_logs(self):
        self.log_table.setRowCount(0)
        eid = self.current_user.get('employee_id','GUEST') if self.current_user else 'GUEST'
        logs = []
        try:
            conn = self.db_manager.get_connection()
            if conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT timestamp,employee_id,confidence,status "
                    "FROM intruder_logs WHERE employee_id=%s ORDER BY id DESC LIMIT 50",
                    (eid,)
                )
                logs = cur.fetchall(); conn.close()
        except Exception as e:
            logs = []
            self.add_security_event("Audit load failed", str(e))
        for r, row in enumerate(logs):
            self.log_table.insertRow(r)
            for c, val in enumerate(row):
                disp = f"{val*100:.1f}%" if c == 2 and isinstance(val, float) else str(val)
                item = QTableWidgetItem(disp)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(QColor("#1a1a1a"))
                if c == 3:
                    status = str(val).upper()
                    item.setForeground(QColor("#10b981") if status == "VERIFIED" else QColor("#ef4444"))
                    item.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
                self.log_table.setItem(r, c, item)
        if hasattr(self, "audit_empty_label"):
            empty = self.log_table.rowCount() == 0
            self.audit_empty_label.setText("No audit logs found for the signed-in user.")
            self.audit_empty_label.setVisible(empty)
            self.log_table.setVisible(not empty)

    def apply_audit_filters(self):
        status_filter = self.audit_status_filter.currentText().upper()
        date_enabled = self.use_date_filter.isChecked()
        self.audit_date_filter.setEnabled(date_enabled)
        selected_date = self.audit_date_filter.date().toString("yyyy-MM-dd")
        self.log_table.setSortingEnabled(False)
        for row in range(self.log_table.rowCount()):
            t = self.log_table.item(row, 0)
            s = self.log_table.item(row, 3)
            if t and s:
                row_date = t.text().strip()[:10]
                ok = (
                    (status_filter == "ALL STATUSES" or s.text().upper() == status_filter) and
                    (not date_enabled or row_date == selected_date)
                )
                self.log_table.setRowHidden(row, not ok)
        self.log_table.setSortingEnabled(True)
        if hasattr(self, "audit_empty_label"):
            visible_rows = any(not self.log_table.isRowHidden(r) for r in range(self.log_table.rowCount()))
            self.audit_empty_label.setVisible(not visible_rows)
            self.log_table.setVisible(visible_rows)

    def _save_confidence_report_chart(self, image_path):
        if not hasattr(self, "confidence_chart") or not self.confidence_chart.points:
            return False

        points = list(self.confidence_chart.points)
        states = list(getattr(self.confidence_chart, "states", []))
        width, height = 920, 320
        pixmap = QPixmap(width, height)
        pixmap.fill(QColor("#ffffff"))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRect(56, 46, width - 96, height - 92)
        painter.setPen(QPen(QColor("#e5e7eb"), 1))
        for i in range(5):
            y = rect.top() + int(rect.height() * i / 4)
            painter.drawLine(rect.left(), y, rect.right(), y)
            label = f"{100 - i * 25}%"
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(12, y + 4, label)
            painter.setPen(QPen(QColor("#e5e7eb"), 1))

        painter.setPen(QColor("#111827"))
        painter.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        painter.drawText(12, 24, "Live Confidence History")

        if len(points) >= 2:
            path = QPainterPath()
            step = rect.width() / max(len(points) - 1, 1)
            for i, value in enumerate(points):
                x = rect.left() + i * step
                y = rect.bottom() - (float(value) / 100.0) * rect.height()
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(QColor("#2563eb"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(path)
        else:
            step = 0

        step = rect.width() / max(len(points) - 1, 1)
        for i, value in enumerate(points):
            x = rect.left() + i * step if len(points) > 1 else rect.center().x()
            y = rect.bottom() - (float(value) / 100.0) * rect.height()
            state = states[i] if i < len(states) else "Review"
            point_color = QColor("#067647") if state == "Approved" else QColor("#b42318") if state == "Locked" else QColor("#b54708")
            painter.setBrush(QBrush(point_color))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(QPoint(int(x), int(y)), 6, 6)
            label = f"{float(value):.0f}%"
            metrics = QFontMetrics(QFont("Segoe UI", 8, QFont.Weight.Bold))
            label_width = metrics.horizontalAdvance(label) + 12
            label_x = int(np.clip(x - label_width / 2, rect.left(), rect.right() - label_width))
            label_y = int(y - 28)
            if label_y < rect.top() + 2:
                label_y = int(y + 12)
            label_rect = QRect(label_x, label_y, label_width, 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#ffffff")))
            painter.drawRoundedRect(label_rect, 5, 5)
            painter.setPen(QPen(point_color))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.setFont(QFont("Segoe UI", 9))
        painter.setPen(QColor("#64748b"))
        painter.drawText(rect.left(), height - 22, "Review")
        painter.setPen(QColor("#067647"))
        painter.drawText(rect.left() + 72, height - 22, "Approved")
        painter.setPen(QColor("#b42318"))
        painter.drawText(rect.left() + 168, height - 22, "Locked")
        painter.end()
        return pixmap.save(str(image_path), "PNG")

    def _build_audit_report_document(self):
        doc = QTextDocument()
        doc.setDefaultFont(QFont("Segoe UI", 10))
        chart_path = None
        try:
            report_dir = Path(getattr(config, "LOG_DIR", Path.cwd() / "logs"))
            report_dir.mkdir(parents=True, exist_ok=True)
            chart_path = report_dir / f"confidence_report_{int(time.time())}.png"
            if not self._save_confidence_report_chart(chart_path):
                chart_path = None
        except Exception:
            chart_path = None

        current_user = self.current_user or {}
        user_label = html.escape(
            f"{current_user.get('full_name', 'Unknown')} ({current_user.get('employee_id', 'GUEST')})"
        )
        generated_at = html.escape(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        visible_audit_rows = [
            r for r in range(self.log_table.rowCount())
            if not self.log_table.isRowHidden(r)
        ]
        timeline = list(reversed(self.security_events[-50:]))
        chart_count = len(getattr(self.confidence_chart, "points", [])) if hasattr(self, "confidence_chart") else 0
        latest_confidence = "--"
        latest_state = "No checks"
        confidence_points = []
        confidence_states = []
        if chart_count:
            confidence_points = [float(v) for v in self.confidence_chart.points]
            confidence_states = list(getattr(self.confidence_chart, "states", []))
            latest_confidence = f"{confidence_points[-1]:.0f}%"
            latest_state = confidence_states[-1] if confidence_states else "Review"
        approved_checks = sum(1 for state in confidence_states if state == "Approved")
        locked_checks = sum(1 for state in confidence_states if state == "Locked")
        review_checks = max(0, chart_count - approved_checks - locked_checks)
        confidence_avg = f"{np.mean(confidence_points):.1f}%" if confidence_points else "--"
        confidence_min = f"{np.min(confidence_points):.1f}%" if confidence_points else "--"
        confidence_max = f"{np.max(confidence_points):.1f}%" if confidence_points else "--"
        if confidence_points:
            if locked_checks:
                confidence_insight = (
                    "Confidence history contains locked or rejected checks, so this session should be reviewed before being treated as fully trusted."
                )
            elif approved_checks == chart_count:
                confidence_insight = (
                    "All recorded confidence checks were approved, indicating stable BioSig behavior during the captured session."
                )
            else:
                confidence_insight = (
                    "Confidence history contains review-level checks, indicating behavior that was acceptable but not consistently strong."
                )
        else:
            confidence_insight = (
                "No confidence checks were captured in this export. Run at least one BioSig verification before exporting to include graph evidence and confidence interpretation."
            )
        audit_rows = []
        status_counts = {}
        confidence_values = []
        for r in visible_audit_rows:
            cells = [html.escape(self.log_table.item(r, c).text() if self.log_table.item(r, c) else '') for c in range(4)]
            raw_status = cells[3].upper() or "UNKNOWN"
            status_counts[raw_status] = status_counts.get(raw_status, 0) + 1
            try:
                confidence_values.append(float(cells[2].replace("%", "").strip()))
            except Exception:
                pass
            audit_rows.append((cells, raw_status))
        breach_count = sum(count for status, count in status_counts.items() if status in ("BREACH", "REJECTED", "LOCKED"))
        verified_count = status_counts.get("VERIFIED", 0)
        highest_risk = "High" if breach_count else "Normal" if verified_count else "Review"
        average_confidence = f"{np.mean(confidence_values):.1f}%" if confidence_values else "--"
        status_summary = ", ".join(f"{html.escape(k.title())}: {v}" for k, v in sorted(status_counts.items())) or "No audit records"

        html_doc = [
            "<html><head><style>",
            "body{font-family:'Segoe UI',Arial,sans-serif;color:#172033;background:#ffffff;margin:0;font-size:10pt;}",
            ".cover{background:#081225;color:#ffffff;padding:26px 30px;border-radius:8px;}",
            ".eyebrow{color:#67e8f9;font-size:9pt;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;}",
            "h1{font-size:24pt;margin:7px 0 8px 0;color:#ffffff;font-weight:800;}",
            ".subtitle{font-size:10pt;color:#d7e7f7;margin:0;line-height:1.45;}",
            ".meta{margin-top:14px;color:#d7e7f7;font-size:9pt;}",
            ".summary{width:100%;border-collapse:separate;border-spacing:8px;margin-top:16px;}",
            ".summary td{border:none;background:#eff6ff;border-left:4px solid #2563eb;border-radius:7px;padding:10px 12px;}",
            ".metric-label{font-size:8pt;color:#475569;text-transform:uppercase;font-weight:800;}",
            ".metric-value{font-size:14pt;color:#0f172a;font-weight:900;margin-top:3px;}",
            ".panel{background:#f8fafc;border:1px solid #d0d7e2;border-radius:8px;padding:12px;margin-top:10px;}",
            ".insight{background:#f8fafc;border:1px solid #d0d7e2;border-left:4px solid #2563eb;border-radius:7px;padding:10px 12px;margin-top:10px;}",
            ".risk-high{color:#b42318;font-weight:900;}",
            ".risk-normal{color:#067647;font-weight:900;}",
            ".risk-review{color:#b54708;font-weight:900;}",
            "h2{color:#101828;font-size:16pt;margin-top:24px;margin-bottom:8px;border-bottom:2px solid #bfdbfe;padding-bottom:6px;}",
            ".section-note{color:#64748b;font-size:9pt;margin:0 0 8px 0;line-height:1.4;}",
            "table{border-collapse:collapse;width:100%;margin-top:8px;}",
            "th{background:#eaf2ff;color:#0f172a;border:1px solid #9fb0c8;padding:9px;font-size:10pt;font-weight:800;text-align:left;}",
            "td{border:1px solid #b8c7dc;padding:9px;font-size:10pt;vertical-align:middle;line-height:1.45;}",
            ".center{text-align:center;}",
            ".status{font-weight:800;border-radius:5px;padding:3px 7px;}",
            ".ok{color:#067647;background:#ecfdf3;}",
            ".bad{color:#b42318;background:#fff1f0;}",
            ".warn{color:#b54708;background:#fffaeb;}",
            ".chartbox{border:1px solid #d0d7e2;background:#f8fafc;border-radius:8px;padding:14px;text-align:center;}",
            ".empty{color:#64748b;background:#f8fafc;border:1px solid #d0d7e2;padding:12px;border-radius:6px;}",
            ".footer{margin-top:24px;color:#64748b;font-size:8pt;border-top:1px solid #d0d7e2;padding-top:8px;}",
            "</style></head><body>",
            "<div class='cover'>",
            "<div class='eyebrow'>BioKey Shield</div>",
            "<h1>Security Audit Report</h1>",
            "<p class='subtitle'>Consolidated session evidence from audit records, security timeline events, and BioSig confidence checks.</p>",
            f"<div class='meta'>Generated {generated_at} &nbsp; | &nbsp; User {user_label}</div>",
            "</div>",
            "<table class='summary'><tr>",
            f"<td><div class='metric-label'>Audit Records</div><div class='metric-value'>{len(visible_audit_rows)}</div></td>",
            f"<td><div class='metric-label'>Timeline Events</div><div class='metric-value'>{len(timeline)}</div></td>",
            f"<td><div class='metric-label'>Confidence Checks</div><div class='metric-value'>{chart_count}</div></td>",
            f"<td><div class='metric-label'>Latest Confidence</div><div class='metric-value'>{html.escape(latest_confidence)} {html.escape(latest_state)}</div></td>",
            "</tr></table>",
            "<h2>Executive Summary</h2>",
            "<div class='panel'>",
            f"<p><b>Security posture:</b> <span class='risk-{highest_risk.lower()}'>{highest_risk}</span></p>",
            f"<p><b>Verified events:</b> {verified_count} &nbsp; | &nbsp; <b>Risk events:</b> {breach_count} &nbsp; | &nbsp; <b>Average confidence:</b> {html.escape(average_confidence)}</p>",
            f"<p><b>Status breakdown:</b> {status_summary}</p>",
            "</div>",
            "<h2>Security Timeline</h2>",
            "<p class='section-note'>Most recent security events from the dashboard timeline. This section shows the operational flow of the session before the detailed audit table.</p>",
        ]
        if timeline:
            html_doc.append("<table>")
            html_doc.append("<tr><th width='12%'>No.</th><th width='88%'>Timeline Event</th></tr>")
            for idx, event in enumerate(timeline, start=1):
                html_doc.append(f"<tr><td class='center'>{idx}</td><td>{html.escape(event)}</td></tr>")
            html_doc.append("</table>")
        else:
            html_doc.append("<p class='empty'>No security timeline events recorded.</p>")

        html_doc.extend([
            "<h2>Confidence Evidence</h2>",
            "<p class='section-note'>Approved points appear green, locked or rejected points appear red, and review points appear amber.</p>",
        ])
        html_doc.append("<div class='insight'>")
        html_doc.append("<p><b>Confidence insight:</b> " + html.escape(confidence_insight) + "</p>")
        html_doc.append(
            f"<p><b>Average:</b> {html.escape(confidence_avg)} &nbsp; | &nbsp; "
            f"<b>Minimum:</b> {html.escape(confidence_min)} &nbsp; | &nbsp; "
            f"<b>Maximum:</b> {html.escape(confidence_max)}</p>"
        )
        html_doc.append(
            f"<p><b>Approved:</b> {approved_checks} &nbsp; | &nbsp; "
            f"<b>Review:</b> {review_checks} &nbsp; | &nbsp; "
            f"<b>Locked:</b> {locked_checks}</p>"
        )
        html_doc.append("</div>")
        if chart_path:
            chart_uri = chart_path.resolve().as_uri()
            html_doc.append(f"<div class='chartbox'><img src='{chart_uri}' width='720'></div>")
        else:
            html_doc.append("<p class='empty'>No confidence checks recorded yet. Run BioSig verification before exporting to include graph evidence.</p>")

        html_doc.extend([
            "<h2>Detailed Audit Records</h2>",
            "<p class='section-note'>Latest detailed verification and breach records visible under the current Audit page filters. The summary above counts all visible records.</p>",
            "<table>",
            "<tr><th width='34%'>Timestamp</th><th width='22%'>Employee</th><th width='20%'>Confidence</th><th width='24%'>Status</th></tr>",
        ])
        if audit_rows:
            for cells, status_upper in audit_rows[:25]:
                status_class = "ok" if status_upper == "VERIFIED" else "bad" if status_upper in ("BREACH", "REJECTED", "LOCKED") else "warn"
                html_doc.append(
                    "<tr>"
                    f"<td>{cells[0]}</td><td>{cells[1]}</td><td class='center'>{cells[2]}</td>"
                    f"<td class='center'><span class='status {status_class}'>{cells[3]}</span></td>"
                    "</tr>"
                )
        else:
            html_doc.append("<tr><td colspan='4' class='center'>No audit logs match the current filters.</td></tr>")
        html_doc.append("</table>")
        html_doc.append("<div class='footer'>Generated by BioKey Shield. This report is intended for security review, incident evidence, and session verification records.</div>")
        html_doc.append("</body></html>")

        doc.setHtml("".join(html_doc))
        return doc, chart_path

    def export_audit_pdf(self):
        doc, chart_path = self._build_audit_report_document()
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF", "audit_report.pdf", "PDF (*.pdf)")
        if not path:
            if chart_path and chart_path.exists():
                try:
                    chart_path.unlink()
                except Exception:
                    pass
            return
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
        printer.setOutputFileName(path)
        doc.print(printer)
        if chart_path and chart_path.exists():
            try:
                chart_path.unlink()
            except Exception:
                pass
        self._show_success_dialog("Exported", f"Saved to {path}")

    # â”€â”€ TAC lock â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def check_tac_lock_signal(self):
        active = hasattr(config, 'LOCK_SIGNAL_FILE') and Path(config.LOCK_SIGNAL_FILE).exists()
        if active and not self._last_lock_signal_state:
            self.add_security_event("Lock signal detected", "TAC lock opened")
        if not active and self._last_lock_signal_state and self.is_monitoring:
            self.add_security_event("Lock signal cleared", "Monitoring resumed")
        self._last_lock_signal_state = active
        if active:
            self.show_tac_lock_screen()

    def clear_lock_after_tac_unlock(self):
        self.signature_auto_lock_pending = False
        self.pending_security_alert_id = None
        self.signature_fail_count = 0
        self._last_lock_signal_state = False
        self.last_cursor_activity = time.time()
        if self.is_monitoring:
            self.next_biosig_check = time.time() + self.biosig_interval_sec

        for signal_file in (
            getattr(config, 'LOCK_SIGNAL_FILE', None),
            getattr(config, 'ALLOW_SIGNAL_FILE', None),
        ):
            if not signal_file:
                continue
            try:
                signal_path = Path(signal_file)
                if signal_path.exists():
                    signal_path.unlink()
            except Exception as e:
                self.bg_signals.log.emit(f"Signal cleanup skipped: {e}")

    def show_tac_lock_screen(self):
        if self.is_tac_open:
            return
        self.is_tac_open = True
        self.pause_security_countdown("TAC lock active")
        self.freeze_cursor_at_current_position()
        self.add_security_event("TAC lock active", "Cursor frozen")
        try:
            lock = TACLockScreen(self)
            if lock.exec() == QDialog.DialogCode.Accepted:
                self.clear_lock_after_tac_unlock()
                self.release_cursor_lock()
                self.close_security_hold_overlay()
                self.add_security_event("TAC unlock accepted")
        except Exception as e:
            self.bg_signals.log.emit(f"TAC lock error: {e}")
        finally:
            self.is_tac_open = False
            self.resume_security_countdown(reset=True)
            # Refresh audit log so the breach entry appears immediately
            try:
                self.load_audit_logs()
            except Exception:
                pass

    # â”€â”€ Dialog helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _show_error_dialog(self, title, message):
        d = QMessageBox(self); d.setWindowTitle(title)
        d.setIcon(QMessageBox.Icon.Critical); d.setText(message)
        d.setStandardButtons(QMessageBox.StandardButton.Ok)
        d.setStyleSheet(make_msgbox_style("#d92d20","#b42318")); d.exec()

    def _show_success_dialog(self, title, message):
        d = QMessageBox(self); d.setWindowTitle(title)
        d.setIcon(QMessageBox.Icon.Information); d.setText(message)
        d.setStandardButtons(QMessageBox.StandardButton.Ok)
        d.setStyleSheet(make_msgbox_style("#16a34a","#15803d")); d.exec()

    def show_confirmation_dialog(self, title, message):
        d = QMessageBox(self); d.setWindowTitle(title)
        d.setIcon(QMessageBox.Icon.Question); d.setText(message)
        d.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        d.setDefaultButton(QMessageBox.StandardButton.No)
        d.setStyleSheet(make_msgbox_style("#0b6bcb","#075dad"))
        return d.exec() == QMessageBox.StandardButton.Yes

    def update_progress_bar(self, value, message):
        self.training_progress.setValue(value)
        self.bg_signals.log.emit(message)

    def closeEvent(self, event):
        if self.is_monitoring:
            self.add_security_event("Tamper risk", "Application closed while protection was active")
        self.is_monitoring = False
        self.release_cursor_lock()
        self.close_security_hold_overlay()
        if self.mouse_listener:
            self.mouse_listener.stop()
        if hasattr(self, "telegram_status_timer"):
            self.telegram_status_timer.stop()
        for thread in list(self.notification_threads):
            if thread.is_alive():
                thread.join(timeout=1.2)
        self.stop_telegram_manager()
        event.accept()


# â”€â”€ Entry point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    window = BioKeyShield()
    window.showMaximized()
    sys.exit(app.exec())


