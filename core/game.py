import sys
import time
import math
import random
import os
import pandas as pd
from datetime import datetime
from pathlib import Path
from collections import deque
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton, 
                             QFrame, QMessageBox, QTextEdit, QHBoxLayout)
from PyQt6.QtCore import Qt, QTimer, QRectF
from PyQt6.QtGui import QPainter, QColor, QFont, QPen, QTextCursor

# ===================== PATH CONFIGURATION =====================
try:
    import config
    BASE_DIR = Path(config.RAW_DATA_DIR)
except Exception:
    BASE_DIR = Path(__file__).resolve().parent.parent / "vault" / "raw_sessions"
BASE_DIR.mkdir(parents=True, exist_ok=True)
# ==============================================================

MIN_DT = 1e-4
MOVEMENT_THRESHOLD = 3
SCROLL_WINDOW_SEC = 2.0

class BioKeyGame(QWidget):
    def __init__(self, user_id, callback):
        super().__init__()
        self.user_id = user_id
        self.finish_callback = callback
        
        self.data = []
        self.scroll_events = deque(maxlen=40)
        self.last_x = self.last_y = 0
        self.last_v = self.last_a = 0.0
        self.last_time = time.time()
        self.last_event_time = time.time()
        self.start_time = time.time()
        
        self.last_click_down_time = 0.0
        self.last_click_up_time = 0.0
        self.click_release_pos = (0, 0)
        self.moved_after_click = False

        self.current_phase = 0
        self.phase_duration = 5   # Change to 300 for real sessions
        self.score = 0

        self.setWindowTitle("BioKey Shield - Behavioral Calibration")
        self.showMaximized()
        
        # Professional global stylesheet
        self.setStyleSheet("""
            QWidget {
                background-color: #f5f7fb;
            }
            QFrame#Header {
                background-color: #ffffff;
                border-bottom: 1px solid #e4e9f2;
            }
            QLabel#Title {
                color: #111827;
                font-size: 28px;
                font-weight: 800;
                letter-spacing: 0px;
            }
            QLabel#Status {
                font-family: 'Consolas', monospace;
                font-size: 16px;
                font-weight: 700;
                color: #526070;
            }
            QPushButton#PrimaryBtn {
                background-color: #16a34a;
                color: white;
                font-weight: 700;
                border-radius: 8px;
                padding: 16px 40px;
                font-size: 15px;
                border: none;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #15803d;
            }
            QTextEdit#TaskArea {
                background-color: #ffffff;
                color: #172033;
                font-family: 'Segoe UI', sans-serif;
                font-size: 16px;
                border: 1px solid #e4e9f2;
                border-radius: 8px;
                padding: 20px;
            }
        """)

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self._init_ui()

    def _init_ui(self):
        # Header
        self.header = QFrame()
        self.header.setObjectName("Header")
        self.header.setFixedHeight(110)
        h_layout = QHBoxLayout(self.header)
        h_layout.setContentsMargins(40, 0, 40, 0)

        self.lbl_title = QLabel("BEHAVIORAL CALIBRATION")
        self.lbl_title.setObjectName("Title")

        self.lbl_stats = QLabel("System Ready")
        self.lbl_stats.setObjectName("Status")

        h_layout.addWidget(self.lbl_title)
        h_layout.addStretch()
        h_layout.addWidget(self.lbl_stats)

        self.main_layout.addWidget(self.header)

        # Game Canvas
        self.game_area = GameCanvas(self)
        self.main_layout.addWidget(self.game_area)

    def get_user_stats(self):
        """Filters files for the specific user and finds the last training time"""
        user_files = list(BASE_DIR.glob(f"baseline_{self.user_id}_*.csv"))
        count = len(user_files)
        last_time = "No Previous Data"
        
        if count > 0:
            newest_file = max(user_files, key=os.path.getctime)
            mtime = os.path.getctime(newest_file)
            last_time = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
        
        return count, last_time

    def log_event(self, event_type, x, y, **kwargs):
        now = time.time()
        idle = round(now - self.last_event_time, 4)
        self.last_event_time = now
        
        dt = max(now - self.last_time, MIN_DT)
        dist_step = math.hypot(x - self.last_x, y - self.last_y)
        v = dist_step / dt
        a = (v - self.last_v) / dt
        jerk = (a - self.last_a) / dt
        angle = math.degrees(math.atan2(y - self.last_y, x - self.last_x))

        record = {
            "timestamp": now, "time_delta": round(dt, 6), "user": self.user_id,
            "type": "Legitimate", "session": f"S{int(self.start_time)}", "event": event_type,
            "x": round(x), "y": round(y), "velocity": round(v, 2), "acceleration": round(a, 2),
            "jerk": round(jerk, 2), "angle": round(angle, 2), "straightness": 1.0,
            "idle_time": idle, "click_hold_time": kwargs.get("hold", ""),
            "dwell_time": kwargs.get("hold", ""), "double_click_latency": "",
            "click_to_move_latency": "", "scroll_notches_per_sec": 0.0,
            "scroll_consistency": 0.0, "window": "BioKey", "process": "python.exe"
        }
        self.data.append(record)
        self.last_x, self.last_y, self.last_v, self.last_a, self.last_time = x, y, v, a, now

    def start_calibration_sequence(self):
        self.current_phase = 1
        self.show_phase_info()

    def show_phase_info(self):
        msgs = [
            "Phase 1: Precision Targeting",
            "Phase 2: Motion Tracking",
            "Phase 3: Visual Search & Selection"
        ]
        QMessageBox.information(self, f"Phase {self.current_phase}", msgs[self.current_phase-1])
        self.start_phase()

    def start_phase(self):
        self.start_time = time.time()
        self.lbl_title.setText(f"PHASE {self.current_phase} - ACTIVE")
        self.game_area.setup_phase(self.current_phase)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_loop)
        self.timer.start(1000)

    def update_loop(self):
        rem = max(0, self.phase_duration - int(time.time() - self.start_time))
        self.lbl_stats.setText(f"Score: {self.score}  |  Time Remaining: {rem:02d}s")
        if rem <= 0:
            self.next_phase()

    def next_phase(self):
        self.timer.stop()
        if self.current_phase < 3:
            self.current_phase += 1
            self.show_phase_info()
        else:
            self.save_data()
            self.finish_callback()
            self.close()

    def save_data(self):
        if self.data:
            filename = f"baseline_{self.user_id}_{int(time.time())}.csv"
            pd.DataFrame(self.data).to_csv(BASE_DIR / filename, index=False)


class GameCanvas(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.setMouseTracking(True)
        self.phase = 0

        # Dashboard Frame (Phase 0)
        self.dash_frame = QFrame(self)
        self.dash_frame.setStyleSheet("""
            QFrame {
                background-color: #ffffff;
                border-radius: 8px;
                border: 1px solid #e4e9f2;
            }
        """)
        self.dash_layout = QVBoxLayout(self.dash_frame)
        self.dash_layout.setContentsMargins(40, 40, 40, 40)
        self.dash_layout.setSpacing(24)

        self.lbl_info = QLabel("Loading user profile...")
        self.lbl_info.setStyleSheet("font-size: 18px; color: #344054; line-height: 160%;")
        self.lbl_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_info.setWordWrap(True)

        self.btn_engage = QPushButton("Start Behavioral Calibration")
        self.btn_engage.setObjectName("PrimaryBtn")
        self.btn_engage.setFixedWidth(340)
        self.btn_engage.clicked.connect(self.parent.start_calibration_sequence)

        self.dash_layout.addStretch()
        self.dash_layout.addWidget(self.lbl_info)
        self.dash_layout.addSpacing(20)
        self.dash_layout.addWidget(self.btn_engage, alignment=Qt.AlignmentFlag.AlignCenter)
        self.dash_layout.addStretch()

        # Phase 3 Text Area
        self.text_task = QTextEdit(self)
        self.text_task.setReadOnly(True)
        self.text_task.setObjectName("TaskArea")
        self.text_task.hide()
        self.text_task.verticalScrollBar().valueChanged.connect(self.on_scroll)
        self.text_task.selectionChanged.connect(self.on_selection)

        # Initial setup
        QTimer.singleShot(100, lambda: self.setup_phase(0))

    def setup_phase(self, phase):
        self.phase = phase
        self.dash_frame.hide()
        self.text_task.hide()

        if phase == 0:
            count, last_date = self.parent.get_user_stats()
            self.lbl_info.setText(
                f"<b>Employee ID:</b> {self.parent.user_id}<br><br>"
                f"<b>Previous Calibration Sessions:</b> {count}<br>"
                f"<b>Last Session:</b> {last_date}"
            )
            # Center dashboard
            fw, fh = 560, 380
            self.dash_frame.setGeometry((self.width() - fw) // 2, (self.height() - fh) // 2, fw, fh)
            self.dash_frame.show()

        elif phase == 3:
            self.text_task.setGeometry(60, 60, self.width() - 120, self.height() - 120)
            self.start_search()
            self.text_task.show()
            self.text_task.raise_()
        else:
            if phase == 1:
                self.spawn_target()
            elif phase == 2:
                self.start_tracking()

    def start_search(self):
        self.target_word = "HIGHLIGHT_ME_NOW"
        target_line = random.randint(300, 800)
        lines = []
        for i in range(1000):
            if i == target_line:
                lines.append(f"<p>Line {i:03d}: <span style='background-color: #fef08c; font-weight: bold; padding: 2px 6px; border-radius: 4px;'>{self.target_word}</span></p>")
            else:
                lines.append(f"<p>Line {i:03d}: BioKey baseline data collection line for behavioral profiling...</p>")
        self.text_task.setHtml("".join(lines))
        self.text_task.verticalScrollBar().setValue(random.randint(0, 600))

    def on_selection(self):
        if self.text_task.textCursor().selectedText() == self.target_word:
            self.parent.score += 1
            # Change color to success green
            green_html = self.text_task.toHtml().replace("#fef08c", "#86efac").replace("color: black", "color: #166534")
            self.text_task.setHtml(green_html)
            QTimer.singleShot(800, self.start_search)

    def on_scroll(self):
        if self.phase == 3:
            self.parent.log_event("scroll", self.parent.last_x, self.parent.last_y)

    def spawn_target(self):
        self.is_double = random.random() < 0.3
        self.target_rect = QRectF(
            random.randint(120, self.width() - 120),
            random.randint(120, self.height() - 120),
            56, 56
        )
        self.update()

    def start_tracking(self):
        self.target_rect = QRectF(self.width()//2 - 40, self.height()//2 - 40, 90, 90)
        self.dx = self.dy = 4
        self.anim = QTimer(self)
        self.anim.timeout.connect(self.move)
        self.anim.start(20)

    def move(self):
        if self.phase != 2:
            self.anim.stop()
            return
        if self.target_rect.left() <= 30 or self.target_rect.right() >= self.width() - 30:
            self.dx *= -1
        if self.target_rect.top() <= 30 or self.target_rect.bottom() >= self.height() - 30:
            self.dy *= -1
        self.target_rect.translate(self.dx, self.dy)
        self.update()

    def paintEvent(self, event):
        if self.phase == 0 or self.phase == 3:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.phase == 1:
            color = QColor("#f59e0b") if getattr(self, 'is_double', False) else QColor("#ef4444")
            painter.setBrush(color)
            painter.setPen(QPen(Qt.GlobalColor.white, 3))
            painter.drawEllipse(self.target_rect)
        elif self.phase == 2:
            painter.setBrush(QColor("#3b82f6"))
            painter.setPen(QPen(Qt.GlobalColor.white, 3))
            painter.drawRect(self.target_rect)

    def mouseMoveEvent(self, event):
        if self.phase > 0:
            self.parent.log_event("move", event.position().x(), event.position().y())

    def mousePressEvent(self, event):
        if self.phase > 0:
            self.parent.last_click_down_time = time.time()
            self.parent.log_event("click_down", event.position().x(), event.position().y())

    def mouseReleaseEvent(self, event):
        if self.phase > 0:
            now = time.time()
            hold_time = round(now - self.parent.last_click_down_time, 4)
            self.parent.log_event("click_up", event.position().x(), event.position().y(), hold=hold_time)

            if self.phase == 1 and self.target_rect.contains(event.position()):
                self.parent.score += 1
                self.spawn_target()
