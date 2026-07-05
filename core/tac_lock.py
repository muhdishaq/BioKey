import sys
import os
import random
import requests
import json
import time
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QLabel, QLineEdit, 
                             QPushButton, QMessageBox, QApplication)
from PyQt6.QtCore import Qt, QEvent, QTimer
from PyQt6.QtGui import QFont, QCloseEvent

import config

class TACLockScreen(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 1. Security Configuration
        self.attempts = 3
        self.tac_code = str(random.randint(100000, 999999))
        self.parent_window = parent
        self.cursor_freeze_point = None
        self.cursor_freeze_timer = QTimer(self)
        self.cursor_freeze_timer.timeout.connect(self._hold_cursor_position)
        
        # 2. Total System Seal Configuration
        self.setWindowTitle("BioKey Security Lock")
        
        # aggressive flags to stay on top and hide from system menus
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | 
            Qt.WindowType.WindowStaysOnTopHint | 
            Qt.WindowType.CustomizeWindowHint |
            Qt.WindowType.Tool
        )
        
        # Set to Modal so it grabs all interaction focus
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        
        # Force the geometry to cover the absolute entire screen
        screen_geometry = QApplication.primaryScreen().geometry()
        self.setGeometry(screen_geometry)
        self.setStyleSheet("background-color: #f5f7fb;")

        # 3. Initialize UI & Dispatch TAC
        self._setup_ui()
        self._send_tac_to_telegram()
        
        # Immediate aggressive focus
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def _setup_ui(self):
        """Setup the UI for lock screen"""
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(30)

        # Header
        header = QLabel("System Security Lock")
        header.setText("BioKey Security Lock")
        header.setStyleSheet("color: #111827; font-size: 42px; font-weight: 800; border: none;")
        layout.addWidget(header, alignment=Qt.AlignmentFlag.AlignCenter)

        # Instructions
        self.lbl_instruction = QLabel(
            f"Identity Verification Required.\n"
            f"Enter the code sent to your Telegram.\n"
            f"Remaining Attempts: {self.attempts}"
        )
        self.lbl_instruction.setStyleSheet("color: #526070; font-size: 16px; font-weight: 600; border: none;")
        self.lbl_instruction.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_instruction)

        # Input Field
        self.ent_tac = QLineEdit()
        self.ent_tac.setFixedWidth(400)
        self.ent_tac.setMaxLength(6)
        self.ent_tac.setPlaceholderText("TAC Code")
        self.ent_tac.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ent_tac.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                color: #111827;
                font-size: 50px;
                font-weight: bold;
                border-radius: 8px;
                padding: 20px;
                border: 2px solid #c7d7ea;
            }
            QLineEdit:focus {
                border: 2px solid #0b6bcb;
            }
        """)
        self.ent_tac.returnPressed.connect(self.verify_tac)
        layout.addWidget(self.ent_tac, alignment=Qt.AlignmentFlag.AlignCenter)

        # Verify Button
        self.btn_verify = QPushButton("Authorize Session")
        self.btn_verify.setFixedWidth(400)
        self.btn_verify.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_verify.setStyleSheet("""
            QPushButton {
                background-color: #0b6bcb;
                color: white;
                font-size: 18px;
                font-weight: 700;
                border-radius: 8px;
                padding: 25px;
                border: none;
            }
            QPushButton:hover {
                background-color: #075dad;
            }
        """)
        self.btn_verify.clicked.connect(self.verify_tac)
        layout.addWidget(self.btn_verify, alignment=Qt.AlignmentFlag.AlignCenter)

    def _send_tac_to_telegram(self):
        """Send TAC code to user via Telegram"""
        try:
            chat_id = self._resolve_telegram_chat_id()
            if not chat_id:
                print("TAC Delivery Failed: Telegram chat ID is missing.")
                return

            url = f"https://api.telegram.org/bot{config.TELEGRAM_TOKEN}/sendMessage"
            payload = {
                'chat_id': chat_id,
                'text': (
                    f"*BIOKEY REMOTE SHIELD ACTIVE*\n"
                    f"Desktop has been sealed. Taskbar locked.\n\n"
                    f"Verification Code: `{self.tac_code}`"
                ),
                'parse_mode': 'Markdown'
            }
            response = requests.post(url, data=payload, timeout=5)
            if response.status_code == 200:
                print(f"TAC code sent: {self.tac_code}")
            else:
                print(f"TAC Delivery Failed: {response.status_code} {response.text[:120]}")
        except Exception as e:
            print(f"TAC Delivery Failed: {e}")

    def _resolve_telegram_chat_id(self):
        """Prefer the logged-in user's Telegram ID, then fall back to config."""
        if self.parent_window and hasattr(self.parent_window, "_telegram_chat_id_for_current_user"):
            chat_id = self.parent_window._telegram_chat_id_for_current_user()
            if chat_id:
                return chat_id

        if self.parent_window and hasattr(self.parent_window, "current_user"):
            user = self.parent_window.current_user or {}
            for key in ("telegram_id", "tid", "telegram_chat_id"):
                chat_id = user.get(key)
                if chat_id:
                    return str(chat_id).strip()

        return str(getattr(config, "TELEGRAM_CHAT_ID", "") or "").strip()

    def verify_tac(self):
        """Verify entered TAC code with aggressive cleanup"""
        entered_code = self.ent_tac.text().strip()
        
        if entered_code == self.tac_code:
            print("✓ TAC verified successfully. Cleaning up...")
            
            # ATOMIC CLEANUP: Ensure file is gone before we even show the success message
            self._cleanup_lock_signal()
            if self.parent_window and hasattr(self.parent_window, "clear_lock_after_tac_unlock"):
                self.parent_window.clear_lock_after_tac_unlock()
            
            QMessageBox.information(self, "BioKey Shield", "Access Authorized. Welcome back.")
            self.release_cursor_lock()
            self.accept() 
        else:
            self.attempts -= 1
            if self.attempts > 0:
                self.lbl_instruction.setText(f"INVALID CODE. {self.attempts} attempts remaining.")
                self.lbl_instruction.setStyleSheet("color: #ef4444; font-size: 16px;")
                self.ent_tac.clear()
                self.ent_tac.setFocus()
            else:
                print("Security breach: Out of attempts. Triggering Protection.")
                self.freeze_cursor_at_current_position()
                self._cleanup_lock_signal()
                if os.name == 'nt':
                    os.system("shutdown /s /t 1")
                else:
                    os.system("shutdown -h now")
                QApplication.quit()
                sys.exit()

    def freeze_cursor_at_current_position(self):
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
            print(f"Cursor freeze failed: {e}")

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

    def _cleanup_lock_signal(self):
        """Robust deletion loop to stop the 'Spam' effect"""
        if not config.LOCK_SIGNAL_FILE.exists():
            return
            
        print(f"Attempting to kill signal: {config.LOCK_SIGNAL_FILE}")
        for i in range(10): # Try 10 times with small delays
            try:
                if config.LOCK_SIGNAL_FILE.exists():
                    config.LOCK_SIGNAL_FILE.unlink()
                print(f"✓ Signal destroyed on attempt {i+1}")
                return # SUCCESS
            except Exception as e:
                print(f"⚠ Delete attempt {i+1} failed: {e}")
                time.sleep(0.1) # Wait for OneDrive to release lock

    def closeEvent(self, event: QCloseEvent):
        """Prevent closing via Alt+F4 or system commands"""
        event.ignore()

    def keyPressEvent(self, event):
        """Block system keys that could bypass the shield"""
        if event.key() in [Qt.Key.Key_Escape, Qt.Key.Key_Meta, Qt.Key.Key_Tab, Qt.Key.Key_F4]:
            event.ignore()
        else:
            super().keyPressEvent(event)

