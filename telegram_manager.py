import os
import sys
import ctypes
import time
import atexit
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_, **__):
        return False

from telegram import Update
from telegram.ext import ApplicationBuilder, CallbackQueryHandler, ContextTypes


try:
    import config
    LOCK_SIGNAL_FILE = config.LOCK_SIGNAL_FILE
    SIGNAL_DIR = getattr(config, "SIGNAL_DIR", Path(r"C:\ProgramData\BioKey\signals"))
    ALLOW_SIGNAL_FILE = getattr(config, "ALLOW_SIGNAL_FILE", SIGNAL_DIR / "allow_access.signal")
    RESET_SIGNAL_FILE = getattr(config, "RESET_SIGNAL_FILE", SIGNAL_DIR / "reset_template.signal")
    CONFIG_TOKEN = getattr(config, "TELEGRAM_TOKEN", None)
except ImportError:
    CONFIG_TOKEN = None
    SIGNAL_DIR = Path(
        os.environ.get(
            "BIOKEY_SIGNAL_DIR",
            Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "BioKey" / "signals",
        )
    )
    try:
        SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        SIGNAL_DIR = Path(os.environ.get("LOCALAPPDATA", Path.cwd())) / "BioKey" / "signals"
        try:
            SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            SIGNAL_DIR = Path.cwd() / "runtime_signals"
            SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_SIGNAL_FILE = SIGNAL_DIR / "lock_active.signal"
    ALLOW_SIGNAL_FILE = SIGNAL_DIR / "allow_access.signal"
    RESET_SIGNAL_FILE = SIGNAL_DIR / "reset_template.signal"


load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN") or CONFIG_TOKEN

if not TOKEN:
    print("CRITICAL: TELEGRAM_TOKEN not found in .env")
    sys.exit(1)


MANAGER_LOCK_FILE = SIGNAL_DIR / "telegram_manager.pid"
USED_CALLBACKS_FILE = SIGNAL_DIR / "used_telegram_callbacks.txt"


def _process_running(pid):
    if not pid or pid == os.getpid():
        return False
    try:
        if os.name == "nt":
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        os.kill(pid, 0)
        return True
    except OSError:
        return False
    except Exception:
        return True


def acquire_manager_lock():
    """Prevent duplicate Telegram pollers from racing for the same callbacks."""
    try:
        SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
        if MANAGER_LOCK_FILE.exists():
            try:
                existing_pid = int(MANAGER_LOCK_FILE.read_text(encoding="utf-8").strip() or "0")
            except Exception:
                existing_pid = 0
            if _process_running(existing_pid):
                print(f"Telegram manager already running as PID {existing_pid}. Exiting.")
                return False
        MANAGER_LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")

        def cleanup_lock():
            try:
                if MANAGER_LOCK_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    MANAGER_LOCK_FILE.unlink()
            except Exception:
                pass

        atexit.register(cleanup_lock)
        return True
    except Exception as e:
        print(f"Telegram manager lock unavailable: {e}")
        return True


def lock_workstation_logic():
    """Lock Windows workstation and create the lock signal file."""
    try:
        if LOCK_SIGNAL_FILE.exists():
            print("System already signaled for lock. Skipping creation.")
        else:
            LOCK_SIGNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
            LOCK_SIGNAL_FILE.write_text("AUTO_LOCKED", encoding="utf-8")
            print("Lock signal file created.")

        ctypes.windll.user32.LockWorkStation()
        print("Windows LockWorkStation command sent.")
        return True
    except Exception as e:
        print(f"Lock execution failed: {e}")
        return False


def _callback_action_key(query):
    """Identify one inline-keyboard message so its buttons are accepted once."""
    message = getattr(query, "message", None)
    chat = getattr(message, "chat", None)
    chat_id = getattr(chat, "id", None)
    message_id = getattr(message, "message_id", None)
    if chat_id is not None and message_id is not None:
        return f"{chat_id}:{message_id}"
    return (query.data or "").strip().lower()


def _consume_callback_once(query):
    """Return False when a Telegram button message was already handled."""
    try:
        SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
        key = _callback_action_key(query)
        used = set()
        if USED_CALLBACKS_FILE.exists():
            used = {
                line.strip()
                for line in USED_CALLBACKS_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            }
        if key in used:
            return False
        with open(USED_CALLBACKS_FILE, "a", encoding="utf-8") as fh:
            fh.write(f"{key}\n")
        return True
    except Exception as e:
        print(f"Callback reuse guard unavailable: {e}")
        return True


async def handle_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Process Lock, Allow Access, and Reset Template approvals from Telegram."""
    query = update.callback_query
    if not _consume_callback_once(query):
        await query.answer("This BioKey action was already used.", show_alert=True)
        try:
            await query.edit_message_text(
                text="This BioKey security action has already been used.",
                parse_mode="Markdown",
            )
        except Exception:
            pass
        return

    await query.answer()

    choice = (query.data or "").strip().lower()

    if choice.startswith("lock"):
        success = lock_workstation_logic()
        text = "*SYSTEM LOCKED BY OWNER*\nWorkstation is now secured." if success else "Failed to lock system."
        await query.edit_message_text(text=text, parse_mode="Markdown")
        return

    if choice.startswith("allow_reset"):
        try:
            RESET_SIGNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
            RESET_SIGNAL_FILE.write_text(choice, encoding="utf-8")
            print(f"Reset approval signal file created: {choice}")
            text = "*RESET APPROVED*\nBioKey can reset the selected BioSig template."
        except Exception as e:
            text = f"Failed to create reset approval signal: {e}"
            print(text)
        await query.edit_message_text(text=text, parse_mode="Markdown")
        return

    if choice.startswith("allow"):
        try:
            ALLOW_SIGNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
            ALLOW_SIGNAL_FILE.write_text(choice, encoding="utf-8")
            print(f"Allow signal file created: {choice}")
        except Exception as e:
            print(f"Failed to create allow signal: {e}")

        if LOCK_SIGNAL_FILE.exists():
            try:
                for _ in range(3):
                    try:
                        LOCK_SIGNAL_FILE.unlink()
                        break
                    except Exception:
                        time.sleep(0.5)
                text = "*ACCESS GRANTED BY OWNER*\nWorkstation cleared for use."
                print("Signal file removed manually via Telegram.")
            except Exception as e:
                text = f"Error removing lock signal: {e}"
        else:
            text = "No active lock signal found. System is already clear."

        await query.edit_message_text(text=text, parse_mode="Markdown")


def main():
    if not acquire_manager_lock():
        return
    print("=" * 50)
    print(" BioKey Telegram Remote Control Active")
    print(f" Lock file: {LOCK_SIGNAL_FILE}")
    print(f" Allow file: {ALLOW_SIGNAL_FILE}")
    print("=" * 50)

    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CallbackQueryHandler(handle_buttons))

    print("Bot is polling. System ready for remote commands.")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
