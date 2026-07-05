import os
import sys
from pathlib import Path
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_, **__):
        return False


# ============================================================================
# DIRECTORY STRUCTURE
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

# Core data folders
DATA_DIR      = BASE_DIR / "vault"
RAW_DATA_DIR  = DATA_DIR / "raw_sessions"    # Raw CSV recordings
SIGNATURE_DIR = DATA_DIR / "signatures"      # Extracted feature CSVs
MODEL_DIR     = DATA_DIR / "models"          # Trained model bundles
LOG_DIR       = BASE_DIR / "logs"            # Security / auth logs
BREACH_DIR    = BASE_DIR / "breaches"        # Breach evidence (photos, logs)

# Lock signal file (used to pause guard during training)
SIGNAL_DIR = Path(os.environ.get("BIOKEY_SIGNAL_DIR", Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "BioKey" / "signals"))
LOCK_SIGNAL_FILE = SIGNAL_DIR / "lock_active.signal"

# Auto-create all required folders
for _folder in [DATA_DIR, RAW_DATA_DIR, SIGNATURE_DIR, MODEL_DIR, LOG_DIR, BREACH_DIR]:
    _folder.mkdir(parents=True, exist_ok=True)
try:
    SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    SIGNAL_DIR = Path(os.environ.get("LOCALAPPDATA", BASE_DIR)) / "BioKey" / "signals"
    try:
        SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        SIGNAL_DIR = BASE_DIR / "runtime_signals"
        SIGNAL_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_SIGNAL_FILE = SIGNAL_DIR / "lock_active.signal"


# ============================================================================
# MODEL PATHS
# ============================================================================

# Main model bundle — saved by trainer.py, loaded by guard.py
MODEL_BUNDLE_PATH = MODEL_DIR / "model_bundle.pkl"

# Optional: path to pipeline.py's selected_features.pkl
PIPELINE_FEATURES_PATH = MODEL_DIR / "selected_features.pkl"


# ============================================================================
# BIOMETRIC & ML PARAMETERS
# ============================================================================

# Sliding window settings for processor.py
WINDOW_SIZE = 200   # Number of mouse events per window
STEP_SIZE   = 20    # Step between windows (overlap = WINDOW_SIZE - STEP_SIZE)

# Minimum time delta between events (prevents division-by-zero)
MIN_DT = 1e-6

# Full feature set — aligned with processor.py v4 + pipeline.py v3
# These are computed by compute_features() in processor.py.
# Order matters: must match the order in which features are added to the dict.
FEATURE_COLUMNS = [
    # Velocity
    "v_mean",
    "v_std",
    "v_max",
    "v_p95",           # 95th percentile velocity — NEW in v4
    "v_skew",
    "v_kurtosis",
    # Acceleration
    "a_mean",
    "a_std",
    "a_max",
    # Jerk
    "j_mean",
    "j_std",
    "j_max",
    "j_range",
    # Angular velocity — NEW in v4 (killer feature for biometrics)
    "ang_vel_mean",
    "ang_vel_std",
    "ang_vel_max",
    "ang_vel_p95",
    "ang_vel_spikes",
    # Path geometry
    "path_efficiency",
    "mean_straightness",
    "min_straightness",
    "path_length",
    "straight_dist",
    "tortuosity",
    "initial_angle_error",
    # Temporal / click dynamics
    "idle_mean",
    "hold_mean",
    "dbl_click_mean",
    "scroll_speed_mean",
    # Spatial
    "x_range",
    "y_range",
    "spatial_spread",
    # Miscellaneous
    "stroke_duration",
    "num_points",
    "energy",
    "stop_count",
    "idle_ratio",
]


# ============================================================================
# ZERO-TRUST GUARD THRESHOLDS
# ============================================================================
TRUST_THRESHOLD_HIGH     = 0.70   # GREEN  — identity confirmed
TRUST_THRESHOLD_WARN     = 0.45   # YELLOW — suspicious, start strike counter
TRUST_THRESHOLD_CRITICAL = 0.25   # RED    — breach, trigger alert immediately

# Anomaly strike system
ANOMALY_STRIKE_WINDOW    = 30     # seconds to look back for strikes
ANOMALY_STRIKES_FOR_BREACH = 3    # number of WARNING hits before breach alert


# ============================================================================
# GUARD TIMING & PERFORMANCE
# ============================================================================

POLLING_RATE   = 15     # UI refresh rate (Hz) — not used directly, kept for reference
ALERT_COOLDOWN = 60     # Minimum seconds between Telegram/DB breach alerts


# ============================================================================
# ADAPTIVE ENROLLMENT (future feature)
# ============================================================================

SAVE_INTERVAL_SECONDS = 3600   # How often to re-save the user model
MIN_SAMPLES_FOR_SAVE  = 500    # Minimum new samples before re-saving


# ============================================================================
# SYSTEM CONSTANTS
# ============================================================================

SCREEN_RES_X      = 1920
SCREEN_RES_Y      = 1080
SECURITY_LOG_FILE = LOG_DIR / "auth_history.log"


# ============================================================================
# TELEGRAM REMOTE SHIELD
# ============================================================================

load_dotenv()

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


# ============================================================================
# VALIDATION  (runs on import — catches misconfiguration early)
# ============================================================================

def _validate():
    errors = []

    # Threshold sanity check
    thresholds = [TRUST_THRESHOLD_CRITICAL, TRUST_THRESHOLD_WARN, TRUST_THRESHOLD_HIGH]
    labels     = ["CRITICAL", "WARN", "HIGH"]
    for val, lbl in zip(thresholds, labels):
        if not (0 < val < 1):
            errors.append(
                f"TRUST_THRESHOLD_{lbl} = {val} is out of range. "
                f"Must be strictly between 0 and 1 (sigmoid max is 1.0)."
            )
    if thresholds[0] >= thresholds[1] or thresholds[1] >= thresholds[2]:
        errors.append(
            f"Thresholds must satisfy CRITICAL < WARN < HIGH. "
            f"Got: {thresholds[0]} / {thresholds[1]} / {thresholds[2]}"
        )

    # Feature column check
    if len(FEATURE_COLUMNS) == 0:
        errors.append("FEATURE_COLUMNS is empty.")

    if errors:
        print("=" * 60)
        print("  CONFIG VALIDATION ERRORS")
        print("=" * 60)
        for e in errors:
            print(f"  ERROR: {e}")
        print("=" * 60)
        sys.exit(1)

_validate()
