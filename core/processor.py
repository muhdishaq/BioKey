import os
import math
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import skew, kurtosis

# Path injection
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

try:
    import config
except ImportError:
    print("Error: config.py not found in root.")
    sys.exit(1)


# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def compute_features(df_window: pd.DataFrame) -> dict | None:
    """
    Extract biometric features from a sliding window of mouse movement data.

    Features align exactly with pipeline.py v3 stroke feature set:
      - Velocity group       : mean, std, max, p95, skew, kurtosis
      - Acceleration group   : mean, std, max
      - Jerk group           : mean, std, max, range
      - Angular velocity     : mean, std, max, p95, spikes  ← NEW
      - Path geometry        : efficiency, straightness, path_length,
                               straight_dist, tortuosity, initial_angle_error
      - Temporal / click     : idle_mean, hold_mean, dbl_click_mean,
                               scroll_speed_mean
      - Spatial              : x_range, y_range, spatial_spread
      - Misc                 : num_points, stroke_duration, energy,
                               stop_count, idle_ratio
    """
    required = ['x', 'y', 'timestamp']
    if not all(c in df_window.columns for c in required):
        return None

    x = df_window['x'].values.astype(float)
    y = df_window['y'].values.astype(float)
    t = df_window['timestamp'].values.astype(float)
    n = len(x)

    if n < 3:
        return None

    dx   = np.diff(x)
    dy   = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)
    path_length = dist.sum()

    if path_length < 2.0:
        return None

    # time deltas
    dt = np.diff(t)
    min_dt = getattr(config, 'MIN_DT', 1e-4)
    dt = np.where(dt <= 0, min_dt, dt)

    duration = float(t[-1] - t[0])

    # ── Velocity ──
    vel = dist / dt
    vel = vel[np.isfinite(vel)]
    if len(vel) == 0:
        vel = np.array([0.])
    v_mean     = float(np.mean(vel))
    v_std      = float(np.std(vel))
    v_max      = float(np.max(vel))
    v_p95      = float(np.percentile(vel, 95))
    v_skew     = float(skew(vel)) if len(vel) > 2 else 0.
    v_kurtosis = float(kurtosis(vel)) if len(vel) > 3 else 0.

    # ── Acceleration ──
    if len(vel) > 1:
        acc = np.diff(vel) / dt[:len(vel)-1]
        acc = acc[np.isfinite(acc)]
    else:
        acc = np.array([0.])
    a_mean = float(np.mean(np.abs(acc)))
    a_std  = float(np.std(acc))
    a_max  = float(np.max(np.abs(acc)))

    # ── Jerk ──
    if len(acc) > 1:
        jrk = np.diff(acc) / dt[:len(acc)-1]
        jrk = jrk[np.isfinite(jrk)]
    else:
        jrk = np.array([0.])
    j_mean  = float(np.mean(np.abs(jrk)))
    j_std   = float(np.std(jrk))
    j_max   = float(np.max(np.abs(jrk)))
    j_range = float(np.ptp(jrk)) if len(jrk) > 0 else 0.

    # ── Angular velocity (direction-change rate) ──
    angles  = np.arctan2(dy, dx)
    d_angle = np.abs(np.diff(angles))
    d_angle = np.minimum(d_angle, 2 * np.pi - d_angle)   # wrap to [0, pi]
    if len(d_angle) > 0 and len(dt) >= len(d_angle):
        ang_vel = d_angle / np.where(dt[:len(d_angle)] < min_dt, min_dt,
                                      dt[:len(d_angle)])
        ang_vel = ang_vel[np.isfinite(ang_vel)]
    else:
        ang_vel = np.array([0.])
    if len(ang_vel) == 0:
        ang_vel = np.array([0.])

    ang_vel_mean   = float(np.mean(ang_vel))
    ang_vel_std    = float(np.std(ang_vel))
    ang_vel_max    = float(np.max(ang_vel))
    ang_vel_p95    = float(np.percentile(ang_vel, 95))
    spike_thr      = float(np.percentile(ang_vel, 75))
    ang_vel_spikes = int(np.sum(ang_vel > spike_thr * 2))

    # ── Path geometry ──
    straight_dist    = math.hypot(x[-1] - x[0], y[-1] - y[0])
    path_efficiency  = straight_dist / max(path_length, 1e-9)
    tortuosity       = min(path_length / max(straight_dist, 1e-9), 20.)

    # Initial angle error
    target_angle    = math.atan2(y[-1] - y[0], x[-1] - x[0])
    first_angle     = float(angles[0]) if len(angles) > 0 else 0.
    init_angle_err  = abs(first_angle - target_angle)

    # Mean/min straightness (rolling efficiency proxy)
    if len(dist) >= 4:
        seg = max(1, len(dist) // 4)
        efficiencies = []
        for i in range(0, len(dist) - seg + 1, seg):
            chunk = dist[i:i+seg]
            sd    = math.hypot(x[i+seg] - x[i], y[i+seg] - y[i])
            efficiencies.append(sd / max(chunk.sum(), 1e-9))
        mean_straightness = float(np.mean(efficiencies))
        min_straightness  = float(np.min(efficiencies))
    else:
        mean_straightness = path_efficiency
        min_straightness  = path_efficiency

    # ── Click / temporal dynamics ──
    def _col_stats(col):
        if col not in df_window.columns:
            return 0., 0.
        v = pd.to_numeric(df_window[col], errors='coerce').dropna().values
        v = v[v > 0]
        return (float(np.mean(v)), float(np.std(v))) if len(v) > 0 else (0., 0.)

    idle_mean,  _  = _col_stats('idle_time')
    hold_mean,  _  = _col_stats('click_hold_time')
    dbl_mean,   _  = _col_stats('double_click_latency')
    scroll_mean, _ = _col_stats('scroll_notches_per_sec')

    # ── Spatial ──
    x_range       = float(x.max() - x.min())
    y_range       = float(y.max() - y.min())
    spatial_spread = float(np.std(x) + np.std(y))

    # ── Misc ──
    energy     = float(np.sum(vel**2))
    stop_count = int(np.sum(vel < 0.5))
    idle_ratio = float(np.sum(dist < 1.) / max(len(dist), 1))

    # ── User metadata ──
    user_name = df_window.iloc[0].get('user', 'unknown')
    user_type = df_window.iloc[0].get('type', 'unknown')

    feat = {
        # metadata
        'user_name'            : user_name,
        'user_type'            : user_type,
        # velocity
        'v_mean'               : v_mean,
        'v_std'                : v_std,
        'v_max'                : v_max,
        'v_p95'                : v_p95,
        'v_skew'               : v_skew,
        'v_kurtosis'           : v_kurtosis,
        # acceleration
        'a_mean'               : a_mean,
        'a_std'                : a_std,
        'a_max'                : a_max,
        # jerk
        'j_mean'               : j_mean,
        'j_std'                : j_std,
        'j_max'                : j_max,
        'j_range'              : j_range,
        # angular velocity
        'ang_vel_mean'         : ang_vel_mean,
        'ang_vel_std'          : ang_vel_std,
        'ang_vel_max'          : ang_vel_max,
        'ang_vel_p95'          : ang_vel_p95,
        'ang_vel_spikes'       : ang_vel_spikes,
        # path geometry
        'path_efficiency'      : path_efficiency,
        'mean_straightness'    : mean_straightness,
        'min_straightness'     : min_straightness,
        'path_length'          : path_length,
        'straight_dist'        : straight_dist,
        'tortuosity'           : tortuosity,
        'initial_angle_error'  : init_angle_err,
        # temporal / click
        'idle_mean'            : idle_mean,
        'hold_mean'            : hold_mean,
        'dbl_click_mean'       : dbl_mean,
        'scroll_speed_mean'    : scroll_mean,
        # spatial
        'x_range'              : x_range,
        'y_range'              : y_range,
        'spatial_spread'       : spatial_spread,
        # misc
        'stroke_duration'      : duration,
        'num_points'           : n,
        'energy'               : energy,
        'stop_count'           : stop_count,
        'idle_ratio'           : idle_ratio,
    }

    # Sanitise
    for k, v in feat.items():
        if isinstance(v, float) and not math.isfinite(v):
            feat[k] = 0.
    return feat


# ============================================================================
# MAIN PREPROCESSING LOOP
# ============================================================================

def preprocess_all_files():
    raw_dir     = Path(config.RAW_DATA_DIR)
    window_size = getattr(config, 'WINDOW_SIZE', 150)
    step_size   = getattr(config, 'STEP_SIZE',   75)

    if not raw_dir.exists():
        print(f"Error: directory not found: {raw_dir}")
        return

    files = sorted(f for f in os.listdir(raw_dir) if f.endswith('.csv'))
    if not files:
        print(f"No CSV files found in {raw_dir}")
        return

    print(f"BioKey Feature Extraction v4 — {len(files)} file(s)")
    feature_rows = []
    total = len(files)

    for idx, fname in enumerate(files):
        print(f"  [{idx+1}/{total}] {fname}")
        try:
            df = pd.read_csv(raw_dir / fname)

            # Normalise column names
            df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

            # Require minimum columns
            if not all(c in df.columns for c in ['x', 'y', 'timestamp']):
                print(f"    Skipped: missing x/y/timestamp")
                continue

            df['x'] = pd.to_numeric(df['x'], errors='coerce')
            df['y'] = pd.to_numeric(df['y'], errors='coerce')
            df      = df.dropna(subset=['x', 'y', 'timestamp'])

            if len(df) < window_size:
                print(f"    Skipped: only {len(df)} rows (need {window_size})")
                continue

            # Infer label from filename if 'type' column missing
            if 'type' not in df.columns:
                if 'legitimate' in fname.lower():
                    df['type'] = 'Legitimate'
                elif 'imposter' in fname.lower():
                    df['type'] = 'Imposter'
                else:
                    df['type'] = 'Unknown'

            if 'user' not in df.columns:
                df['user'] = fname.split('_')[0]

            windows = 0
            for start in range(0, len(df) - window_size + 1, step_size):
                feat = compute_features(df.iloc[start: start + window_size])
                if feat:
                    feature_rows.append(feat)
                    windows += 1

            print(f"    {windows} windows extracted")

        except Exception as e:
            print(f"    Error: {e}")

    if not feature_rows:
        print("No features extracted. Check RAW_DATA_DIR and CSV format.")
        return

    out_df = pd.DataFrame(feature_rows)
    config.SIGNATURE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.SIGNATURE_DIR / 'biometric_features_final.csv'
    out_df.to_csv(out_path, index=False)

    legit_count    = (out_df['user_type'] == 'Legitimate').sum()
    imposter_count = (out_df['user_type'] == 'Imposter').sum()
    print(f"\nDone. {len(out_df)} total windows saved to {out_path}")
    print(f"  Legitimate : {legit_count}")
    print(f"  Imposter   : {imposter_count}")
    print(f"  Features   : {out_df.shape[1] - 2}")  # minus metadata cols


if __name__ == '__main__':
    preprocess_all_files()