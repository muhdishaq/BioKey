from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import OneClassSVM
    SKLEARN_AVAILABLE = True
except Exception:
    make_pipeline = None
    RobustScaler = None
    OneClassSVM = None
    SKLEARN_AVAILABLE = False


def _smooth(values: np.ndarray) -> np.ndarray:
    if len(values) < 5:
        return values
    kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    kernel = kernel / kernel.sum()
    return np.convolve(values, kernel, mode="same")


def _cdist(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.sqrt(((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=2))


def _compute_rate_summary(genuine_scores: List[float], accept_threshold: float) -> Dict[str, float]:
    scores = np.array(genuine_scores or [], dtype=float)
    if len(scores) == 0:
        return {"eer": 0.0, "eer_threshold": accept_threshold, "far": 0.0, "frr": 0.0}

    frr = float(np.mean(scores < accept_threshold))
    candidate_thresholds = np.linspace(0.0, 1.0, 201)
    frr_curve = np.array([np.mean(scores < threshold) for threshold in candidate_thresholds], dtype=float)
    # No imposter score distribution exists for BioSig templates yet, so FAR is estimated as
    # the theoretical acceptance area above threshold. Add imposter samples later for measured FAR.
    far_curve = 1.0 - candidate_thresholds
    idx = int(np.argmin(np.abs(far_curve - frr_curve)))
    return {
        "eer": float((far_curve[idx] + frr_curve[idx]) / 2.0),
        "eer_threshold": float(candidate_thresholds[idx]),
        "far": float(max(0.0, 1.0 - accept_threshold)),
        "frr": frr,
    }


try:
    import config
    BIOSIG_DIR = Path(config.DATA_DIR) / "biosig"
except Exception:
    BIOSIG_DIR = Path(__file__).resolve().parent.parent / "vault" / "biosig"
BIOSIG_DIR.mkdir(parents=True, exist_ok=True)
ENC_PREFIX = "BIOKEY_ENC_V1\n"

DYNAMIC_FEATURE_NAMES = [
    "duration", "path_length", "point_count",
    "mean_velocity", "max_velocity", "velocity_std",
    "mean_acceleration", "acceleration_std", "max_acceleration",
    "mean_jerk", "jerk_std", "max_jerk",
    "acceleration_spikes", "smoothness", "pause_ratio",
    "point_density", "jitter",
]

DEFAULT_DYNAMIC_WEIGHTS = np.array([
    1.20, 0.85, 0.55,
    1.25, 0.90, 1.05,
    1.10, 0.95, 0.70,
    0.85, 0.75, 0.55,
    0.75, 1.00, 0.85,
    0.70, 0.85,
], dtype=float)


@dataclass
class PatternData:
    pattern_id: int
    timestamp: str
    total_duration_ms: float
    point_count: int
    points: List[Dict[str, float]]
    quality_score: Optional[float] = None
    similarity_score: Optional[float] = None
    source: str = "enrollment"
    adaptive_version: Optional[int] = None
    trusted_score: Optional[float] = None


def user_slug(user_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(user_id))
    return safe or "unknown"


def pattern_path(user_id: str) -> Path:
    return BIOSIG_DIR / f"{user_slug(user_id)}_patterns.json"


def template_path(user_id: str) -> Path:
    return BIOSIG_DIR / f"{user_slug(user_id)}_template.json"


def settings_path(user_id: str) -> Path:
    return BIOSIG_DIR / f"{user_slug(user_id)}_settings.json"


def _vault_key(user_id: str) -> bytes:
    machine_hint = f"{os.environ.get('COMPUTERNAME','')}/{os.environ.get('USERNAME','')}"
    material = f"BioKey:{user_slug(user_id)}:{machine_hint}".encode("utf-8")
    return hashlib.sha256(material).digest()


def _xor_stream(data: bytes, key: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        out.extend(hashlib.sha256(key + counter.to_bytes(8, "big")).digest())
        counter += 1
    return bytes(a ^ b for a, b in zip(data, out))


def _read_json_file(path: Path, user_id: str) -> Dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith(ENC_PREFIX):
        return json.loads(raw)
    payload = json.loads(raw[len(ENC_PREFIX):])
    key = _vault_key(user_id)
    cipher = base64.b64decode(payload.get("data", ""))
    sig = str(payload.get("hmac", ""))
    expected = hmac.new(key, cipher, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise ValueError(f"Encrypted BioSig vault integrity check failed for {path.name}.")
    plain = _xor_stream(cipher, key)
    return json.loads(plain.decode("utf-8"))


def _write_json_file(path: Path, user_id: str, data: Dict[str, Any], encrypted: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not encrypted:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return
    key = _vault_key(user_id)
    plain = json.dumps(data, indent=2).encode("utf-8")
    cipher = _xor_stream(plain, key)
    payload = {
        "algorithm": "sha256-stream-hmac",
        "data": base64.b64encode(cipher).decode("ascii"),
        "hmac": hmac.new(key, cipher, hashlib.sha256).hexdigest(),
    }
    path.write_text(ENC_PREFIX + json.dumps(payload, indent=2), encoding="utf-8")


def profile_path(user_id: str, template_name: str, kind: str) -> Path:
    safe_user = user_slug(user_id)
    safe_template = user_slug(template_name or "default")
    if safe_template == "default":
        if kind == "patterns":
            return pattern_path(user_id)
        if kind == "template":
            return template_path(user_id)
    return BIOSIG_DIR / f"{safe_user}_{safe_template}_{kind}.json"


class BioSigAnalyzer:
    def __init__(self, similarity_threshold: float = 0.70):
        self.similarity_threshold = similarity_threshold

    def quality_report(self, points: List[Dict[str, float]]) -> Dict[str, Any]:
        if len(points) < 2:
            return {
                "ok": False,
                "score": 0.0,
                "label": "Too short",
                "message": "Pattern is too short. Draw a fuller BioSig pattern.",
            }

        coords = np.array([[p["x"], p["y"]] for p in points], dtype=float)
        diffs = np.diff(coords, axis=0)
        seg_lengths = np.sqrt(np.sum(diffs**2, axis=1))
        path_length = float(np.sum(seg_lengths))
        direct_distance = float(np.linalg.norm(coords[-1] - coords[0]))
        min_pt = np.min(coords, axis=0)
        max_pt = np.max(coords, axis=0)
        width = float(max_pt[0] - min_pt[0])
        height = float(max_pt[1] - min_pt[1])
        duration_ms = self._duration_ms(points)

        issues = []
        labels = []
        if len(points) < 12:
            issues.append("Use a longer pattern with more movement points.")
            labels.append("Too short")
        if duration_ms < 450:
            issues.append("Draw a little slower.")
            labels.append("Too fast")
        if duration_ms > 8000:
            issues.append("Draw a little faster and more naturally.")
            labels.append("Too slow")
        if path_length < 120:
            issues.append("Draw a larger pattern.")
            labels.append("Too short")
        if max(width, height) < 35:
            issues.append("Use more screen space.")
            labels.append("Too small")
        if path_length > 0 and direct_distance / path_length > 0.94:
            issues.append("Avoid a simple straight line.")
            labels.append("Too simple")

        point_score = min(1.0, len(points) / 32.0)
        duration_score = min(1.0, duration_ms / 1200.0) if duration_ms < 1200 else max(0.35, 1.0 - ((duration_ms - 1200.0) / 9000.0))
        path_score = min(1.0, path_length / 420.0)
        spread_score = min(1.0, max(width, height) / 160.0)
        complexity = 1.0 - min(1.0, direct_distance / max(path_length, 1e-6))
        complexity_score = min(1.0, complexity / 0.18)
        score = float(np.clip(
            0.18 * point_score +
            0.22 * duration_score +
            0.22 * path_score +
            0.18 * spread_score +
            0.20 * complexity_score,
            0.0,
            1.0,
        ))
        ok = not issues and score >= 0.45
        label = "Good" if ok else (labels[0] if labels else "Low quality")
        return {
            "ok": ok,
            "score": score,
            "label": label,
            "message": "Pattern quality looks good." if ok else " ".join(issues),
            "duration_ms": duration_ms,
            "path_length": path_length,
            "point_count": len(points),
            "width": width,
            "height": height,
        }

    def _duration_ms(self, points: List[Dict[str, float]]) -> float:
        if len(points) < 2:
            return 0.0
        start = float(points[0].get("timestamp", 0.0) or 0.0)
        end = float(points[-1].get("timestamp", start) or start)
        if end <= start:
            return 0.0
        return (end - start) * 1000.0

    def _temporal_curve(self, points: List[Dict[str, float]], target_points: int = 48) -> Optional[np.ndarray]:
        if len(points) < 3:
            return None
        coords = np.array([[p["x"], p["y"]] for p in points], dtype=float)
        times = np.array([float(p.get("timestamp", 0.0) or 0.0) for p in points], dtype=float)
        duration = times[-1] - times[0]
        if duration <= 0:
            return None
        diffs = np.diff(coords, axis=0)
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        cumulative = np.concatenate([[0.0], np.cumsum(dists)])
        if cumulative[-1] <= 0:
            return None
        samples = np.linspace(0, cumulative[-1], target_points)
        norm_time = (times - times[0]) / duration
        return np.interp(samples, cumulative, norm_time)

    def temporal_similarity(self, points1: List[Dict[str, float]], points2: List[Dict[str, float]]) -> float:
        duration1 = self._duration_ms(points1)
        duration2 = self._duration_ms(points2)
        if duration1 <= 0 or duration2 <= 0:
            return 0.50
        duration_ratio = duration1 / max(duration2, 1e-6)
        duration_score = float(np.exp(-1.35 * abs(math.log(max(duration_ratio, 1e-6)))))

        curve1 = self._temporal_curve(points1)
        curve2 = self._temporal_curve(points2)
        if curve1 is None or curve2 is None:
            return duration_score
        rhythm_gap = float(np.mean(np.abs(curve1 - curve2)))
        rhythm_score = float(np.exp(-4.5 * rhythm_gap))
        return float(np.clip(0.60 * duration_score + 0.40 * rhythm_score, 0.0, 1.0))

    def dynamic_features(self, points: List[Dict[str, float]]) -> Optional[np.ndarray]:
        if len(points) < 5:
            return None
        coords = np.array([[p["x"], p["y"]] for p in points], dtype=float)
        times = np.array([float(p.get("timestamp", 0.0) or 0.0) for p in points], dtype=float)
        duration = max(float(times[-1] - times[0]), 1e-6)
        diffs = np.diff(coords, axis=0)
        distances = np.sqrt(np.sum(diffs**2, axis=1))
        dt = np.diff(times)
        dt = np.clip(dt, 1e-4, None)
        velocity = distances / dt
        acceleration = np.diff(velocity) / np.clip(dt[1:], 1e-4, None) if len(velocity) > 1 else np.array([0.0])
        jerk = np.diff(acceleration) / np.clip(dt[2:], 1e-4, None) if len(acceleration) > 1 else np.array([0.0])
        path_length = float(np.sum(distances))
        if path_length <= 1e-6:
            return None

        pause_ratio = float(np.mean(dt > 0.12)) if len(dt) else 0.0
        point_density = float(len(points) / path_length)
        accel_abs = np.abs(acceleration)
        jerk_abs = np.abs(jerk)
        accel_spikes = float(np.mean(accel_abs > (np.mean(accel_abs) + 2.0 * np.std(accel_abs)))) if len(accel_abs) else 0.0

        if len(diffs) > 1:
            angles = np.arctan2(diffs[:, 1], diffs[:, 0])
            angle_changes = np.diff(angles)
            angle_changes = (angle_changes + np.pi) % (2 * np.pi) - np.pi
            movement_smoothness = float(1.0 / (1.0 + np.mean(np.abs(angle_changes))))
            jitter = float(np.std(angle_changes))
        else:
            movement_smoothness = 1.0
            jitter = 0.0

        return np.array([
            duration * 1000.0,
            path_length,
            float(len(points)),
            float(np.mean(velocity)) if len(velocity) else 0.0,
            float(np.max(velocity)) if len(velocity) else 0.0,
            float(np.std(velocity)) if len(velocity) else 0.0,
            float(np.mean(accel_abs)) if len(accel_abs) else 0.0,
            float(np.std(accel_abs)) if len(accel_abs) else 0.0,
            float(np.max(accel_abs)) if len(accel_abs) else 0.0,
            float(np.mean(jerk_abs)) if len(jerk_abs) else 0.0,
            float(np.std(jerk_abs)) if len(jerk_abs) else 0.0,
            float(np.max(jerk_abs)) if len(jerk_abs) else 0.0,
            accel_spikes,
            movement_smoothness,
            pause_ratio,
            point_density,
            jitter,
        ], dtype=float)

    def dynamic_similarity(self, points1: List[Dict[str, float]], points2: List[Dict[str, float]]) -> float:
        f1 = self.dynamic_features(points1)
        f2 = self.dynamic_features(points2)
        if f1 is None or f2 is None:
            return 0.50
        scale = np.maximum(np.maximum(np.abs(f1), np.abs(f2)), 1e-6)
        relative_gap = np.abs(f1 - f2) / scale
        distance = float(np.average(np.clip(relative_gap, 0.0, 3.0), weights=DEFAULT_DYNAMIC_WEIGHTS))
        return float(np.clip(np.exp(-2.35 * distance), 0.0, 1.0))

    def train_one_class_svm(self, patterns: List[PatternData]) -> Dict[str, Any]:
        if not SKLEARN_AVAILABLE:
            return {
                "enabled": False,
                "algorithm": "One-Class SVM",
                "reason": "scikit-learn is not available",
            }

        rows = [self.dynamic_features(pattern.points) for pattern in patterns]
        rows = [row for row in rows if row is not None and np.all(np.isfinite(row))]
        if len(rows) < 5:
            return {
                "enabled": False,
                "algorithm": "One-Class SVM",
                "reason": "not_enough_genuine_patterns",
                "minimum_required": 5,
                "sample_count": len(rows),
            }

        matrix = np.vstack(rows)
        nu = float(np.clip(1.0 / max(len(rows), 1), 0.05, 0.20))
        model = make_pipeline(
            RobustScaler(),
            OneClassSVM(kernel="rbf", gamma="scale", nu=nu),
        )
        model.fit(matrix)
        train_scores = model.decision_function(matrix).reshape(-1)
        decision_threshold = float(np.percentile(train_scores, 10))
        payload = base64.b64encode(pickle.dumps(model)).decode("ascii")

        return {
            "enabled": True,
            "algorithm": "One-Class SVM",
            "purpose": "genuine_user_anomaly_detection",
            "feature_names": list(DYNAMIC_FEATURE_NAMES),
            "sample_count": int(len(rows)),
            "nu": nu,
            "decision_threshold": decision_threshold,
            "score_min": float(np.min(train_scores)),
            "score_p10": decision_threshold,
            "score_median": float(np.median(train_scores)),
            "score_max": float(np.max(train_scores)),
            "model_format": "pickle_base64",
            "model_data": payload,
        }

    def one_class_svm_result(self, points: List[Dict[str, float]], ml_model: Dict[str, Any]) -> Dict[str, Any]:
        if not ml_model or not ml_model.get("enabled"):
            return {
                "enabled": False,
                "passed": True,
                "score": 0.50,
                "reason": str((ml_model or {}).get("reason") or "model_disabled"),
            }
        if not SKLEARN_AVAILABLE:
            return {
                "enabled": False,
                "passed": True,
                "score": 0.50,
                "reason": "scikit-learn is not available",
            }

        features = self.dynamic_features(points)
        if features is None or not np.all(np.isfinite(features)):
            return {
                "enabled": True,
                "passed": False,
                "score": 0.0,
                "prediction": "invalid_features",
                "decision_score": 0.0,
            }

        try:
            model = pickle.loads(base64.b64decode(str(ml_model.get("model_data") or "")))
            decision = float(model.decision_function(features.reshape(1, -1))[0])
            prediction = int(model.predict(features.reshape(1, -1))[0])
        except Exception as exc:
            return {
                "enabled": False,
                "passed": True,
                "score": 0.50,
                "reason": f"model_load_failed: {exc}",
            }

        threshold = float(ml_model.get("decision_threshold", 0.0))
        low = float(ml_model.get("score_p10", threshold))
        high = float(ml_model.get("score_median", low + 1e-6))
        ml_score = float(np.clip((decision - low) / max(high - low, 1e-6), 0.0, 1.0))
        passed = bool(prediction == 1 and decision >= threshold)
        return {
            "enabled": True,
            "passed": passed,
            "score": ml_score,
            "prediction": "genuine_region" if prediction == 1 else "anomaly",
            "decision_score": decision,
            "decision_threshold": threshold,
            "algorithm": str(ml_model.get("algorithm") or "One-Class SVM"),
        }

    def behavior_embedding(self, patterns: List[PatternData]) -> Dict[str, Any]:
        feature_rows = [self.dynamic_features(pattern.points) for pattern in patterns]
        feature_rows = [row for row in feature_rows if row is not None]
        if not feature_rows:
            return {}
        matrix = np.vstack(feature_rows)
        mean = np.mean(matrix, axis=0)
        std = np.std(matrix, axis=0)
        median = np.median(matrix, axis=0)
        q1 = np.percentile(matrix, 25, axis=0)
        q3 = np.percentile(matrix, 75, axis=0)
        iqr = np.maximum(q3 - q1, 1e-6)
        robust_scale = np.maximum(iqr / 1.349, 1e-6)
        coefficient_variation = std / np.maximum(np.abs(mean), 1e-6)
        reliability = 1.0 / (1.0 + coefficient_variation)
        reliability = np.clip(reliability, 0.25, 1.25)
        reliability_weights = DEFAULT_DYNAMIC_WEIGHTS * reliability
        if float(np.sum(reliability_weights)) > 0:
            reliability_weights = reliability_weights / float(np.mean(reliability_weights))
        return {
            "feature_names": list(DYNAMIC_FEATURE_NAMES),
            "mean": mean.tolist(),
            "std": np.maximum(std, 1e-6).tolist(),
            "median": median.tolist(),
            "iqr": iqr.tolist(),
            "robust_scale": robust_scale.tolist(),
            "reliability": reliability.tolist(),
            "reliability_weights": reliability_weights.tolist(),
            "sample_count": int(len(feature_rows)),
        }

    def _embedding_similarity_from_features(self, features: np.ndarray, embedding: Dict[str, Any]) -> float:
        center = np.array(embedding.get("median") or embedding.get("mean") or [], dtype=float)
        scale = np.array(embedding.get("robust_scale") or embedding.get("std") or [], dtype=float)
        weights = np.array(embedding.get("reliability_weights") or [], dtype=float)
        if len(center) != len(features) or len(scale) != len(features):
            return 0.50
        if len(weights) != len(features) or not np.all(np.isfinite(weights)):
            weights = DEFAULT_DYNAMIC_WEIGHTS
        scale = np.maximum(scale, np.maximum(np.abs(center) * 0.12, 1e-6))
        robust_gap = np.abs(features - center) / scale
        distance = float(np.average(np.clip(robust_gap, 0.0, 5.0), weights=np.maximum(weights, 0.05)))
        return float(np.clip(np.exp(-0.72 * distance), 0.0, 1.0))

    def embedding_similarity(self, points: List[Dict[str, float]], embedding: Dict[str, Any]) -> float:
        features = self.dynamic_features(points)
        if features is None or not embedding:
            return 0.50
        return self._embedding_similarity_from_features(features, embedding)

    def behavior_clusters(self, patterns: List[PatternData], max_clusters: int = 3) -> List[Dict[str, Any]]:
        rows = []
        valid_patterns = []
        for pattern in patterns:
            features = self.dynamic_features(pattern.points)
            if features is not None:
                rows.append(features)
                valid_patterns.append(pattern)
        if len(rows) < 6:
            embedding = self.behavior_embedding(valid_patterns)
            return [{**embedding, "cluster_id": 1, "pattern_ids": [p.pattern_id for p in valid_patterns]}] if embedding else []

        matrix = np.vstack(rows)
        k = min(max_clusters, 3 if len(rows) >= 12 else 2)
        center = np.median(matrix, axis=0)
        scale = np.maximum(np.percentile(matrix, 75, axis=0) - np.percentile(matrix, 25, axis=0), 1e-6)
        normalized = (matrix - center) / scale

        selected = [int(np.argmin(np.linalg.norm(normalized, axis=1)))]
        while len(selected) < k:
            distances = np.min(
                np.vstack([np.linalg.norm(normalized - normalized[index], axis=1) for index in selected]),
                axis=0,
            )
            selected.append(int(np.argmax(distances)))

        centroids = normalized[selected].copy()
        labels = np.zeros(len(rows), dtype=int)
        for _ in range(8):
            distance_matrix = np.vstack([np.linalg.norm(normalized - centroid, axis=1) for centroid in centroids]).T
            labels = np.argmin(distance_matrix, axis=1)
            for cluster_index in range(k):
                members = normalized[labels == cluster_index]
                if len(members):
                    centroids[cluster_index] = np.median(members, axis=0)

        clusters = []
        for cluster_index in range(k):
            members = [valid_patterns[i] for i, label in enumerate(labels) if label == cluster_index]
            if len(members) < 2:
                continue
            embedding = self.behavior_embedding(members)
            if embedding:
                embedding["cluster_id"] = len(clusters) + 1
                embedding["pattern_ids"] = [p.pattern_id for p in members]
                clusters.append(embedding)
        if not clusters:
            embedding = self.behavior_embedding(valid_patterns)
            return [{**embedding, "cluster_id": 1, "pattern_ids": [p.pattern_id for p in valid_patterns]}] if embedding else []
        return clusters

    def cluster_embedding_similarity(self, points: List[Dict[str, float]], clusters: List[Dict[str, Any]]) -> Dict[str, Any]:
        features = self.dynamic_features(points)
        if features is None or not clusters:
            return {"score": 0.50, "cluster_id": None, "cluster_count": len(clusters or [])}
        scored = []
        for cluster in clusters:
            score = self._embedding_similarity_from_features(features, cluster)
            scored.append((score, cluster.get("cluster_id")))
        best_score, cluster_id = max(scored, key=lambda item: item[0]) if scored else (0.50, None)
        return {
            "score": float(best_score),
            "cluster_id": cluster_id,
            "cluster_count": len(clusters),
        }

    def siamese_feature_vector(self, points: List[Dict[str, float]]) -> Optional[np.ndarray]:
        shape = self.normalize_pattern(points, target_points=64)
        dynamics = self.dynamic_features(points)
        temporal = self._temporal_curve(points, target_points=48)
        if shape is None or dynamics is None:
            return None
        if temporal is None:
            temporal = np.zeros(48, dtype=float)
        safe_dynamics = np.sign(dynamics) * np.log1p(np.abs(dynamics))
        return np.concatenate([shape.reshape(-1), temporal, safe_dynamics]).astype(float)

    def _siamese_pair_features(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        gap = np.abs(left - right)
        return np.concatenate([gap, gap * gap]).astype(float)

    def _load_imposter_vectors(self, sample_root: Optional[Path] = None) -> List[np.ndarray]:
        root = sample_root or (Path.cwd() / "imposter_sample")
        if not root.exists():
            return []
        vectors = []
        for file_path in sorted(root.rglob("*.json")):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                for pattern in data.get("patterns") or []:
                    points = pattern.get("points")
                    if isinstance(points, list):
                        vector = self.siamese_feature_vector(points)
                        if vector is not None:
                            vectors.append(vector)
            except Exception:
                continue
        return vectors

    def train_siamese_model(self, patterns: List[PatternData]) -> Dict[str, Any]:
        genuine_vectors = [self.siamese_feature_vector(pattern.points) for pattern in patterns]
        genuine_vectors = [vector for vector in genuine_vectors if vector is not None]
        imposter_vectors = self._load_imposter_vectors()
        if len(genuine_vectors) < 4 or len(imposter_vectors) < 4:
            return {
                "enabled": False,
                "reason": "Need at least 4 genuine and 4 imposter drawings for Siamese training.",
                "genuine_count": len(genuine_vectors),
                "imposter_count": len(imposter_vectors),
            }

        all_vectors = np.vstack(genuine_vectors + imposter_vectors)
        mean = np.mean(all_vectors, axis=0)
        std = np.maximum(np.std(all_vectors, axis=0), 1e-6)
        genuine_z = [(vector - mean) / std for vector in genuine_vectors]
        imposter_z = [(vector - mean) / std for vector in imposter_vectors]

        pair_rows = []
        labels = []
        for i, left in enumerate(genuine_z):
            for right in genuine_z[i + 1:]:
                pair_rows.append(self._siamese_pair_features(left, right))
                labels.append(1.0)

        max_negative = min(500, max(80, len(pair_rows) * 4))
        negative_count = 0
        for g_index, genuine in enumerate(genuine_z):
            for imp_index, imposter in enumerate(imposter_z):
                if negative_count >= max_negative:
                    break
                if (g_index + imp_index) % max(1, len(genuine_z) // 2) == 0:
                    pair_rows.append(self._siamese_pair_features(genuine, imposter))
                    labels.append(0.0)
                    negative_count += 1
            if negative_count >= max_negative:
                break

        X = np.vstack(pair_rows)
        y = np.array(labels, dtype=float).reshape(-1, 1)
        rng = np.random.default_rng(42)
        hidden = 18
        W1 = rng.normal(0.0, 0.08, size=(X.shape[1], hidden))
        b1 = np.zeros((1, hidden), dtype=float)
        W2 = rng.normal(0.0, 0.08, size=(hidden, 1))
        b2 = np.zeros((1, 1), dtype=float)
        lr = 0.035
        l2 = 0.0008

        for _ in range(360):
            hidden_raw = X @ W1 + b1
            hidden_act = np.tanh(hidden_raw)
            logits = hidden_act @ W2 + b2
            pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            error = pred - y
            dW2 = (hidden_act.T @ error) / len(X) + l2 * W2
            db2 = np.mean(error, axis=0, keepdims=True)
            dh = (error @ W2.T) * (1.0 - hidden_act * hidden_act)
            dW1 = (X.T @ dh) / len(X) + l2 * W1
            db1 = np.mean(dh, axis=0, keepdims=True)
            W1 -= lr * dW1
            b1 -= lr * db1
            W2 -= lr * dW2
            b2 -= lr * db2

        def predict_pair(left: np.ndarray, right: np.ndarray) -> float:
            pair = self._siamese_pair_features(left, right).reshape(1, -1)
            hidden_act = np.tanh(pair @ W1 + b1)
            logit = hidden_act @ W2 + b2
            return float(1.0 / (1.0 + np.exp(-np.clip(logit[0, 0], -40.0, 40.0))))

        pos_scores = [
            predict_pair(genuine_z[i], genuine_z[j])
            for i in range(len(genuine_z))
            for j in range(i + 1, len(genuine_z))
        ]
        neg_scores = [
            predict_pair(genuine_z[i % len(genuine_z)], imposter_z[i])
            for i in range(min(len(imposter_z), 240))
        ]
        if pos_scores:
            threshold = float(max(0.52, np.percentile(pos_scores, 15) * 0.94))
        else:
            threshold = 0.62
        if neg_scores:
            threshold = float(max(threshold, np.percentile(neg_scores, 90) + 0.03))
        threshold = float(np.clip(threshold, 0.50, 0.88))

        return {
            "enabled": True,
            "version": "numpy-siamese-mlp-v1",
            "feature_names": ["shape64", "temporal48", *DYNAMIC_FEATURE_NAMES],
            "input_mean": mean.tolist(),
            "input_std": std.tolist(),
            "W1": W1.tolist(),
            "b1": b1.reshape(-1).tolist(),
            "W2": W2.reshape(-1).tolist(),
            "b2": float(b2[0, 0]),
            "threshold": threshold,
            "genuine_count": len(genuine_vectors),
            "imposter_count": len(imposter_vectors),
            "positive_mean": float(np.mean(pos_scores)) if pos_scores else 0.0,
            "negative_mean": float(np.mean(neg_scores)) if neg_scores else 0.0,
        }

    def siamese_similarity(self, points: List[Dict[str, float]], patterns: List[PatternData], model: Dict[str, Any]) -> float:
        if not model or not model.get("enabled"):
            return self.embedding_similarity(points, {})
        vector = self.siamese_feature_vector(points)
        if vector is None:
            return 0.0
        mean = np.array(model.get("input_mean") or [], dtype=float)
        std = np.array(model.get("input_std") or [], dtype=float)
        W1 = np.array(model.get("W1") or [], dtype=float)
        b1 = np.array(model.get("b1") or [], dtype=float).reshape(1, -1)
        W2 = np.array(model.get("W2") or [], dtype=float).reshape(-1, 1)
        b2 = float(model.get("b2", 0.0))
        if len(mean) != len(vector) or W1.ndim != 2 or W2.ndim != 2:
            return 0.50
        z = (vector - mean) / np.maximum(std, 1e-6)
        scores = []
        for pattern in patterns:
            ref = self.siamese_feature_vector(pattern.points)
            if ref is None:
                continue
            ref_z = (ref - mean) / np.maximum(std, 1e-6)
            pair = self._siamese_pair_features(z, ref_z).reshape(1, -1)
            hidden_act = np.tanh(pair @ W1 + b1)
            logit = hidden_act @ W2 + b2
            scores.append(float(1.0 / (1.0 + np.exp(-np.clip(logit[0, 0], -40.0, 40.0)))))
        if not scores:
            return 0.50
        return float(np.mean(sorted(scores, reverse=True)[: min(5, len(scores))]))

    def normalize_pattern(self, points: List[Dict[str, float]], target_points: int = 64) -> Optional[np.ndarray]:
        if len(points) < 5:
            return None

        coords = np.array([[p["x"], p["y"]] for p in points], dtype=float)
        coords = coords - np.mean(coords, axis=0)
        max_dist = np.max(np.sqrt(np.sum(coords**2, axis=1)))
        if max_dist < 10:
            return None
        coords = coords / max_dist

        diffs = np.diff(coords, axis=0)
        distances = np.sqrt(np.sum(diffs**2, axis=1))
        cumulative = np.concatenate([[0], np.cumsum(distances)])
        if cumulative[-1] == 0:
            return None

        samples = np.linspace(0, cumulative[-1], target_points)
        x_new = np.interp(samples, cumulative, coords[:, 0])
        y_new = np.interp(samples, cumulative, coords[:, 1])
        x_new = _smooth(x_new)
        y_new = _smooth(y_new)
        return np.column_stack([x_new, y_new])

    def extract_shape_features(self, pattern: np.ndarray) -> np.ndarray:
        if pattern is None or len(pattern) < 3:
            return np.zeros(10, dtype=float)

        diffs = np.diff(pattern, axis=0)
        seg_lengths = np.sqrt(np.sum(diffs**2, axis=1))
        path_length = float(np.sum(seg_lengths))
        centroid = np.mean(pattern, axis=0)
        distances = np.sqrt(np.sum((pattern - centroid) ** 2, axis=1))
        mean_radius = float(np.mean(distances))

        features = [
            mean_radius / (float(np.std(distances)) + 1e-6),
            float(np.max(distances)) / (mean_radius + 1e-6),
            float(np.sum(np.abs(np.diff(distances)))) / (path_length + 1e-6),
        ]

        if len(diffs) > 1:
            angles = np.arctan2(diffs[:, 1], diffs[:, 0])
            changes = np.diff(angles)
            changes = (changes + np.pi) % (2 * np.pi) - np.pi
            features.append(float(np.mean(np.abs(changes))) / np.pi)
            features.append(float(np.sum(np.abs(changes) > np.pi / 4)) / max(len(changes), 1))
        else:
            features.extend([0.0, 0.0])

        closure = float(np.linalg.norm(pattern[-1] - pattern[0]))
        min_pt = np.min(pattern, axis=0)
        max_pt = np.max(pattern, axis=0)
        area = float((max_pt[0] - min_pt[0]) * (max_pt[1] - min_pt[1]))
        mirrored = np.copy(pattern)
        mirrored[:, 0] = -mirrored[:, 0]
        sym_dist = float(np.mean(np.min(_cdist(pattern, mirrored), axis=1)))

        features.extend([
            closure / (path_length + 1e-6),
            path_length**2 / (area + 1e-6),
            sym_dist / (mean_radius + 1e-6),
        ])

        curvatures = []
        for i in range(1, len(pattern) - 1):
            v1 = pattern[i - 1] - pattern[i]
            v2 = pattern[i + 1] - pattern[i]
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            if denom > 1e-6:
                curvatures.append(math.acos(float(np.clip(np.dot(v1, v2) / denom, -1, 1))))
        features.append(float(np.std(curvatures)) / (float(np.mean(curvatures)) + 1e-6) if curvatures else 0.0)

        while len(features) < 10:
            features.append(0.0)
        return np.array(features[:10], dtype=float)

    def dtw_similarity(self, path1: np.ndarray, path2: np.ndarray) -> float:
        p1 = self.normalize_array(path1, 64)
        p2 = self.normalize_array(path2, 64)
        n, m = len(p1), len(p2)
        window = max(int(0.1 * max(n, m)), abs(n - m))
        dtw = np.full((n + 1, m + 1), np.inf)
        dtw[0, 0] = 0.0

        for i in range(1, n + 1):
            for j in range(max(1, i - window), min(m, i + window) + 1):
                cost = float(np.linalg.norm(p1[i - 1] - p2[j - 1]))
                dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
        return float(np.exp(-4 * (dtw[n, m] / max(n, m))))

    def frechet_similarity(self, path1: np.ndarray, path2: np.ndarray) -> float:
        p1 = self.normalize_array(path1, 48)
        p2 = self.normalize_array(path2, 48)
        n, m = len(p1), len(p2)
        dist = _cdist(p1, p2)
        free = np.full((n, m), -1.0)
        free[0, 0] = dist[0, 0]
        for i in range(1, n):
            free[i, 0] = max(free[i - 1, 0], dist[i, 0])
        for j in range(1, m):
            free[0, j] = max(free[0, j - 1], dist[0, j])
        for i in range(1, n):
            for j in range(1, m):
                free[i, j] = max(min(free[i - 1, j], free[i, j - 1], free[i - 1, j - 1]), dist[i, j])
        return float(np.exp(-5 * free[n - 1, m - 1]))

    def normalize_array(self, path: np.ndarray, target_points: int) -> np.ndarray:
        if len(path) < 2:
            return path
        diffs = np.diff(path, axis=0)
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        cumulative = np.concatenate([[0], np.cumsum(dists)])
        if cumulative[-1] == 0:
            return path
        samples = np.linspace(0, cumulative[-1], target_points)
        return np.column_stack([
            np.interp(samples, cumulative, path[:, 0]),
            np.interp(samples, cumulative, path[:, 1]),
        ])

    def path_from_points(self, points: List[Dict[str, float]]) -> Optional[np.ndarray]:
        return self.normalize_pattern(points, 64)

    def similarity(self, points1: List[Dict[str, float]], points2: List[Dict[str, float]]) -> float:
        p1 = self.path_from_points(points1)
        p2 = self.path_from_points(points2)
        if p1 is None or p2 is None:
            return 0.0

        shape1 = self.extract_shape_features(p1)
        shape2 = self.extract_shape_features(p2)
        shape_dist = float(np.linalg.norm(shape1 - shape2) / max(len(shape1), 1))
        shape_score = float(np.exp(-shape_dist))
        dtw_score = self.dtw_similarity(p1, p2)
        frechet_score = self.frechet_similarity(p1, p2)
        temporal_score = self.temporal_similarity(points1, points2)
        dynamic_score = self.dynamic_similarity(points1, points2)
        return float(np.clip(
            0.30 * dtw_score +
            0.20 * frechet_score +
            0.20 * shape_score +
            0.15 * temporal_score +
            0.15 * dynamic_score,
            0.0,
            1.0,
        ))

    def consistency(self, new_points: List[Dict[str, float]], existing: List[PatternData]) -> Dict[str, Any]:
        if not existing:
            return {"is_consistent": True, "average_similarity": 1.0, "consistency_percentage": 100.0}
        scores = [self.similarity(new_points, p.points) for p in existing]
        avg = float(np.mean(scores)) if scores else 0.0
        return {
            "is_consistent": avg >= self.similarity_threshold,
            "average_similarity": avg,
            "consistency_percentage": avg * 100.0,
            "best_similarity": float(np.max(scores)) if scores else 0.0,
            "worst_similarity": float(np.min(scores)) if scores else 0.0,
        }

    def analyze(self, patterns: List[PatternData]) -> Dict[str, Any]:
        if len(patterns) < 2:
            raise ValueError("At least 2 BioSig patterns are required for analysis.")

        pair_scores = []
        dynamic_pair_scores = []
        for i, left in enumerate(patterns):
            for right in patterns[i + 1:]:
                pair_scores.append(self.similarity(left.points, right.points))
                dynamic_pair_scores.append(self.dynamic_similarity(left.points, right.points))

        scores = np.array(pair_scores, dtype=float)
        dynamic_scores = np.array(dynamic_pair_scores, dtype=float)
        thresholds = {
            "excellent": float(np.percentile(scores, 75)),
            "good": float(np.percentile(scores, 50)),
            "acceptable": float(max(0.50, np.percentile(scores, 25) * 0.92)),
        }
        rate_summary = _compute_rate_summary(pair_scores, thresholds["acceptable"])
        behavior_threshold = float(max(0.38, np.percentile(dynamic_scores, 20) * 0.86)) if len(dynamic_scores) else 0.38
        embedding = self.behavior_embedding(patterns)
        clusters = self.behavior_clusters(patterns)
        siamese_model = self.train_siamese_model(patterns)
        embedding_scores = []
        if len(patterns) >= 4:
            for index, pattern in enumerate(patterns):
                remaining = patterns[:index] + patterns[index + 1:]
                partial_embedding = self.behavior_embedding(remaining)
                features = self.dynamic_features(pattern.points)
                if features is not None and partial_embedding:
                    embedding_scores.append(self._embedding_similarity_from_features(features, partial_embedding))
        else:
            for pattern in patterns:
                features = self.dynamic_features(pattern.points)
                if features is not None and embedding:
                    embedding_scores.append(self._embedding_similarity_from_features(features, embedding))
        embedding_scores_arr = np.array(embedding_scores, dtype=float)
        embedding_threshold = (
            float(max(0.36, np.percentile(embedding_scores_arr, 20) * 0.86))
            if len(embedding_scores_arr)
            else float(max(0.36, behavior_threshold * 0.92))
        )
        pattern_frr_estimate = float(np.mean(scores < thresholds["acceptable"]))
        behavior_frr_estimate = float(np.mean(dynamic_scores < behavior_threshold)) if len(dynamic_scores) else 0.0
        embedding_frr_estimate = float(np.mean(embedding_scores_arr < embedding_threshold)) if len(embedding_scores_arr) else 0.0
        combined_frr_estimate = max(pattern_frr_estimate, behavior_frr_estimate, embedding_frr_estimate)
        quality_scores = [float(p.quality_score or 0.0) for p in patterns]
        return {
            "created_at": datetime.now().isoformat(),
            "version": "biosig-session-v3-dynamic",
            "pattern_count": len(patterns),
            "consistency": float(np.mean(scores)),
            "thresholds": thresholds,
            "rate_summary": rate_summary,
            "behavior_threshold": behavior_threshold,
            "behavior_embedding": embedding,
            "behavior_clusters": clusters,
            "embedding_threshold": embedding_threshold,
            "siamese_model": siamese_model,
            "siamese_threshold": float(siamese_model.get("threshold", embedding_threshold)) if siamese_model else embedding_threshold,
            "genuine_reject_estimate": combined_frr_estimate,
            "adaptive_weights": {"dtw": 0.30, "frechet": 0.20, "shape_features": 0.20, "timing": 0.15, "dynamics": 0.15},
            "quality_summary": {
                "min": float(np.min(quality_scores)) if quality_scores else 0.0,
                "mean": float(np.mean(quality_scores)) if quality_scores else 0.0,
            },
            "behavior_summary": {
                "min": float(np.min(dynamic_scores)) if len(dynamic_scores) else 0.0,
                "max": float(np.max(dynamic_scores)) if len(dynamic_scores) else 0.0,
                "mean": float(np.mean(dynamic_scores)) if len(dynamic_scores) else 0.0,
                "std": float(np.std(dynamic_scores)) if len(dynamic_scores) else 0.0,
                "threshold": behavior_threshold,
                "embedding_threshold": embedding_threshold,
                "pattern_frr_estimate": pattern_frr_estimate,
                "behavior_frr_estimate": behavior_frr_estimate,
                "embedding_frr_estimate": embedding_frr_estimate,
                "combined_frr_estimate": combined_frr_estimate,
                "features": list(DYNAMIC_FEATURE_NAMES),
                "standardization": "median_iqr",
                "reliability_weighting": True,
                "cluster_count": len(clusters),
            },
            "score_summary": {
                "min": float(np.min(scores)),
                "max": float(np.max(scores)),
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
            },
        }


class BioSigStore:
    def __init__(self, user_id: str, template_name: Optional[str] = None):
        self.user_id = user_id
        self.settings_file = settings_path(user_id)
        self.template_name = self._normalize_template_name(template_name or self._load_active_template_name())
        self.pattern_file = profile_path(user_id, self.template_name, "patterns")
        self.template_file = profile_path(user_id, self.template_name, "template")
        self.adaptive_file = profile_path(user_id, self.template_name, "adaptive")
        self.analyzer = BioSigAnalyzer()

    def _normalize_template_name(self, name: Optional[str]) -> str:
        normalized = str(name or "default").strip()
        return normalized or "default"

    def _load_active_template_name(self) -> str:
        try:
            settings = self.load_settings()
            return self._normalize_template_name(settings.get("active_template") or "default")
        except Exception:
            return "default"

    def list_templates(self) -> List[Dict[str, Any]]:
        settings = self.load_settings()
        saved = settings.get("templates") or {}
        names = set(saved.keys())
        active_name = self._normalize_template_name(settings.get("active_template") or self.template_name)
        names.add(active_name)
        names.add("default")

        def add_template_name(candidate: str) -> None:
            normalized = self._normalize_template_name(candidate)
            known_slugs = {user_slug(name) for name in names}
            if user_slug(normalized) not in known_slugs:
                names.add(normalized)

        safe_user = user_slug(self.user_id)
        known_suffixes = ("patterns", "template", "adaptive")
        for path in BIOSIG_DIR.glob(f"{safe_user}_*.json"):
            stem = path.stem
            prefix = f"{safe_user}_"
            if not stem.startswith(prefix):
                continue
            remainder = stem[len(prefix):]
            for kind in known_suffixes:
                suffix = f"_{kind}"
                if remainder.endswith(suffix):
                    template_slug = remainder[:-len(suffix)]
                    add_template_name(template_slug or "default")
                    break
        profiles = []
        for name in sorted(names):
            store = BioSigStore(self.user_id, name)
            template = store.load_template()
            count = int(template.get("pattern_count") or len(store.load_patterns()))
            profiles.append({
                "name": name,
                "active": name == self.template_name,
                "pattern_count": count,
                "health": store.template_health(),
            })
        return profiles

    def set_active_template(self, name: str) -> None:
        normalized = self._normalize_template_name(name)
        settings = self.load_settings()
        settings["active_template"] = normalized
        self.save_settings(settings)
        self.template_name = normalized
        self.pattern_file = profile_path(self.user_id, self.template_name, "patterns")
        self.template_file = profile_path(self.user_id, self.template_name, "template")
        self.adaptive_file = profile_path(self.user_id, self.template_name, "adaptive")

    def remember_template(self, name: Optional[str] = None) -> None:
        normalized = self._normalize_template_name(name or self.template_name)
        settings = self.load_settings()
        templates = dict(settings.get("templates") or {})
        templates[normalized] = {
            "name": normalized,
            "updated_at": datetime.now().isoformat(),
        }
        settings["templates"] = templates
        settings["active_template"] = normalized
        self.save_settings(settings)

    def load_patterns(self) -> List[PatternData]:
        if not self.pattern_file.exists():
            return []
        data = _read_json_file(self.pattern_file, self.user_id)
        return [PatternData(**item) for item in data.get("patterns", [])]

    def save_patterns(self, patterns: List[PatternData]) -> None:
        payload = {
            "user_id": self.user_id,
            "template_name": self.template_name,
            "total_patterns": len(patterns),
            "updated_at": datetime.now().isoformat(),
            "patterns": [asdict(p) for p in patterns],
        }
        _write_json_file(self.pattern_file, self.user_id, payload)

    def load_adaptive_state(self) -> Dict[str, Any]:
        if self.adaptive_file.exists():
            state = _read_json_file(self.adaptive_file, self.user_id)
        else:
            state = {}
        state.setdefault("user_id", self.user_id)
        state.setdefault("template_name", self.template_name)
        state.setdefault("pending_trusted_samples", [])
        state.setdefault("versions", [])
        state.setdefault("drift_history", [])
        state.setdefault("updated_at", datetime.now().isoformat())
        return state

    def save_adaptive_state(self, state: Dict[str, Any]) -> None:
        payload = dict(state)
        payload["user_id"] = self.user_id
        payload["template_name"] = self.template_name
        payload["updated_at"] = datetime.now().isoformat()
        _write_json_file(self.adaptive_file, self.user_id, payload)

    def _next_adaptive_version(self, state: Dict[str, Any]) -> int:
        versions = state.get("versions") or []
        if not versions:
            return 1
        return int(max(int(v.get("version", 0) or 0) for v in versions) + 1)

    def add_pattern(self, points: List[Dict[str, float]], duration_ms: float, quality_score: float) -> PatternData:
        quality = self.analyzer.quality_report(points)
        if not quality.get("ok"):
            raise ValueError(str(quality.get("message") or "BioSig pattern quality is too low."))
        patterns = self.load_patterns()
        pattern = PatternData(
            pattern_id=len(patterns) + 1,
            timestamp=datetime.now().isoformat(),
            total_duration_ms=float(duration_ms),
            point_count=len(points),
            points=points,
            quality_score=float(quality.get("score", quality_score)),
        )
        patterns.append(pattern)
        self.save_patterns(patterns)
        return pattern

    def build_template(self) -> Dict[str, Any]:
        patterns = self.load_patterns()
        template = self.analyzer.analyze(patterns)
        template["template_name"] = self.template_name
        template["ml_model"] = self.analyzer.train_one_class_svm(patterns)
        activation_key = self.load_activation_key()
        if activation_key:
            template["activation_key"] = activation_key
        template["adaptive_learning"] = self.adaptive_learning_summary(patterns, template)
        self.remember_template()
        _write_json_file(self.template_file, self.user_id, template)
        return template

    def load_template(self) -> Dict[str, Any]:
        if self.template_file.exists():
            return _read_json_file(self.template_file, self.user_id)
        return {}

    def load_settings(self) -> Dict[str, Any]:
        if self.settings_file.exists():
            return _read_json_file(self.settings_file, self.user_id)
        return {}

    def save_settings(self, settings: Dict[str, Any]) -> None:
        payload = dict(settings)
        payload["updated_at"] = datetime.now().isoformat()
        _write_json_file(self.settings_file, self.user_id, payload)

    def load_activation_key(self) -> str:
        settings = self.load_settings()
        key = str(settings.get("activation_key") or "").strip().upper()
        if key:
            return key[:1]
        template = self.load_template()
        return str(template.get("activation_key") or "").strip().upper()[:1]

    def save_activation_key(self, key: str) -> None:
        normalized = str(key or "").strip().upper()[:1]
        if not normalized:
            raise ValueError("Activation key is required.")
        settings = self.load_settings()
        settings["activation_key"] = normalized
        self.save_settings(settings)

    def adaptive_learning_summary(self, patterns: Optional[List[PatternData]] = None, template: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        patterns = patterns if patterns is not None else self.load_patterns()
        state = self.load_adaptive_state()
        protected = [p for p in patterns if (p.source or "enrollment") == "enrollment"]
        adaptive = [p for p in patterns if (p.source or "") == "adaptive"]
        summary = {
            "enabled": True,
            "pending_trusted_samples": len(state.get("pending_trusted_samples") or []),
            "version_count": len(state.get("versions") or []),
            "adaptive_pattern_count": len(adaptive),
            "base_pattern_count": len(protected),
            "drift_status": "not_enough_data",
            "drift_score": 0.0,
            "last_version": (state.get("versions") or [{}])[-1].get("version"),
            "last_update": (state.get("versions") or [{}])[-1].get("created_at"),
        }
        if len(protected) < 2 or not adaptive:
            return summary
        try:
            drift_scores = []
            behavior_scores = []
            for item in adaptive[-10:]:
                shape_scores = [self.analyzer.similarity(item.points, base.points) for base in protected]
                dynamic_scores = [self.analyzer.dynamic_similarity(item.points, base.points) for base in protected]
                drift_scores.append(float(np.mean(sorted(shape_scores, reverse=True)[: min(5, len(shape_scores))])))
                behavior_scores.append(float(np.mean(sorted(dynamic_scores, reverse=True)[: min(5, len(dynamic_scores))])))
            pattern_drift = float(np.mean(drift_scores)) if drift_scores else 0.0
            behavior_drift = float(np.mean(behavior_scores)) if behavior_scores else 0.0
            combined = float(0.55 * pattern_drift + 0.45 * behavior_drift)
            if combined >= 0.68:
                status = "stable"
            elif combined >= 0.58:
                status = "watch"
            else:
                status = "rollback_recommended"
            summary.update({
                "drift_status": status,
                "drift_score": combined,
                "pattern_drift_score": pattern_drift,
                "behavior_drift_score": behavior_drift,
            })
        except Exception:
            pass
        return summary

    def reset_profile(self, template_name: Optional[str] = None, all_templates: bool = False) -> None:
        normalized_name = self._normalize_template_name(template_name or self.template_name)
        if all_templates:
            files = [p for p in BIOSIG_DIR.glob(f"{user_slug(self.user_id)}_*.json")]
        else:
            store = BioSigStore(self.user_id, normalized_name)
            files = [store.pattern_file, store.template_file, store.adaptive_file]
        for file_path in files:
            if file_path.exists():
                file_path.unlink()
        settings = self.load_settings()
        if all_templates:
            settings.pop("templates", None)
            settings.pop("active_template", None)
            settings.pop("activation_key", None)
        else:
            templates = dict(settings.get("templates") or {})
            templates.pop(normalized_name, None)
            settings["templates"] = templates
            if settings.get("active_template") == normalized_name:
                settings["active_template"] = "default"
        self.save_settings(settings)

    def template_health(self) -> Dict[str, Any]:
        patterns = self.load_patterns()
        template = self.load_template()
        count = len(patterns)
        consistency = float(template.get("consistency") or 0.0)
        if not template and count >= 2:
            try:
                consistency = float(self.analyzer.analyze(patterns).get("consistency") or 0.0)
            except Exception:
                consistency = 0.0
        if count >= 10 and consistency >= 0.70:
            status = "strong"
            score = min(100, int(70 + consistency * 30))
        elif count >= 5 and consistency >= 0.55:
            status = "good"
            score = min(89, int(45 + consistency * 45))
        elif count >= 2:
            status = "weak"
            score = max(20, int(consistency * 70))
        else:
            status = "needs enrollment"
            score = 0
        adaptive = self.adaptive_learning_summary(patterns, template)
        return {
            "template_name": self.template_name,
            "status": status,
            "score": score,
            "pattern_count": count,
            "consistency": consistency,
            "activation_key_set": bool(self.load_activation_key()),
            "encrypted": self.pattern_file.exists() and self.pattern_file.read_text(encoding="utf-8", errors="ignore").startswith(ENC_PREFIX),
            "adaptive": adaptive,
        }

    def verify(self, points: List[Dict[str, float]]) -> Dict[str, Any]:
        patterns = self.load_patterns()
        template = self.load_template()
        if not patterns:
            return {"verified": False, "score": 0.0, "status": "NO_PROFILE", "message": "No enrolled BioSig profile."}

        quality = self.analyzer.quality_report(points)
        if not quality.get("ok"):
            return {
                "verified": False,
                "score": 0.0,
                "status": "LOW_QUALITY",
                "message": quality.get("message", "BioSig pattern quality is too low."),
                "threshold": float((template.get("thresholds") or {}).get("acceptable", 0.50)),
                "pattern_count": len(patterns),
                "quality": quality,
            }

        scores = [self.analyzer.similarity(points, p.points) for p in patterns]
        behavior_scores = [self.analyzer.dynamic_similarity(points, p.points) for p in patterns]
        best = float(max(scores)) if scores else 0.0
        avg_top = float(np.mean(sorted(scores, reverse=True)[: min(5, len(scores))])) if scores else 0.0
        score = float(0.55 * best + 0.45 * avg_top)
        behavior_best = float(max(behavior_scores)) if behavior_scores else 0.0
        behavior_avg_top = float(np.mean(sorted(behavior_scores, reverse=True)[: min(5, len(behavior_scores))])) if behavior_scores else 0.0
        behavior_score = float(0.50 * behavior_best + 0.50 * behavior_avg_top)
        thresholds = template.get("thresholds", {"excellent": 0.70, "good": 0.55, "acceptable": 0.40})
        acceptable = float(thresholds.get("acceptable", 0.50))
        behavior_threshold = template.get("behavior_threshold")
        if behavior_threshold is None and len(patterns) >= 2:
            try:
                dynamic_pairs = []
                for i, left in enumerate(patterns):
                    for right in patterns[i + 1:]:
                        dynamic_pairs.append(self.analyzer.dynamic_similarity(left.points, right.points))
                behavior_threshold = float(max(0.38, np.percentile(dynamic_pairs, 20) * 0.86)) if dynamic_pairs else 0.38
            except Exception:
                behavior_threshold = 0.38
        behavior_threshold = float(behavior_threshold if behavior_threshold is not None else 0.38)
        statistical_embedding_score = self.analyzer.embedding_similarity(points, template.get("behavior_embedding") or {})
        cluster_result = self.analyzer.cluster_embedding_similarity(points, template.get("behavior_clusters") or [])
        cluster_embedding_score = float(cluster_result.get("score", 0.50))
        statistical_embedding_score = float(max(statistical_embedding_score, cluster_embedding_score))
        siamese_model = template.get("siamese_model") or {}
        siamese_enabled = bool(siamese_model.get("enabled"))
        siamese_score = self.analyzer.siamese_similarity(points, patterns, siamese_model) if siamese_enabled else statistical_embedding_score
        siamese_threshold = float(template.get("siamese_threshold", siamese_model.get("threshold", 0.43)))
        embedding_score = float(siamese_score if siamese_enabled else statistical_embedding_score)
        embedding_threshold = float(siamese_threshold if siamese_enabled else template.get("embedding_threshold", max(0.36, behavior_threshold * 0.92)))
        embedding_ok = embedding_score >= embedding_threshold
        ml_result = self.analyzer.one_class_svm_result(points, template.get("ml_model") or {})
        ml_enabled = bool(ml_result.get("enabled"))
        ml_score = float(ml_result.get("score", 0.50))
        ml_passed = bool(ml_result.get("passed", True))
        excellent_threshold = float(thresholds.get("excellent", 0.70))
        skilled_band_limit = max(excellent_threshold + 0.02, acceptable + 0.10)
        skilled_behavior_floor = max(behavior_threshold, 0.56)
        skilled_embedding_floor = max(embedding_threshold, 0.41)
        low_pattern_embedding_floor = max(skilled_embedding_floor, 0.48)
        low_pattern_risk = (
            acceptable <= score < max(0.65, acceptable + 0.04) and
            embedding_score < low_pattern_embedding_floor
        )
        strong_behavior_rescue = (
            score >= 0.68 and
            behavior_score >= 0.62 and
            embedding_score >= 0.30
        )
        high_pattern_rescue = (
            score >= 0.72 and
            behavior_score >= 0.57 and
            embedding_score >= 0.38
        )
        usable_genuine_rescue = (
            score >= 0.655 and
            behavior_score >= 0.585 and
            embedding_score >= 0.18
        )
        ml_rescue = (
            ml_enabled and
            ml_passed and
            ml_score >= 0.72 and
            score >= max(0.60, acceptable - 0.02) and
            behavior_score >= max(0.52, behavior_threshold)
        )
        pattern_vote = score >= acceptable
        behavior_vote_threshold = max(behavior_threshold, 0.62)
        embedding_vote_threshold = max(embedding_threshold, 0.43)
        behavior_vote = behavior_score >= behavior_vote_threshold
        embedding_vote = embedding_score >= embedding_vote_threshold
        ml_vote = ml_passed if ml_enabled else False
        vote_count = int(pattern_vote) + int(behavior_vote) + int(embedding_vote) + int(ml_vote)
        pattern_floor_ok = score >= max(0.575, acceptable - 0.03)
        two_of_three_ok = pattern_floor_ok and (
            vote_count >= (3 if ml_enabled else 2)
        )
        near_siamese_threshold = max(0.75, embedding_threshold - 0.015)
        strict_siamese_ok = bool(
            siamese_enabled and
            pattern_vote and
            behavior_vote and
            embedding_score >= near_siamese_threshold
        )
        trusted_genuine_rescue = bool(
            siamese_enabled and
            pattern_vote and
            score >= excellent_threshold and
            behavior_score >= 0.50 and
            embedding_score >= 0.90
        )
        skilled_mimic_risk = (
            acceptable <= score < skilled_band_limit and
            (behavior_score < skilled_behavior_floor or embedding_score < skilled_embedding_floor) and
            not strong_behavior_rescue and
            not high_pattern_rescue and
            not usable_genuine_rescue and
            not ml_rescue and
            not strict_siamese_ok and
            not trusted_genuine_rescue
        ) or low_pattern_risk or (
            ml_enabled and
            not ml_passed and
            acceptable <= score < skilled_band_limit
        )
        behavior_ok = (
            behavior_score >= behavior_threshold and
            (embedding_ok or strict_siamese_ok or trusted_genuine_rescue or strong_behavior_rescue or high_pattern_rescue or usable_genuine_rescue or ml_rescue or two_of_three_ok) and
            not skilled_mimic_risk
        )

        direct_biometric_ok = (
            strict_siamese_ok or trusted_genuine_rescue
            if siamese_enabled
            else two_of_three_ok and behavior_ok
        )

        if direct_biometric_ok:
            if score >= excellent_threshold:
                status = "EXCELLENT"
            elif vote_count == 2:
                status = "TWO_OF_THREE"
            elif score >= float(thresholds.get("good", 0.55)):
                status = "GOOD"
            else:
                status = "ACCEPTABLE"
        elif skilled_mimic_risk:
            status = "SKILLED_MIMIC_RISK"
        elif score >= acceptable and behavior_ok:
            status = "BIOSIG_REVIEW"
        elif score >= acceptable and not behavior_ok:
            status = "BEHAVIOR_MISMATCH"
        else:
            status = "REJECTED"

        return {
            "verified": direct_biometric_ok,
            "step_up_required": False,
            "score": score,
            "status": status,
            "threshold": acceptable,
            "behavior_score": behavior_score,
            "behavior_threshold": behavior_threshold,
            "embedding_score": embedding_score,
            "embedding_threshold": embedding_threshold,
            "statistical_embedding_score": statistical_embedding_score,
            "siamese_score": float(siamese_score),
            "siamese_threshold": siamese_threshold,
            "siamese_enabled": siamese_enabled,
            "embedding_ok": embedding_ok,
            "pattern_vote": pattern_vote,
            "behavior_vote": behavior_vote,
            "embedding_vote": embedding_vote,
            "ml_enabled": ml_enabled,
            "ml_score": ml_score,
            "ml_passed": ml_passed,
            "ml_vote": ml_vote,
            "ml_result": ml_result,
            "vote_count": vote_count,
            "behavior_vote_threshold": behavior_vote_threshold,
            "embedding_vote_threshold": embedding_vote_threshold,
            "pattern_floor_ok": pattern_floor_ok,
            "two_of_three_ok": two_of_three_ok,
            "strict_siamese_ok": strict_siamese_ok,
            "trusted_genuine_rescue": trusted_genuine_rescue,
            "near_siamese_threshold": near_siamese_threshold,
            "strong_behavior_rescue": strong_behavior_rescue,
            "high_pattern_rescue": high_pattern_rescue,
            "usable_genuine_rescue": usable_genuine_rescue,
            "ml_rescue": ml_rescue,
            "skilled_mimic_risk": skilled_mimic_risk,
            "skilled_behavior_floor": skilled_behavior_floor,
            "skilled_embedding_floor": skilled_embedding_floor,
            "low_pattern_risk": low_pattern_risk,
            "low_pattern_embedding_floor": low_pattern_embedding_floor,
            "cluster_embedding_score": cluster_embedding_score,
            "matched_cluster": cluster_result.get("cluster_id"),
            "cluster_count": cluster_result.get("cluster_count", 0),
            "behavior_best_score": behavior_best,
            "behavior_ok": behavior_ok,
            "best_score": best,
            "avg_top_score": avg_top,
            "pattern_count": len(patterns),
            "quality": quality,
            "message": (
                "Pattern is close, but behavior and embedding indicate possible imitation."
                if skilled_mimic_risk else
                "Drawing behavior differs from the enrolled user." if score >= acceptable and not behavior_ok else ""
            ),
        }

    def _adaptive_candidate_gate(self, points: List[Dict[str, float]], result: Dict[str, Any], quality: Dict[str, Any]) -> Dict[str, Any]:
        score = float(result.get("score", 0.0))
        behavior_score = float(result.get("behavior_score", 0.0))
        embedding_score = float(result.get("embedding_score", 0.0))
        threshold = float(result.get("threshold", 0.0))
        behavior_threshold = float(result.get("behavior_threshold", 0.0))
        embedding_threshold = float(result.get("embedding_threshold", 0.0))
        vote_count = int(result.get("vote_count", 0) or 0)
        reasons = []
        if not result.get("verified"):
            reasons.append("verification_failed")
        if result.get("skilled_mimic_risk") or result.get("low_pattern_risk"):
            reasons.append("mimic_or_low_pattern_risk")
        if str(result.get("status", "")).upper() in {"TWO_OF_THREE", "BIOSIG_REVIEW", "BEHAVIOR_MISMATCH"}:
            reasons.append("not_high_confidence_status")
        if vote_count < 3:
            reasons.append("all_three_votes_required")
        if score < max(0.78, threshold + 0.12):
            reasons.append("pattern_score_not_strong_enough")
        if behavior_score < max(0.65, behavior_threshold + 0.12):
            reasons.append("behavior_score_not_strong_enough")
        if embedding_score < max(0.55, embedding_threshold + 0.12):
            reasons.append("embedding_score_not_strong_enough")
        if not quality.get("ok") or float(quality.get("score", 0.0)) < 0.55:
            reasons.append("quality_gate_failed")

        template = self.load_template()
        statistical_embedding = self.analyzer.embedding_similarity(points, template.get("behavior_embedding") or {})
        cluster = self.analyzer.cluster_embedding_similarity(points, template.get("behavior_clusters") or [])
        if statistical_embedding < 0.48 and float(cluster.get("score", 0.0)) < 0.48:
            reasons.append("too_far_from_behavior_template")

        return {
            "accepted": not reasons,
            "reasons": reasons,
            "scores": {
                "pattern": score,
                "behavior": behavior_score,
                "embedding": embedding_score,
                "statistical_embedding": float(statistical_embedding),
                "cluster_embedding": float(cluster.get("score", 0.0)),
                "quality": float(quality.get("score", 0.0)),
            },
        }

    def _snapshot_adaptive_version(self, state: Dict[str, Any], patterns: List[PatternData], template: Dict[str, Any], reason: str) -> int:
        version = self._next_adaptive_version(state)
        versions = list(state.get("versions") or [])
        versions.append({
            "version": version,
            "created_at": datetime.now().isoformat(),
            "reason": reason,
            "pattern_count_before": len(patterns),
            "template_consistency_before": float(template.get("consistency") or 0.0),
            "patterns_before": [asdict(p) for p in patterns],
            "template_before": template,
            "rolled_back": False,
        })
        state["versions"] = versions[-12:]
        return version

    def _restore_adaptive_version(self, version_record: Dict[str, Any], reason: str) -> None:
        restored_patterns = [PatternData(**item) for item in version_record.get("patterns_before", [])]
        self.save_patterns(restored_patterns)
        template_before = dict(version_record.get("template_before") or {})
        if template_before:
            _write_json_file(self.template_file, self.user_id, template_before)
        state = self.load_adaptive_state()
        versions = list(state.get("versions") or [])
        for item in versions:
            if item.get("version") == version_record.get("version"):
                item["rolled_back"] = True
                item["rollback_at"] = datetime.now().isoformat()
                item["rollback_reason"] = reason
        state["versions"] = versions
        self.save_adaptive_state(state)

    def rollback_adaptive_update(self, version: Optional[int] = None, reason: str = "manual_rollback") -> bool:
        state = self.load_adaptive_state()
        versions = [v for v in state.get("versions") or [] if not v.get("rolled_back")]
        if not versions:
            return False
        record = None
        if version is not None:
            for item in versions:
                if int(item.get("version", 0) or 0) == int(version):
                    record = item
                    break
        else:
            record = versions[-1]
        if not record:
            return False
        self._restore_adaptive_version(record, reason)
        return True

    def adaptive_update(self, points: List[Dict[str, float]], result: Dict[str, Any], max_patterns: int = 35, retrain_after: int = 3) -> Dict[str, Any]:
        quality = self.analyzer.quality_report(points)
        gate = self._adaptive_candidate_gate(points, result, quality)
        state = self.load_adaptive_state()
        if not gate.get("accepted"):
            state["last_rejected_candidate"] = {
                "timestamp": datetime.now().isoformat(),
                "reasons": gate.get("reasons", []),
                "scores": gate.get("scores", {}),
            }
            self.save_adaptive_state(state)
            return {
                "updated": False,
                "queued": False,
                "reason": "candidate_rejected",
                "reasons": gate.get("reasons", []),
                "pending": len(state.get("pending_trusted_samples") or []),
            }

        pending = list(state.get("pending_trusted_samples") or [])
        pending.append({
            "timestamp": datetime.now().isoformat(),
            "points": points,
            "duration_ms": float(self.analyzer._duration_ms(points)),
            "point_count": len(points),
            "quality_score": float(quality.get("score", 0.0)),
            "trusted_score": float(result.get("score", 0.0)),
            "behavior_score": float(result.get("behavior_score", 0.0)),
            "embedding_score": float(result.get("embedding_score", 0.0)),
            "status": str(result.get("status", "")),
            "gate": gate,
        })
        state["pending_trusted_samples"] = pending[-retrain_after:]
        if len(state["pending_trusted_samples"]) < retrain_after:
            self.save_adaptive_state(state)
            return {
                "updated": False,
                "queued": True,
                "reason": "trusted_sample_queued",
                "pending": len(state["pending_trusted_samples"]),
                "required": retrain_after,
            }

        patterns = self.load_patterns()
        template_before = self.load_template()
        version = self._snapshot_adaptive_version(state, patterns, template_before, "automatic_retraining_after_trusted_samples")
        new_patterns = list(patterns)
        for sample in state["pending_trusted_samples"]:
            new_patterns.append(PatternData(
                pattern_id=len(new_patterns) + 1,
                timestamp=sample.get("timestamp") or datetime.now().isoformat(),
                total_duration_ms=float(sample.get("duration_ms", 0.0)),
                point_count=int(sample.get("point_count", len(sample.get("points", [])))),
                points=sample.get("points") or [],
                quality_score=float(sample.get("quality_score", 0.0)),
                similarity_score=float(sample.get("trusted_score", 0.0)),
                source="adaptive",
                adaptive_version=version,
                trusted_score=float(sample.get("trusted_score", 0.0)),
            ))

        if len(new_patterns) > max_patterns:
            protected = [p for p in new_patterns if (p.source or "enrollment") == "enrollment"][:20]
            adaptive = [p for p in new_patterns if (p.source or "") == "adaptive"]
            adaptive = adaptive[-max(0, max_patterns - len(protected)):]
            new_patterns = protected + adaptive
        for new_id, item in enumerate(new_patterns, start=1):
            item.pattern_id = new_id

        old_consistency = float(template_before.get("consistency") or 0.0)
        self.save_patterns(new_patterns)
        new_template = self.build_template()
        new_consistency = float(new_template.get("consistency") or 0.0)
        drift = self.adaptive_learning_summary(new_patterns, new_template)
        state = self.load_adaptive_state()
        state["drift_history"] = (state.get("drift_history") or [])[-24:] + [{
            "timestamp": datetime.now().isoformat(),
            "version": version,
            "drift_status": drift.get("drift_status"),
            "drift_score": drift.get("drift_score"),
            "consistency_before": old_consistency,
            "consistency_after": new_consistency,
        }]

        if new_consistency + 0.08 < old_consistency or drift.get("drift_status") == "rollback_recommended":
            record = None
            for item in state.get("versions") or []:
                if item.get("version") == version:
                    record = item
                    break
            if record:
                self._restore_adaptive_version(record, "automatic_rollback_failed_drift_check")
            state = self.load_adaptive_state()
            state["pending_trusted_samples"] = []
            self.save_adaptive_state(state)
            return {
                "updated": False,
                "queued": False,
                "rolled_back": True,
                "reason": "drift_or_consistency_failed",
                "version": version,
                "drift": drift,
            }

        state["pending_trusted_samples"] = []
        versions = list(state.get("versions") or [])
        for item in versions:
            if item.get("version") == version:
                item["pattern_count_after"] = len(new_patterns)
                item["template_consistency_after"] = new_consistency
                item["drift"] = drift
                item["committed"] = True
        state["versions"] = versions
        self.save_adaptive_state(state)
        return {
            "updated": True,
            "queued": False,
            "version": version,
            "added_samples": retrain_after,
            "pattern_count": len(new_patterns),
            "drift": drift,
        }
