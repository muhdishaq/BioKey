import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton,
    QProgressBar, QTextEdit, QSlider, QMessageBox, QHBoxLayout
)
from PyQt6.QtCore import Qt, QTimer

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_curve, auc,
    classification_report, roc_auc_score
)
from scipy.spatial.distance import euclidean

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

try:
    import config
except ImportError:
    print("Error: config.py not found.")
    sys.exit(1)


# ============================================================================
# SIGMOID  (same as guard.py — applied once at inference)
# ============================================================================

SIGMOID_K = 30
SIGMOID_M = 0.85

def sigmoid(x, k=SIGMOID_K, m=SIGMOID_M):
    return 1. / (1. + np.exp(-k * (x - m)))


# ============================================================================
# EER CALCULATION
# ============================================================================

def compute_eer(y_true, y_score):
    """Return (eer_value, eer_threshold)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1. - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    eer = float((fpr[idx] + fnr[idx]) / 2.)
    thr = float(thresholds[idx])
    return eer, thr


# ============================================================================
# PYQT6 GUI
# ============================================================================

class ModelTrainerApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BioKey Intelligence Trainer v4.1")
        self.setFixedSize(750, 880)
        self.setStyleSheet("background-color: #ffffff;")
        self._setup_ui()

    def _setup_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(30, 30, 30, 30)
        lay.setSpacing(15)

        title = QLabel("BioKey Hybrid Trio Trainer")
        title.setStyleSheet("font-size: 22px; font-weight: bold; color: #0f172a;")
        lay.addWidget(title)

        sub = QLabel("XGBoost (primary) + Random Forest + One-Class SVM")
        sub.setStyleSheet("font-size: 13px; color: #64748b;")
        lay.addWidget(sub)

        thresh_label = QLabel("EER threshold (set automatically after training):")
        thresh_label.setStyleSheet("font-weight: bold; color: #1e293b; margin-top: 8px;")
        lay.addWidget(thresh_label)

        slider_row = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(10, 99)
        default_t = int(getattr(config, 'TRUST_THRESHOLD_HIGH', 0.75) * 100)
        self.slider.setValue(default_t)
        slider_row.addWidget(self.slider)
        self.lbl_thresh = QLabel(f"{self.slider.value()/100:.2f}")
        self.lbl_thresh.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thresh.setStyleSheet("font-weight: bold; color: #3b82f6; min-width: 40px;")
        slider_row.addWidget(self.lbl_thresh)
        lay.addLayout(slider_row)
        self.slider.valueChanged.connect(lambda v: self.lbl_thresh.setText(f"{v/100:.2f}"))

        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("color: #3b82f6; font-weight: bold; font-size: 13px;")
        lay.addWidget(self.status_label)

        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setStyleSheet(
            "background: #f8fafc; font-family: Consolas; font-size: 11px; "
            "border: 1px solid #e2e8f0;"
        )
        lay.addWidget(self.info_text)

        self.progress = QProgressBar()
        self.progress.setStyleSheet(
            "QProgressBar { border: 1px solid #e2e8f0; border-radius: 5px; text-align: center; }"
            "QProgressBar::chunk { background: #10b981; }"
        )
        lay.addWidget(self.progress)

        self.btn_train = QPushButton("Train Hybrid Trio (XGBoost + RF + OCSVM)")
        self.btn_train.setStyleSheet(
            "QPushButton { background: #0f172a; color: white; padding: 14px; "
            "font-weight: bold; border-radius: 8px; font-size: 13px; }"
            "QPushButton:hover { background: #1e293b; }"
            "QPushButton:disabled { background: #94a3b8; }"
        )
        self.btn_train.clicked.connect(self.start_training)
        lay.addWidget(self.btn_train)
        lay.addStretch()

    def log(self, msg):
        self.info_text.append(f" {msg}")
        self.info_text.ensureCursorVisible()

    def start_training(self):
        input_file = config.SIGNATURE_DIR / 'biometric_features_final.csv'
        if not input_file.exists():
            QMessageBox.critical(
                self, "Missing data",
                f"Run processor.py first.\nExpected: {input_file}"
            )
            return
        self.btn_train.setEnabled(False)
        self.status_label.setText("Status: Training...")
        self.progress.setRange(0, 0)
        QTimer.singleShot(100, self.run_training)

    def run_training(self):
        try:
            self._execute_training()
        except Exception as e:
            import traceback
            self.log(f"Error: {e}")
            self.log(traceback.format_exc())
            self._finish(False)

    # =========================================================================
    # CORE TRAINING LOGIC
    # =========================================================================

    def _execute_training(self):
        input_file = config.SIGNATURE_DIR / 'biometric_features_final.csv'

        # ── 1. Load data ──
        self.log("Loading features...")
        df = pd.read_csv(input_file).replace([np.inf, -np.inf], np.nan).dropna()

        if 'Legitimate' not in df['user_type'].values:
            self.log("Error: no Legitimate samples found.")
            self._finish(False); return
        if 'Imposter' not in df['user_type'].values:
            self.log("Error: no Imposter samples found.")
            self._finish(False); return

        df['target'] = df['user_type'].map({'Legitimate': 1, 'Imposter': 0})
        df = df.dropna(subset=['target'])

        legit_n    = int((df['target'] == 1).sum())
        imposter_n = int((df['target'] == 0).sum())
        self.log(f"   Legitimate: {legit_n}")
        self.log(f"   Imposter  : {imposter_n}")
        self.log(f"   Total     : {len(df)}")

        # ── 2. Determine feature columns ──
        pipeline_feats_path = getattr(config, 'PIPELINE_FEATURES_PATH', None)
        if pipeline_feats_path and Path(pipeline_feats_path).exists():
            feature_cols = joblib.load(pipeline_feats_path)
            feature_cols = [f for f in feature_cols if f in df.columns]
            self.log(f"   Feature source: pipeline selected ({len(feature_cols)} features)")
        else:
            feature_cols = [
                c for c in getattr(config, 'FEATURE_COLUMNS', [])
                if c in df.columns
            ]
            if not feature_cols:
                # Fallback: all numeric non-metadata columns
                meta = {'user_name', 'user_type', 'target'}
                feature_cols = [
                    c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in meta
                ]
            self.log(f"   Feature source: config / auto ({len(feature_cols)} features)")

        if not feature_cols:
            self.log("Error: no usable feature columns."); self._finish(False); return

        X = df[feature_cols]
        y = df['target'].values

        # ── 3. User signature (mean legit profile) ──
        user_signature = X[y == 1].mean().values
        self.log("User signature profile created.")

        # ── 4. Split & scale ──
        self.log("Splitting 75/25 (stratified)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        scaler         = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # ── 5. One-Class SVM ──
        contamination = imposter_n / (legit_n + imposter_n)
        nu_val        = min(0.15, max(0.01, contamination * 1.2))
        self.log(f"Training OCSVM (nu={nu_val:.3f})...")
        oc_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=nu_val)
        oc_svm.fit(X_train_scaled[y_train == 1])

        # ── 6. XGBoost + RF ensemble ──
        self.log("Training XGBoost (primary)...")
        scale_pos = imposter_n / legit_n if legit_n > 0 else 1.
        xgb_clf = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            scale_pos_weight=scale_pos,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

        self.log("Training Random Forest (secondary)...")
        rf_clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight='balanced',
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )

        # XGBoost gets 3× the weight — matches pipeline.py v3 findings
        self.log("Building Ensemble (XGB weight=3, RF weight=1)...")
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb_clf), ('rf', rf_clf)],
            voting='soft',
            weights=[3, 1]
        )
        ensemble.fit(X_train_scaled, y_train)

        # ── 7. Evaluate ──
        self.log("Evaluating...")
        y_probs = ensemble.predict_proba(X_test_scaled)[:, 1]

        # EER on raw probs (not sigmoid — sigmoid is applied in guard.py)
        eer_val, eer_thr = compute_eer(y_test, y_probs)

        # Validate threshold
        if np.isnan(eer_thr) or not (0.05 < eer_thr < 0.95):
            self.log(f"   EER threshold {eer_thr:.3f} out of range — using 0.50")
            eer_thr = 0.50

        y_pred = (y_probs >= eer_thr).astype(int)
        acc    = accuracy_score(y_test, y_pred)
        cm     = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2,2) else (0,0,0,0)
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0.

        # AUC
        try:
            roc_auc = roc_auc_score(y_test, y_probs)
        except Exception:
            roc_auc = float('nan')

        # 5-fold CV
        cv_scores = cross_val_score(
            ensemble, X_train_scaled, y_train,
            cv=StratifiedKFold(5, shuffle=True, random_state=42),
            scoring='roc_auc'
        )

        # Update slider to EER threshold
        self.slider.setValue(int(eer_thr * 100))

        # ── 8. Save bundle ──
        bundle = {
            'model'         : ensemble,
            'xgb'           : xgb_clf,
            'rf'            : rf_clf,
            'oc_svm'        : oc_svm,
            'scaler'        : scaler,
            'features'      : feature_cols,
            'threshold'     : eer_thr,
            'user_signature': user_signature,
            'sigmoid_k'     : SIGMOID_K,
            'sigmoid_m'     : SIGMOID_M,
            'eer_value'     : eer_val,
            'cv_mean'       : float(cv_scores.mean()),
            'cv_std'        : float(cv_scores.std()),
            'roc_auc'       : roc_auc,
            'far'           : far,
            'frr'           : frr,
        }
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, config.MODEL_BUNDLE_PATH)

        # ── 9. Print results ──
        self.log("=" * 48)
        self.log("TRAINING RESULTS")
        self.log("=" * 48)
        self.log(f"  Accuracy         : {acc:.2%}")
        self.log(f"  EER              : {eer_val:.2%}")
        self.log(f"  EER threshold    : {eer_thr:.4f}")
        self.log(f"  FAR @ EER        : {far:.2%}")
        self.log(f"  FRR @ EER        : {frr:.2%}")
        self.log(f"  ROC-AUC          : {roc_auc:.4f}")
        self.log(f"  CV ROC-AUC       : {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
        self.log("-" * 48)
        self.log(f"  Saved: {config.MODEL_BUNDLE_PATH}")
        self.log("=" * 48)

        self._finish(True)

        # Show plots
        self._show_results(
            y_test, y_pred, y_probs,
            oc_svm, X_test_scaled, user_signature,
            X_test, feature_cols,
            eer_thr, eer_val
        )

    def _finish(self, success: bool):
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if success else 0)
        if success:
            self.status_label.setText("Training complete")
            self.status_label.setStyleSheet("color: #10b981; font-weight: bold; font-size: 13px;")
        else:
            self.status_label.setText("Training failed")
            self.status_label.setStyleSheet("color: #ef4444; font-weight: bold; font-size: 13px;")
        self.btn_train.setEnabled(True)

    # =========================================================================
    # RESULTS VISUALISATION
    # =========================================================================

    def _show_results(self, y_true, y_pred, y_probs,
                      oc_svm, X_test_scaled, signature,
                      X_test_raw, feature_cols,
                      threshold, eer):
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle(
                f"BioKey Hybrid Trio — Security Audit  (EER: {eer:.2%}  |  Threshold: {threshold:.3f})",
                fontsize=14, color='#0f172a', fontweight='bold'
            )

            classes       = ['Imposter', 'Legitimate']
            legit_color   = '#10b981'
            imposter_color= '#ef4444'

            # 1 — Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                ax=axes[0, 0],
                xticklabels=classes, yticklabels=classes,
                annot_kws={'size': 14, 'weight': 'bold'}
            )
            axes[0, 0].set_title("Confusion Matrix", fontweight='bold')
            axes[0, 0].set_xlabel("Predicted"); axes[0, 0].set_ylabel("Actual")

            # 2 — OCSVM normalcy distribution
            oc_scores = oc_svm.decision_function(X_test_scaled)
            for label, color, name in [(1, legit_color, 'Legitimate'), (0, imposter_color, 'Imposter')]:
                mask = y_true == label
                if mask.any():
                    sns.kdeplot(oc_scores[mask], color=color, fill=True,
                                alpha=0.5, label=name, ax=axes[0, 1])
            axes[0, 1].axvline(0, color='gray', linestyle='--', alpha=0.5, label='decision boundary')
            axes[0, 1].set_title("OCSVM Normalcy Score", fontweight='bold')
            axes[0, 1].set_xlabel("Decision function"); axes[0, 1].legend()

            # 3 — Euclidean distance from signature
            try:
                raw_vals = X_test_raw.values if hasattr(X_test_raw, 'values') else X_test_raw
                dists    = np.array([euclidean(row, signature) for row in raw_vals])
                mask_fin = np.isfinite(dists)
                for label, color, name in [(1, legit_color, 'Legitimate'), (0, imposter_color, 'Imposter')]:
                    mask = (y_true == label) & mask_fin
                    if mask.any():
                        sns.histplot(dists[mask], color=color, label=name,
                                     kde=True, ax=axes[0, 2], bins=25,
                                     stat='density', alpha=0.5)
                axes[0, 2].set_title("Distance from Bio-Signature", fontweight='bold')
                axes[0, 2].set_xlabel("Euclidean distance"); axes[0, 2].legend()
            except Exception:
                axes[0, 2].set_visible(False)

            # 4 — Probability distribution with threshold
            for label, color, name in [(1, legit_color, 'Legitimate'), (0, imposter_color, 'Imposter')]:
                mask = y_true == label
                if mask.any():
                    sns.histplot(y_probs[mask], color=color, alpha=0.5,
                                 label=name, ax=axes[1, 0], bins=25, kde=True)
            axes[1, 0].axvline(threshold, color='black', linestyle='--', linewidth=2,
                               label=f'EER threshold: {threshold:.3f}')
            axes[1, 0].set_title("XGB Probability Distribution", fontweight='bold')
            axes[1, 0].set_xlabel("P(Legitimate)"); axes[1, 0].legend()

            # 5 — ROC curve
            fpr, tpr, _ = roc_curve(y_true, y_probs)
            roc_auc     = auc(fpr, tpr)
            axes[1, 1].plot(fpr, tpr, color='#3b82f6', linewidth=2,
                            label=f'ROC (AUC={roc_auc:.3f})')
            axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.3)
            axes[1, 1].plot([eer], [1 - eer], 'ro', markersize=8, label=f'EER={eer:.3f}')
            axes[1, 1].set_xlabel('FAR (False Positive Rate)')
            axes[1, 1].set_ylabel('1 - FRR (True Positive Rate)')
            axes[1, 1].set_title("ROC Curve", fontweight='bold')
            axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)

            # 6 — Classification report text
            axes[1, 2].axis('off')
            report = classification_report(y_true, y_pred,
                                           target_names=classes, output_dict=True)
            txt = "Classification Report\n" + "=" * 28 + "\n\n"
            for cls in classes:
                if cls in report:
                    r = report[cls]
                    txt += f"{cls}:\n"
                    txt += f"  Precision : {r['precision']:.3f}\n"
                    txt += f"  Recall    : {r['recall']:.3f}\n"
                    txt += f"  F1-Score  : {r['f1-score']:.3f}\n\n"
            txt += f"Accuracy   : {report['accuracy']:.3f}\n"
            txt += f"Macro F1   : {report['macro avg']['f1-score']:.3f}"
            axes[1, 2].text(
                0.05, 0.95, txt,
                transform=axes[1, 2].transAxes,
                fontsize=10, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='#f1f5f9', alpha=0.8)
            )
            axes[1, 2].set_title("Classification Report", fontweight='bold')

            plt.tight_layout(); plt.subplots_adjust(top=0.93)
            plt.show()

        except Exception as e:
            self.log(f"Plot error: {e}")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == '__main__':
    from PyQt6.QtWidgets import QApplication
    app     = QApplication(sys.argv)
    trainer = ModelTrainerApp()
    trainer.show()
    sys.exit(app.exec())