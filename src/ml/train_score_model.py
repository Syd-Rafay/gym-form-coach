"""Model training pipeline for Architecture 1: Post-Rep Quality Score Regressor.

Generates synthetic training dataset, trains a non-linear regression model,
evaluates precision on held-out test data, and saves the trained model artifact.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

from .scorer import RepTier
from .synthetic_generator import SyntheticRepGenerator


FEATURE_COLUMNS = [
    "minimum_angle",
    "range_of_motion",
    "concentric_duration",
    "eccentric_duration",
    "peak_duration",
    "max_upper_arm_dev",
    "max_elbow_dev",
    "max_torso_dev",
    "max_wrist_lateral_dev",
]


def train_score_model(
    num_samples: int = 2000,
    output_model_path: str = "models/curl_score_model.joblib",
    output_data_path: str = "data/synthetic_curl_reps.csv",
) -> None:
    """Execute complete dataset generation, model training, and diagnostic evaluation."""
    print("\n=======================================================")
    print(" 🏋️‍♂️ GYM FORM COACH: ARCHITECTURE 1 SCORE MODEL TRAINING")
    print("=======================================================\n")

    # 1. Synthesize dataset
    print(f"[STEP 1/5] Generating {num_samples} realistic simulated reps...")
    generator = SyntheticRepGenerator(seed=42)
    df = generator.generate_dataset(num_samples=num_samples)

    # Ensure output directories exist
    os.makedirs(os.path.dirname(output_data_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)

    df.to_csv(output_data_path, index=False)
    print(f" -> Saved synthetic dataset to: {output_data_path}")
    print(f" -> Archetype distribution:\n{df['tier'].value_counts().to_string()}\n")

    # 2. Train / Test Split
    print("[STEP 2/5] Splitting data into 80% Training Set and 20% Unseen Test Set...")
    X = df[FEATURE_COLUMNS]
    y = df["quality_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f" -> Training samples: {len(X_train)} reps")
    print(f" -> Testing samples:  {len(X_test)} reps\n")

    # 3. Model Training
    print("[STEP 3/5] Training Gradient Boosted Form Scoring Regressor...")
    model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.08,
        max_depth=6,
        random_state=42,
    )
    model.fit(X_train, y_train)
    print(" -> Model training completed successfully!\n")

    # 4. Evaluation on Held-Out Test Set
    print("[STEP 4/5] Evaluating performance on held-out test data...")
    y_pred = model.predict(X_test)
    y_pred_clamped = np.clip(y_pred, 0.0, 100.0)

    mae = mean_absolute_error(y_test, y_pred_clamped)
    r2 = r2_score(y_test, y_pred_clamped)

    # Calculate Tier-level Classification Accuracy
    true_tiers = [RepTier.from_score(s).value for s in y_test]
    pred_tiers = [RepTier.from_score(s).value for s in y_pred_clamped]
    tier_accuracy = np.mean(np.array(true_tiers) == np.array(pred_tiers)) * 100.0

    print("-------------------------------------------------------")
    print(" 📊 MODEL DIAGNOSTIC RESULTS")
    print("-------------------------------------------------------")
    print(f" Mean Absolute Error (MAE):    ±{mae:.2f} points (out of 100)")
    print(f" R² Determination Score:       {r2 * 100:.2f}% explained variance")
    print(f" Tier Placement Accuracy:      {tier_accuracy:.1f}% exact match")
    print("-------------------------------------------------------\n")

    # Feature Importance analysis
    print("[STEP 5/5] Analyzing which movement factors the AI relies on most...")
    perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
    sorted_idx = perm.importances_mean.argsort()[::-1]

    print(" Movement Fault Priority (Feature Importance):")
    for rank, idx in enumerate(sorted_idx, 1):
        feat = FEATURE_COLUMNS[idx]
        imp = perm.importances_mean[idx]
        print(f"   #{rank:02d} {feat:<24} : {imp:.4f}")

    # Save model artifact
    joblib.dump(model, output_model_path)
    print(f"\n -> Saved trained model to: {output_model_path}")

    # Sample demo predictions
    print("\n-------------------------------------------------------")
    print(" 🎯 SAMPLE LIVE PREDICTIONS ON TEST DATA")
    print("-------------------------------------------------------")
    test_indices = [0, 15, 30, 45, 60]
    for i in test_indices:
        sample_x = X_test.iloc[i : i + 1]
        actual_score = y_test.iloc[i]
        predicted_score = float(model.predict(sample_x)[0])
        actual_tier = RepTier.from_score(actual_score).value
        predicted_tier = RepTier.from_score(predicted_score).value

        print(
            f" Rep sample {i:02d} | Actual: {actual_score:5.1f} ({actual_tier:<9}) "
            f"| AI Predicted: {predicted_score:5.1f} ({predicted_tier:<9}) "
            f"| Diff: {abs(actual_score - predicted_score):.1f} pts"
        )
    print("=======================================================\n")


if __name__ == "__main__":
    train_score_model()
