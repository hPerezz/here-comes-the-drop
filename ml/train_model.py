"""Train drop detection model."""

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from dataset_builder import DatasetBuilder, prepare_features_for_training


def train_drop_detector(
    model_type: str = "random_forest",
    lookahead: float = 2.0,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Train a drop detection model.

    Args:
        model_type: "random_forest" or "gradient_boosting"
        lookahead: Seconds before drop to predict
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
    """
    print("=" * 60)
    print("DROP DETECTION MODEL TRAINING")
    print("=" * 60)

    # Build dataset
    print("\n[1/5] Building dataset...")
    builder = DatasetBuilder(lookahead_seconds=lookahead)
    dataset = builder.build_full_dataset()

    # Prepare features
    print("\n[2/5] Preparing features...")
    X, y = prepare_features_for_training(dataset, include_temporal=True, window_size=5)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Classes: 0=normal, 1=pre-drop, 2=drop")

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data (stratified to maintain class balance)
    print("\n[3/5] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Create model
    print(f"\n[4/5] Training {model_type} model...")
    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",  # Handle class imbalance
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    print("\n[5/5] Evaluating model...")
    y_pred = model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Normal", "Pre-Drop", "Drop"],
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Cross-validation score
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring="f1_weighted")
    print(f"\nCross-validation F1 (weighted): {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

    # Feature importance (for tree-based models)
    if hasattr(model, "feature_importances_"):
        feature_names = [c for c in dataset.columns if c not in ["time", "track", "label"]]
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        print("\nTop 10 Important Features:")
        for i in range(min(10, len(feature_names))):
            idx = indices[i]
            print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

    # Save model and scaler
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    model_path = output_dir / f"drop_detector_{model_type}.pkl"
    scaler_path = output_dir / "scaler.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nModel saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")

    return model, scaler


def train_binary_predictor(
    lookahead: float = 2.0,
    test_size: float = 0.2,
):
    """
    Train a simpler binary model: "drop coming soon" vs "no drop".

    This is better for real-time prediction where you just want
    to know if a drop is imminent.
    """
    print("=" * 60)
    print("BINARY DROP PREDICTOR TRAINING")
    print("=" * 60)

    # Build dataset
    builder = DatasetBuilder(lookahead_seconds=lookahead)
    dataset = builder.build_full_dataset()

    # Convert to binary: 0 = no drop coming, 1 = drop coming or happening
    dataset["binary_label"] = (dataset["label"] > 0).astype(int)

    X, _ = prepare_features_for_training(dataset, include_temporal=True)
    y = dataset["binary_label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nBinary Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["No Drop", "Drop Coming"],
    ))

    # Save
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "binary_drop_predictor.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(output_dir / "binary_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print(f"\nBinary model saved to: {output_dir / 'binary_drop_predictor.pkl'}")

    return model, scaler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train drop detection model")
    parser.add_argument(
        "--model", type=str, default="random_forest",
        choices=["random_forest", "gradient_boosting"],
        help="Model type to train",
    )
    parser.add_argument(
        "--lookahead", type=float, default=2.0,
        help="Seconds before drop to start predicting (default: 2.0)",
    )
    parser.add_argument(
        "--binary", action="store_true",
        help="Train binary predictor instead of 3-class",
    )

    args = parser.parse_args()

    if args.binary:
        train_binary_predictor(lookahead=args.lookahead)
    else:
        train_drop_detector(model_type=args.model, lookahead=args.lookahead)
