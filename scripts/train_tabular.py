"""
Train tabular CVD models (Random Forest or XGBoost) on:
  - cardiac_failure_processed.csv  (target: cardio)
  - heart_processed.csv            (target: HeartDisease)

Usage:
  python scripts/train_tabular.py --dataset cardiac --out out/cardiac_rf.joblib
  python scripts/train_tabular.py --dataset heart   --out out/heart_rf.joblib --kind xgb
"""
import argparse
import os
import sys
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score

# Allow imports from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.features import load_cardiac_failure, load_heart_attack
from src.models import TabularModel
from src.evaluation import evaluate_classifier


DATASET_LOADERS = {
    "cardiac": (
        os.path.join(ROOT, "Datasets", "Cardiac Failure", "cardiac_failure_processed.csv"),
        load_cardiac_failure,
        ("Healthy", "CVD"),
    ),
    "heart": (
        os.path.join(ROOT, "Datasets", "Heart Attack", "heart_processed.csv"),
        load_heart_attack,
        ("No Disease", "Heart Disease"),
    ),
}


def main(args):
    if args.dataset not in DATASET_LOADERS:
        print(f"Unknown dataset '{args.dataset}'. Choose from {list(DATASET_LOADERS)}")
        sys.exit(1)

    data_path, loader_fn, target_names = DATASET_LOADERS[args.dataset]
    print(f"📂  Loading {args.dataset} dataset from: {data_path}")
    X, y = loader_fn(data_path)
    print(f"✅  Loaded: X={X.shape}, y={y.value_counts().to_dict()}")

    feature_names = list(X.columns)

    # Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build model
    print(f"\n🏋️  Training {args.kind.upper()} model …")
    model = TabularModel(kind=args.kind)
    model.fit(X_train, y_train, feature_names=feature_names)

    # 5-fold CV on training set
    cv_scores = cross_val_score(
        model.pipeline, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1
    )
    print(f"   5-fold CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Eval on held-out test set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    evaluate_classifier(y_test, y_pred, y_prob, target_names=target_names)

    # Feature importance
    fi = model.feature_importances_
    if fi is not None:
        top5 = sorted(zip(feature_names, fi), key=lambda x: -x[1])[:5]
        print("🔍  Top-5 feature importances:")
        for name, imp in top5:
            print(f"     {name:25s}  {imp:.4f}")

    # Save
    bundle = {
        "model": model,
        "feature_names": feature_names,
        "dataset": args.dataset,
        "target_names": target_names,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    joblib.dump(bundle, args.out)
    print(f"\n💾  Model saved to: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_LOADERS), default="cardiac")
    parser.add_argument("--kind", choices=["rf", "xgb"], default="rf")
    parser.add_argument("--out", default="out/model.joblib")
    main(parser.parse_args())
