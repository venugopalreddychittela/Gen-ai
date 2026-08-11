import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from src.data_preprocessing import load_and_preprocess_data

def train_and_evaluate(data_path='data/german_credit_data.csv', models_dir='models'):
    """
    Trains ML models, selects the top performer, evaluates metrics, and serializes artifacts.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    data = load_and_preprocess_data(data_path)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    feature_cols = data['feature_cols']

    candidates = {
        'RandomForest': RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight='balanced'),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42),
        'ExtraTrees': ExtraTreesClassifier(n_estimators=120, max_depth=8, random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42)
    }

    best_score = -1.0
    best_model_name = None
    best_model = None
    metrics_summary = {}

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1] if hasattr(clf, "predict_proba") else preds

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, probs)
        cm = confusion_matrix(y_test, preds).tolist()

        metrics_summary[name] = {
            'accuracy': round(acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1_score': round(f1, 4),
            'roc_auc': round(roc_auc, 4),
            'confusion_matrix': cm
        }

        # Select best model based on ROC-AUC score
        if roc_auc > best_score:
            best_score = roc_auc
            best_model_name = name
            best_model = clf

    # Calculate ROC Curve points for best model
    probs_best = best_model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, probs_best)
    roc_data = {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'thresholds': thresholds.tolist()
    }

    # Extract Feature Importances
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_.tolist()
    else:
        importances = np.abs(best_model.coef_[0]).tolist()

    feature_importance_dict = dict(zip(feature_cols, importances))
    sorted_importance = dict(sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True))

    final_metrics = {
        'best_model': best_model_name,
        'metrics': metrics_summary[best_model_name],
        'all_models': metrics_summary,
        'feature_importance': sorted_importance,
        'feature_cols': feature_cols,
        'roc_curve': roc_data
    }

    # Save artifacts
    joblib.dump(best_model, os.path.join(models_dir, 'loan_model.pkl'))
    joblib.dump(data['scaler'], os.path.join(models_dir, 'scaler.pkl'))
    joblib.dump(data['encoders'], os.path.join(models_dir, 'encoders.pkl'))

    with open(os.path.join(models_dir, 'model_metrics.json'), 'w') as f:
        json.dump(final_metrics, f, indent=4)

    print(f"Model Training Complete! Best Model: {best_model_name} (ROC-AUC: {best_score:.4f})")
    return final_metrics

if __name__ == '__main__':
    train_and_evaluate()
