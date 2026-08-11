#!/usr/bin/env python
"""
Command line training script for Automated Credit Decision Engine
"""
import os
import sys

# Add root directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_trainer import train_and_evaluate

def main():
    print("=" * 60)
    print("AUTOMATED FINANCIAL CREDIT & LOAN DECISION ENGINE")
    print("Training Machine Learning Classification Models...")
    print("=" * 60)

    data_path = os.path.join('data', 'german_credit_data.csv')
    models_dir = 'models'

    results = train_and_evaluate(data_path=data_path, models_dir=models_dir)

    print("\n--- MODEL TRAINING SUMMARY ---")
    print(f"Selected Best Model: {results['best_model']}")
    print(f"ROC-AUC Score:      {results['metrics']['roc_auc']:.4f}")
    print(f"Accuracy:           {results['metrics']['accuracy']:.4f}")
    print(f"Precision:          {results['metrics']['precision']:.4f}")
    print(f"Recall:             {results['metrics']['recall']:.4f}")
    print(f"F1 Score:           {results['metrics']['f1_score']:.4f}")
    print("=" * 60)
    print("Model artifacts successfully saved to 'models/' directory.")

if __name__ == '__main__':
    main()
