import pandas as pd
import numpy as np
import pickle
import os
import json
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

def optimize_ultimate():
    print("Loading Clean Data...")
    df = pd.read_csv("data/heart_clean.csv")
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Matching baseline split for fair comparison
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training on {len(X_train)} samples. Testing on {len(X_test)} samples.")
    
    # --- 1. Hyperparameter Tuning for Individual Models ---
    
    print("\n--- Tuning Random Forest ---")
    rf_params = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    }
    # Using GridSearchCV for more exhaustive search on key params
    rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, n_jobs=-1)
    rf_grid.fit(X_train_scaled, y_train)
    rf_best = rf_grid.best_estimator_
    print(f"Best RF Params: {rf_grid.best_params_}")
    
    print("\n--- Tuning XGBoost ---")
    xgb_params = {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'use_label_encoder': [False],
        'eval_metric': ['logloss']
    }
    xgb_grid = RandomizedSearchCV(XGBClassifier(random_state=42), xgb_params, n_iter=10, cv=5, n_jobs=-1, random_state=42)
    xgb_grid.fit(X_train_scaled, y_train)
    xgb_best = xgb_grid.best_estimator_
    print(f"Best XGB Params: {xgb_grid.best_params_}")
    
    print("\n--- Tuning Gradient Boosting ---")
    gb_params = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    gb_grid = RandomizedSearchCV(GradientBoostingClassifier(random_state=42), gb_params, n_iter=5, cv=5, n_jobs=-1, random_state=42)
    gb_grid.fit(X_train_scaled, y_train)
    gb_best = gb_grid.best_estimator_
    
    # Other models with standard robust params
    lr_model = LogisticRegression(C=1.0, solver='liblinear', random_state=42)
    svm_model = SVC(kernel='linear', probability=True, C=1.0, random_state=42)
    knn_model = KNeighborsClassifier(n_neighbors=7)
    
    # --- 2. Create Voting Ensemble ---
    
    print("\n--- Building Voting Ensemble ---")
    estimators = [
        ('rf', rf_best),
        ('xgb', xgb_best),
        ('gb', gb_best),
        ('lr', lr_model),
        ('svm', svm_model),
        ('knn', knn_model)
    ]
    
    voting_clf = VotingClassifier(estimators=estimators, voting='soft')
    voting_clf.fit(X_train_scaled, y_train)
    
    # --- 3. Evaluation ---
    
    print("\n--- Evaluation Results ---")
    models_to_eval = {
        "Random Forest (Tuned)": rf_best,
        "XGBoost (Tuned)": xgb_best,
        "Gradient Boosting (Tuned)": gb_best,
        "Voting Ensemble": voting_clf
    }
    
    best_acc = 0
    best_model = None
    best_name = ""
    
    for name, model in models_to_eval.items():
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"{name}: {acc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name
            
    print(f"\nCHAMPION MODEL: {best_name} with Accuracy: {best_acc:.4f}")
    
    # --- 4. Save Artifacts ---
    
    os.makedirs("models", exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
        
    with open("models/metrics.json", "w") as f:
        json.dump({
            "accuracy": best_acc, 
            "model_type": best_name,
            "best_rf_params": rf_grid.best_params_,
            "best_xgb_params": xgb_grid.best_params_
        }, f, indent=4)
        
    print(f"Model and Scaler saved to 'models/'")

if __name__ == "__main__":
    optimize_ultimate()
