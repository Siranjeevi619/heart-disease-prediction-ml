import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

def run_experiment():
    print("Loading data...")
    df = pd.read_csv("data/heart_clean.csv")
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nTuning Random Forest...")
    rf_params = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    }
    rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, n_jobs=-1)
    rf_grid.fit(X_train_scaled, y_train)
    
    rf_best = rf_grid.best_estimator_
    rf_acc = accuracy_score(y_test, rf_best.predict(X_test_scaled))
    print(f"Best Random Forest Accuracy: {rf_acc:.4f}")
    print(f"Best RF Params: {rf_grid.best_params_}")
    
    print("\nTraining Gradient Boosting...")
    gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    gb_model.fit(X_train_scaled, y_train)
    gb_acc = accuracy_score(y_test, gb_model.predict(X_test_scaled))
    print(f"Gradient Boosting Accuracy: {gb_acc:.4f}")
    
    if gb_acc > rf_acc:
        print("\nWinner: Gradient Boosting")
        best_model = gb_model
        best_acc = gb_acc
    else:
        print("\nWinner: Random Forest (Tuned)")
        best_model = rf_best
        best_acc = rf_acc
        
    os.makedirs("models", exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    import json
    with open("models/metrics.json", "w") as f:
        json.dump({"accuracy": best_acc}, f)
        
    print(f"Best model saved with Accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    run_experiment()
