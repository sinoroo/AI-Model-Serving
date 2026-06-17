"""Script to train and save sample ML models."""

import pickle
import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


def train_linear_model():
    """Train a simple linear regression model."""
    print("📚 선형 회귀 모델 학습 중...")
    
    # Generate sample training data
    X_train = np.array([
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [4, 5, 6],
        [5, 6, 7],
        [2, 4, 6],
        [3, 5, 7],
        [4, 6, 8],
        [1.5, 3.5, 5.5],
        [5.5, 6.5, 7.5]
    ])
    
    # Target values (sum of features + some noise)
    y_train = np.array([6, 9, 12, 15, 18, 12, 15, 18, 10.5, 19.5])
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Train scaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    print(f"✅ 모델 학습 완료")
    print(f"   계수(Coefficients): {model.coef_}")
    print(f"   절편(Intercept): {model.intercept_}")
    print(f"   학습 점수: {model.score(X_train, y_train):.4f}")
    
    return model, scaler


def train_random_forest_model():
    """Train a random forest model."""
    print("\n🌲 Random Forest 모델 학습 중...")
    
    # Generate sample training data
    X_train = np.array([
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [4, 5, 6],
        [5, 6, 7],
        [2, 4, 6],
        [3, 5, 7],
        [4, 6, 8],
        [1.5, 3.5, 5.5],
        [5.5, 6.5, 7.5],
        [2.5, 3.5, 4.5],
        [3.5, 4.5, 5.5]
    ])
    
    # Target values with some non-linearity
    y_train = np.array([6, 9, 12, 15, 18, 12, 15, 18, 10.5, 19.5, 11, 13.5])
    
    # Train model
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Train scaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    print(f"✅ 모델 학습 완료")
    print(f"   피처 중요도: {model.feature_importances_}")
    print(f"   학습 점수: {model.score(X_train, y_train):.4f}")
    
    return model, scaler


def save_model(model, scaler, model_name: str):
    """Save model and scaler to files."""
    os.makedirs("./models", exist_ok=True)
    
    # Save model
    model_path = f"./models/{model_name}_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"💾 모델 저장: {model_path}")
    
    # Save scaler
    scaler_path = f"./models/{model_name}_scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"💾 스케일러 저장: {scaler_path}")


def main():
    """Train and save all models."""
    print("=" * 60)
    print("AI Model Training 시작")
    print("=" * 60)
    
    # Train and save linear model
    linear_model, linear_scaler = train_linear_model()
    save_model(linear_model, linear_scaler, "linear")
    
    # Train and save random forest model
    rf_model, rf_scaler = train_random_forest_model()
    save_model(rf_model, rf_scaler, "random_forest")
    
    print("\n" + "=" * 60)
    print("✅ 모든 모델 학습 및 저장 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
