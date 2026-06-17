"""Demo script to verify the AI Model Serving application."""

import sys
import json
from fastapi.testclient import TestClient

# Add project to path
sys.path.insert(0, '.')

from app.main import app


def demo():
    """Run demonstration of the AI Model Serving API."""
    client = TestClient(app)
    
    print("=" * 60)
    print("AI Model Serving API - 데모")
    print("=" * 60)
    
    # 1. Health Check
    print("\n1️⃣  Health Check 요청:")
    print("-" * 60)
    response = client.get("/health")
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 2. Root Endpoint
    print("\n2️⃣  Root Endpoint 요청:")
    print("-" * 60)
    response = client.get("/")
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 3. List Models
    print("\n3️⃣  사용 가능한 모델 목록:")
    print("-" * 60)
    response = client.get("/models")
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 4. Get Model Info - Linear
    print("\n4️⃣  모델 정보 조회 (선형 회귀):")
    print("-" * 60)
    response = client.get("/models/linear")
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 5. Make Prediction with Linear Model
    print("\n5️⃣  예측 요청 (선형 회귀 모델):")
    print("-" * 60)
    payload = {
        "features": [1.0, 2.0, 3.0],
        "model_name": "linear"
    }
    print(f"요청 데이터: {json.dumps(payload, indent=2)}")
    response = client.post("/predict", json=payload)
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 6. Make Prediction with Random Forest Model
    print("\n6️⃣  예측 요청 (Random Forest 모델):")
    print("-" * 60)
    payload = {
        "features": [2.5, 3.5, 4.5],
        "model_name": "random_forest"
    }
    print(f"요청 데이터: {json.dumps(payload, indent=2)}")
    response = client.post("/predict", json=payload)
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 7. Error Handling - Invalid Model
    print("\n7️⃣  에러 처리 테스트 (존재하지 않는 모델):")
    print("-" * 60)
    payload = {
        "features": [1.0, 2.0, 3.0],
        "model_name": "nonexistent"
    }
    print(f"요청 데이터: {json.dumps(payload, indent=2)}")
    response = client.post("/predict", json=payload)
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 8. Error Handling - Empty Features
    print("\n8️⃣  에러 처리 테스트 (빈 features):")
    print("-" * 60)
    payload = {
        "features": [],
        "model_name": "linear"
    }
    print(f"요청 데이터: {json.dumps(payload, indent=2)}")
    response = client.post("/predict", json=payload)
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 9. Get Random Forest Model Info
    print("\n9️⃣  모델 정보 조회 (Random Forest):")
    print("-" * 60)
    response = client.get("/models/random_forest")
    print(f"상태: {response.status_code}")
    print(f"응답: {json.dumps(response.json(), indent=2)}")
    
    # 10. Multiple Predictions
    print("\n🔟 여러 데이터로 예측 테스트:")
    print("-" * 60)
    test_cases = [
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        [3.0, 3.0, 3.0],
        [5.0, 5.0, 5.0]
    ]
    for i, features in enumerate(test_cases, 1):
        payload = {
            "features": features,
            "model_name": "linear"
        }
        response = client.post("/predict", json=payload)
        if response.status_code == 200:
            pred = response.json()
            print(f"   입력: {features} → 예측: {pred['prediction']:.4f} (신뢰도: {pred['confidence']:.4f})")
        else:
            print(f"   입력: {features} → 에러")
    
    print("\n" + "=" * 60)
    print("✅ 데모 완료!")
    print("=" * 60)


if __name__ == "__main__":
    demo()
