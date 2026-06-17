"""REST API Client for testing AI Model Serving API."""

import requests
import json
import time
from typing import Dict, Any, List
from datetime import datetime


class ModelServingClient:
    """Client for interacting with Model Serving API."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        """Initialize the client."""
        self.base_url = base_url
        self.session = requests.Session()
    
    def _request(self, method: str, endpoint: str, **kwargs) -> requests.Response:
        """Make a request to the API."""
        url = f"{self.base_url}{endpoint}"
        try:
            response = self.session.request(method, url, timeout=5, **kwargs)
            return response
        except requests.exceptions.ConnectionError:
            raise ConnectionError(f"서버에 연결할 수 없습니다: {self.base_url}")
        except Exception as e:
            raise Exception(f"요청 오류: {str(e)}")
    
    def health_check(self) -> Dict[str, Any]:
        """Check service health."""
        response = self._request("GET", "/health")
        response.raise_for_status()
        return response.json()
    
    def get_models(self) -> List[str]:
        """Get list of available models."""
        response = self._request("GET", "/models")
        response.raise_for_status()
        data = response.json()
        return data["available_models"]
    
    def get_model_schema(self, model_name: str) -> Dict[str, Any]:
        """Get complete schema for a model."""
        response = self._request("GET", f"/models/{model_name}/schema")
        response.raise_for_status()
        return response.json()
    
    def predict(self, features: List[float], model_name: str = "linear") -> Dict[str, Any]:
        """Make a prediction."""
        payload = {
            "features": features,
            "model_name": model_name
        }
        response = self._request("POST", "/predict", json=payload)
        response.raise_for_status()
        return response.json()


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def print_subsection(title: str):
    """Print a formatted subsection header."""
    print(f"\n📌 {title}")
    print("-" * 70)


def print_response(label: str, data: Any):
    """Print a formatted response."""
    print(f"\n✓ {label}:")
    print(json.dumps(data, indent=2, ensure_ascii=False))


def test_health():
    """Test health check endpoint."""
    print_subsection("1️⃣  Health Check")
    client = ModelServingClient()
    
    try:
        health = client.health_check()
        print_response("상태", health)
        return True
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return False


def test_models_list():
    """Test models listing."""
    print_subsection("2️⃣  사용 가능한 모델 목록")
    client = ModelServingClient()
    
    try:
        models = client.get_models()
        print(f"\n✓ 사용 가능한 모델:")
        for i, model in enumerate(models, 1):
            print(f"   {i}. {model}")
        return True
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return False


def test_model_info():
    """Test model info endpoints."""
    print_subsection("3️⃣  모델 정보 조회")
    client = ModelServingClient()
    
    try:
        # Get available models
        models = client.get_models()
        
        # Get info for each model
        for model_name in models:
            print(f"\n▪ {model_name} 모델:")
            info = client.get_model_info(model_name)
            print(f"    버전: {info['version']}")
            print(f"    입력 형태: {info['input_shape']}")
            print(f"    프레임워크: {info.get('framework', 'N/A')}")
            print(f"    설명: {info['description']}")
        
        return True
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return False


def test_model_schema():
    """Test model schema endpoints."""
    print_subsection("3️⃣(+) 모델 입출력 스펙 조회")
    client = ModelServingClient()
    
    try:
        models = client.get_models()
        
        for model_name in models:
            print(f"\n▪ {model_name} 모델 스펙:")
            schema = client.get_model_schema(model_name)
            
            print(f"    타입: {schema.get('type', 'N/A')}")
            print(f"    프레임워크: {schema.get('framework', 'N/A')}")
            print(f"    모델 클래스: {schema.get('model_class', 'N/A')}")
            
            # Input spec
            input_spec = schema.get('input_spec', {})
            if input_spec:
                print(f"\n    📥 입력 (Input):")
                print(f"       타입: {input_spec.get('type')}")
                print(f"       형태: {input_spec.get('shape')}")
                print(f"       설명: {input_spec.get('description')}")
            
            # Output spec
            output_spec = schema.get('output_spec', {})
            if output_spec:
                print(f"\n    📤 출력 (Output):")
                print(f"       타입: {output_spec.get('type')}")
                print(f"       설명: {output_spec.get('description')}")
        
        return True
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return False


def test_predictions():
    """Test prediction endpoints."""
    print_subsection("4️⃣  예측 테스트 (Various Models)")
    client = ModelServingClient()
    
    try:
        models = client.get_models()
        test_cases = [
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0],
            [3.0, 4.0, 5.0],
            [5.0, 5.0, 5.0]
        ]
        
        for model_name in models:
            print(f"\n▪ {model_name} 모델로 예측:")
            for features in test_cases:
                result = client.predict(features, model_name=model_name)
                pred = result['prediction']
                conf = result['confidence']
                print(f"    입력: {features} → 예측: {pred:.4f} (신뢰도: {conf:.2f})")
        
        return True
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return False


def test_error_handling():
    """Test error handling."""
    print_subsection("5️⃣  에러 처리 테스트")
    client = ModelServingClient()
    
    test_passed = 0
    
    # Test 1: Non-existent model
    print("\n▪ 존재하지 않는 모델:")
    try:
        features = [1.0, 2.0, 3.0]
        result = client.predict(features, model_name="nonexistent")
        print("❌ 에러가 발생하지 않음 (예상: 에러)")
    except Exception as e:
        if "400" in str(e) or "400" in str(type(e)):
            print(f"✓ 올바른 에러 발생: {str(e)[:60]}...")
            test_passed += 1
        else:
            print(f"⚠ 예상과 다른 에러: {str(e)[:60]}...")
    
    # Test 2: Empty features
    print("\n▪ 빈 features:")
    try:
        result = client.predict([], model_name="linear")
        print("❌ 에러가 발생하지 않음 (예상: 에러)")
    except Exception as e:
        if "400" in str(e) or "400" in str(type(e)):
            print(f"✓ 올바른 에러 발생: {str(e)[:60]}...")
            test_passed += 1
        else:
            print(f"⚠ 예상과 다른 에러: {str(e)[:60]}...")
    
    return test_passed >= 1


def performance_test():
    """Test API response time."""
    print_subsection("6️⃣  성능 테스트 (Response Time)")
    client = ModelServingClient()
    
    try:
        features = [1.5, 2.5, 3.5]
        num_requests = 10
        
        print(f"\n▪ {num_requests}개 요청 성능 측정:")
        
        times = []
        for i in range(num_requests):
            start_time = time.time()
            result = client.predict(features, model_name="linear")
            elapsed = (time.time() - start_time) * 1000  # Convert to ms
            times.append(elapsed)
            if i < 3:
                print(f"    요청 {i+1}: {elapsed:.2f}ms")
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        print(f"\n   평균 응답시간: {avg_time:.2f}ms")
        print(f"   최소 응답시간: {min_time:.2f}ms")
        print(f"   최대 응답시간: {max_time:.2f}ms")
        
        return True
    except Exception as e:
        print(f"❌ 오류: {str(e)}")
        return False


def main():
    """Run all tests."""
    print("\n")
    print_section("🧪 AI Model Serving API - REST API 테스트")
    
    print(f"\n⏰ 시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📍 서버 주소: http://127.0.0.1:8000")
    
    # Check if server is running
    try:
        client = ModelServingClient()
        health = client.health_check()
    except ConnectionError as e:
        print_section("⚠️  서버 연결 실패")
        print(f"\n❌ {str(e)}")
        print("\n💡 다음 명령으로 서버를 시작하세요:")
        print("   python run.py")
        print("\n   또는")
        print("   uvicorn app.main:app --reload")
        return
    except Exception as e:
        print(f"\n❌ 오류 발생: {str(e)}")
        return
    
    # Run tests
    results = []
    results.append(("Health Check", test_health()))
    results.append(("모델 목록", test_models_list()))
    results.append(("모델 정보", test_model_info()))
    results.append(("입출력 스펙", test_model_schema()))
    results.append(("예측 테스트", test_predictions()))
    results.append(("에러 처리", test_error_handling()))
    results.append(("성능 테스트", performance_test()))
    
    # Print summary
    print_section("📊 테스트 결과 요약")
    
    total = len(results)
    passed = sum(1 for _, result in results if result)
    
    print()
    for test_name, result in results:
        status = "✅ 통과" if result else "❌ 실패"
        print(f"  {status} - {test_name}")
    
    print(f"\n  총 {passed}/{total} 테스트 통과")
    
    print(f"\n⏰ 종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print_section("✅ 테스트 완료")


if __name__ == "__main__":
    main()
