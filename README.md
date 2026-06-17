# AI Model Serving API

FastAPI를 기반으로 구축된 AI 모델 서빙 API 애플리케이션입니다.

## 프로젝트 구조

```
AI-Model-Serving/
├── app/                      # 애플리케이션 메인 코드
│   ├── __init__.py
│   ├── main.py              # FastAPI 애플리케이션
│   ├── config.py            # 설정
│   ├── models.py            # Pydantic 데이터 모델
│   └── model_service.py     # 모델 서비스 로직
├── tests/                    # Unit 테스트
│   ├── __init__.py
│   ├── conftest.py          # pytest 설정
│   ├── test_model_service.py # 모델 서비스 테스트
│   └── test_main.py         # API 엔드포인트 테스트
├── models/                   # 저장된 모델 디렉토리
├── requirements.txt         # 파이썬 의존성
└── .gitignore
```

## 시작하기

### 1. Virtual Environment 생성

```bash
python -m venv .venv
```

### 2. Virtual Environment 활성화

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 3. 의존성 설치

```bash
pip install -r requirements.txt
```

## 실행

### 애플리케이션 시작

```bash
python -m app.main
```

또는

```bash
uvicorn app.main:app --reload
```

서버는 `http://localhost:8000`에서 실행됩니다.

### API 문서

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 테스트

### 모든 테스트 실행

```bash
pytest
```

### 상세 출력과 함께 테스트 실행

```bash
pytest -v
```

### 특정 테스트 파일 실행

```bash
pytest tests/test_model_service.py
pytest tests/test_main.py
```

### 커버리지 리포트 생성

```bash
pytest --cov=app tests/
```

## API 엔드포인트

### 1. Health Check
- **URL**: `GET /health`
- **설명**: 서비스 상태 확인
- **응답**: 서비스 상태, 버전, 사용 가능한 모델 수

### 2. 모델 목록
- **URL**: `GET /models`
- **설명**: 사용 가능한 모든 모델 목록 조회
- **응답**: 모델 목록과 개수

### 3. 모델 정보
- **URL**: `GET /models/{model_name}`
- **설명**: 특정 모델의 상세 정보 조회
- **응답**: 모델 이름, 버전, 입력 형태, 설명

### 4. 예측
- **URL**: `POST /predict`
- **설명**: 모델을 사용하여 예측 수행
- **요청 본문**:
  ```json
  {
    "features": [1.0, 2.0, 3.0],
    "model_name": "default"
  }
  ```
- **응답**: 예측값, 확신도, 사용된 모델명, 입력 특성 수

## 사용 예제

### cURL을 사용한 예측 요청

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": [1.0, 2.0, 3.0],
    "model_name": "default"
  }'
```

### Python을 사용한 예측 요청

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "features": [1.0, 2.0, 3.0],
        "model_name": "default"
    }
)

print(response.json())
```

## 주요 기능

- ✅ 다중 모델 지원
- ✅ RESTful API
- ✅ Swagger/OpenAPI 문서
- ✅ CORS 지원
- ✅ 포괄적인 에러 처리
- ✅ 로깅
- ✅ 모델 저장 및 로드
- ✅ 입력 검증
- ✅ Unit 테스트

## 기술 스택

- **Framework**: FastAPI
- **Server**: Uvicorn
- **Validation**: Pydantic
- **ML/Data**: NumPy, scikit-learn
- **Testing**: pytest, httpx

## 라이센스

MIT
