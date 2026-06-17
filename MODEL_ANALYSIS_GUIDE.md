# 🤖 모델 자동 분석 가이드 - Model Auto-Analysis Guide

사용자가 추가한 pickle 기반 AI 모델을 자동으로 분석하고 `model_specs.json`을 업데이트하는 두 가지 방법을 제공합니다.

## 📋 목차
- [방법 1: 자동 분석 (권장)](#방법-1-자동-분석-프로그램-실행-시)
- [방법 2: 독립 스크립트](#방법-2-독립-실행-스크립트)
- [지원하는 모델](#-지원하는-모델)
- [FAQ](#-faq)

---

## 방법 1: 자동 분석 (프로그램 실행 시)

**프로그램이 시작될 때 자동으로 새 모델을 감지하고 분석합니다.**

### 사용 방법

#### Step 1: 모델 파일 추가
새로운 pickle 모델을 `models/` 폴더에 복사합니다:

```bash
# 예시: 외부 모델 복사
cp /path/to/my_model.pkl models/my_model_model.pkl
cp /path/to/my_scaler.pkl models/my_model_scaler.pkl  # (선택사항)
```

⚠️ **중요**: 파일명은 `{model_name}_model.pkl` 형식이어야 합니다.

#### Step 2: 프로그램 실행
```bash
# UV 가상환경 활성화 (Windows PowerShell)
.venv/Scripts/Activate.ps1

# 또는 .venv 자동 활성화 후:
python run.py

# 또는 직접 uvicorn 실행
uvicorn app.main:app --reload
```

### 작동 원리

1. **프로그램 시작** → `ModelService` 초기화
2. **모델 스펙 로드** → 기존 `model_specs.json` 로드
3. **자동 분석** → models/ 폴더의 모든 `*_model.pkl` 파일 스캔
4. **신규 모델 감지** → 스펙에 없는 모델 분석
5. **사양 추출** → 모델 타입, framework, input/output shape 분석
6. **자동 저장** → 새 사양을 `model_specs.json`에 추가

### 출력 예시

```
✅ 3개 모델 스펙 로드 완료
🔍 새 모델 분석 중: xgboost_model... ✅
🔍 새 모델 분석 중: custom_classifier... ✅
```

---

## 방법 2: 독립 실행 스크립트

**수동으로 모든 모델을 분석하고 싶거나, 기존 모델을 다시 분석하고 싶을 때 사용합니다.**

### 기본 사용법

```bash
# 기본 (./models 디렉토리 분석)
python analyze_models.py

# 커스텀 디렉토리 지정
python analyze_models.py --dir ./path/to/models

# 상세 정보 출력
python analyze_models.py --verbose

# 출력 파일 지정
python analyze_models.py --output ./path/to/specs.json
```

### 출력 예시

```
============================================================
🤖 AI 모델 분석기 - Model Analyzer
============================================================

📂 모델 디렉토리: ./models
🔍 Analyzing linear_model.pkl... ✅
🔍 Analyzing random_forest_model.pkl... ✅
🔍 Analyzing xgboost_model.pkl... ✅

💾 저장 중: ./models/model_specs.json

✅ 완료! 3개 모델 분석됨
```

### 상세 정보 보기

```bash
python analyze_models.py --verbose
```

출력:
```
============================================================
📋 분석된 모델 사양
============================================================

▪ xgboost_model
  📦 모델 클래스: XGBRegressor
  🔧 프레임워크: XGBoost
  📊 모델 타입: regression
  📥 입력:
     - 타입: array
     - 형태: [None, 10]
     - 설명: Input features for the model
  📤 출력:
     - 타입: float
     - 설명: Predicted regression output from the model
```

---

## 📦 지원하는 모델

### Scikit-learn
- ✅ Regression: `LinearRegression`, `Ridge`, `Lasso`, `SVR`, `RandomForestRegressor`, `GradientBoostingRegressor`
- ✅ Classification: `LogisticRegression`, `SVC`, `RandomForestClassifier`, `GradientBoostingClassifier`
- ✅ Clustering: `KMeans`, `AgglomerativeClustering`

### XGBoost
- ✅ `XGBRegressor`
- ✅ `XGBClassifier`

### LightGBM
- ✅ `LGBMRegressor`
- ✅ `LGBMClassifier`

### PyTorch (기본 지원)
- ✅ 모델 구조 감지

### TensorFlow/Keras (기본 지원)
- ✅ 모델 구조 감지

---

## 🔍 분석 내용

각 모델에서 자동으로 추출되는 정보:

| 항목 | 설명 | 예시 |
|------|------|------|
| **framework** | 사용된 ML 라이브러리 | scikit-learn, XGBoost, PyTorch |
| **model_class** | 모델 클래스명 | RandomForestRegressor |
| **type** | 모델 타입 | regression, classification, clustering |
| **input_spec** | 입력 사양 | {type: "array", shape: [None, 10]} |
| **output_spec** | 출력 사양 | {type: "float"} |

### 생성된 model_specs.json 예시

```json
{
  "linear": {
    "type": "regression",
    "framework": "scikit-learn",
    "model_class": "LinearRegression",
    "input_spec": {
      "type": "array",
      "shape": [null, 3],
      "dtype": "float32",
      "description": "Input features for the model"
    },
    "output_spec": {
      "type": "float",
      "description": "Predicted regression output from the model"
    }
  }
}
```

---

## ✏️ 수동 편집

`model_specs.json`을 직접 수정할 수 있습니다:

```json
{
  "my_model": {
    "type": "classification",
    "framework": "scikit-learn",
    "model_class": "RandomForestClassifier",
    "input_spec": {
      "type": "array",
      "shape": [null, 20],
      "dtype": "float32",
      "description": "20개의 숫자 특성 입력"
    },
    "output_spec": {
      "type": "integer",
      "description": "클래스 예측 (0 또는 1)"
    }
  }
}
```

---

## 🔗 API 활용

분석된 사양은 REST API를 통해 조회할 수 있습니다:

```bash
# 모델 스키마 조회
curl http://localhost:8000/models/linear/schema

# 응답
{
  "name": "linear",
  "type": "regression",
  "framework": "scikit-learn",
  "model_class": "LinearRegression",
  "input_spec": {
    "type": "array",
    "shape": [null, 3],
    "dtype": "float32",
    "description": "Input features for the model"
  },
  "output_spec": {
    "type": "float",
    "description": "Predicted regression output from the model"
  }
}
```

---

## ❓ FAQ

### Q: 왜 파일명이 `{name}_model.pkl` 형식이어야 하나요?
**A:** 이 형식을 사용하면 `{name}`을 모델 이름으로 자동 인식할 수 있습니다.
- ✅ `my_model_model.pkl` → `my_model`
- ✅ `xgboost_model.pkl` → `xgboost`
- ❌ `my_model.pkl` (인식 안 됨)

### Q: 기존 모델의 사양을 다시 분석하고 싶어요.
**A:** 스크립트를 사용하면 모든 모델을 다시 분석합니다:
```bash
python analyze_models.py --verbose
```

### Q: 같은 이름의 모델이 있으면?
**A:** 새 모델 파일이 기존 specs를 덮어씁니다. 수정된 내용을 다시 적용하려면 JSON을 수동 편집하세요.

### Q: Python 패키지 추가로 설치 필요?
**A:** 아니요! 기존 패키지만으로 작동합니다. (pickle, json, numpy, scikit-learn 등)

### Q: 분석이 실패하면?
**A:** 콘솔에서 오류가 표시됩니다. `--verbose` 플래그로 더 자세한 정보를 확인하세요.

### Q: 사용자 정의 모델도 지원되나요?
**A:** 네, 기본 Python 객체 분석이 지원됩니다. JSON에 수동으로 사양을 추가할 수도 있습니다.

---

## 🛠️ 트러블슈팅

### 모델이 인식되지 않을 때
1. 파일명이 `*_model.pkl` 형식인지 확인
2. 모델 파일이 `./models` 폴더에 있는지 확인
3. 파일이 유효한 pickle 형식인지 확인:
   ```bash
   python -c "import pickle; pickle.load(open('models/my_model.pkl', 'rb'))"
   ```

### "Cannot load model" 오류
- 모델 파일이 손상되었을 수 있습니다
- 다른 Python 버전으로 저장된 모델일 수 있습니다
- 필요한 라이브러리가 설치되지 않았을 수 있습니다

### 스크립트 실행 권한 오류 (Windows)
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## 📝 요약

| 상황 | 방법 |
|------|------|
| **새 모델을 자동으로 감지하고 싶음** | 프로그램 실행 (자동) |
| **모든 모델을 한 번에 분석하고 싶음** | `python analyze_models.py` |
| **상세 정보를 보고 싶음** | `python analyze_models.py --verbose` |
| **커스텀 디렉토리 분석** | `python analyze_models.py --dir ./path` |
| **사양 수동 편집** | `models/model_specs.json` 편집 |

---

## 📚 추가 참고

- `app/model_analyzer.py`: 모델 분석 엔진
- `analyze_models.py`: 독립 실행 스크립트
- `app/model_service.py`: 자동 분석 통합 코드
