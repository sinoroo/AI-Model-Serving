"""Service for managing and using AI models."""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.preprocessing import StandardScaler
import pickle
import os
import json
from pathlib import Path


class ModelService:
    """Service for loading, managing, and using AI models."""
    
    def __init__(self, model_path: str = "./models"):
        """
        Initialize the model service.
        
        Args:
            model_path: Path to the directory containing model files
        """
        self.model_path = model_path
        self.models: Dict[str, any] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.specs: Dict[str, Dict[str, Any]] = {}
        self._load_specs()
        self._auto_analyze_models()  # New: Auto-analyze models in directory
        self._initialize_default_models()
    
    def _load_specs(self) -> None:
        """Load model specifications from JSON file."""
        specs_file = f"{self.model_path}/model_specs.json"
        try:
            if os.path.exists(specs_file):
                with open(specs_file, 'r', encoding='utf-8') as f:
                    self.specs = json.load(f)
                print(f"✅ {len(self.specs)}개 모델 스펙 로드 완료")
            else:
                print("⚠️ 모델 스펙 파일을 찾을 수 없음")
        except Exception as e:
            print(f"⚠️ 모델 스펙 로드 오류: {e}")
    
    def _auto_analyze_models(self) -> None:
        """Auto-analyze new models that are not in specs yet."""
        try:
            from app.model_analyzer import ModelAnalyzer
            
            models_path = Path(self.model_path)
            pkl_files = list(models_path.glob("*_model.pkl"))
            
            new_specs = {}
            for pkl_file in pkl_files:
                model_name = pkl_file.stem.replace("_model", "")
                
                # Only analyze if not already in specs
                if model_name not in self.specs:
                    print(f"🔍 새 모델 분석 중: {model_name}...", end=" ")
                    try:
                        spec = ModelAnalyzer.analyze_model(str(pkl_file))
                        new_specs[model_name] = spec
                        self.specs[model_name] = spec
                        print("✅")
                    except Exception as e:
                        print(f"❌ ({str(e)[:40]}...)")
            
            # Save updated specs if new models were found
            if new_specs:
                self._save_specs()
        
        except Exception as e:
            # Silently skip if import fails (model_analyzer not needed for basic operation)
            pass
    
    def _save_specs(self) -> None:
        """Save model specifications to JSON file."""
        specs_file = f"{self.model_path}/model_specs.json"
        try:
            with open(specs_file, 'w', encoding='utf-8') as f:
                json.dump(self.specs, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️ 모델 스펙 저장 오류: {e}")
    
    def _initialize_default_models(self) -> None:
        """Initialize default models for demonstration."""
        # Try to load trained models from files
        loaded_linear = self.load_model("linear", f"{self.model_path}/linear_model.pkl")
        if loaded_linear:
            self.load_model("linear", f"{self.model_path}/linear_scaler.pkl")
            print("✅ 선형 회귀 모델 로드 성공")
        else:
            # Fallback to dummy model
            self.models["linear"] = self._create_dummy_model()
            self.scalers["linear"] = StandardScaler()
            print("⚠️ 선형 회귀 모델 파일을 찾을 수 없음. Dummy 모델 사용")
        
        # Try to load random forest model
        loaded_rf = self.load_model("random_forest", f"{self.model_path}/random_forest_model.pkl")
        if loaded_rf:
            self.load_model("random_forest", f"{self.model_path}/random_forest_scaler.pkl")
            print("✅ Random Forest 모델 로드 성공")
        else:
            # Fallback to dummy model
            self.models["random_forest"] = self._create_dummy_model()
            self.scalers["random_forest"] = StandardScaler()
            print("⚠️ Random Forest 모델 파일을 찾을 수 없음. Dummy 모델 사용")
    
    def _create_dummy_model(self) -> Dict:
        """Create a dummy model for testing purposes."""
        return {
            "weights": np.array([0.5, 0.3, 0.2]),
            "bias": 0.1,
            "version": "1.0"
        }
    
    def load_model(self, model_name: str, file_path: str) -> bool:
        """
        Load a model from a file.
        
        Args:
            model_name: Name to store the model as
            file_path: Path to the model file
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            if not os.path.exists(file_path):
                return False
            
            with open(file_path, 'rb') as f:
                obj = pickle.load(f)
            
            # Check if it's a scaler or a model
            if isinstance(obj, StandardScaler):
                # Store scaler directly without adding to models
                self.scalers[model_name] = obj
                return True
            else:
                # Store as model
                self.models[model_name] = obj
                # Initialize scaler for this model if not already present
                if model_name not in self.scalers:
                    self.scalers[model_name] = StandardScaler()
                return True
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return False
    
    def save_model(self, model_name: str, file_path: str) -> bool:
        """
        Save a model to a file.
        
        Args:
            model_name: Name of the model to save
            file_path: Path where to save the model
            
        Returns:
            True if model saved successfully, False otherwise
        """
        try:
            if model_name not in self.models:
                return False
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'wb') as f:
                pickle.dump(self.models[model_name], f)
            
            return True
        except Exception as e:
            print(f"Error saving model {model_name}: {e}")
            return False
    
    def predict(self, features: List[float], model_name: str = "linear") -> Tuple[float, Optional[float]]:
        """
        Make a prediction using the specified model.
        
        Args:
            features: Input features for prediction
            model_name: Name of the model to use
            
        Returns:
            Tuple of (prediction, confidence)
            
        Raises:
            ValueError: If model not found or invalid features
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        if not features or len(features) == 0:
            raise ValueError("Features cannot be empty")
        
        # Convert to numpy array
        features_array = np.array(features).reshape(1, -1)
        
        # Get model
        model = self.models[model_name]
        
        # Check if it's a scikit-learn model or dummy model
        if hasattr(model, 'predict'):
            # Real scikit-learn model
            try:
                # Normalize features
                if model_name in self.scalers:
                    normalized_features = self.scalers[model_name].transform(features_array)
                else:
                    normalized_features = features_array
                
                # Make prediction
                prediction = float(model.predict(normalized_features)[0])
                confidence = 0.85  # Default confidence for real models
                
                return prediction, confidence
            except Exception as e:
                raise ValueError(f"Prediction error: {str(e)}")
        else:
            # Fallback for dummy model structure
            if isinstance(model, dict) and "weights" in model:
                # Normalize features
                try:
                    normalized_features = self.scalers[model_name].transform(features_array)
                except Exception:
                    normalized_features = features_array
                
                prediction = np.dot(normalized_features[0], model["weights"]) + model.get("bias", 0)
                confidence = float(np.clip(abs(prediction), 0, 1))
            else:
                # Unknown model format
                prediction = float(np.mean(features_array))
                confidence = 0.5
            
            return float(prediction), confidence
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available model names.
        
        Returns:
            List of available model names
        """
        return list(self.models.keys())
    
    def get_model_info(self, model_name: str) -> Dict:
        """
        Get information about a specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with model information
            
        Raises:
            ValueError: If model not found
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        model = self.models[model_name]
        
        # Get model description based on name
        descriptions = {
            "linear": "선형 회귀 모델 - 입력 특성과 출력 간의 선형 관계를 학습한 모델",
            "random_forest": "Random Forest 모델 - 앙상블 방법을 사용한 회귀 모델",
            "default": "기본 더미 모델",
            "advanced": "고급 더미 모델"
        }
        
        # Get model type
        model_type = "scikit-learn 모델" if hasattr(model, 'predict') else "더미 모델"
        
        # Get version info
        if hasattr(model, 'n_estimators'):
            version = f"Random Forest (n_estimators={model.n_estimators})"
        elif hasattr(model, 'coef_'):
            version = f"LinearRegression (coef_shape={model.coef_.shape})"
        else:
            version = "1.0"
        
        # Get framework info
        framework = "scikit-learn" if hasattr(model, 'predict') else "custom"
        
        # Get input/output specs from metadata
        spec = self.specs.get(model_name, {})
        input_spec = spec.get("input_spec")
        output_spec = spec.get("output_spec")
        
        # Get number of features if available
        num_features = 3  # Default
        if hasattr(model, 'n_features_in_'):
            num_features = model.n_features_in_
        
        info = {
            "name": model_name,
            "version": version,
            "input_shape": [num_features],  # Dynamic input features
            "description": descriptions.get(model_name, f"AI Model: {model_name}"),
            "model_type": model_type,
            "framework": framework,
            "input_spec": input_spec,
            "output_spec": output_spec
        }
        
        return info
    
    def get_model_schema(self, model_name: str) -> Dict:
        """
        Get complete schema for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with complete schema information
            
        Raises:
            ValueError: If model not found
        """
        if model_name not in self.specs:
            raise ValueError(f"Schema not found for model '{model_name}'")
        
        schema = self.specs[model_name].copy()
        schema["name"] = model_name
        
        return schema
