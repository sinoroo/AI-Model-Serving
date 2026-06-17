"""
Model analyzer for automatically detecting model specifications from pickle files.
"""

import pickle
import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np


class ModelAnalyzer:
    """Analyze pickle-based ML models and extract their specifications."""
    
    @staticmethod
    def analyze_model(model_path: str) -> Dict[str, Any]:
        """
        Analyze a pickle model file and extract specifications.
        
        Args:
            model_path: Path to the pickle model file
            
        Returns:
            Dictionary with model specifications
            
        Raises:
            ValueError: If model cannot be analyzed
        """
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
        except Exception as e:
            raise ValueError(f"Cannot load model from {model_path}: {str(e)}")
        
        # Determine model type and framework
        model_class = model.__class__.__name__
        module = model.__class__.__module__
        
        spec = {
            "model_class": model_class,
            "framework": ModelAnalyzer._detect_framework(module),
            "type": ModelAnalyzer._detect_model_type(model_class),
        }
        
        # Analyze input/output specs
        input_spec = ModelAnalyzer._extract_input_spec(model)
        output_spec = ModelAnalyzer._extract_output_spec(model)
        
        spec["input_spec"] = input_spec
        spec["output_spec"] = output_spec
        
        return spec
    
    @staticmethod
    def _detect_framework(module: str) -> str:
        """Detect ML framework from module name."""
        if "sklearn" in module or "scikit" in module:
            return "scikit-learn"
        elif "torch" in module or "pytorch" in module:
            return "PyTorch"
        elif "tensorflow" in module or "keras" in module:
            return "TensorFlow"
        elif "xgboost" in module:
            return "XGBoost"
        elif "lightgbm" in module:
            return "LightGBM"
        else:
            return "unknown"
    
    @staticmethod
    def _detect_model_type(model_class: str) -> str:
        """Detect model type from class name."""
        model_class_lower = model_class.lower()
        
        # Regression
        if any(x in model_class_lower for x in ["regressor", "regression"]):
            return "regression"
        
        # Classification
        if any(x in model_class_lower for x in ["classifier", "classification"]):
            return "classification"
        
        # Clustering
        if any(x in model_class_lower for x in ["cluster", "kmeans"]):
            return "clustering"
        
        # NLP - specific models
        if any(x in model_class_lower for x in ["vectorizer", "tfidf"]):
            return "feature_extraction"
        
        # Unknown
        return "unknown"
    
    @staticmethod
    def _extract_input_spec(model: Any) -> Dict[str, Any]:
        """Extract input specification from model."""
        input_spec = {
            "type": "array",
            "dtype": "float32",
            "description": "Input features for the model"
        }
        
        # Try to determine input shape from model attributes
        shape = ModelAnalyzer._infer_input_shape(model)
        if shape:
            input_spec["shape"] = shape
        
        return input_spec
    
    @staticmethod
    def _infer_input_shape(model: Any) -> Optional[List]:
        """Infer input shape from model attributes."""
        # scikit-learn models
        if hasattr(model, 'n_features_in_'):
            # Shape is [batch_size (None), n_features]
            return [None, int(model.n_features_in_)]
        
        if hasattr(model, 'coef_'):
            # For linear models, coef_ shape is (n_features,) or (n_classes, n_features)
            coef = np.array(model.coef_)
            if coef.ndim == 1:
                return [None, coef.shape[0]]
            elif coef.ndim == 2:
                return [None, coef.shape[-1]]
        
        if hasattr(model, 'feature_importances_'):
            # For tree-based models
            n_features = len(model.feature_importances_)
            return [None, n_features]
        
        # PyTorch models
        if hasattr(model, 'input_shape'):
            return list(model.input_shape)
        
        # TensorFlow models
        if hasattr(model, 'input_shape'):
            return list(model.input_shape)
        
        return None
    
    @staticmethod
    def _extract_output_spec(model: Any) -> Dict[str, Any]:
        """Extract output specification from model."""
        model_type = ModelAnalyzer._detect_model_type(model.__class__.__name__)
        
        output_spec = {
            "type": "float",
            "description": f"Predicted {model_type} output from the model"
        }
        
        # Classification models output single class or probabilities
        if model_type == "classification" and hasattr(model, 'classes_'):
            n_classes = len(model.classes_)
            if n_classes == 2:
                output_spec["type"] = "float"
                output_spec["description"] = "Binary classification probability"
            else:
                output_spec["type"] = "array"
                output_spec["description"] = f"Probabilities for {n_classes} classes"
        
        # Clustering output is integer cluster ID
        elif model_type == "clustering":
            output_spec["type"] = "integer"
            output_spec["description"] = "Cluster identifier"
        
        return output_spec
    
    @staticmethod
    def analyze_models_in_directory(models_dir: str = "./models") -> Dict[str, Dict[str, Any]]:
        """
        Analyze all pickle models in a directory.
        
        Args:
            models_dir: Directory containing model files
            
        Returns:
            Dictionary mapping model names to their specifications
        """
        specs = {}
        models_path = Path(models_dir)
        
        if not models_path.exists():
            raise ValueError(f"Models directory not found: {models_dir}")
        
        # Find all .pkl files
        pkl_files = list(models_path.glob("*_model.pkl"))
        
        if not pkl_files:
            print(f"⚠️  No model files found in {models_dir}")
            return specs
        
        for pkl_file in pkl_files:
            # Extract model name (e.g., "linear_model.pkl" -> "linear")
            model_name = pkl_file.stem.replace("_model", "")
            
            try:
                print(f"🔍 Analyzing {pkl_file.name}...", end=" ")
                spec = ModelAnalyzer.analyze_model(str(pkl_file))
                specs[model_name] = spec
                print("✅")
            except Exception as e:
                print(f"❌ Error: {str(e)}")
        
        return specs
    
    @staticmethod
    def update_model_specs(
        specs: Dict[str, Dict[str, Any]],
        output_file: str = "./models/model_specs.json"
    ) -> bool:
        """
        Update model_specs.json with analyzed specifications.
        
        Args:
            specs: Dictionary of model specifications
            output_file: Output file path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load existing specs to preserve manual additions
            existing_specs = {}
            if os.path.exists(output_file):
                with open(output_file, 'r', encoding='utf-8') as f:
                    existing_specs = json.load(f)
            
            # Merge: analyzed specs override existing ones
            merged_specs = {**existing_specs, **specs}
            
            # Write updated specs
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(merged_specs, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Model specifications updated: {output_file}")
            return True
        
        except Exception as e:
            print(f"❌ Error updating model specs: {str(e)}")
            return False
    
    @staticmethod
    def print_specs(specs: Dict[str, Dict[str, Any]]) -> None:
        """Print model specifications in a readable format."""
        print("\n" + "="*60)
        print("📋 분석된 모델 사양")
        print("="*60)
        
        for model_name, spec in specs.items():
            print(f"\n▪ {model_name}")
            print(f"  📦 모델 클래스: {spec.get('model_class', 'N/A')}")
            print(f"  🔧 프레임워크: {spec.get('framework', 'N/A')}")
            print(f"  📊 모델 타입: {spec.get('type', 'N/A')}")
            
            input_spec = spec.get('input_spec', {})
            if input_spec:
                print(f"  📥 입력:")
                print(f"     - 타입: {input_spec.get('type')}")
                print(f"     - 형태: {input_spec.get('shape')}")
                print(f"     - 설명: {input_spec.get('description')}")
            
            output_spec = spec.get('output_spec', {})
            if output_spec:
                print(f"  📤 출력:")
                print(f"     - 타입: {output_spec.get('type')}")
                print(f"     - 설명: {output_spec.get('description')}")
        
        print("\n" + "="*60)
