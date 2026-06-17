"""
Unit tests for model analyzer functionality.
"""

import pytest
import json
import pickle
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from app.model_analyzer import ModelAnalyzer


@pytest.fixture
def temp_models_dir(tmp_path):
    """Create a temporary directory with test models."""
    # Create a simple regression model
    X = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]])
    y = np.array([6, 9, 12])
    
    model = LinearRegression()
    model.fit(X, y)
    
    model_path = tmp_path / "linear_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Create a classification model
    X_clf = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
    y_clf = np.array([0, 0, 1, 1])
    
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X_clf, y_clf)
    
    clf_path = tmp_path / "forest_model.pkl"
    with open(clf_path, 'wb') as f:
        pickle.dump(clf, f)
    
    return tmp_path


class TestModelAnalyzer:
    """Tests for ModelAnalyzer class."""
    
    def test_analyze_linear_regression_model(self, temp_models_dir):
        """Test analyzing a Linear Regression model."""
        model_path = temp_models_dir / "linear_model.pkl"
        spec = ModelAnalyzer.analyze_model(str(model_path))
        
        # Check basic fields
        assert spec["framework"] == "scikit-learn"
        assert spec["model_class"] == "LinearRegression"
        assert spec["type"] == "regression"
        
        # Check input/output specs
        assert "input_spec" in spec
        assert "output_spec" in spec
        assert spec["input_spec"]["type"] == "array"
        assert spec["input_spec"]["shape"] == [None, 3]
        assert spec["output_spec"]["type"] == "float"
    
    def test_analyze_random_forest_classifier(self, temp_models_dir):
        """Test analyzing a Random Forest Classifier model."""
        model_path = temp_models_dir / "forest_model.pkl"
        spec = ModelAnalyzer.analyze_model(str(model_path))
        
        # Check basic fields
        assert spec["framework"] == "scikit-learn"
        assert spec["model_class"] == "RandomForestClassifier"
        assert spec["type"] == "classification"
        
        # Check input/output specs
        assert spec["input_spec"]["type"] == "array"
        assert spec["input_spec"]["shape"] == [None, 2]
    
    def test_analyze_models_in_directory(self, temp_models_dir):
        """Test analyzing all models in a directory."""
        specs = ModelAnalyzer.analyze_models_in_directory(str(temp_models_dir))
        
        # Should find 2 models
        assert len(specs) == 2
        assert "linear" in specs
        assert "forest" in specs
        
        # Check they have proper structure
        for model_name, spec in specs.items():
            assert "framework" in spec
            assert "model_class" in spec
            assert "type" in spec
            assert "input_spec" in spec
            assert "output_spec" in spec
    
    def test_update_model_specs(self, temp_models_dir):
        """Test updating model specs JSON file."""
        specs = {
            "test_model": {
                "framework": "test",
                "model_class": "TestModel",
                "type": "regression",
                "input_spec": {"type": "array"},
                "output_spec": {"type": "float"}
            }
        }
        
        output_file = temp_models_dir / "model_specs.json"
        success = ModelAnalyzer.update_model_specs(specs, str(output_file))
        
        assert success
        assert output_file.exists()
        
        # Verify content
        with open(output_file, 'r', encoding='utf-8') as f:
            saved_specs = json.load(f)
        
        assert "test_model" in saved_specs
        assert saved_specs["test_model"]["framework"] == "test"
    
    def test_preserve_existing_specs(self, temp_models_dir):
        """Test that updating specs preserves existing data."""
        output_file = temp_models_dir / "model_specs.json"
        
        # Create initial specs
        initial_specs = {
            "existing_model": {
                "framework": "existing",
                "model_class": "ExistingModel",
                "type": "regression"
            }
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(initial_specs, f)
        
        # Update with new model
        new_specs = {
            "new_model": {
                "framework": "new",
                "model_class": "NewModel",
                "type": "classification"
            }
        }
        
        ModelAnalyzer.update_model_specs(new_specs, str(output_file))
        
        # Verify both exist
        with open(output_file, 'r') as f:
            final_specs = json.load(f)
        
        assert "existing_model" in final_specs
        assert "new_model" in final_specs
    
    def test_invalid_model_file(self):
        """Test handling of invalid model file."""
        with pytest.raises(ValueError):
            ModelAnalyzer.analyze_model("/path/to/nonexistent/model.pkl")
    
    def test_detect_framework(self):
        """Test framework detection."""
        assert ModelAnalyzer._detect_framework("sklearn.linear_model") == "scikit-learn"
        assert ModelAnalyzer._detect_framework("xgboost") == "XGBoost"
        assert ModelAnalyzer._detect_framework("torch") == "PyTorch"
        assert ModelAnalyzer._detect_framework("tensorflow") == "TensorFlow"
    
    def test_detect_model_type(self):
        """Test model type detection."""
        assert ModelAnalyzer._detect_model_type("LinearRegression") == "regression"
        assert ModelAnalyzer._detect_model_type("RandomForestClassifier") == "classification"
        assert ModelAnalyzer._detect_model_type("KMeans") == "clustering"
        assert ModelAnalyzer._detect_model_type("TfidfVectorizer") == "feature_extraction"


class TestModelAnalyzerIntegration:
    """Integration tests for model analyzer."""
    
    def test_end_to_end_analysis_and_save(self, temp_models_dir):
        """Test complete workflow: analyze and save."""
        # Analyze all models
        specs = ModelAnalyzer.analyze_models_in_directory(str(temp_models_dir))
        
        # Save specs
        output_file = temp_models_dir / "model_specs.json"
        ModelAnalyzer.update_model_specs(specs, str(output_file))
        
        # Verify output file
        assert output_file.exists()
        
        with open(output_file, 'r', encoding='utf-8') as f:
            saved_specs = json.load(f)
        
        # Verify all models are saved
        assert len(saved_specs) >= 2
        for model_name in ["linear", "forest"]:
            assert model_name in saved_specs
            assert saved_specs[model_name]["framework"] == "scikit-learn"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
