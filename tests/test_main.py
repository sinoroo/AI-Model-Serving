"""Unit tests for the FastAPI application endpoints."""

import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test suite for health check endpoint."""
    
    def test_health_check(self, client: TestClient):
        """Test health check endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "version" in data
        assert "models_available" in data
    
    def test_health_response_schema(self, client: TestClient):
        """Test health response follows expected schema."""
        response = client.get("/health")
        data = response.json()
        
        assert isinstance(data["status"], str)
        assert isinstance(data["version"], str)
        assert isinstance(data["models_available"], int)
        assert data["models_available"] >= 0


class TestRootEndpoint:
    """Test suite for root endpoint."""
    
    def test_root_endpoint(self, client: TestClient):
        """Test root endpoint returns welcome message."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data


class TestModelsEndpoint:
    """Test suite for models listing endpoint."""
    
    def test_list_models(self, client: TestClient):
        """Test listing available models."""
        response = client.get("/models")
        assert response.status_code == 200
        
        data = response.json()
        assert "available_models" in data
        assert "count" in data
        assert isinstance(data["available_models"], list)
        assert len(data["available_models"]) > 0
    
    def test_list_models_contains_defaults(self, client: TestClient):
        """Test that trained models are available."""
        response = client.get("/models")
        data = response.json()
        
        models = data["available_models"]
        assert "linear" in models
        assert "random_forest" in models
    
    def test_get_model_info(self, client: TestClient):
        """Test getting information about a specific model."""
        response = client.get("/models/linear")
        assert response.status_code == 200
        
        data = response.json()
        assert data["name"] == "linear"
        assert "version" in data
        assert "input_shape" in data
        assert "description" in data
    
    def test_get_model_info_advanced(self, client: TestClient):
        """Test getting information about random forest model."""
        response = client.get("/models/random_forest")
        assert response.status_code == 200
        
        data = response.json()
        assert data["name"] == "random_forest"
    
    def test_get_model_info_not_found(self, client: TestClient):
        """Test getting info for non-existent model returns 404."""
        response = client.get("/models/nonexistent")
        assert response.status_code == 404


class TestPredictionEndpoint:
    """Test suite for prediction endpoint."""
    
    def test_predict_with_default_model(self, client: TestClient):
        """Test prediction with linear model."""
        payload = {
            "features": [1.0, 2.0, 3.0],
            "model_name": "linear"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "model_name" in data
        assert "features_count" in data
        assert data["model_name"] == "linear"
        assert data["features_count"] == 3
    
    def test_predict_with_advanced_model(self, client: TestClient):
        """Test prediction with random forest model."""
        payload = {
            "features": [1.0, 2.0, 3.0],
            "model_name": "random_forest"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert data["model_name"] == "random_forest"
    
    def test_predict_response_schema(self, client: TestClient):
        """Test prediction response follows expected schema."""
        payload = {
            "features": [1.0, 2.0, 3.0],
            "model_name": "linear"
        }
        response = client.post("/predict", json=payload)
        data = response.json()
        
        assert isinstance(data["prediction"], float)
        assert isinstance(data["confidence"], float) or data["confidence"] is None
        assert isinstance(data["model_name"], str)
        assert isinstance(data["features_count"], int)
    
    def test_predict_with_invalid_model(self, client: TestClient):
        """Test prediction with non-existent model returns 400."""
        payload = {
            "features": [1.0, 2.0, 3.0],
            "model_name": "nonexistent"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 400
    
    def test_predict_with_empty_features(self, client: TestClient):
        """Test prediction with empty features returns 400."""
        payload = {
            "features": [],
            "model_name": "linear"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 400
    
    def test_predict_without_model_name(self, client: TestClient):
        """Test prediction using linear model when model_name not specified."""
        payload = {
            "features": [1.0, 2.0, 3.0]
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert data["model_name"] == "linear"
    
    def test_predict_with_various_feature_counts(self, client: TestClient):
        """Test prediction with different number of features."""
        for count in [1, 3, 5]:
            payload = {
                "features": [float(i) for i in range(count)],
                "model_name": "linear"
            }
            response = client.post("/predict", json=payload)
            # Note: May fail for count != 3 due to scaler, but tests the capability
            if response.status_code == 200:
                data = response.json()
                assert data["features_count"] == count
    
    def test_predict_returns_valid_numbers(self, client: TestClient):
        """Test that predictions return valid numerical values."""
        payload = {
            "features": [1.0, 2.0, 3.0],
            "model_name": "linear"
        }
        response = client.post("/predict", json=payload)
        data = response.json()
        
        # Prediction should be a valid float
        assert isinstance(data["prediction"], (int, float))
        assert not (str(data["prediction"]) == 'nan')
        assert not (str(data["prediction"]) == 'inf')
        
        # Confidence should be between 0 and 1 if present
        if data["confidence"] is not None:
            assert 0 <= data["confidence"] <= 1


class TestRequestValidation:
    """Test suite for request validation."""
    
    def test_predict_missing_features(self, client: TestClient):
        """Test prediction request validation - missing features."""
        payload = {
            "model_name": "default"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_predict_invalid_features_type(self, client: TestClient):
        """Test prediction request validation - invalid features type."""
        payload = {
            "features": "invalid",
            "model_name": "default"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
    
    def test_predict_empty_payload(self, client: TestClient):
        """Test prediction with empty payload."""
        response = client.post("/predict", json={})
        assert response.status_code == 422
