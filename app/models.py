"""Pydantic models for request and response validation."""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    
    features: List[float] = Field(..., description="List of input features")
    model_name: str = Field("linear", description="Name of the model to use")


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    
    prediction: float = Field(..., description="Model prediction value")
    confidence: Optional[float] = Field(None, description="Confidence score")
    model_name: str = Field(..., description="Name of the model used")
    features_count: int = Field(..., description="Number of input features")


class InputSpec(BaseModel):
    """Input specification for a model."""
    
    type: str = Field(..., description="Data type (array, float, int, etc.)")
    shape: Optional[List[Optional[int]]] = Field(None, description="Expected shape (None dimension = variable)")
    dtype: Optional[str] = Field(None, description="Data type (float32, int32, etc.)")
    description: str = Field(..., description="Description of the input")


class OutputSpec(BaseModel):
    """Output specification for a model."""
    
    type: str = Field(..., description="Output type (float, int, array, etc.)")
    description: str = Field(..., description="Description of the output")


class ModelInfo(BaseModel):
    """Information about available models."""
    
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    input_shape: List[int] = Field(..., description="Expected input shape (deprecated, use input_spec)")
    description: str = Field(..., description="Model description")
    model_type: Optional[str] = Field(None, description="Model type (regression, classification, etc.)")
    framework: Optional[str] = Field(None, description="ML framework (scikit-learn, tensorflow, etc.)")
    input_spec: Optional[InputSpec] = Field(None, description="Detailed input specification")
    output_spec: Optional[OutputSpec] = Field(None, description="Detailed output specification")


class ModelSchema(BaseModel):
    """Complete schema information for a model."""
    
    name: str = Field(..., description="Model name")
    type: str = Field(..., description="Model type (regression, classification, etc.)")
    framework: str = Field(..., description="ML framework used")
    model_class: str = Field(..., description="Model class name")
    input_spec: InputSpec = Field(..., description="Input specification")
    output_spec: OutputSpec = Field(..., description="Output specification")
    examples: Optional[List[Dict[str, Any]]] = Field(None, description="Example inputs and outputs")


class HealthResponse(BaseModel):
    """Health check response model."""
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    models_available: int = Field(..., description="Number of available models")
