"""FastAPI application for AI Model Serving."""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from app.config import settings
from app.models import (
    PredictionRequest,
    PredictionResponse,
    ModelInfo,
    ModelSchema,
    HealthResponse,
    InputSpec,
    OutputSpec
)
from app.model_service import ModelService


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model service instance
model_service: ModelService = ModelService(model_path=settings.model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup
    logger.info("Model service initialized")
    
    yield
    
    # Shutdown
    logger.info("Application shutting down")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API for serving AI models",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status information
    """
    try:
        available_models = model_service.get_available_models() if model_service else []
        return HealthResponse(
            status="healthy",
            version=settings.app_version,
            models_available=len(available_models)
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service unavailable"
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Make a prediction using the specified model.
    
    Args:
        request: Prediction request containing features and model name
        
    Returns:
        Prediction response with result and confidence
    """
    if not model_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service not initialized"
        )
    
    try:
        prediction, confidence = model_service.predict(
            features=request.features,
            model_name=request.model_name
        )
        
        return PredictionResponse(
            prediction=prediction,
            confidence=confidence,
            model_name=request.model_name,
            features_count=len(request.features)
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/models", tags=["Models"])
async def list_models():
    """
    Get list of available models.
    
    Returns:
        List of available model names
    """
    if not model_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service not initialized"
        )
    
    try:
        models = model_service.get_available_models()
        return {"available_models": models, "count": len(models)}
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/models/{model_name}", response_model=ModelInfo, tags=["Models"])
async def get_model_info(model_name: str):
    """
    Get information about a specific model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Model information
    """
    if not model_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service not initialized"
        )
    
    try:
        info = model_service.get_model_info(model_name)
        return ModelInfo(**info)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/models/{model_name}/schema", tags=["Models"])
async def get_model_schema(model_name: str):
    """
    Get complete schema for a specific model including input/output specifications.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Complete schema information with input/output specs
        
    Example:
        GET /models/linear/schema
        Returns:
        {
          "name": "linear",
          "type": "regression",
          "framework": "scikit-learn",
          "input_spec": {
            "type": "array",
            "shape": [null, 3],
            "dtype": "float32",
            "description": "3개의 연속형 입력 특성"
          },
          "output_spec": {
            "type": "float",
            "description": "연속형 예측값"
          }
        }
    """
    if not model_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model service not initialized"
        )
    
    try:
        schema = model_service.get_model_schema(model_name)
        return schema
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error getting model schema: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "AI Model Serving API",
        "version": settings.app_version,
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug
    )
