"""Configuration settings for the AI Model Serving application."""

from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = ConfigDict(env_file=".env")
    
    app_name: str = "AI Model Serving API"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    model_path: str = "./models"


settings = Settings()
