import os
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider


def gemini_model(model_name: str) -> GoogleModel:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ValueError("Environment variable 'GOOGLE_API_KEY' is not set.")
    provider = GoogleProvider(api_key=key)
    return GoogleModel(model_name, provider=provider)
