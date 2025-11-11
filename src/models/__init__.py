
from src.models.common import DataAgentModel
from src.models.google import gemini_model
from src.models.common import get_model 



MODELS = [
    DataAgentModel(name="gemini-2.5-flash", model=gemini_model),
]

__all__ = ["get_model"]
