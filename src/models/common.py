import os
from typing import Callable
from pydantic import BaseModel
from pydantic_ai.models import Model


class DataAgentModel(BaseModel):
    name: str
    model: Callable[[], Model]


def get_model_name() -> str:
    model = os.getenv("DATA_AGENT_MODEL")
    if not model:
        raise ValueError("Environment variable 'DATA_AGENT_MODEL' is not set.")
    return model


def get_model(models: list[DataAgentModel]) -> Model:
    model_name = get_model_name()
    models = [model for model in models if model.name == model_name]
    if not models:
        raise ValueError("Model {} is not supported. Supported models are: {}".format(model_name, ",".join([m.name for m in models])))
    elif len(models) > 1:
        raise ValueError("Multiple models found for '{}'. Please check the configuration.".format(model_name))
    else:
        return models[0].model(model_name)
