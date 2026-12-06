"""Model adapter registry."""

from __future__ import annotations

from benchlab.config import ModelConfig
from benchlab.errors import ConfigError
from benchlab.models.anthropic import AnthropicModel
from benchlab.models.base import GenerationRequest, Message, Model, ModelResponse, Usage
from benchlab.models.mock import MockModel
from benchlab.models.openai_compat import OpenAICompatibleModel

_BUILDERS = {
    "mock": MockModel.from_config,
    "openai_compatible": OpenAICompatibleModel.from_config,
    "anthropic": AnthropicModel.from_config,
}

MODEL_TYPES = tuple(sorted(_BUILDERS))


def build_model(config: ModelConfig) -> Model:
    builder = _BUILDERS.get(config.type)
    if builder is None:
        raise ConfigError(
            f"unknown model type {config.type!r}; available: {', '.join(MODEL_TYPES)}"
        )
    return builder(config)


__all__ = [
    "MODEL_TYPES",
    "AnthropicModel",
    "GenerationRequest",
    "Message",
    "MockModel",
    "Model",
    "ModelResponse",
    "OpenAICompatibleModel",
    "Usage",
    "build_model",
]
