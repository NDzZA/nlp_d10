"""Validated experiment settings, resolved independently of terminal working directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BaselineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = 20261127
    questions: str
    corpus: str
    splits: str
    index: str
    output: str
    embedding: str = "BAAI/bge-base-en-v1.5"
    chunk_tokens: int = Field(default=256, gt=0)
    overlap_tokens: int = Field(default=32, ge=0)
    top_k: int = Field(default=10, gt=0)
    provider: Literal["deepseek", "dashscope"] = "dashscope"
    model: str = Field(min_length=1)
    thinking: Literal["disabled"] = "disabled"
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int = Field(default=1536, gt=0)
    batch_size: int = Field(default=32, gt=0)
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"

    @model_validator(mode="after")
    def check_overlap(self) -> BaselineConfig:
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        if self.provider == "dashscope" and self.model != "qwen3.8-flash":
            raise ValueError("DashScope generation requires model qwen3.8-flash")
        if self.provider == "deepseek" and not self.model.startswith("deepseek-"):
            raise ValueError("DeepSeek provider requires a deepseek-* model")
        return self


class ReliabilityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    human_agreement: float = Field(default=0.90, ge=0, le=1)
    repeat_agreement: float = Field(default=0.90, ge=0, le=1)
    min_answered: int = Field(default=15, gt=0)


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protocol_version: str
    answer_mode: Literal["native", "structured"] = "native"
    judge_model: str = Field(min_length=1)
    thinking: Literal["disabled"] = "disabled"
    temperature: float = Field(default=0, ge=0, le=2)
    max_tokens: int = Field(default=2048, gt=0)
    ragas_version: Literal["0.4.4"] = "0.4.4"
    cache: str
    citation_question: str = Field(min_length=1)
    citation_question_mode: Literal["neutral", "original"] = "neutral"
    groundedness_question_mode: Literal["neutral", "original"] = "original"
    evidence_scope_markers: bool = False
    citation_parser_version: Literal["v1", "v2"] = "v1"
    evidence_prompt_addendum: Literal["minimal-v1"] | None = None
    threshold: Literal[1.0] = 1.0
    reliability: ReliabilityConfig


def resolve_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def load_config(path: str | Path, *, evaluation: bool = False) -> dict[str, Any]:
    with resolve_path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    schema = EvaluationConfig if evaluation else BaselineConfig
    result = schema.model_validate(data).model_dump()
    if evaluation:
        # Preserve hashes for historical configs that predate this explicit mode.
        for key in (
            "citation_question_mode",
            "groundedness_question_mode",
            "evidence_scope_markers",
            "citation_parser_version",
            "evidence_prompt_addendum",
        ):
            if key not in data:
                result.pop(key, None)
    else:
        # Keep historical/default DeepSeek config hashes unchanged. These fields
        # are explicit only in isolated experiments that need them.
        for key in ("provider",):
            if key not in data:
                result.pop(key, None)
    return result
