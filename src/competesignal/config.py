"""Settings from config.toml, and API keys from .env."""

import tomllib
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Section(BaseModel):
    # A misspelt setting should fail loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(_Section):
    master_data: Path
    competitor_docs: Path
    cache_dir: Path
    output_dir: Path


class LLMSettings(_Section):
    read_model: str
    reread_model: str
    write_model: str
    reasoning_effort: str | None = None
    max_tokens: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)
    max_concurrency: int = Field(gt=0)


class ComparisonSettings(_Section):
    min_competitor_lines: int = Field(gt=0)
    min_industry_lines: int = Field(gt=0)
    min_our_lines: int = Field(gt=0)
    price_bands: list[float] = Field(min_length=1)
    review_above: float = Field(ge=0)
    match_days: int = Field(ge=0)
    as_of: date = Field(default_factory=date.today)

    @field_validator("price_bands")
    @classmethod
    def _in_order(cls, edges: list[float]) -> list[float]:
        if edges != sorted(set(edges)) or edges[0] <= -1:
            raise ValueError("price_bands must rise, and start above -1")
        return edges


class PricingSettings(_Section):
    near_best: float = Field(gt=0, le=1)
    other_costs: list[float] = Field(min_length=1)


class Settings(_Section):
    paths: Paths
    llm: LLMSettings
    comparison: ComparisonSettings
    pricing: PricingSettings


def load_settings(config_path: Path) -> Settings:
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    root = config_path.parent
    load_dotenv(root / ".env")
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    raw["paths"] = {name: root / value for name, value in raw.get("paths", {}).items()}
    return Settings.model_validate(raw)
