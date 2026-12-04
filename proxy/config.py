from __future__ import annotations

import os
import sysconfig
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveInt, SecretStr, field_validator


NonEmpty = Annotated[str, Field(min_length=1)]
Task = Literal["text", "table", "formula", "chart", "seal", "unknown"]


class ConfigSection(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerConfig(ConfigSection):
    host: str = "127.0.0.1"
    port: int = Field(default=18500, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    debug_log: bool = False
    workers: PositiveInt = 1


class UpstreamConfig(ConfigSection):
    urls: list[HttpUrl] = Field(min_length=1)
    model_name: NonEmpty
    api_key: SecretStr | None = None
    advertised_models: list[NonEmpty] = Field(default_factory=list)
    max_model_len: int = Field(default=40960, ge=256)
    prompt_reserve_tokens: int = Field(default=512, ge=0)
    request_timeout_sec: float = Field(default=300, gt=0, allow_inf_nan=False)
    request_ready_timeout_sec: float = Field(default=60, ge=0, allow_inf_nan=False)
    retry_interval_sec: float = Field(default=1, gt=0, allow_inf_nan=False)
    max_connections: PositiveInt = 256
    max_keepalive_connections: PositiveInt = 128
    failure_cooldown_sec: float = Field(default=5, ge=0, allow_inf_nan=False)
    context_overflow_markers: list[NonEmpty] = Field(
        default_factory=lambda: ["maximum context length"], min_length=1
    )
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("urls")
    @classmethod
    def validate_urls(cls, urls: list[HttpUrl]) -> list[HttpUrl]:
        for url in urls:
            if url.query is not None or url.fragment is not None or url.username is not None:
                raise ValueError("Upstream URLs must omit query strings, fragments and credentials")
        return urls

    def endpoint(self, url: HttpUrl, resource: str) -> str:
        base = str(url).rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        return f"{base}/{resource}"


class MultimodalConfig(ConfigSection):
    downsample_mode: Literal["4x", "16x"] = "4x"
    max_slice_nums: PositiveInt = 9


class DecodeConfig(ConfigSection):
    temperature: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    top_p: float = Field(default=0.001, gt=0, le=1)
    top_k: int = Field(default=1, ge=-1)
    repetition_penalty: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    no_repeat_ngram_size: int = Field(default=100, ge=0)


class PromptRoute(ConfigSection):
    prompt: NonEmpty
    task: Task
    max_tokens: PositiveInt


class RoutingConfig(ConfigSection):
    unmapped_prompt_policy: Literal["passthrough", "fallback_text"] = "passthrough"
    respect_client_max_tokens: bool = False
    strip_fields: list[str] = Field(default_factory=lambda: ["min_pixels", "max_pixels", "vllm_xargs"])
    prompt_map: dict[str, PromptRoute]


class PostprocessConfig(ConfigSection):
    truncate_repetitive: bool = True
    repair_latex_formula: bool = True
    convert_chart_otsl_to_paddlex_rows: bool = True


class ProxyConfig(ConfigSection):
    server: ServerConfig = Field(default_factory=ServerConfig)
    upstream: UpstreamConfig
    mm: MultimodalConfig = Field(default_factory=MultimodalConfig)
    decode: DecodeConfig = Field(default_factory=DecodeConfig)
    routing: RoutingConfig
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)


def load_config(path: str | Path | None = None) -> ProxyConfig:
    """Load the project YAML, with environment overrides for deployment."""
    default_path = Path(__file__).resolve().parents[1] / "config.yaml"
    if not default_path.is_file():
        default_path = Path(sysconfig.get_path("data")) / "share/minicpm-paddlex-proxy/config.yaml"
    config_path = Path(path or os.environ.get("MINICPM_PROXY_CONFIG", default_path))
    with config_path.open(encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file)
    config = ProxyConfig.model_validate(data)

    server = config.server.model_dump()
    if host := os.environ.get("MINICPM_PROXY_HOST"):
        server["host"] = host
    if workers := os.environ.get("MINICPM_PROXY_WORKERS"):
        server["workers"] = workers
    config.server = ServerConfig.model_validate(server)

    upstream = config.upstream.model_dump()
    if urls := os.environ.get("MINICPM_PROXY_UPSTREAM_URLS"):
        upstream["urls"] = [url.strip() for url in urls.split(",")]
    if model_name := os.environ.get("MINICPM_PROXY_UPSTREAM_MODEL"):
        upstream["model_name"] = model_name
    if "MINICPM_PROXY_UPSTREAM_API_KEY" in os.environ:
        upstream["api_key"] = os.environ["MINICPM_PROXY_UPSTREAM_API_KEY"] or None
    config.upstream = UpstreamConfig.model_validate(upstream)
    return config
