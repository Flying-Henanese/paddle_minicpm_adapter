from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from .config import PostprocessConfig, ProxyConfig, Task, UpstreamConfig
from .postprocess.latex_repair import repair_latex_formula
from .postprocess.otsl.converter import convert_otsl_to_paddlex_rows
from .postprocess.repeat_truncate import truncate_repetitive_content


LOGGER = logging.getLogger(__name__)
MIN_RETRY_TOKENS = 256


@dataclass(frozen=True)
class AdaptedRequest:
    payload: dict[str, Any]
    task: Task
    matched_prompt: str | None
    mapped_prompt: str | None
    client_max_tokens: int | None
    image_count: int
    image_b64_bytes: int


@dataclass(frozen=True)
class RequestDefaults:
    decode: dict[str, Any]
    multimodal: dict[str, Any]

    @classmethod
    def from_config(cls, config: ProxyConfig) -> RequestDefaults:
        return cls(config.decode.model_dump(), config.mm.model_dump())


def clamp_max_tokens(max_tokens: int, config: UpstreamConfig) -> int:
    context_budget = max(MIN_RETRY_TOKENS, config.max_model_len - config.prompt_reserve_tokens)
    return min(max_tokens, context_budget)


def is_context_overflow(status: int, body: str, markers: list[str]) -> bool:
    return status == 400 and any(marker.lower() in body.lower() for marker in markers)


def rewrite_chat_request(
    body: dict[str, Any], config: ProxyConfig, defaults: RequestDefaults | None = None,
) -> AdaptedRequest:
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
        raise ValueError("messages must be an array of message objects")
    user_index = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), None)
    if user_index is None:
        raise ValueError("messages must contain a user message")

    user = messages[user_index]
    content = user.get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    if not isinstance(content, list) or not all(isinstance(part, dict) for part in content):
        raise ValueError("user content must be a string or an array of content objects")
    images = [part for part in content if part.get("type") == "image_url"]
    for part in images:
        image_url = part.get("image_url")
        if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
            raise ValueError("image_url content must contain a URL string")
    other_parts = [part for part in content if part.get("type") != "image_url"]
    texts = [part.get("text") for part in other_parts if part.get("type") == "text"]
    if not texts or not all(isinstance(text, str) for text in texts):
        raise ValueError("user content must contain a text prompt")

    prompt = "\n".join(texts)
    route = config.routing.prompt_map.get(prompt.strip())
    matched_prompt = prompt.strip() if route else None
    if route is None:
        LOGGER.warning("No mapping for a prompt of %d characters", len(prompt))
        if config.routing.unmapped_prompt_policy == "fallback_text":
            route = config.routing.prompt_map.get("OCR:")
            if route is None:
                raise ValueError("fallback_text requires an OCR: prompt mapping")

    if route:
        other_parts = [part for part in other_parts if part.get("type") != "text"]
        other_parts.append({"type": "text", "text": route.prompt})
    rewritten_messages = list(messages)
    rewritten_messages[user_index] = {**user, "content": images + other_parts}

    payload = {**body, **config.upstream.extra_body}
    for field in config.routing.strip_fields:
        payload.pop(field, None)
    client_max_tokens = min((
        value for field in ("max_tokens", "max_completion_tokens")
        if type(value := body.get(field)) is int and value > 0
    ), default=None)
    max_tokens = route.max_tokens if route else 4096
    if config.routing.respect_client_max_tokens and client_max_tokens is not None:
        max_tokens = min(max_tokens, client_max_tokens)
    payload.pop("max_completion_tokens", None)
    defaults = defaults or RequestDefaults.from_config(config)
    payload.update(defaults.decode)
    payload.update(
        model=config.upstream.model_name,
        messages=rewritten_messages,
        max_tokens=clamp_max_tokens(max_tokens, config.upstream),
        mm_processor_kwargs=defaults.multimodal.copy(),
        chat_template_kwargs={"enable_thinking": False},
        stream=body.get("stream", False),
    )
    return AdaptedRequest(
        payload=payload,
        task=route.task if route else "unknown",
        matched_prompt=matched_prompt,
        mapped_prompt=route.prompt if route else None,
        client_max_tokens=client_max_tokens,
        image_count=len(images),
        image_b64_bytes=sum(
            len(url) - comma - 1 for part in images
            if (url := part["image_url"]["url"]).startswith("data:")
            and (comma := url.find(",")) >= 0
        ),
    )


def postprocess_response(body: dict[str, Any], task: Task, config: PostprocessConfig) -> list[str]:
    """Update the first choice in place and report the transformations applied."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return []
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(original := message.get("content"), str):
        return []

    content = original
    applied = []
    if config.truncate_repetitive:
        content = truncate_repetitive_content(content, min_count=5000 if task == "table" else 50)
        if content != original:
            applied.append("truncate_repetitive")
    if task == "formula" and config.repair_latex_formula:
        repaired = _repair_formula(content)
        if repaired != content:
            content = repaired
            applied.append("repair_latex_formula")
    if task == "chart" and config.convert_chart_otsl_to_paddlex_rows:
        converted = convert_otsl_to_paddlex_rows(content)
        if converted is not None:
            content = converted
            applied.append("convert_chart_otsl_to_paddlex_rows")
    message["content"] = content
    return applied


def _repair_formula(content: str) -> str:
    stripped = content.strip()
    for opening, closing in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if len(stripped) > len(opening) + len(closing) and stripped.startswith(opening) and stripped.endswith(closing):
            inner = stripped[len(opening):-len(closing)]
            repaired = repair_latex_formula(inner, label="display_formula")
            return content.replace(stripped, f"{opening}{repaired}{closing}", 1)
    return repair_latex_formula(content, label="display_formula")
