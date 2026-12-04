from __future__ import annotations

import asyncio
import logging
import random
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from uuid import uuid4

import httpx
from anyio import CancelScope
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from .adapter import MIN_RETRY_TOKENS, RequestDefaults, is_context_overflow, postprocess_response, rewrite_chat_request
from .config import ProxyConfig, UpstreamConfig, load_config
from .json_codec import FastJSONResponse, dumps, loads


LOGGER = logging.getLogger("uvicorn.error").getChild("minicpm_proxy")
RETRYABLE_STATUSES = {502, 503, 504}


@dataclass(eq=False)
class UpstreamEndpoint:
    url: str
    in_flight: int = 0
    cooldown_until: float = 0


def _select_endpoint(endpoints: list[UpstreamEndpoint]) -> UpstreamEndpoint:
    if len(endpoints) == 1:
        return endpoints[0]
    now = time.monotonic()
    eligible = [endpoint for endpoint in endpoints if endpoint.cooldown_until <= now] or endpoints
    minimum = min(endpoint.in_flight for endpoint in eligible)
    return random.choice([endpoint for endpoint in eligible if endpoint.in_flight == minimum])


@dataclass(frozen=True)
class ForwardedCompletion:
    response: httpx.Response | None
    endpoint: UpstreamEndpoint | None
    attempts: int
    max_tokens: int


async def _forward_completion(
    client: httpx.AsyncClient, config: UpstreamConfig, endpoints: list[UpstreamEndpoint], payload: dict,
) -> ForwardedCompletion:
    deadline = time.monotonic() + config.request_ready_timeout_sec
    attempts = 0
    encoded = dumps(payload)
    max_tokens = payload["max_tokens"]
    streaming = payload["stream"]
    last_result = ForwardedCompletion(None, None, 0, max_tokens)

    while True:
        remaining_endpoints = endpoints.copy()
        while remaining_endpoints:
            endpoint = _select_endpoint(remaining_endpoints)
            remaining_endpoints.remove(endpoint)
            endpoint.in_flight += 1
            stream_open = False
            try:
                while True:
                    attempts += 1
                    request = client.build_request(
                        "POST", endpoint.url, content=encoded, headers={"content-type": "application/json"},
                    )
                    try:
                        response = await client.send(request, stream=streaming)
                        if not response.is_success:
                            try:
                                await response.aread()
                            finally:
                                await response.aclose()
                    except httpx.RequestError as exc:
                        if not isinstance(exc, httpx.PoolTimeout):
                            endpoint.cooldown_until = time.monotonic() + config.failure_cooldown_sec
                        if last_result.response is None:
                            last_result = ForwardedCompletion(None, endpoint, attempts, max_tokens)
                        break

                    last_result = ForwardedCompletion(response, endpoint, attempts, max_tokens)
                    if response.status_code in RETRYABLE_STATUSES:
                        endpoint.cooldown_until = time.monotonic() + config.failure_cooldown_sec
                        break
                    if max_tokens > MIN_RETRY_TOKENS and is_context_overflow(
                        response.status_code, response.text if response.status_code == 400 else "",
                        config.context_overflow_markers,
                    ):
                        max_tokens = max(MIN_RETRY_TOKENS, max_tokens // 2)
                        encoded = dumps({**payload, "max_tokens": max_tokens})
                        continue
                    stream_open = streaming and response.is_success
                    return last_result
            finally:
                if not stream_open:
                    endpoint.in_flight -= 1

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(config.retry_interval_sec, remaining))
        if time.monotonic() >= deadline:
            break

    return replace(last_result, attempts=attempts)


async def _fetch_model_list(client: httpx.AsyncClient, url: str) -> dict | None:
    try:
        response = await client.get(url)
        response.raise_for_status()
        body = loads(response.content)
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        return None
    if all(isinstance(model, dict) and isinstance(model.get("id"), str) for model in body["data"]):
        return body
    return None


async def _fetch_models(client: httpx.AsyncClient, config: UpstreamConfig) -> dict | None:
    try:
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            tasks = [group.create_task(_fetch_model_list(client, config.endpoint(url, "models"))) for url in config.urls]
            for completed in asyncio.as_completed(tasks):
                body = await completed
                if body is not None:
                    for pending in tasks:
                        pending.cancel()
                    return body
    except TimeoutError:
        pass
    return None


def _error(status: int, message: str) -> FastJSONResponse:
    error_type = "invalid_request_error" if status == 400 else "server_error"
    return FastJSONResponse({"error": {"message": message, "type": error_type}}, status_code=status)


def _upstream_response(response: httpx.Response) -> Response:
    return Response(response.content, status_code=response.status_code, media_type=response.headers.get("content-type"))


class UpstreamStreamResponse(StreamingResponse):
    """Forward SSE bytes and own the upstream connection until ASGI finishes."""

    def __init__(self, upstream: httpx.Response, endpoint: UpstreamEndpoint) -> None:
        self.upstream = upstream
        self.endpoint = endpoint
        headers = {"content-type": upstream.headers.get("content-type", "text/event-stream")}
        if encoding := upstream.headers.get("content-encoding"):
            headers["content-encoding"] = encoding
        super().__init__(upstream.stream, status_code=upstream.status_code, headers=headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with CancelScope(shield=True):
                    await self.upstream.aclose()
            finally:
                self.endpoint.in_flight -= 1


def create_app(config: ProxyConfig | None = None, *, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = config or load_config()
        upstream = app.state.config.upstream
        app.state.request_defaults = RequestDefaults.from_config(app.state.config)
        completion_urls = dict.fromkeys(upstream.endpoint(base, "chat/completions") for base in upstream.urls)
        app.state.endpoints = [UpstreamEndpoint(url) for url in completion_urls]
        headers = {}
        if upstream.api_key:
            headers["Authorization"] = f"Bearer {upstream.api_key.get_secret_value()}"
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(upstream.request_timeout_sec, connect=min(5, upstream.request_timeout_sec)),
            limits=httpx.Limits(
                max_connections=upstream.max_connections,
                max_keepalive_connections=upstream.max_keepalive_connections,
            ),
            headers=headers,
            transport=transport,
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(title="MiniCPM-OCR PaddleX proxy", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> FastJSONResponse:
        start = time.monotonic()
        models = await _fetch_models(request.app.state.client, request.app.state.config.upstream)
        return FastJSONResponse({
            "status": "ok" if models is not None else "unavailable",
            "upstream_models": [model["id"] for model in models["data"]] if models is not None else [],
            "latency_ms": round((time.monotonic() - start) * 1000),
        }, status_code=200 if models is not None else 503)

    @app.get("/v1/models")
    async def models(request: Request) -> FastJSONResponse:
        upstream = request.app.state.config.upstream
        body = await _fetch_models(request.app.state.client, upstream)
        if body is None:
            return _error(503, "Upstream model list unavailable")
        existing = {model["id"] for model in body["data"]}
        aliases = [
            {"id": alias, "object": "model", "created": 0, "owned_by": "minicpm-paddlex-proxy"}
            for alias in dict.fromkeys(upstream.advertised_models) if alias not in existing
        ]
        return FastJSONResponse({**body, "data": body["data"] + aliases})

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request) -> Response:
        start = time.monotonic()
        config: ProxyConfig = request.app.state.config
        try:
            body = loads(await request.body())
        except (ValueError, UnicodeError):
            return _error(400, "Request body must be valid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("stream", False), bool):
            return _error(400, "Request body must be an object with a boolean stream field")
        try:
            adapted = rewrite_chat_request(body, config, request.app.state.request_defaults)
        except ValueError as exc:
            return _error(400, str(exc))

        forwarded = await _forward_completion(
            request.app.state.client, config.upstream, request.app.state.endpoints, adapted.payload,
        )
        response = forwarded.response
        fields = {
            "request_id": uuid4().hex,
            "task_type": adapted.task,
            "image_count": adapted.image_count,
            "image_b64_bytes": adapted.image_b64_bytes,
            "orig_max_tokens": adapted.client_max_tokens,
            "effective_max_tokens": forwarded.max_tokens,
            "retries": forwarded.attempts - 1,
            "upstream_url": forwarded.endpoint.url if forwarded.endpoint else None,
            "upstream_status": response.status_code if response is not None else None,
        }
        if config.server.debug_log:
            fields.update(raw_prompt=adapted.matched_prompt, mapped_prompt=adapted.mapped_prompt)
        if body.get("model") in config.upstream.advertised_models:
            fields["client_model"] = body["model"]

        content = None
        if response is None:
            result = _error(502, "Upstream completion service unavailable")
        elif not response.is_success:
            result = _upstream_response(response)
        elif adapted.payload["stream"]:
            assert forwarded.endpoint is not None
            result = UpstreamStreamResponse(response, forwarded.endpoint)
        else:
            try:
                content = loads(response.content)
            except ValueError:
                pass
            if isinstance(content, dict) and isinstance(content.get("choices"), list):
                fields["postprocess_applied"] = postprocess_response(content, adapted.task, config.postprocess)
                usage = content.get("usage")
                if isinstance(usage, dict):
                    for key in ("prompt_tokens", "completion_tokens"):
                        if type(usage.get(key)) is int:
                            fields[key] = usage[key]
                result = FastJSONResponse(content, status_code=response.status_code)
            else:
                result = _error(502, "Upstream returned an invalid completion response")

        fields["latency_ms"] = round((time.monotonic() - start) * 1000)
        LOGGER.info("completion %s", dumps(fields).decode())
        return result

    return app


app = create_app()


def main() -> None:
    import uvicorn

    config = load_config()
    server = config.server
    application = "proxy.app:app" if server.workers > 1 else create_app(config)
    uvicorn.run(application, host=server.host, port=server.port, workers=server.workers,
                log_level=server.log_level.lower())
