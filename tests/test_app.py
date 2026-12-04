import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import HttpUrl, SecretStr

from proxy.app import create_app
from proxy.config import load_config


CHAT = "/v1/chat/completions"
REQUEST = {"model": "PaddleOCR-VL", "messages": [{"role": "user", "content": "OCR:"}]}


@pytest.fixture
def config():
    config = load_config()
    config.upstream.urls = [HttpUrl("https://upstream.invalid/v1")]
    config.upstream.request_ready_timeout_sec = 0
    return config


def test_health_and_model_aliases(config):
    config.upstream.api_key = SecretStr("upstream-secret")
    config.upstream.advertised_models = ["PaddleOCR-VL", "PaddleOCR-VL", "minicpm-ocr"]
    real_model = {"id": "minicpm-ocr", "object": "model", "created": 10, "owned_by": "vllm"}

    def upstream(request):
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer upstream-secret"
        return httpx.Response(200, json={"object": "list", "data": [real_model]})

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        health = client.get("/health")
        models = client.get("/v1/models")

    assert health.status_code == 200
    assert health.json()["upstream_models"] == ["minicpm-ocr"]
    assert models.status_code == 200
    assert models.json()["data"] == [real_model, {
        "id": "PaddleOCR-VL", "object": "model", "created": 0, "owned_by": "minicpm-paddlex-proxy",
    }]


def test_models_uses_healthy_endpoint_when_first_endpoint_stalls(config):
    config.upstream.urls.insert(0, HttpUrl("https://stalled.invalid"))
    cancelled_probes = []

    async def upstream(request):
        if request.url.host == "stalled.invalid":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled_probes.append(request.url.host)
        return httpx.Response(200, json={"object": "list", "data": [{"id": "minicpm-ocr"}]})

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        health = client.get("/health")
        models = client.get("/v1/models")

    assert health.json()["upstream_models"] == ["minicpm-ocr"]
    assert models.status_code == 200
    assert cancelled_probes == ["stalled.invalid", "stalled.invalid"]


def test_context_overflow_halves_limit_and_preserves_response_metadata(config):
    visited = []

    def upstream(request):
        body = json.loads(request.content)
        visited.append(body["max_tokens"])
        assert request.url.path == CHAT
        assert body["model"] == "minicpm-ocr"
        assert body["messages"][0]["content"][0]["text"] == "Text Recognition:"
        if body["max_tokens"] > 1024:
            return httpx.Response(400, json={"error": {"message": "Maximum context length exceeded"}})
        return httpx.Response(200, json={
            "id": "completion-1", "model": "minicpm-ocr", "object": "chat.completion", "created": 123,
            "choices": [{"message": {"role": "assistant", "content": "line\n" * 20}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 128, "completion_tokens": 80},
        })

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(CHAT, json=REQUEST)

    assert visited == [4096, 2048, 1024]
    assert response.status_code == 200
    assert response.json() == {
        "id": "completion-1", "model": "minicpm-ocr", "object": "chat.completion", "created": 123,
        "choices": [{"message": {"role": "assistant", "content": "line"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 128, "completion_tokens": 80},
    }


def test_context_overflow_stops_at_floor_and_other_400s_pass_through(config):
    visited = []

    def upstream(request):
        body = json.loads(request.content)
        visited.append(body["max_tokens"])
        message = "invalid sampling option" if body.get("seed") else "maximum context length"
        return httpx.Response(400, json={"error": {"message": message}})

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(CHAT, json=REQUEST)
        assert response.status_code == 400
        assert visited == [4096, 2048, 1024, 512, 256]
        visited.clear()
        response = client.post(CHAT, json={**REQUEST, "seed": 1})
        assert response.json() == {"error": {"message": "invalid sampling option"}}
        assert visited == [4096]


def test_network_error_fails_over_to_another_endpoint(config, monkeypatch):
    config.upstream.urls.insert(0, HttpUrl("https://unreachable.invalid"))
    monkeypatch.setattr("proxy.app.random.choice", lambda endpoints: endpoints[0])
    visited = []

    def upstream(request):
        visited.append(request.url.host)
        if request.url.host == "unreachable.invalid":
            raise httpx.ConnectError("unreachable", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "OCR result"}}]})

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(CHAT, json=REQUEST)

    assert response.status_code == 200
    assert visited == ["unreachable.invalid", "upstream.invalid"]


def test_failed_upstream_cools_down_then_can_recover(config, monkeypatch):
    config.upstream.urls.insert(0, HttpUrl("https://recovering.invalid"))
    clock = [100]
    monkeypatch.setattr("proxy.app.time", type("Clock", (), {"monotonic": lambda: clock[0]}))
    monkeypatch.setattr("proxy.app.random.choice", lambda endpoints: endpoints[0])
    visited = []

    def upstream(request):
        visited.append(request.url.host)
        if request.url.host == "recovering.invalid" and clock[0] == 100:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": []})

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        assert client.post(CHAT, json=REQUEST).status_code == 200
        assert client.post(CHAT, json=REQUEST).status_code == 200
        clock[0] += config.upstream.failure_cooldown_sec + 1
        assert client.post(CHAT, json=REQUEST).status_code == 200

    assert visited == ["recovering.invalid", "upstream.invalid", "upstream.invalid", "recovering.invalid"]


def test_live_stream_counts_as_in_flight_until_closed(config, monkeypatch):
    config.upstream.urls.insert(0, HttpUrl("https://streaming.invalid"))
    monkeypatch.setattr("proxy.app.random.choice", lambda endpoints: endpoints[0])

    async def check_routing():
        entered = asyncio.Event()
        finish = asyncio.Event()
        visited = []

        class Events(httpx.AsyncByteStream):
            async def __aiter__(self):
                entered.set()
                await finish.wait()
                yield b"data: [DONE]\n\n"

        def upstream(request):
            visited.append(request.url.host)
            if json.loads(request.content)["stream"]:
                return httpx.Response(200, stream=Events())
            return httpx.Response(200, json={"choices": []})

        app = create_app(config, transport=httpx.MockTransport(upstream))
        async with app.router.lifespan_context(app), asyncio.timeout(2), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy",
        ) as client:
            async with asyncio.TaskGroup() as group:
                streamed = group.create_task(client.post(CHAT, json={**REQUEST, "stream": True}))
                await entered.wait()
                assert (await client.post(CHAT, json=REQUEST)).status_code == 200
                finish.set()
            assert streamed.result().content == b"data: [DONE]\n\n"
            assert (await client.post(CHAT, json=REQUEST)).status_code == 200

        assert visited == ["streaming.invalid", "upstream.invalid", "streaming.invalid"]

    asyncio.run(check_routing())


@pytest.mark.parametrize("large_integer", [2**70 + 1, 10**400])
def test_json_round_trip_preserves_large_integers(config, large_integer):
    def upstream(request):
        assert json.loads(request.content)["seed"] == large_integer
        return httpx.Response(200, json={"choices": [], "seed": large_integer})

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        assert client.post(CHAT, json={**REQUEST, "seed": large_integer}).json()["seed"] == large_integer
        body = b"\xef\xbb\xbf" + json.dumps({**REQUEST, "seed": large_integer}).encode()
        assert client.post(CHAT, content=body).json()["seed"] == large_integer


def test_json_decoder_rejects_invalid_utf8_and_nonfinite_constants(config):
    with TestClient(create_app(config, transport=httpx.MockTransport(lambda _: httpx.Response(200)))) as client:
        assert client.post(CHAT, content=b'{"text":"\xff"}').status_code == 400
        assert client.post(CHAT, content=b'{"text": NaN}').status_code == 400


def test_streaming_retries_before_forwarding_events_and_closes_upstream(config):
    data = b'data: {"choices":[{"delta":{"content":"text"}}]}\n\ndata: [DONE]\n\n'

    class Events(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield data[:20]
            yield data[20:]

        async def aclose(self):
            self.closed = True

    events = Events()
    visited = []

    def upstream(request):
        body = json.loads(request.content)
        assert body["stream"] is True
        visited.append(body["max_tokens"])
        if body["max_tokens"] > 2048:
            return httpx.Response(400, json={"error": {"message": "maximum context length"}})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=events)

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(CHAT, json={**REQUEST, "stream": True})

    assert visited == [4096, 2048]
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == data
    assert events.closed


def test_client_disconnect_completes_upstream_stream_cleanup(config):
    async def check_disconnect():
        started = asyncio.Event()
        sent_request = False

        class Events(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                yield b"data: partial\n\n"
                await asyncio.Event().wait()

            async def aclose(self):
                await asyncio.sleep(0)
                self.closed = True

        async def receive():
            nonlocal sent_request
            if not sent_request:
                sent_request = True
                return {"type": "http.request", "body": json.dumps({**REQUEST, "stream": True}).encode()}
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                started.set()

        events = Events()
        upstream = httpx.MockTransport(lambda _: httpx.Response(200, stream=events))
        app = create_app(config, transport=upstream)
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "scheme": "http", "http_version": "1.1", "method": "POST", "path": CHAT,
            "query_string": b"", "headers": [(b"content-type", b"application/json")],
        }
        async with app.router.lifespan_context(app), asyncio.timeout(1):
            await app(scope, receive, send)
        assert events.closed

    asyncio.run(check_disconnect())


def test_unreachable_upstream_and_invalid_json(config):
    def upstream(request):
        raise httpx.ConnectError("unreachable", request=request)

    with TestClient(create_app(config, transport=httpx.MockTransport(upstream))) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/v1/models").status_code == 503
        assert client.post(CHAT, json=REQUEST).status_code == 502
        assert client.post(CHAT, content="{").status_code == 400
        assert client.post(CHAT, json={"messages": ["bad"]}).status_code == 400
