"""Run an open-loop benchmark against a proxy and a simulated vLLM server."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, Request


CHAT = "/v1/chat/completions"
TABLE = "".join(f"<fcel>样品{i:04d}<fcel>统计记录{i:04d}<nl>" for i in range(1024))[:28000]
TEXT = "Invoice A100-0042. Total due: 450.00 USD."


def mock_app(delay_ms: int) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models() -> dict:
        return {"data": [{"id": "minicpm-ocr"}]}

    @app.post(CHAT)
    async def complete(request: Request) -> dict:
        started = time.perf_counter()
        body = await request.json()
        table = body["messages"][-1]["content"][-1]["text"] == "Table Recognition:"
        await asyncio.sleep(delay_ms / 1000)
        return {
            "choices": [{"message": {"content": TABLE if table else TEXT}}],
            "mock_service_ms": (time.perf_counter() - started) * 1000,
        }

    return app


def requests() -> list[tuple[bytes, str]]:
    rng = random.Random(42)
    payloads = []
    # Repeat this distribution across trials, including concurrent large bodies and tables.
    for i, size_kib in enumerate((50, 256, 50, 1024, 256, 50, 256, 2048, 50, 256)):
        encoded = base64.b64encode(rng.randbytes(size_kib * 1024)).decode("ascii")
        table = i in (0, 3)
        prompt = "Table Recognition:" if table else "OCR:"
        body = {"model": "PaddleOCR-VL-1.6-0.9B", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            {"type": "text", "text": prompt},
        ]}]}
        payloads.append((json.dumps(body).encode(), TABLE if table else TEXT))
    return payloads


def percentile(samples: list[float], quantile: float) -> float | None:
    return round(sorted(samples)[max(0, math.ceil(len(samples) * quantile) - 1)], 2) if samples else None


def proxy_resources(root_pid: int) -> tuple[float, int]:
    output = subprocess.check_output(["ps", "-Ao", "pid=,ppid=,time=,rss="], text=True)
    stats = [entry.split() for entry in output.splitlines() if len(entry.split()) == 4]
    pids = {root_pid}
    while True:
        children = {int(pid) for pid, parent, _, _ in stats if int(parent) in pids}
        if children <= pids:
            break
        pids.update(children)
    cpu_seconds = 0.0
    rss_kib = 0
    for pid, _, cpu, rss in stats:
        if int(pid) in pids:
            days, _, clock = cpu.rpartition("-")
            cpu_seconds += int(days or 0) * 86400
            cpu_seconds += sum(float(part) * 60**i for i, part in enumerate(reversed(clock.split(":"))))
            rss_kib += int(rss)
    return cpu_seconds, rss_kib


async def run_trial(args: argparse.Namespace, rate: int, url: str, proxy_pid: int) -> dict:
    samples = requests()
    latencies: list[float] = []
    overheads: list[float] = []
    scheduling_lags: list[float] = []
    counts: Counter = Counter()
    active: set[asyncio.Task] = set()
    sampled_rss = []
    peak_active = 0
    stop_sampling = asyncio.Event()

    async def monitor() -> None:
        while not stop_sampling.is_set():
            _, rss = await asyncio.to_thread(proxy_resources, proxy_pid)
            sampled_rss.append(rss)
            try:
                await asyncio.wait_for(stop_sampling.wait(), timeout=0.5)
            except TimeoutError:
                pass

    async with AsyncExitStack() as stack:
        # Shard the generator's own queues so HTTPX pool contention does not set the load ceiling.
        idle_per_client = math.ceil(args.max_in_flight / args.client_shards)
        clients = [await stack.enter_async_context(httpx.AsyncClient(
            timeout=args.timeout, trust_env=False,
            limits=httpx.Limits(max_connections=args.max_in_flight, max_keepalive_connections=idle_per_client),
        )) for _ in range(args.client_shards)]

        async def send(client: httpx.AsyncClient, data: bytes, expected: str) -> None:
            started = time.perf_counter()
            try:
                response = await client.post(url + CHAT, content=data, headers={"content-type": "application/json"})
                elapsed_ms = (time.perf_counter() - started) * 1000
                if response.status_code != 200:
                    counts[f"http_{response.status_code}"] += 1
                    return
                result = response.json()
                if result["choices"][0]["message"]["content"] != expected:
                    counts["unexpected_content"] += 1
                    return
                latencies.append(elapsed_ms)
                overheads.append(elapsed_ms - result["mock_service_ms"])
                counts["ok"] += 1
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as exc:
                counts[type(exc).__name__] += 1

        cpu_at_start, _ = proxy_resources(proxy_pid)
        monitor_task = asyncio.create_task(monitor())
        started = time.perf_counter()
        planned = int(args.duration * rate)
        for index in range(planned):
            due = started + index / rate
            await asyncio.sleep(max(0, due - time.perf_counter()))
            scheduling_lags.append((time.perf_counter() - due) * 1000)
            if len(active) >= args.max_in_flight:
                counts["in_flight_limit"] += 1
                continue
            task = asyncio.create_task(send(clients[index % len(clients)], *samples[index % len(samples)]))
            active.add(task)
            task.add_done_callback(active.discard)
            peak_active = max(peak_active, len(active))
        await asyncio.gather(*active)
        elapsed = max(time.perf_counter() - started, args.duration)
        stop_sampling.set()
        await monitor_task
        cpu_at_end, rss_at_end = proxy_resources(proxy_pid)

    return {
        "target_rps": rate, "offered": planned, "completed_rps_including_drain": round(counts["ok"] / elapsed, 2),
        "workers": args.workers, "upstream_delay_ms": args.delay_ms, "proxy_log_level": args.log_level,
        "client_shards": args.client_shards,
        "peak_in_flight": peak_active, "outcomes": dict(counts),
        "latency_ms": {key: percentile(latencies, q) for key, q in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))},
        "overhead_ms": {key: percentile(overheads, q) for key, q in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))},
        "client_schedule_lag_p99_ms": percentile(scheduling_lags, 0.99),
        "proxy_cpu_seconds": round(max(0, cpu_at_end - cpu_at_start), 2),
        "proxy_peak_rss_mib": round(max(sampled_rss + [rss_at_end]) / 1024, 2),
    }


@contextmanager
def running(command: list[str], log_path: Path, **options):
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, **options)
        try:
            yield process
        except Exception:
            print(log_path.read_text(errors="replace")[-4000:], file=sys.stderr)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()


def available_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(process: subprocess.Popen, url: str) -> None:
    deadline = time.monotonic() + 15
    with httpx.Client(timeout=1, trust_env=False) as client:
        while process.poll() is None and time.monotonic() < deadline:
            try:
                if client.get(url).is_success:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.1)
    raise RuntimeError(f"Service failed to start: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--proxy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rates", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--max-in-flight", type=int, default=350)
    parser.add_argument("--client-shards", type=int, default=8)
    parser.add_argument("--delay-ms", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--log-level", choices=("INFO", "WARNING"), default="INFO")
    parser.add_argument("--mock-port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mock_port is not None:
        uvicorn.run(mock_app(args.delay_ms), host="127.0.0.1", port=args.mock_port, access_log=False)
        return
    if min(*args.rates, args.duration, args.max_in_flight, args.workers, args.timeout, args.client_shards) <= 0:
        parser.error("Rates, duration, timeout, worker count, in-flight limit and client shard count must be positive.")
    if args.delay_ms < 0:
        parser.error("Delay must be nonnegative.")

    with tempfile.TemporaryDirectory(prefix="paddle-proxy-bench-") as directory:
        directory = Path(directory)
        mock_port = available_port()
        mock_url = f"http://127.0.0.1:{mock_port}"
        script = str(Path(__file__).resolve())
        with running([sys.executable, script, "--mock-port", str(mock_port), "--delay-ms", str(args.delay_ms)],
                     directory / "mock.log") as upstream:
            wait_ready(upstream, mock_url + "/v1/models")
            proxy_port = available_port()
            proxy_url = f"http://127.0.0.1:{proxy_port}"
            config = yaml.safe_load((args.project / "config.yaml").read_text())
            config["server"].update(port=proxy_port, log_level=args.log_level)
            config_path = directory / "proxy.yaml"
            config_path.write_text(yaml.safe_dump(config))
            env = {
                **os.environ, "MINICPM_PROXY_CONFIG": str(config_path), "MINICPM_PROXY_WORKERS": str(args.workers),
                "MINICPM_PROXY_HOST": "127.0.0.1", "MINICPM_PROXY_UPSTREAM_URLS": mock_url,
                "MINICPM_PROXY_UPSTREAM_API_KEY": "",
            }
            with running([str(args.proxy_python.absolute()), "-c", "from proxy.app import main; main()"],
                         directory / "proxy.log", cwd=args.project, env=env) as proxy:
                wait_ready(proxy, proxy_url + "/health")
                for rate in args.rates:
                    print(json.dumps(asyncio.run(run_trial(args, rate, proxy_url, proxy.pid))), flush=True)


if __name__ == "__main__":
    main()
