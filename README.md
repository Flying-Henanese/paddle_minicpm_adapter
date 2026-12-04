# MiniCPM-OCR proxy for PaddleOCR-VL

[中文](README_zh.md) · [Apache 2.0 license](LICENSE)

Deploy the proxy alongside the PaddleOCR-VL service. It calls a remote MiniCPM-OCR vLLM endpoint over HTTP and maps the five text, table, formula, chart, and seal prompts. PaddleX renders table OTSL directly and formats chart rows separated by `|`. You can copy this directory to the deployment environment as a standalone project.

## Install and test with uv

Use Python 3.11 or later from this directory. The examples use uv 0.13.12. `pyproject.toml` declares the dependencies, and `uv.lock` pins the resolution. These commands install the test dependencies and exercise the proxy with a simulated upstream. Run `uv lock` after changing dependencies.

```bash
uv sync --locked --extra test
uv run --locked --extra test pytest
```

## Run the proxy directly

Replace the example address and model name with your deployment values. Set `MINICPM_PROXY_UPSTREAM_API_KEY` if the upstream requires authentication. You can also set `upstream.urls` and `upstream.model_name` in [`config.yaml`](config.yaml). Use `MINICPM_PROXY_CONFIG` to select another YAML file.

```bash
export MINICPM_PROXY_UPSTREAM_URLS='http://minicpm-host:18499'
export MINICPM_PROXY_UPSTREAM_MODEL='minicpm-ocr'
bash scripts/start_proxy.sh
```

The startup script installs runtime dependencies from the lockfile. The proxy listens on `127.0.0.1:18500` by default. `MINICPM_PROXY_UPSTREAM_URLS` accepts a comma-separated list of addresses. [`scripts/start_vllm.sh`](scripts/start_vllm.sh) provides example vLLM startup flags for a CUDA upstream.

Set `MINICPM_PROXY_WORKERS` or `server.workers` to choose the number of worker processes (default 1). Each worker has its own upstream connection pool and scheduling state. In `config.yaml`, `upstream.max_connections` limits total connections (default 256), `upstream.max_keepalive_connections` limits idle connections (default 128), and `upstream.failure_cooldown_sec` controls how long a worker deprioritizes a failed endpoint (default 5 seconds). Use 0 seconds to disable cooldown.

## Run in Docker on Ascend 910B

The [Dockerfile](Dockerfile) uses the Ascend CANN 9.2.2 base image for 910B with Ubuntu 22.04 and Python 3.12. It pins the multi-platform image digest and the build-time uv version. The build stage installs runtime dependencies from `uv.lock`. The base image supports `linux/arm64` and `linux/amd64`. Docker defaults to the host architecture when you build on the target machine. The upstream vLLM service uses the NPU devices for inference.

```bash
docker build -t minicpm-paddlex-proxy:ascend910b .
docker run --rm --name minicpm-paddlex-proxy \
  -p 127.0.0.1:18500:18500 \
  -e MINICPM_PROXY_UPSTREAM_URLS='http://minicpm-host:18499' \
  -e MINICPM_PROXY_UPSTREAM_MODEL='minicpm-ocr' \
  -e MINICPM_PROXY_UPSTREAM_API_KEY \
  minicpm-paddlex-proxy:ascend910b
```

The container listens on `0.0.0.0:18500`. The example publishes the port on the host loopback interface. When PaddleOCR runs in another container, attach the proxy to the same Docker network and use `http://minicpm-paddlex-proxy:18500/v1` as the recognition backend URL. You can select an internal copy of the same base image with `--build-arg ASCEND_BASE_IMAGE=image-address`. Mount a custom YAML file read-only at `/opt/minicpm-paddlex-proxy/config.yaml` when needed.

## Check the remote model

Once the proxy starts and can reach the upstream, run the commands below in another terminal. Replace `sample.png` with a readable PNG or JPEG image.

```bash
curl -fsS http://127.0.0.1:18500/health
uv run --locked --no-dev python scripts/smoke_test.py --image sample.png
```

`/health` checks the upstream model list. The smoke test sends a live recognition request for each of the five tasks.

To measure proxy throughput with a simulated upstream, run `uv run --locked --no-dev python scripts/bench_proxy.py --rates 50 100 200`. Use `--workers 2` to compare a multi-worker setup. The benchmark reports completed requests and content mismatches, latency, proxy CPU time and estimated peak RSS.

## Configure PaddleOCR-VL

With the PaddleOCR Python API or CLI, use `vl_rec_backend=vllm-server` and `vl_rec_server_url=http://127.0.0.1:18500/v1`.

```python
from paddleocr import PaddleOCRVL

pipeline = PaddleOCRVL(
    vl_rec_backend="vllm-server",
    vl_rec_server_url="http://127.0.0.1:18500/v1",
)
for result in pipeline.predict("sample.png", use_chart_recognition=True, use_seal_recognition=True):
    result.save_to_markdown(save_path="./output")
```

For `paddlex.create_pipeline`, export the full YAML for your installed pipeline version and apply the [`genai_config` example](paddlex_config/PaddleOCR-VL-minicpm.yaml). The chart and seal tests use synthetic responses. Verify output on real documents once the service is available.
