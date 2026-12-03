# syntax=docker/dockerfile:1
ARG ASCEND_BASE_IMAGE=quay.io/ascend/cann:9.2.2-910b-ubuntu22.04-py3.12@sha256:f38e12258b8eb3a5f0ce92800bd718f767681c6577b84c4c667c95dae7f57794
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.12@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff

FROM ${UV_IMAGE} AS uv-bin

FROM ${ASCEND_BASE_IMAGE} AS builder
USER root
WORKDIR /opt/minicpm-paddlex-proxy
ENV PYTHONPATH="" \
    UV_PYTHON_DOWNLOADS=never \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_LINK_MODE=copy

COPY --from=uv-bin /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md LICENSE config.yaml ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --python 3.12

COPY proxy/ ./proxy/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --python 3.12

FROM ${ASCEND_BASE_IMAGE}
WORKDIR /opt/minicpm-paddlex-proxy
COPY --from=builder /opt/minicpm-paddlex-proxy/.venv ./.venv
COPY config.yaml ./

ENV PATH="/opt/minicpm-paddlex-proxy/.venv/bin:${PATH}" \
    PYTHONPATH="" \
    PYTHONUNBUFFERED=1 \
    MINICPM_PROXY_CONFIG=/opt/minicpm-paddlex-proxy/config.yaml \
    MINICPM_PROXY_HOST=0.0.0.0

EXPOSE 18500
USER 10001:10001
HEALTHCHECK --interval=30s --timeout=8s --start-period=15s \
    CMD ["python", "-c", "from urllib.request import ProxyHandler, build_opener; from proxy.config import load_config; build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{load_config().server.port}/health', timeout=6).close()"]
ENTRYPOINT ["/opt/minicpm-paddlex-proxy/.venv/bin/minicpm-paddlex-proxy"]
