# MiniCPM-OCR 的 PaddleOCR-VL 适配代理

[English](README.md) · [Apache 2.0 许可证](LICENSE)

代理部署在 PaddleOCR-VL 服务一侧，通过 HTTP 调用远程 MiniCPM-OCR vLLM。它适配文字、表格、公式、图表和印章五类提示词。PaddleX 直接渲染表格 OTSL，并根据 `|` 分列的文本渲染图表。整个目录可以独立复制到部署环境。

## 使用 uv 安装和测试

在本目录使用 Python 3.11 或以上版本。示例使用 uv 0.13.12。`pyproject.toml` 声明依赖，`uv.lock` 固定解析结果。以下命令安装测试依赖并使用模拟上游验证代理接口。修改依赖后，用 `uv lock` 更新锁文件。

```bash
uv sync --locked --extra test
uv run --locked --extra test pytest
```

## 直接运行代理

把示例地址和模型名改为实际部署值。上游需要鉴权时，设置 `MINICPM_PROXY_UPSTREAM_API_KEY`。也可以在 [`config.yaml`](config.yaml) 中填写 `upstream.urls` 和 `upstream.model_name`。需要使用另一个 YAML 时，设置 `MINICPM_PROXY_CONFIG`。

```bash
export MINICPM_PROXY_UPSTREAM_URLS='http://minicpm-host:18499'
export MINICPM_PROXY_UPSTREAM_MODEL='minicpm-ocr'
bash scripts/start_proxy.sh
```

启动脚本按锁文件安装运行依赖。代理默认监听 `127.0.0.1:18500`。`MINICPM_PROXY_UPSTREAM_URLS` 接受逗号分隔的多个地址。[`scripts/start_vllm.sh`](scripts/start_vllm.sh) 提供 CUDA 上游的 vLLM 启动参数示例。

通过 `MINICPM_PROXY_WORKERS` 或 `server.workers` 设置 worker 进程数，默认 1。每个 worker 独立维护连接池和上游调度状态。`config.yaml` 中 `upstream.max_connections` 限制总连接数，默认 256，`upstream.max_keepalive_connections` 限制空闲连接数，默认 128。`upstream.failure_cooldown_sec` 控制失败节点降低调度优先级的时长，默认 5 秒，设为 0 可关闭冷却。

## 在升腾 910B 环境中使用 Docker

[Dockerfile](Dockerfile) 以 Ascend CANN 9.2.2 的 910B Ubuntu 22.04、Python 3.12 镜像为基础，固定了基础镜像的多架构摘要及构建所用的 uv 版本。构建阶段从 `uv.lock` 安装运行依赖。镜像支持 `linux/arm64` 和 `linux/amd64`，在目标宿主机上构建时 Docker 默认使用宿主机架构。NPU 设备由运行模型的上游 vLLM 使用。

```bash
docker build -t minicpm-paddlex-proxy:ascend910b .
docker run --rm --name minicpm-paddlex-proxy \
  -p 127.0.0.1:18500:18500 \
  -e MINICPM_PROXY_UPSTREAM_URLS='http://minicpm-host:18499' \
  -e MINICPM_PROXY_UPSTREAM_MODEL='minicpm-ocr' \
  -e MINICPM_PROXY_UPSTREAM_API_KEY \
  minicpm-paddlex-proxy:ascend910b
```

容器监听 `0.0.0.0:18500`，示例只将端口发布到宿主机回环地址。PaddleOCR 如果运行在另一个容器中，把代理加入 PaddleOCR 所在的 Docker 网络，并将识别后端地址设为 `http://minicpm-paddlex-proxy:18500/v1`。内网镜像仓的同版本基础镜像可通过 `--build-arg ASCEND_BASE_IMAGE=image-address` 指定。需要挂载自定义 YAML 时，可只读挂载到 `/opt/minicpm-paddlex-proxy/config.yaml`。

## 检查远程模型

代理启动且上游可访问后，在另一个终端运行以下命令。用可读取的 PNG 或 JPEG 图片替换 `sample.png`。

```bash
curl -fsS http://127.0.0.1:18500/health
uv run --locked --no-dev python scripts/smoke_test.py --image sample.png
```

`/health` 检查上游模型列表。冒烟脚本实际发送五类识别请求。

用模拟上游测量代理吞吐时，运行 `uv run --locked --no-dev python scripts/bench_proxy.py --rates 50 100 200`。可添加 `--workers 2` 对比多 worker。脚本报告请求完成情况、内容差异、延迟、代理 CPU 时间和 RSS 峰值估算。

## 配置 PaddleOCR-VL

通过 PaddleOCR Python API 或 CLI 接入时，设置 `vl_rec_backend=vllm-server` 和 `vl_rec_server_url=http://127.0.0.1:18500/v1`。

```python
from paddleocr import PaddleOCRVL

pipeline = PaddleOCRVL(
    vl_rec_backend="vllm-server",
    vl_rec_server_url="http://127.0.0.1:18500/v1",
)
for result in pipeline.predict("sample.png", use_chart_recognition=True, use_seal_recognition=True):
    result.save_to_markdown(save_path="./output")
```

通过 `paddlex.create_pipeline` 接入时，先导出当前安装版本的完整管线 YAML，再应用 [`genai_config` 示例](paddlex_config/PaddleOCR-VL-minicpm.yaml)。图表和印章测试使用模拟响应。待服务可访问后，用真实文档确认输出。
