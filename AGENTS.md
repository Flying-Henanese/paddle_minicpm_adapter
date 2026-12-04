# AGENTS.md

## 项目定位

`paddle_minicpm_adapter` 是一个独立部署在 PaddleOCR-VL 一侧的 HTTP 代理。Python 包和 CLI 名称为 `minicpm-paddlex-proxy`，Python 模块为 `proxy`。调用链为 **PaddleOCR-VL/PaddleX → 本代理 → MiniCPM-OCR vLLM**。PaddleOCR-VL 负责版面分析、裁剪和文档输出，代理负责协议和识别任务适配，远程 vLLM 负责模型推理。

## 代码导航

| 路径 | 职责 |
| --- | --- |
| [`proxy/app.py`](proxy/app.py) | FastAPI 应用和 CLI 入口。`create_app()` 管理共享的上游 HTTP 客户端、健康检查、模型列表、转发重试和 SSE 生命周期。 |
| [`proxy/adapter.py`](proxy/adapter.py) | `rewrite_chat_request()` 映射提示词、重写请求并限制生成长度。`postprocess_response()` 处理非流式识别结果。 |
| [`proxy/config.py`](proxy/config.py)、[`config.yaml`](config.yaml) | Pydantic 配置模型、YAML 默认值、部署环境变量和上游 URL 处理。 |
| [`proxy/postprocess/`](proxy/postprocess/) | 重复文本截断、LaTeX 修复、OTSL 解析和图表行格式转换。保留移植代码的来源说明。 |
| [`paddlex_config/PaddleOCR-VL-minicpm.yaml`](paddlex_config/PaddleOCR-VL-minicpm.yaml) | 将 `SubModules.VLRecognition.genai_config` 合并进 PaddleOCR-VL 的完整管线配置。 |
| [`tests/test_adapter.py`](tests/test_adapter.py)、[`tests/test_app.py`](tests/test_app.py) | 适配器单元测试和 HTTP 接口测试。HTTP 测试通过 `create_app(..., transport=httpx.MockTransport(...))` 注入模拟上游。 |
| [`scripts/start_proxy.sh`](scripts/start_proxy.sh)、[`scripts/smoke_test.py`](scripts/smoke_test.py) | 启动代理和验证真实上游。`scripts/start_vllm.sh` 是 CUDA 上游的启动示例。 |

## 协议约定

- `GET /health` 检查远程上游的模型列表。`GET /v1/models` 返回可用上游的模型列表并追加去重后的 `upstream.advertised_models`。上游模型列表不可用时，两者都返回 `503`。
- `POST /v1/chat/completions` 处理最后一条 `user` 消息，把 `image_url` 块放在前面，保留图像 URL 或 data URL。提示词规则见 `routing.prompt_map`，覆盖文字、表格、公式、图表、印章五类。未命中时默认透传，`fallback_text` 使用 `OCR:` 的映射。
- 上游请求使用 `upstream.model_name`，生成长度字段统一为 `max_tokens`。默认使用任务的 token 上限并预留 prompt 空间。启用 `routing.respect_client_max_tokens` 后，客户端的 `max_tokens` 或 `max_completion_tokens` 也参与限额。多模态和采样参数由代理配置决定，`chat_template_kwargs.enable_thinking` 设为 `false`。
- 网络错误及 `502`、`503`、`504` 可触发上游切换。匹配上下文溢出标记的 `400` 会将 `max_tokens` 对半降低并重试，最低降到 256。普通上游错误保留状态码和响应体。
- 非流式后处理只修改首个选项的 `message.content`，保留 `usage` 等响应字段。表格 OTSL 交给 PaddleX 渲染；图表 OTSL 转为按 `|` 分列的行；公式可做 LaTeX 修复。`stream: true` 直接转发上游 SSE 字节，客户端断开时关闭上游流。
- 请求日志使用任务、耗时、状态和图片大小等元数据。维护日志时避免记录密钥、图像数据和未经匹配的提示词正文。

## 使用与部署

主要部署场景是昇腾 910B。按 [昇腾部署与验收流程](.harness/workflows/ascend-deploy-and-validate.md) 依次准备 MiniCPM-OCR vLLM、启动本代理、接入 PaddleOCR-VL，再用真实文档检查 Markdown 和结构化结果。[Harness 入口](.harness/README.md) 汇总可复用的操作流程和验证入口。

| 组件 | 用法 |
| --- | --- |
| MiniCPM-OCR vLLM | 独立部署的识别服务。`MINICPM_PROXY_UPSTREAM_URLS` 指向它的 HTTP 地址，`MINICPM_PROXY_UPSTREAM_MODEL` 取其 `/v1/models` 返回的模型 ID，例如 `minicpm-ocr`。 |
| `minicpm-paddlex-proxy` | 本仓库交付的 HTTP 适配代理。在 PaddleOCR-VL 一侧运行。昇腾镜像可以直接用 Docker 启动，代理只消耗 CPU，无需 NPU 设备映射。 |
| PaddleOCR-VL / PaddleX | 负责版面检测、裁剪和文档输出。在 `PaddleOCR-VL-1.6` 完整管线的 `SubModules.VLRecognition.genai_config` 中选用 `vllm-server`，将 `server_url` 指向代理的 `/v1`。业务侧调用 PaddleX Serving 的 `POST /layout-parsing`。 |

`PP-StructureV3` 项目的虚拟环境可以复用，接入时加载 `PaddleOCR-VL` 管线配置。`scripts/start_vllm.sh` 使用 CUDA 的 `FLASH_ATTN`，昇腾上游按模型及 NPU 运行时的部署说明启动。PaddleOCR-VL 的版面模型使用 PaddleX 环境所配置的设备，MiniCPM-OCR 的识别推理由上游 vLLM 使用其分配的设备。

- `load_config()` 按显式路径、`MINICPM_PROXY_CONFIG`、默认 `config.yaml` 的顺序选取配置文件。wheel 安装会提供默认配置。`MINICPM_PROXY_HOST`、`MINICPM_PROXY_UPSTREAM_URLS`、`MINICPM_PROXY_UPSTREAM_MODEL` 和 `MINICPM_PROXY_UPSTREAM_API_KEY` 覆盖对应字段。多个上游地址以逗号分隔，地址可以包含 `/v1`。
- `MINICPM_PROXY_WORKERS` 覆盖 `server.workers`。各 worker 独立维护上游连接池、在途请求数和失败冷却状态。流式请求在上游连接关闭后释放计数。
- 本地默认监听 `127.0.0.1:18500`，Docker 默认监听 `0.0.0.0:18500`。PaddleOCR-VL 使用 `backend: vllm-server`，`server_url` 指向**代理**的 `/v1`。容器互调时使用同一 Docker 网络中的代理服务名，例如 `http://minicpm-paddlex-proxy:18500/v1`。代理的上游地址另行配置为真实 vLLM 服务。
- [Dockerfile](Dockerfile) 使用固定摘要的昇腾 910B CANN 9.2.2 / Ubuntu 22.04 / Python 3.12 基础镜像，支持 `linux/arm64` 和 `linux/amd64`。镜像构建依赖 `uv.lock`，发布镜像只安装运行依赖。

## 开发和验证

项目支持 Python 3.11+。`pyproject.toml` 定义依赖和 CLI 入口 `proxy.app:main`，`uv.lock` 固定依赖版本。示例和 Docker 构建使用 uv 0.13.12。

```bash
uv sync --locked --extra test
uv run --locked --extra test pytest
uv lock --check
```

离线测试覆盖请求映射、配置覆盖、响应格式、健康检查、故障切换、上下文重试和流式断开。真实上游可访问且代理已启动时，可运行 `uv run --locked --no-dev python scripts/smoke_test.py --image sample.png` 验证五种识别请求。真实文档的解析和排版通过 PaddleOCR-VL 端到端验证。

修改依赖时用 uv 更新 `pyproject.toml` 和 `uv.lock`。修改公开配置或部署命令时同步更新 [英文 README](README.md) 和 [中文 README](README_zh.md)，保持命令、配置键和示例地址一致。
