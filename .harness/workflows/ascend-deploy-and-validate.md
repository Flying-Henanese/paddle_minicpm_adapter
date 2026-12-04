# 昇腾 910B 部署与验收

业务请求经过 **PaddleOCR-VL / PaddleX Serving → `minicpm-paddlex-proxy` → MiniCPM-OCR vLLM**。PaddleOCR-VL 在自己的运行环境中做版面检测、裁剪和文档输出。代理负责识别协议适配，容器只运行 HTTP 服务，无需挂载昇腾设备。MiniCPM-OCR vLLM 独立管理模型及推理设备，允许部署在同一台昇腾服务器或另一台可达的推理服务器上。

## 1. 确认 MiniCPM-OCR 上游

确认代理所在网络能够访问上游的 `GET /v1/models` 和 `POST /v1/chat/completions`。记录 `/v1/models` 中实际用于识别的 `data[].id`，并确认服务支持图片 `image_url`、请求级 `mm_processor_kwargs` 和关闭思考的 `chat_template_kwargs`。若 vLLM 构建通过 `--trust-request-mm-kwargs` 放行请求级参数，在该上游的启动参数中配置它。`/v1/models` 可用只验证了模型列表，识别请求还需在验收阶段实测。

```bash
curl -fsS http://minicpm-host:18499/v1/models
```

以上地址是示例。上游开启鉴权时，为直连检查添加 `Authorization: Bearer` 请求头，并将同一密钥通过部署环境注入 `MINICPM_PROXY_UPSTREAM_API_KEY`。在昇腾上新建上游时，先核对目标机的驱动、固件和运行时与 MiniCPM-OCR 昇腾适配版本的要求。仓库中的 CUDA 启动脚本使用 `FLASH_ATTN`，昇腾的模型加载与启动参数由相应上游部署负责。 [MiniCPM-OCR 官方多芯部署说明](https://github.com/OpenBMB/MiniCPM-OCR/blob/main/docs/flagos_deploy_zh.md)

## 2. 在 PaddleOCR-VL 一侧启动代理

在本仓库根目录构建镜像。示例以宿主机上的 PaddleX 或本机调试为例，把代理端口发布到宿主机回环地址。将地址和模型 ID 替换为步骤 1 的结果。[Dockerfile](../../Dockerfile)

```bash
docker build -t minicpm-paddlex-proxy:ascend910b .
docker run --rm --name minicpm-paddlex-proxy \
  -p 127.0.0.1:18500:18500 \
  -e MINICPM_PROXY_UPSTREAM_URLS='http://minicpm-host:18499' \
  -e MINICPM_PROXY_UPSTREAM_MODEL='minicpm-ocr' \
  -e MINICPM_PROXY_UPSTREAM_API_KEY \
  minicpm-paddlex-proxy:ascend910b
```

镜像内监听 `0.0.0.0:18500`。内网构建可通过 `--build-arg ASCEND_BASE_IMAGE=内网镜像地址` 指定相同版本的基础镜像。自定义代理 YAML 可只读挂载到 `/opt/minicpm-paddlex-proxy/config.yaml`。多个上游以逗号分隔，每个地址都可带 `/v1`。

| PaddleX 的运行位置 | 配置中的代理地址 |
| --- | --- |
| 与代理同一宿主机且在宿主机进程中运行 | `http://127.0.0.1:18500/v1` |
| 与代理位于同一个 Docker 网络 | `http://minicpm-paddlex-proxy:18500/v1` |

PaddleX 在容器里时，启动代理时加 `--network <PaddleX 所在的 Docker 网络>`，或由 Compose 将两个服务加入同一网络。若 MiniCPM-OCR 也在这个网络，可用它的服务名作为上游地址。容器内的 `127.0.0.1` 指向容器自身。同机部署的上游若是宿主机进程，需让它监听代理容器能访问的地址。

## 3. 接入 PaddleOCR-VL 和 Serving

使用与昇腾适配的 PaddlePaddle、PaddleX 及其 Serving 和 GenAI 客户端依赖。保留部署环境原有的设备映射和模型缓存。可以复制已有的完整 PaddleOCR-VL 1.6 管线 YAML，或在 PaddleX 环境的空目录导出一份。`PP-StructureV3` 可提供现成的 Python 环境，启动时加载 PaddleOCR-VL 管线。 [PaddleX 3.7 的管线配置与 Serving 说明](https://paddlepaddle.github.io/PaddleX/3.7/en/pipeline_usage/tutorials/ocr_pipelines/PaddleOCR-VL.html)

```bash
paddlex --get_pipeline_config PaddleOCR-VL-1.6
cp PaddleOCR-VL-1.6.yaml PaddleOCR-VL-1.6-minicpm.local.yaml
```

在复制的完整 YAML 中合并以下字段，保留 `VLRecognition.model_name` 和 `LayoutDetection` 等配置。代理会把管线提交的模型名改写为步骤 1 的真实模型 ID。示例并发 `2` 用于首次验收，部署后按目标吞吐和上游容量调节。 [仓库配置片段](../../paddlex_config/PaddleOCR-VL-minicpm.yaml)

```yaml
SubModules:
  VLRecognition:
    genai_config:
      backend: vllm-server
      server_url: http://127.0.0.1:18500/v1
      max_concurrency: 2
```

在 `npu:0` 是 PaddleX 进程可见的第一张 NPU 时，可用以下命令启动。容器部署时，在 PaddleX 容器内监听 `0.0.0.0` 并按部署配置发布端口。复用已有 PaddleOCR-VL Compose 栈时，将 API 服务挂载改好的完整 YAML，并同步调整 `depends_on` 或启动顺序，使其等待代理可用。改接 MiniCPM-OCR 的管线只依赖代理提供识别后端。

```bash
paddlex --serve --pipeline PaddleOCR-VL-1.6-minicpm.local.yaml \
  --device npu:0 --host 127.0.0.1 --port 8080
```

## 4. 分层验收

从能访问代理的一侧验证模型列表和实际识别。下面在代理仓库根目录运行，`sample.png` 为本地文字裁剪图。容器互调场景可在同网络执行并用实际地址替换示例地址。 [冒烟脚本](../../scripts/smoke_test.py)

```bash
curl -fsS http://127.0.0.1:18500/health
curl -fsS http://127.0.0.1:18500/v1/models
uv run --locked --no-dev python scripts/smoke_test.py \
  --base-url http://127.0.0.1:18500/v1 --image sample.png
```

- `/health` 返回 `status: ok` 后，确认 `upstream_models` 包含配置的模型 ID。`/v1/models` 还应列出对应的 PaddleOCR-VL 模型别名。健康检查 `503` 时，优先核对上游地址、网络和鉴权。模型列表通过但识别返回 `400` 时，检查原始错误、真实模型 ID 和上游对多模态参数的支持。
- 冒烟脚本用同一张裁剪图发送文字、表格、公式、图表和印章请求，验证请求可完成且响应格式正确。实际质量用对应类型的整页样本验收。

向 PaddleX Serving 发整页请求。先用 `sample.png 1` 检查图片，再用 `sample.pdf 0` 检查 PDF。

```bash
python3 - sample.png 1 <<'PY' | curl -fsS -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:8080/layout-parsing > paddleocr-result.json
import base64
import json
import sys
from pathlib import Path

path, file_type = sys.argv[1:]
print(json.dumps({
    "file": base64.b64encode(Path(path).read_bytes()).decode("ascii"),
    "fileType": int(file_type),
    "visualize": False,
    "returnMarkdownImages": False,
    "showFormulaNumber": True,
}))
PY
```

确认响应 `errorCode` 为 `0`，逐页检查 `result.layoutParsingResults[].markdown.text` 和 `prunedResult.parsing_res_list`。至少对照一页多栏正文、一张含合并单元格的表、一页公式和一处小字号编号。业务使用图表或印章时，在请求中启用 `useChartRecognition` 或 `useSealRecognition` 并检查对应样本。Markdown 省略页眉、页脚等内容时，先核查结构化结果。需要在 Markdown 中纳入这些块时可传 `markdownIgnoreLabels: []`。公式编号通过 `showFormulaNumber: true` 写入 Markdown，需要 Markdown 引用的图片时可将 `returnMarkdownImages` 设为 `true`。

已知 CUDA 基线来自 a100 的 PaddleOCR 3.7.0 / PaddleX 3.7.2。合成 PNG 和单页 PDF 已跑通，另抽查了 6 页 OmniDocBench，观察到小字号编号误读和表格撇号二次转义。昇腾上线验收需在目标机重跑上述步骤，并记录驱动、镜像、管线版本、样本和输出。 [OmniDocBench](https://github.com/opendatalab/OmniDocBench)
