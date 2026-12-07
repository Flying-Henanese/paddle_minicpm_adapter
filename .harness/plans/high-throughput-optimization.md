# 高吞吐性能优化改造计划

面向 **PaddleOCR-VL / PaddleX → `minicpm-paddlex-proxy` → MiniCPM-OCR vLLM** 链路的高并发场景（目标稳定支撑 **50~200+ RPS** 及 **50+ running requests**），记录当前瓶颈分析、分阶段改造方案、架构权衡与验收清单。

## 1. 背景与架构结论

- **端到端耗时分布**：推理主要耗时位于上游 MiniCPM-OCR vLLM（单次推理通常 `300 ms ~ 3000 ms`）以及 PaddleX 侧版面检测、裁剪与图像编码。经过针对性优化后，代理层对常规裁剪块（`50~300 KB`）增加的额外延迟仅约 `1~3 ms`（`1~2 MB` 大图约 `5~15 ms`），占全链路比例约 `1% ~ 3%`。
- **吞吐与并发口径**：区分 **in-flight 并发（vLLM running requests ≥ 50）** 与 **RPS ≥ 50 req/s**。按利特尔法则 `在途并发 = RPS × 平均推理耗时`，若平均推理耗时为 `1.5 s ~ 6 s`，则持续 `50 RPS` 对应 `75 ~ 300` 个在途请求。
- **当前路线决策**：**保留独立 HTTP 代理，实施 P0 + P1 定向性能改造**，保持对 PaddleX 零侵入的同时消除单事件循环阻塞与热路径 CPU 瓶颈；仅在满足特定触发条件时，再考虑合入 PaddleOCR 源码或使用 Go / Rust 重写。

## 2. 现状瓶颈清单

| 瓶颈项 | 代码位置 | 根因与高并发影响 |
| --- | --- | --- |
| 后处理 $O(N^2)$ 同步阻塞 | [repeat_truncate.py](../../proxy/postprocess/repeat_truncate.py#L13-L35) | 该模块源自 MiniCPM-OCR SDK 的防复读兜底（配合 `no_repeat_ngram_size`）。其中规则 2（L27-L34）`unit_len` 遍历至 `N // 2` 且每轮分配并比较 `unit * count` 与整串切片，时间与临时内存分配均为 $O(N^2)$；规则 1（L13-L25）每轮也至少执行 3 次 `unit_len` 切片（$O(N^2)$）。OTSL 表格使用 `<nl>` 换行而不含 `\n`，大表格（≥ 5000 字符，上限 `max_tokens: 8192`）会同步阻塞事件循环（约 2.8 万字中文 OTSL 在 Apple Silicon 耗时约 28 ms，在昇腾 910B 鲲鹏 ARM 单核可达 80~100 ms）。 |
| 请求改写热路径拷贝与重复 dump | [adapter.py](../../proxy/adapter.py#L88-L93)、[adapter.py](../../proxy/adapter.py#L104-L107) | `len(url.partition(",")[2])` 为统计长度而拷贝整段 base64 字符串；每次请求均重复调用 `config.decode.model_dump()` 与 `config.mm.model_dump()`。 |
| 纯 Python HTTP 解析与标准库 JSON | [pyproject.toml](../../pyproject.toml)、[app.py](../../proxy/app.py#L47) | 仅依赖裸 `uvicorn`（默认 `asyncio` + 纯 Python `h11`），且入站解析（`app.py#L186`）、出站转发（`app.py#L47`）、响应解析与返回（`app.py#L223`、`L233`）均使用标准库 `json`，在 `1~3 MB` 大图高 RPS 下 CPU 消耗显著。 |
| 固定单进程单核运行 | [app.py](../../proxy/app.py#L247-L252) | `main()` 直接将 `create_app(config)` 实例传入 `uvicorn.run`，无法通过 `workers` 利用多核，且同步 CPU 开销会直接卡住所有在途协程。 |
| 连接池上限硬编码 | [app.py](../../proxy/app.py#L149) | 硬编码 `max_connections=256, max_keepalive_connections=128` 不可配置。当 `50+ RPS` 叠加慢请求堆积（如在途 > 256）时会在连接池排队；并发超过 128 后多余连接频繁建断连。 |
| 多上游随机选点无熔断 | [app.py](../../proxy/app.py#L34-L79) | 仅通过 `random.shuffle(urls)` 轮询，缺乏最少在途并发（least-in-flight）调度与故障/慢节点短期冷却，高并发下任一上游异常会拖垮整体尾延迟。 |
| 上下游配置并发偏保守 | [PaddleOCR-VL-minicpm.yaml](../../paddlex_config/PaddleOCR-VL-minicpm.yaml#L7)、[start_vllm.sh](../../scripts/start_vllm.sh#L15) | PaddleX 示例 `max_concurrency: 32`、单实例 vLLM 示例 `--max-num-seqs 32`，若不按集群容量同步放开，代理未达瓶颈前上下游就会先限流。 |

## 3. 分阶段改造计划

### P0：零新增依赖，消除事件循环阻塞与热路径拷贝

1. **将 [repeat_truncate.py](../../proxy/postprocess/repeat_truncate.py) 重构为严格 $O(N)$ 并保持语义等价**
   - 保留文件头来自 MiniCPM-OCR SDK 的来源说明，以及 [config.yaml](../../config.yaml#L45) 中的 `postprocess.truncate_repetitive` 开关。
   - **规则 2（L27-L34）**：将周期探测上限从 `N // 2` 收缩至 `N // 10`（因为仅 `count >= 10` 时截断），并用一次 $O(N)$ 的 **Z-algorithm** 计算 `z` 数组，以 `z[k] >= (count - 1) * k` 判定整串周期重复（同时保留尾部非整除余数时 `break` 的原始语义），消除每轮 `unit * count` 整串拼接与切片拷贝。
   - **规则 1（L13-L25）**：对 `stripped` 的反转串计算一次 $O(N)$ 的 Z-algorithm，直接通过 `count = 1 + z_rev[k] // k` 得到末尾连续重复次数，替换内层切片 `while` 循环。
   - **补齐单测**：在 [test_adapter.py](../../tests/test_adapter.py)（或独立测试文件）补充单行尾部循环、整串周期（含尾部余数与最小周期优先）、多行重复及 28k 中文 OTSL 大表不误截断且耗时达标（亚毫秒~数毫秒级）的测试。

2. **清理 [adapter.py](../../proxy/adapter.py) 热路径冗余开销**
   - 计算 `image_b64_bytes`（L104-L107）时，将 `len(url.partition(",")[2])` 替换为基于 `url.find(",")` 的索引长度差计算，避免为统计字节数而拷贝整段 base64。
   - 预缓存 `config.decode.model_dump()` 与 `config.mm.model_dump()`（或在配置不可变假设下缓存到转换上下文），避免每个请求重复构建字典。

### P1：升级运行时与 JSON 编解码，支持多 Worker、连接池配置与智能调度

1. **升级 ASGI 运行时与 JSON 序列化**（[pyproject.toml](../../pyproject.toml)、[uv.lock](../../uv.lock)、[app.py](../../proxy/app.py)）
   - 将 `uvicorn>=0.30` 升级为 `uvicorn[standard]>=0.30`，在 Linux（含昇腾 910B 的 `linux/arm64` 与 `linux/amd64`）上自动启用 C 扩展 `uvloop` 与 `httptools` 替代 `h11`。
   - 引入 `orjson`（需核对 `uv.lock` 同时锁定 `linux/arm64` 与 `linux/amd64` 预编译 wheel，适配 [Dockerfile](../../Dockerfile)）处理入站请求解析、出站请求体序列化、非流式响应输出及结构化日志序列化，并确保非法 JSON / 非法 UTF-8 仍按既有契约返回 `400`。

2. **支持多 Worker 与可配置连接池**（[config.py](../../proxy/config.py)、[config.yaml](../../config.yaml)、[app.py](../../proxy/app.py)）
   - `ServerConfig` 新增 `workers: PositiveInt = 1`（并支持部署环境变量 `MINICPM_PROXY_WORKERS` 覆盖）；`main()` 在 `workers > 1` 时改用 import string `"proxy.app:app"` 启动（当前 `create_app()` 已在 `lifespan` 中调用 `load_config()`，可直接支持多进程隔离初始化）。
   - `UpstreamConfig` 新增 `max_connections: PositiveInt = 256` 与 `max_keepalive_connections: PositiveInt = 128`，默认保持向后兼容，高并发慢请求场景可按单 worker 目标并发调大。
   - 按 [AGENTS.md](../../AGENTS.md) 要求，同步更新 [config.yaml](../../config.yaml)、[English README](../../README.md) 与 [中文 README](../../README_zh.md) 中的公开配置说明与环境变量文档。

3. **多上游 Least-In-Flight 调度与短期冷却**（[app.py](../../proxy/app.py)、[config.py](../../proxy/config.py)、[test_app.py](../../tests/test_app.py)）
   - 在各 worker 的 `app.state` 中维护每个上游 URL 的当前 `in_flight` 计数及失败冷却截止时间（可配置冷却时长如 `failure_cooldown_sec`，默认 5~10 s）。
   - 每次选点优先从“未处于冷却期”的上游中按 `in_flight` 升序挑选（同值随机打散），当全部节点均在冷却期时降级退回全部列表重试，继续保留 `502/503/504`/网络错误 failover 与 `400` 上下文溢出折半降低 `max_tokens` 的既有协议语义。
   - 同步调整 [test_app.py](../../tests/test_app.py) 中依赖 `monkeypatch.setattr("proxy.app.random.shuffle", ...)` 的用例，并补充 least-in-flight 选点及冷却摘除/恢复单元测试。

### P2：离线压测、全链路联动与备选架构触发条件

1. **建立可复现的离线压测脚本**
   - 新增压测脚本（如 `scripts/bench_proxy.py`），在本地启动高并发 mock 上游（模拟 `0.5 s ~ 2 s` 推理延迟，混合返回常规文本、28k 中文 OTSL 大表、以及 `50 KB ~ 2 MB` 请求 base64 图片）。
   - 在 `50 / 100 / 200 RPS` 与 `50 ~ 300` 在途并发下对比改造前后的代理 P50 / P95 / P99 额外延迟、CPU 占用、RSS 内存与错误率。

2. **全链路协同调优**
   - 放开上游能力与客户端并发：调大 [PaddleOCR-VL-minicpm.yaml](../../paddlex_config/PaddleOCR-VL-minicpm.yaml) 的 `max_concurrency`，以及 MiniCPM-OCR vLLM 侧的 `--max-num-seqs` 与多实例副本数。
   - 核查 PaddleX 侧传出的裁剪图编码格式：若当前为无损 PNG，评估改为高质量 JPEG，通常可将请求体缩小 `3 ~ 8 倍`，同时降低代理 JSON 开销、网络传输与 vLLM 视觉预处理耗时。

3. **架构备选路线与触发条件**
   - **合入 PaddleOCR / PaddleX 源码**：仅在同时满足以下条件时考虑——（1）已维护私有 PaddleOCR 分支且无需紧跟上游升级；（2）多 vLLM 负载均衡与故障摘除已由 Nginx / Envoy / K8s Gateway 统一接管；（3）打算同步改造 PaddleX 侧发图编码。可省去 1 跳本地 HTTP 与二次序列化（约 `1~10 ms`）及独立代理进程资源，代价是与 PaddleX 强耦合。
   - **Go / Rust 重写代理**：仅当单机需持续承载 `500+ RPS` 或数百 MB/s 级大图流量、且 Python 多 worker CPU/内存已成为显著瓶颈时启动。

## 4. 验收标准与执行检查清单

- **离线单测与锁文件**：修改依赖与代码后执行 `uv run --locked --extra test pytest` 与 `uv lock --check` 全部通过。
- **离线压测指标**：在 `50 ~ 100 RPS`（混合 `200 KB ~ 1 MB` 图像与大表格 OTSL 响应）模拟负载下，代理自身引入的 P99 额外延迟 `< 15 ms`，无事件循环明显卡顿、无连接池耗尽或非预期 `5xx`。
- **昇腾 910B 实机复验**：按 [昇腾部署与验收流程](../workflows/ascend-deploy-and-validate.md) 重新构建 `linux/arm64` 镜像并完成整页文档与高并发稳定性验证。
