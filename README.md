# Qwen4-35B-A3B Colab G4 极速多模态启动器

面向 **Google Colab G4 (`RTX PRO 6000 Blackwell 96GB`)** 的通用大模型一键部署与本机 CLI 工具。默认开箱即用 **`Infernix`（`NVFP4-Dense8` + `DFlash2` 投机解码 + `INT8 KV Cache` + 1M 原生上下文 + 4M 共享显存 KV 池 + 8 路并发 + 无损视觉识图）**，同时支持自动识别 Hugging Face 任意魔改版仓库的 **`llama.cpp` (GGUF)** 与 **`vLLM` (Safetensors)**，并通过内置安全反代暴露统一的 OpenAI / Anthropic 兼容公网端点与 SSE 实时监控后台。

> 🌐 **在线展示页（GitHub Pages）**：https://luodaoyi.github.io/qwen4-35b-a3b/  
> 内含本模型通过 DeepSeek Harness 实测生成的 **Three.js 3D 交互作品**（[鹈鹕骑自行车](./docs/demos/pelican-bicycle.html)、[骑行少女](./docs/demos/girl-bicycle.html)）及监控台实拍图。

---

## 核心特性

- **三引擎自动识别**（`engine: "auto"`）：
  - 含 `.infernix` / `.ninfer` → **Infernix**（自动检测并安装 CUDA 13.4+ Toolkit，编译 `sm_120a` Release，开启 `DFlash2` 投机解码、`Prefix Cache`、`INT8 KV`、`1M` 上下文与最高 `8` 路并发，并原生支持 **Loop 隐空间循环深度外挂**）。
  - 含 `.gguf` → **llama.cpp**（自动匹配 CUDA 版本预编译包，自动拉取主权重与 `mmproj` 视觉编码器）。
  - 其他权重 → **vLLM**（直接托管原始 / FP8 / AWQ 权重）。
- **原生 Loop 隐空间循环深度外挂（`Looped-Qwen4-35B-A3B v2.2`）**：
  - 启动时交互式提醒选择是否开启 Loop（关闭 / `T=2` 推荐 / `T=3` 最深循环），自动下载 `ckpt_best.safetensors` + `ckpt_best.json`（仅占 `49 MiB` 显存）并按档位安全匹配 KV 容量，兼容 `DFlash2` 投机解码。
- **内置轻量安全反代 & 实时监控面板**：
  - 统一 `Authorization: Bearer <api_key>` 与 `x-api-key` 鉴权，自动屏蔽 `/metrics`（返回 `403`）。
  - 支持自定义简洁 **`model_alias`**（默认对外暴露 `Qwen4-35B-A3B`，自动双向映射后端真实模型名）。
  - **强制开启思考模式（Think）**：兼容 OpenAI Chat、OpenAI Responses、Anthropic Messages 三种协议，未传或传 `off`/`none` 时自动兜底为 `low`，其他等级自动映射。
  - **Loop 状态条 + 右下角浮动 Tips 窗口**：面板实时展示是否加载 Loop、加载的外挂文件与循环深度，并在右下角提供不触发布局抖动、可折叠的浮动 Tips 窗口（实时推理状态 + 最近 30 条推理历史记录）。
- **双使用模式**：既可直接在 Google Colab 网页运行 `colab_llm_launcher.ipynb`，也可在本机通过零依赖 Node.js CLI 一键抢卡、部署、对话、识图与释放实例。

---

## 方式一：Google Colab Notebook 一键运行（最简单）

1. 将仓库中的 [`colab_llm_launcher.ipynb`](./colab_llm_launcher.ipynb) 上传到 Google Drive 并用 Google Colab 打开。
2. 右上角「更改运行时类型」选择 **G4 GPU**（推荐）。
3. 在第 1 个 Cell 的 `#@param` 表单中按需填写：
   - `MODEL_REPO`：默认 `yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix`
   - `MODEL_ALIAS`：默认 `Qwen4-35B-A3B`
   - `API_KEY`：建议填入固定密钥（留空则每次随机生成）
   - `CLOUDFLARED_TOKEN` 与 `CLOUDFLARED_PUBLIC_URL`：填入你自己的 Cloudflare Zero Trust 固定域名隧道（留空则尝试免注册临时隧道）
4. 点击 **「全部运行」**，等待自动环境配置与模型加载完成后，输出区域会打印可直接填入客户端的 **API Base** 与 **API Key**。

---

## 方式二：本机 CLI 一键抢卡与控制

### 1. 前置准备

- **Node.js 20+**（本工具本机端零第三方 npm 依赖）
- 已安装并登录 **`agy-colab-panel`** 算力面板（用于复用 Colab OAuth 登录态、后台抢卡队列、保活与 Proxy）
- **公网隧道（推荐 Cloudflare 固定域名隧道）**：
  - 在 Cloudflare Zero Trust 控制台（Networks → Tunnels）创建一个 Cloudflared 隧道，添加 Public Hostname（例如 `https://llm.example.com` 指向 `http://127.0.0.1:8000`），并复制 Tunnel Token。

### 2. 创建本地配置 `config.local.json`

复制 [`config.example.json`](./config.example.json) 为 `config.local.json`（已加入 `.gitignore`，不会被提交）：

```json
{
  "api_key": "sk-colab-your-fixed-key",
  "tunnel": "cloudflare",
  "cloudflared_token": "your-cloudflare-tunnel-token",
  "cloudflared_public_url": "https://llm.example.com"
}
```

> 如需访问 Hugging Face 上的受限（Gated）仓库，可在 `config.local.json` 中额外添加 `"hf_token": "hf_xxx"`。

### 3. 常用命令

```powershell
# 1) 一键抢 G4 实例并部署默认模型（Infernix + NVFP4 + DFlash2 + 1M 上下文 + 8 路并发）
node launcher.mjs start

# 2) 查看当前 CU 余额、活跃实例与隧道在线探活
node launcher.mjs status

# 3) 本机命令行文本对话与多模态识图测试
node launcher.mjs chat "用一句话介绍你自己"
node launcher.mjs chat "描述这张图片的内容" --image .\demo.png

# 4) 用完释放 Colab 实例（重要：避免持续消耗 CU）
node launcher.mjs stop
```

### 4. 切换其他 Hugging Face 魔改模型

```powershell
# 示例 A：切换其他 GGUF 模型（自动识别走 llama.cpp）
node launcher.mjs start --repo owner/Qwen4-35B-A3B-Custom-GGUF --quant Q6_K --ctx 1048576 --alias Qwen4-Custom

# 示例 B：如果 GGUF 仓库未打包 mmproj，可借用上游视觉编码器
node launcher.mjs start --repo owner/text-only-GGUF --quant Q6_K --fallback-mmproj unsloth/Qwen4-35B-A3B-GGUF

# 示例 C：通过 --hf-token 拉取 Gated 仓库
node launcher.mjs start --repo owner/gated-model-repo --hf-token hf_xxx
```

### 5. CLI 参数速查

| 参数 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `--repo <id>` | Hugging Face 模型仓库 ID | `yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix` |
| `--alias <name>` | 对外暴露的模型名 | `Qwen4-35B-A3B` |
| `--engine <name>` | 强制指定引擎 (`auto` / `infernix` / `llama.cpp` / `vllm`) | `auto` |
| `--concurrency <n>` | Infernix 并发数（1–8） | `8` |
| `--kv-capacity <n>` | Infernix 显存共享 KV 总容量（tokens） | `4194304`（按 Loop 档位自动适配） |
| `--loop <mode>` | Loop 外挂开关（`ask` / `on` / `off`） | `ask`（交互式启动时询问） |
| `--loop-passes <n>` | Loop 核心层循环深度（`1–8`，`v2.2` 训练上限 `3`） | `2` |
| `--loop-repo <id>` | Loop 外挂 Hugging Face 仓库 | `sliderforthewin/Looped-Qwen4-35B-A3B` |
| `--loop-file <name>` | Loop 外挂权重文件名（自动拉取同名 `.json`） | `ckpt_best.safetensors` |
| `--loop-prompt-split` | Prefill 阶段核心层只跑 1 遍以加速长输入（可选） | `false` |
| `--quant <str>` | GGUF 量化文件名关键词 | `Q6_K` |
| `--ctx <n>` | 上下文长度（llama.cpp / vLLM） | `1048576` |
| `--kv <type>` | llama.cpp KV Cache 量化 (`q8_0` / `q4_0` / `f16`) | `q8_0` |
| `--wait-min <n>` | 排队抢卡最大等待分钟数 | `120` |
| `--api-key <key>` | 固定 Bearer / x-api-key 鉴权密钥 | 配置文件或随机生成 |
| `--cf-token` / `--cf-url` | 覆盖 Cloudflare Tunnel Token 与公网域名 | 读取配置 |

---

## Loop 隐空间循环深度外挂（Looped-Qwen4-35B-A3B v2.2）

本启动器原生集成了 Jason Titus 的 **Looped-Qwen4-35B-A3B (`v2.2`)** 隐空间循环深度外挂（`sliderforthewin/Looped-Qwen4-35B-A3B`），通过 Infernix 原生 `--loop-adapter` 在运行时加载（不修改底座权重，仅额外占用 **`49 MiB`** 显存），让模型 40 层中的核心中间层（**Layers 12–27**）在每个 token 生成时循环执行 $T$ 遍，显著增强复杂编码、数学与多步 Agent 推理深度，同时完整兼容 **Heretic 去审查底座**与 **`DFlash2` 投机解码**。

### 1. 启动方式（交互式询问 / 命令行直开）

默认配置 `"infernix_loop_enabled": "ask"`，运行 `node launcher.mjs start` 时会自动提示选择：
- **`[0]` 关闭 Loop**：标准直通模式（`T=1`），自动配 `6M` KV 容量，追求极限速度。
- **`[2]` 开启 Loop `T=2`（推荐）**：平衡推理深度与速度（56 层访问），自动配 `4M` KV 容量。
- **`[3]` 开启 Loop `T=3`（最深循环）**：达到 `v2.2` 训练上限（72 层访问），最强编码/推理深度，自动配 `3.25M` KV 容量防止 OOM。

也可以通过命令行或 `config.local.json` 直接跳过交互：

```powershell
# 开启 Loop T=2（默认推荐，4M KV）
node launcher.mjs start --loop on --loop-passes 2 --kv-capacity 4194304

# 开启 Loop T=3 最深循环（3.25M KV，预留 ~5.7 GiB 显存余量）
node launcher.mjs start --loop on --loop-passes 3 --kv-capacity 3407872

# 关闭 Loop（标准 6M KV 满速模式）
node launcher.mjs start --loop off --kv-capacity 6291456
```

### 2. Colab G4 (96GB) 各档位实测对比

| 档位 | 层访问数 / token | 推荐 `--kv-capacity` | 实测显存占用（95.6 GiB 总） | 实测 Decode 速度 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **关闭 (`T=1`)** | 40 层 | `6,291,456` (`6M`) | `90.7 GiB`（余 `4.9 GiB`） | **`244 ~ 560+ tok/s`**（103K Prefill `26.2k tok/s`） | 极致速度、大并发超长上下文 |
| **Loop `T=2`（推荐）** | 56 层 | `4,194,304` (`4M`) | `86.8 GiB`（余 `8.8 GiB`） | **`~540 tok/s`**（`dflash2` 接受率 `67.9%`） | 日常主力编码 & Agent，兼顾深度与极速 |
| **Loop `T=3`（最深）** | 72 层 | `3,407,872` (`3.25M`) | `89.9 GiB`（余 `5.7 GiB`） | **`~207 tok/s`**（`dflash2` 接受率 `71.5%`） | 复杂算法、重构与高难度长程推理 |

> **监控后台可见性**：开启后，Web 监控面板顶部会显示 `Loop T=2/3` 紫色状态徽章与常驻 `Loop 状态条`（展示外挂名、文件名、循环层区间、显存占用与运行状态），右下角固定浮动 **Tips 窗口**可折叠查看实时推理进度与最近 30 条推理历史。

---

## 支持的 API 协议与客户端接入

启动后，公网端点同时支持以下协议（以 `https://llm.example.com` 为例）：

| 协议 | 端点 | 适用客户端 |
| :--- | :--- | :--- |
| **OpenAI Chat Completions** | `POST https://llm.example.com/v1/chat/completions` | Cherry Studio、ChatBox、Open WebUI、Cline、Roo Code |
| **OpenAI Responses** | `POST https://llm.example.com/v1/responses` | Codex CLI、新版 OpenAI Agents SDK |
| **Anthropic Messages** | `POST https://llm.example.com/v1/messages` | **Claude Code** 等 Anthropic 协议客户端 |
| **OpenAI Completions** | `POST https://llm.example.com/v1/completions` | 传统代码补全 / FIM 插件 |
| **实时监控后台面板** | `GET https://llm.example.com/` | 浏览器直接访问，使用同一个 `api_key` 登录查看 GPU、实时速度、上下文与日志 |
| **模型列表与健康检查** | `GET /v1/models`、`GET /health` | 通用客户端自动发现 |

### Claude Code 接入示例

```powershell
$env:ANTHROPIC_BASE_URL = "https://llm.example.com"
$env:ANTHROPIC_API_KEY  = "sk-colab-your-fixed-key"
```

### 思考深度（Reasoning Effort）自动映射规则

为避免部分客户端传入模型模板不支持的档位或漏传参数导致关闭思考，反代会自动规范化并强制开启思考：

| 客户端传入 | `Infernix` 实际生效 | `llama.cpp` 实际生效 |
| :--- | :--- | :--- |
| 未传 / `off` / `none` / `disabled` / `minimal` | `low` | `low` |
| `low` | `low` | `low` |
| `medium` / `default` / `auto` | `medium` | `high` |
| `high` | `high` | `high` |
| `xhigh` / `max` / `maximum` / `ultra` | `xhigh` | `xhigh` |

---

## 实测性能参考（Colab G4 96GB）

以下数据均基于本仓库在真实 Google Colab G4 实例上通过 Cloudflare 固定域名隧道端到端实测得到：

### 1. 测试环境与显存占用
- **GPU**：`NVIDIA RTX PRO 6000 Blackwell Server Edition`（`97,887 MiB`）
- **环境与引擎**：CUDA `13.5.79` · `Infernix`（`NVFP4-Dense8` + `DFlash2` + `INT8 KV` + 8 路并发）
- **模型**：`yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix`
- **显存与容量**：开启 `--kv-capacity 4194304` 后，总显存占用 **~68.8 / 95.6 GiB**（全 256 个专家常驻显存 `20.89 GiB` + 4M 共享 `INT8` KV Cache 池 `43.76 GiB`），可用共享 KV 池 **`4,194,816` tokens**（`65,544` 页），单请求原生上下文 **`1,048,576` tokens**，`/v1/models` 默认广播最大输出 **`131,072` tokens（128K）**，系统 RAM Prefix Cache `143.2 GiB`。

### 2. 单路与监控台实测速度（含公网隧道往返）
| 测试场景 | 指标 | 实测结果 |
| :--- | :--- | :--- |
| **实时推理综合均值（4M KV 池）** | Decode 均值 / 峰值 | **472.9 tok/s** / 峰值 **862.2 tok/s** |
| **引擎内核有效吞吐** | Prefill / 首字 TTFT P50 | **21.8k tok/s** / TTFT P50 **57.5 ms** |
| **JSON 结构化输出（1,024 tok）** | 端到端速度 / TTFT | **591.5 tok/s**（713 ms · 2.44s） |
| **Python 代码生成（1,024 tok）** | 端到端速度 / TTFT | **618.2 tok/s**（302 ms · 1.96s） |
| **中文深度思考（`medium`，1,024 tok）** | 端到端速度 / TTFT | **769.3 tok/s**（301 ms · 1.63s） |
| **多模态识图（128×128 PNG）** | 总耗时 | **0.99 s**（96 prompt + 77 out） |

### 3. 内置 SSE 实时推理监控台截图

访问公网根路径 `GET /` 并使用 `api_key` 登录，即可查看 GPU 负载、4×2 核心 KPI 矩阵、P50/P95/P99 分位延迟、B1–B8 并发 Batch 分布与实时日志（支持亮色 / 暗色 / 跟随系统三态主题）：

![监控台暗色总览](./docs/assets/dashboard-dark-overview.png)
![监控台暗色深度分析](./docs/assets/dashboard-dark-analytics.png)
![监控台亮色总览](./docs/assets/dashboard-light-overview.png)

### 3. 长上下文 Agent 实战与 8 路并发
- **Agent 长上下文（48K → 166K tokens，挂载 130 个 Tools）**：
  - Prefix Cache 命中率 **99.6%–100.0%**，服务端首字延迟 **45–107 ms**；
  - 在 **152K–166K** 上下文长度下，服务端真实 Decode 仍稳定在 **330–475 tok/s**。
- **8 路并发压力测试**：
  - 8 个并发请求（每路输出 512 tokens，共 **4,096 tokens**）**8/8 全部成功**，总墙上耗时 **4.98 秒**，公网端到端聚合吞吐 **`822.4 tok/s`**。

### 4. 实战使用经验
- **Agent 场景务必开启思考模式**：本项目反代已默认强制开启思考（未传或关闭时兜底为 `low`），可显著降低 `35B-A3B` 在 100+ 工具调用下因报错引发原地复读的概率。
- **长上下文体感优化**：100K+ 上下文下，单轮总间隔的大头通常是本地工具执行与大体积 JSON 上传，G4 推理本身仅需 0.4–0.8 秒；定期压缩对话历史或为隧道域名配置低延迟亚太节点可明显提升交互响应。
- **算力消耗参考**：Colab G4 约消耗 **6.4–6.7+ CU/小时**，推荐按需开机并在结束时执行 `node launcher.mjs stop`。

---

## 常见问题与注意事项

1. **为什么代码里锁定了仅允许 `G4`？**
   `Infernix` 的 `NVFP4-Dense8` 算子针对 Blackwell (`sm_120a`) 编译，且 96 GB 显存可让全部 256 个 MoE 专家、1M 上下文与 8 路并发共享 KV 池完整常驻显存，避免掉到系统内存导致速度暴跌。
2. **首次全新实例冷启动需要多久？**
   空白 G4 实例首次启动需自动安装 CUDA 13.4+ Toolkit、编译 `infernix-serve` 并拉取约 41 GB 模型权重与词表，全程无人值守约 **8–10 分钟**；同一实例内重启仅需约 30 秒。
3. **跨国链路延迟优化**：
   如使用 Cloudflare Tunnel，建议在本地代理工具中为你的隧道域名选择低延迟亚太节点，以加快大上下文 JSON 上传速度。
4. **合规与计费提醒**：
   Google Colab 单实例最长运行 **24 小时**会被系统回收，且不建议违反 Colab ToS 用于对外商业托管；个人学习研究结束后请务必运行 `node launcher.mjs stop` 释放实例以免持续消耗 CU。

---

## 本地测试

```powershell
node --check launcher.mjs
node --check lib/colab-client.mjs
npm test
```

## License

[MIT](./LICENSE)
