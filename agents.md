# agents.md — 深入浅出 llama.cpp 项目

## 项目概述

本项目编写一本 **深入浅出 llama.cpp** 技术文档，使用 reStructuredText（`.rst`）格式，基于 Sphinx 构建。

- 文档源目录：`source/`
- 构建输出：`./_build/html/`（`make html` 后生成）
- 目标读者：有 C/C++ 基础、希望了解 llama.cpp 内部机制的开发者
- 参考实现：**llama.cpp** 主线 master（`ggerganov/llama.cpp`）
- 平台：Linux x86_64；GPU 相关章节涉及 CUDA、Metal、Vulkan 等后端

## 项目文件说明

| 文件 | 说明 |
|------|------|
| `source/preface/index.rst` | 前言：编写动机、目标读者、预备知识、全书结构 |
| `source/index.rst` | Sphinx 根文档（toctree 入口） |
| `source/chapter_01_intro/` | llama.cpp 简介（Hello World、生态定位、性能初探） |
| `source/chapter_02_overview/` | 整体架构（推理流水线、源码目录结构、构建系统） |
| `source/chapter_03_ggml/` | GGML 张量库（张量与上下文、数据类型、计算图、算子、后端抽象） |
| `source/chapter_04_gguf/` | GGUF 模型格式（文件结构、元数据、张量存储、转换工具链） |
| `source/chapter_05_quantization/` | 量化（分块量化、K-quants、IQ、反量化 Kernel） |
| `source/chapter_06_inference/` | 模型加载与推理（模型加载、分词器、KV Cache、推理主循环） |
| `source/chapter_07_sampling/` | 采样与解码（Logits 处理、采样器族、语法约束解码） |
| `source/chapter_08_backends/` | 后端实现（后端框架、CPU/CUDA/Metal/Vulkan/SYCL） |
| `source/chapter_09_optimization/` | 性能优化（mmap、Flash Attention、批量解码、投机解码） |
| `source/chapter_10_ecosystem/` | 服务与生态（llama-server、CLI 工具、编程接口、应用案例） |
| `source/appendix/` | 附录（参考资源、代码阅读指南、术语表、环境搭建） |
| `examples/` | 可运行的示例代码（C/C++ 与 Python，规划中） |
| `source/conf.py` | Sphinx 构建配置 |
| `Makefile` | 构建入口（`make html` / `make clean` / `make serve`） |
| `scripts/precommit-check.sh` | 预提交检查脚本（验证 RST 文档语法） |
| `requirements.txt` | 构建依赖（sphinx, sphinx-rtd-theme, sphinxcontrib-mermaid） |
| `.readthedocs.yaml` | Read the Docs 构建配置 |
| `LICENSE` | CC BY-SA 4.0 许可证 |
| `.gitignore` | 版本控制忽略规则（含本地 `llama.cpp/` 源码目录） |
| `agents.md` | **本文件**：AI 助手的工作上下文和约束 |

## 通用约束

1. **许可证**：本文档采用 CC BY-SA 4.0（Creative Commons Attribution-ShareAlike 4.0 International），详见 `LICENSE` 文件
2. **文档格式**：使用 reStructuredText（`.rst`）格式，中文写作
3. **git hooks**：clone 后首次提交前，运行以下命令启用 pre-commit 检查：

   ```bash
   git config --local core.hooksPath .githooks
   ```

   否则 pre-commit 检查不会自动生效。
4. **引用源码**：使用绝对路径的 `file:///` 链接引用 llama.cpp 源码文件，格式为 `` `链接文本 <file:///绝对路径/文件>`__ ``。本地源码约定克隆到项目根目录下的 `llama.cpp/`（已被 `.gitignore` 忽略）
5. **避免冗余**：不创建不必要的文件，优先编辑已有文件
6. **权限**：不做 `git push --force`、`reset --hard` 等破坏性操作
7. **代码示例**：在文档中引用代码时，说明其所属文件和行号范围
8. **示例验证**：所有示例代码应保证可编译/可运行（C 示例用 `make` 验证，Python 示例直接运行）

## 文档写作规范

### 文档结构
- 每篇文档应有标题
- 按章节组织，章节层级不超过三级
- 内容末尾标注生成日期和项目名称

### 引用规范
- 引用 llama.cpp 源码文件使用绝对路径 markdown 链接，并标注关键行号范围
- 引用 API 或概念使用 `` ` `` 反引号标记
- 关键代码片段应提供文件定位

### 内容深度
- 概念讲解与代码示例相结合
- 复杂流程配合 Mermaid 图表说明
- 关键抽象用表格列出其核心字段与方法
- 避免大段堆叠代码，优先提炼核心模式

### 写作风格（核心：浅入深出，夹叙夹议）

**禁止罗列结论**。每一个知识点都必须有推导过程，遵循"是什么 → 为什么 → 怎么用 → 源码长什么样"的递进链条。

- **浅入深出**：从直观可运行的例子出发引入概念，读者能"看见"它在做什么，再逐步揭开底层实现。每一节都遵循：表象问题 → 直观解法 → 引出深层机制 → 源码印证。**不要一上来就甩概念定义或架构图。**
- **夹叙夹议**：叙述"代码做了什么"的同时，必须穿插"为什么这样设计"——性能考量、历史背景、与其他方案的权衡对比。代码是论据，不是结论。
- **避免知识点罗列**：每个新概念必须有上下文铺垫才引入。如果出现"XX有以下几个特点：1... 2... 3..."这种列表体，必须有前置案例让读者自然感受到这些特点的存在，而不是突兀地堆砌。
- **代码即证据**：每一个论断必须附代码或源码引用佐证。没有源码引用支撑的观点都是空谈。关键代码片段要标注来自 llama.cpp 源码的具体文件和行号。
- **过渡自然**：段落之间、章节之间要有承上启下的过渡句。比如"上一节我们看到了 X 的行为，但它背后依赖 Y 机制，接下来我们深入 Y"。禁止生硬切换话题。

## 写作路线图

按以下顺序推进内容编写：

1. **第 1 章：llama.cpp 简介** — 项目起源、Hello World、生态定位、性能初探
2. **第 2 章：整体架构** — 推理流水线、源码目录结构、构建系统
3. **第 3 章：GGML 张量库** — 张量与上下文 → 数据类型 → 计算图 → 算子 → 后端抽象
4. **第 4 章：GGUF 模型格式** — 格式概览 → 文件结构 → 元数据 → 张量存储 → 转换工具
5. **第 5 章：量化** — 量化概览 → 分块量化 → K-quants → IQ → 反量化 Kernel → 质量评测
6. **第 6 章：模型加载与推理** — 模型加载 → 分词器 → KV Cache → Batch/上下文 → 推理主循环
7. **第 7 章：采样与解码** — Logits 处理 → 采样器族 → 语法约束 → 高级采样
8. **第 8 章：后端实现** — 后端框架 → CPU → CUDA → Metal/Vulkan/SYCL
9. **第 9 章：性能优化** — mmap/内存 → Flash Attention → 批量解码 → 投机解码 → 评测
10. **第 10 章：服务与生态** — llama-server → CLI 工具 → 编程接口 → 应用案例

## 构建方法

```bash
# 安装依赖
pip install -r requirements.txt

# 构建 HTML 文档
make html

# 构建产物位于 _build/html/
```

自动部署到 Read the Docs 后，文档会自动构建并托管。本地构建也可通过 `make html` 完成。

## 常用命令速查

- **构建**：`make html`（产物在 `_build/html/`）。本地开发用 `make html` 即可；不要加 `-W`。CI（`.github/workflows/ci.yml`）使用 `make html SPHINXOPTS="-W"` 把警告当错误。
- **预览**：`make serve` 会先构建再用 `python3 -m http.server` 启动预览，默认端口 8000（`PORT` 变量未设时为 8000）。也可直接 `cd _build/html && python3 -m http.server 8000`。
- **Lint / RST 检查**：`bash scripts/precommit-check.sh`（即 CI 的 "Check RST syntax" 步骤）。
- **术语表检查**：`python3 scripts/validate-glossary.py`（默认模式只检查未引用的 glossary 术语）。添加 `--suggest` 可扫描正文中 **加粗** 但 glossary 未收录的候选术语。
- **外部链接检查**：`bash scripts/check-links.sh`（基于 Sphinx linkcheck 构建）。CI 中作为定时任务每周运行一次。
- **git hooks**（仅在需要提交触发 pre-commit RST 检查时）：`git config --local core.hooksPath .githooks`。
- 修改 `.rst` 内容后无热重载，需重新 `make html` 才能在预览中看到更新。
