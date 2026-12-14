.. _chapter-10-future:

==================
未来展望
==================

.. note::

   本节学习目标：

   - 从当前代码结构判断 llama.cpp 正在应对的三类变化：模型架构多样化、推理范式扩展与工具链收敛；
   - 理解社区协作机制与质量门槛，知道一次“支持新模型”的改动要跨过哪些关卡；
   - 看清 llama.cpp 在本地推理生态中的位置，以及它与其他推理引擎的分工和竞争方向；
   - 学会用“读代码”的方式跟踪一个高速演进的开源项目，而不是依赖过时的二手结论。

写这一章时 llama.cpp 的主干仍在以周为单位快速变化：新的模型架构、量化格式和工具接口几乎不断合入。预测具体
版本会有什么功能意义不大，但代码库本身已经暴露出若干确定的结构性趋势。本节不给出产品路线图式的承诺，而是
从当前源码出发，讨论这些趋势会把项目带向哪里、又会带来哪些工程挑战。

架构泛化：从 Transformer 到混合与循环模型
=========================================

前八章的分析对象主要是标准的 decoder-only Transformer，但 llama.cpp 的模型注册表早已超出这一范围。
``src/llama-arch.cpp`` 中的架构名表从早期的 Llama 系列扩展到 Gemma、Qwen、DeepSeek 等数十种命名，其中
``mamba`` / ``mamba2`` / ``jamba`` / ``falcon-h1`` 等条目紧挨着排在一起（ ``src/llama-arch.cpp:63-66`` ）。
在 ``src/llama-arch.h`` 的枚举里，Mamba、Jamba、RWKV6、Qwen3Next、DeepSeek4 等不同代际的模型已进入同一份
架构清单（ ``src/llama-arch.h:43, 68-71, 87, 103-104`` ）。

这不是简单的“多写几个模型文件”。``src/llama-arch.cpp`` 用两个辅助函数将近年的架构分成两类：

.. code-block:: cpp
   :caption: src/llama-arch.cpp:1048-1085（节选）

   bool llm_arch_is_recurrent(const llm_arch & arch) {
       switch (arch) {
           case LLM_ARCH_MAMBA:
           case LLM_ARCH_MAMBA2:
           case LLM_ARCH_RWKV6:
           case LLM_ARCH_RWKV6QWEN2:
           case LLM_ARCH_RWKV7:
           case LLM_ARCH_ARWKV7:
               return true;
           default:
               return false;
       }
   }

   bool llm_arch_is_hybrid(const llm_arch & arch) {
       switch (arch) {
           case LLM_ARCH_JAMBA:
           case LLM_ARCH_FALCON_H1:
           case LLM_ARCH_PLAMO2:
           case LLM_ARCH_GRANITE_HYBRID:
           case LLM_ARCH_LFM2:
           case LLM_ARCH_LFM2MOE:
           case LLM_ARCH_NEMOTRON_H:
           case LLM_ARCH_NEMOTRON_H_MOE:
           case LLM_ARCH_QWEN3NEXT:
           case LLM_ARCH_KIMI_LINEAR:
           case LLM_ARCH_BAILINGMOE3:
           case LLM_ARCH_KIMI_K3:
           case LLM_ARCH_QWEN35:
           case LLM_ARCH_QWEN35MOE:
           case LLM_ARCH_QWEN4EXP:
           case LLM_ARCH_DEEPSEEK4:
           case LLM_ARCH_MINIMAX_01:
               return true;
           default:
               return false;
       }
   }

循环模型用固定大小的状态代替随序列增长的 KV Cache，混合模型则在同一网络里交替排布注意力层与状态空间/线性
注意力层。它们共同瞄准的是长上下文推理的成本问题：如果状态大小与序列长度无关，显存和计算就能大幅节省，
代价则是状态难以像 KV Cache 那样精确回滚、也难以被前缀缓存简单复用。这正是源码树里 ``src/llama-memory.cpp``
之外出现 ``llama-memory-recurrent.cpp`` 、``llama-memory-hybrid.cpp`` 等一系列实现，以及 C 接口里新增
``n_rs_seq`` （每个序列保留多少个循环状态快照用于回滚，标注为实验特性）的原因（ ``include/llama.h:363-364`` ）。

另一条变化来自推理范式本身。MTP（多 token 预测）被引入模型参数： ``llama_model_params`` 增加了 ``load_mtp``
开关（ ``include/llama.h:349`` ），上下文参数增加了 ``ctx_type`` 以支持 MTP 上下文（ ``include/llama.h:370`` ）；
参数解析层也出现了多种投机解码类型（mtp、dflash、eagle3、dspark），并自动从 draft 仓库下载对应侧模型文件
（ ``common/arg.cpp:366-378, 393-396`` ）。与此同时，仓库甚至提供了扩散语言模型（Diffusion LLM）的实验实现：

.. code-block:: markdown
   :caption: examples/diffusion/README.md:1-8（节选）

   # Diffusion Text Generation

   This directory contains implementations for Diffusion LLMs (DLLMs)

   More Info:
   - https://github.com/ggml-org/llama.cpp/pull/14644
   - https://github.com/ggml-org/llama.cpp/pull/14771

扩散模型的生成不再按自回归逐 token 推进，而是对整段序列迭代去噪。这说明 llama.cpp 对“文本生成”的抽象正在
从“循环调用一次前向 + 采样”向更一般的“迭代式解码”扩展。短期内自回归 Transformer 仍会是主流，但这些代码
已经在试探下一代推理内核需要具备的形状。

多模态则代表了另一种收敛方向。早期视觉能力放在示例 ``llava.cpp`` 中，如今统一收敛为 ``libmtmd`` ，
覆盖图像、音频和视频输入，并由 ``llama-cli`` 、``llama-server`` 与 ``llama-mtmd-cli`` 共用
（ ``docs/multimodal.md:1-8`` ）。这种“示例先验证、成熟后沉淀为共享库”的路径，很可能会继续发生在其他新能力
上：先以工具或示例形式存在，验证接口稳定后再进入公共层。

社区协作：GGML 生态与贡献门槛
===============================

要理解 llama.cpp 的演进速度，就绕不开它和 GGML 社区的关系。llama.cpp 的推理计算建立在同组织的 ggml 张量库
之上，源码树中的 ``ggml/`` 即其拷贝；这一层提供 ggml 张量类型、图执行、后端抽象与算子实现，CPU、CUDA、HIP、
Metal、SYCL、Vulkan、OpenCL、RPC、WebGPU 等后端都在 ``ggml/src/`` 下各自成目录。第 8 章讲过的后端插件机制
把算子实现与上层模型解耦，使得新增一种硬件往往只需补齐 ggml 后端，而不用修改模型图构造。

这种分层也决定了协作方式。上游的模型适配 PR 通常先在 CPU 后端跑通，再按需要补 GPU 实现；如果修改了 ggml 算子，
贡献指南要求本地跑完整的 ``test-backend-ops`` 对比不同后端的结果一致性，并用困惑度和基准测试确认没有性能退化
（ ``CONTRIBUTING.md:45-49`` ）。新增量化类型面临更高的门槛：需要转换一个小模型上传到 HuggingFace，并提供相对原
精度的困惑度对比（ ``CONTRIBUTING.md:52-55`` ）。这些规则看似繁琐，却是 llama.cpp 能在硬件碎片化如此严重的
前提下维持可用质量的制度保障。

社区治理也在适应生成式 AI 本身带来的冲击。仓库的 ``CONTRIBUTING.md`` 把协作者分为 Contributor、Triage、
Maintainer 三级（ ``CONTRIBUTING.md:3-7`` ），并专门设立了 AI 使用政策：AI 生成代码被允许，但提交者必须披露
使用方式、自行完成人工审查、准备解释每一行改动，且禁止用 AI 代写 issue 或 PR 讨论文本
（ ``CONTRIBUTING.md:9-25`` ）。对新功能的总体原则是“先有 issue 再谈 PR”，新增 CLI 或公共 API 的门槛高于内部
改动（ ``CONTRIBUTING.md:33-40`` ）。在模型厂商几乎每周发布新架构的节奏下，这套流程是在“接纳速度”与“可维护性”
之间勉强维持平衡的产物。

工具层面还有一个值得注意的收敛信号：仓库引入了统一的 ``llama`` 入口，把 ``serve`` 、``cli`` 、``download`` 、
``quantize`` 等命令收进同一个可执行文件（ ``app/llama.cpp:64-78`` ），并按平台提供下载与自更新子命令。这降低了
新手的选择成本，也让 llama.cpp 从“一组工具”更像“一个本地模型运行时”。未来若这条路径继续发展，二进制命名、
发布方式与向后兼容性都会更多地向产品化靠拢。

推理引擎生态：分工与竞争
=========================

把视野放到整个推理引擎生态，llama.cpp 面对的不是单一对手，而是几类定位不同的项目：

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - 类别
     - 代表项目
     - 定位以及与 llama.cpp 的关系
   * - 本地推理库/工具集
     - llama.cpp
     - 以 C/C++ 为核心，强调 GGUF、量化、多硬件覆盖与可嵌入性；很多其他项目的底座
   * - 本地模型平台
     - Ollama、LM Studio
     - 在推理内核之上做模型管理、产品界面与统一 API；Ollama 源码级复用 llama.cpp
   * - 数据中心推理服务
     - vLLM、SGLang、TensorRT-LLM
     - 面向高吞吐、多租户与大规模 GPU 集群，强调调度、张量并行与生态框架兼容
   * - 单文件/移动分发
     - llamafile、各类移动端绑定
     - 侧重零依赖分发或端侧集成，内核常同样基于 llama.cpp 或 ggml

竞争最直接地体现在服务端。llama.cpp 的 ``llama-server`` 已经具备连续批处理、异步任务队列、多模型 router、
OpenAI 兼容接口、工具调用与 MCP 桥接，以及嵌入与重排接口（见 10.1、10.4 节）。这些能力与数据中心引擎的
功能面正在重叠，但两者的优化目标并不完全相同：llama.cpp 更关心单机混合硬件（CPU/消费级 GPU/统一内存）上的
“开箱即用”和广泛的量化支持，而 vLLM 一类项目更关心给定高端 GPU 集群上的吞吐上限与调度效率。只要本地推理与
云上推理的需求差异存在，这种分工就会持续；而 OpenAI 兼容接口又让用户可以在不同后端之间低成本迁移，竞争最终
会落到模型覆盖速度、长上下文成本、工具链体验和运维能力上。

Agent 化的浪潮会进一步改写需求结构。本地智能体看重的隐私、离线可用与零边际成本，恰是 llama.cpp 的长项；
但智能体工作负载对长上下文状态管理、可靠的 JSON 输出与工具调用、多轮会话的 KV 复用提出了更高要求。前面看到的
MTP 与投机解码、JSON Schema 转 GBNF、Jinja 模板与 MCP 支持，都是这一方向上的基础设施投资。未来一两年，比
“模型能不能跑”更重要的竞争点，很可能是“长任务能不能稳定、低延迟、少内存地跑完”。

同时也要正视 llama.cpp 面临的挑战：

- 复杂度累积。单是服务器上下文实现 ``tools/server/server-context.cpp`` 在本章基线已达 5531 行，参数解析
  ``common/arg.cpp`` 达 4767 行；架构、记忆、采样与协议层的组合爆炸会持续考验模块边界与测试覆盖。
- API 稳定性与绑定维护。C API 中的实验字段、废弃接口和结构体扩展（如 ``include/llama.h:357-419`` 的多次
  标注）要求各语言绑定锁定版本并承担同步成本，这会成为生态扩张的摩擦点。
- 量化与低比特极限。GGUF 生态让 llama.cpp 在低比特量化上领先，但极低比特的精度退化、硬件指令适配以及新
  量化类型带来的维护成本，需要社区持续投入。
- 安全边界。当 llama-server 暴露网络接口、执行工具调用并连接 MCP 服务时，鉴权、CORS 与工具权限就从“部署
  细节”变成了产品能力；第 10.1 节看到的默认无 API key 警告正提醒了这一点。

这些挑战并不意味着衰退。恰恰相反，它们是一个项目从“爱好者工具”走向“基础设施”时必然出现的症状。从当前代码
判断，更可能的演进轨迹是：本地推理继续围绕 GGUF 与 llama.cpp 内核形成事实标准；项目本身向统一运行时与更完整的
服务能力收敛；新架构支持从“尽快能跑”转向“抽象化、可组合”；而量化、混合注意力与端侧部署仍将是它最坚固的
护城河。

全章小结
========

第 10 章从生态视角重新审视了 llama.cpp。``llama-server`` 用路由器、任务队列、并发 slot 和 OpenAI 兼容层把
推理内核包装成服务；命令行工具家族与共享的 ``common/`` 层证明同一套能力也能以进程内方式高效使用；
``llama.h`` 的 C ABI 与各类语言绑定让推理能力可以嵌入几乎任何技术栈；本地聊天、RAG、多模态问答、Ollama 式
平台与边缘量化部署则展示了这些能力落地后的形态。最后，源码中不断出现的新架构、新记忆抽象、新推理范式与统一
工具入口提醒我们：llama.cpp 依然是一个“活”的工程，它的边界仍在移动。

写作本书时反复验证的一件事情是：理解 llama.cpp 最可靠的方式始终是回到源码，沿着一次 ``llama_decode`` 或一条
HTTP 请求把调用链走完。模型架构会变、工具名字会变，但张量计算、内存管理、调度与采样这些基本原理，以及“从
证据出发读代码”的方法不会过时。附录整理了构建、调试、常用工具与术语索引，便于你在版本更新后继续跟踪这个项目。
