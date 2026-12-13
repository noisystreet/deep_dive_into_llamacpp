.. _chapter-02-architecture-overview:

==============
架构总览
==============

.. note::

   本节是第 2 章的入口。学习目标：在动手跑过第 1 章的 Hello World 之后，建立起 llama.cpp 的完整心智模型——它由哪几层组成、每一层做什么、一次推理的数据流是什么样、为什么这样分层。

如果你已经用 ``llama-cli`` 跑过一次对话，你可能会有这样的感觉：这个程序"很简单"——输入一句话，模型就接着往下说。但一条 prompt 从键盘到你看到输出之间，跨越了数千个函数调用。这一节我们把这趟旅程的"地图"画出来：**llama.cpp 的分层架构** 。

从一个能跑的例子说起
========================

先回想第 1 章里那次推理。你敲下：

.. code-block:: bash
   :caption: 第 1 章中的 Hello World 命令

   llama-cli -m llama-3.2-1b-instruct-q4_k_m.gguf -p "Hello"

屏幕上开始滚动 token。在这条命令的背后，发生了什么？抽象成调用链大致是这样：

.. code-block:: text
   :caption: 一条 prompt 的旅程

   llama-cli（应用层）
     │  解析命令行参数
     ▼
   llama_model_load_from_file / llama_tokenize（库层）
     │  打开 GGUF 文件、映射权重、把文本变成 token
     ▼
   llama_decode（库层 → GGML 层）
     │  构建计算图 ggml_cgraph
     ▼
   ggml_graph_compute（GGML 层）
     │  按算子类型分派到后端
     ▼
   ggml_backend（后端层）
     │  CPU 版：调用 ggml_cpu 的 kernel；GPU 版：launch CUDA kernel
     ▼
   计算结果 → logits → 采样器选下一个 token → 循环

注意这条链路上的一个关键事实：**llama-cli 自己并不知道"计算"是怎么发生的** 。它只负责把参数传给 llama 库；llama 库把模型前向表达成一张计算图交给 GGML；GGML 把图上的算子分派给后端；后端才是真正在 CPU/GPU 上跑数值计算的那一层。这就是 llama.cpp 架构最核心的分层思想：**每一层都只做好自己的事，并且只依赖它下面那一层** 。

五层架构
============

把上面的调用链横过来看，就是 llama.cpp 的完整分层：

.. mermaid::

   graph TB
       subgraph App["应用层（examples/）"]
           cli["llama-cli"]
           srv["llama-server"]
           bench["llama-bench / llama-perplexity"]
       end
       subgraph Lib["库层（llama.cpp）"]
           load["模型加载 / GGUF 解析"]
           tok["分词器"]
           samp["采样器"]
           kvc["KV Cache / Batch 调度"]
       end
       subgraph GG["张量库（GGML）"]
           tensor["ggml_tensor"]
           cgraph["计算图 ggml_cgraph"]
           op["GGML_OP 算子体系"]
       end
       subgraph BE["后端层（ggml-backend）"]
           cpu["ggml-cpu"]
           cuda["ggml-cuda"]
           metal["ggml-metal / vulkan / sycl"]
       end
       App -->|调用 C API| Lib
       Lib -->|构图与执行| GG
       GG -->|算子分派| BE
       Lib -.->|读权重 / mmap| GGUF[("GGUF 模型文件")]

分层图里只有一条依赖链：**应用层 → 库层 → GGML → 后端** 。模型文件 GGUF 不参与调用链，它是库层读取的数据来源，所以在图中用虚线表示。

各层职责可以浓缩成一张表：

.. list-table::
   :header-rows: 1
   :widths: 15 45 40

   * - 层
     - 职责
     - 关键组成
   * - 应用层
     - 面向用户的程序：对话、服务、评测、工具
     - ``tools/`` （cli、server、bench 等），统一入口 ``app/llama.cpp`` ，共用 ``common/`` 工具
   * - 库层
     - 推理的业务逻辑：加载模型、分词、采样、管理会话
     - ``src/llama.cpp`` 、``include/llama.h`` ，核心对象 ``llama_model`` / ``llama_context`` / ``llama_batch``
   * - GGML
     - 张量与计算图：与"跑什么模型"无关的通用张量计算库
     - ``ggml/include/ggml.h`` 、``ggml/src/ggml.c`` 、``ggml-alloc.c`` 、``ggml-backend.cpp``
   * - 后端层
     - 在具体硬件上执行算子：CPU 指令集、GPU kernel
     - ``ggml/src/ggml-cpu/`` 、``ggml-cuda/`` 、``ggml-metal/`` 、``ggml-vulkan/`` 等
   * - GGUF（数据层）
     - 模型的文件格式：权重、超参数、分词器的序列化载体
     - ``ggml/include/gguf.h`` 、``ggml/src/gguf.cpp`` 、``gguf-py/`` 转换工具

逐层往下看，每一层都在解决一个具体的"为什么"。

应用层：命令与工具
========================

``tools/`` 目录下是各可执行程序的入口，顶层 ``app/llama.cpp`` 把它们聚合成统一的 ``llama`` 命令
（``llama cli`` / ``llama serve``），``examples/`` 则保留了一些独立示例。最常用的几个：

.. list-table::
   :header-rows: 1

   * - 程序
     - 用途
   * - ``llama-cli``
     - 交互式对话（第 1 章的 Hello World）
   * - ``llama-server``
     - HTTP 服务，提供 OpenAI 兼容 API（第 10 章）
   * - ``llama-bench``
     - 基准测试，量化评测推理速度（第 9 章）
   * - ``llama-perplexity``
     - 用困惑度评估模型与量化质量（第 5、9 章）
   * - ``llama-quantize``
     - 把模型权重量化为 Q4_K 等低比特格式（第 5 章）

这些程序体量都很小，因为它们自己几乎不做"推理"——只是解析参数、创建 ``llama_context`` 、然后循环调用 ``llama_decode`` 和采样。公共的参数解析、上下文初始化逻辑被抽到了 ``common/`` 目录，避免每个程序重复造轮子。这是典型的"瘦客户端"设计。

库层：推理的业务逻辑
========================

库层源码位于 ``src/`` ，按职责拆成 ``llama.cpp`` （模型加载与公共 API）、``llama-context.cpp``
（上下文与 ``llama_decode``）、``llama-vocab.cpp`` （分词器）、``llama-sampler.cpp`` （采样）、
``llama-graph.cpp`` （计算图构建）等 40 多个文件，``llama-*.cpp`` 合计约 4 万行。它是 llama.cpp 最核心的一层。它定义了三个贯穿全书的核心对象：

- **llama_model** —— 加载完成的模型：GGUF 权重、超参数、分词器。一个模型可以被多个上下文共享（比如服务端同时服务多个会话）
- **llama_context** —— 一次推理会话：KV Cache、batch 缓冲、采样状态。每个会话独立，互不干扰
- **llama_batch** —— 一次 ``llama_decode`` 的输入：一组 token、各自的位置、所属的序列号。这是"多序列并发推理"的基石（第 6、9 章）

库层的"业务逻辑"体现在：它知道 Transformer 的层数、头数、上下文长度这些"模型语义"，并据此决定计算图长什么样、KV Cache 分配多大。但它不关心"矩阵乘法具体怎么算"——那是 GGML 和后端的事。这种分工让 GGML 可以独立演进：即便某个后端完全重写，llama 库层的代码一行都不用改。

GGML：一张图的引擎
========================

GGML（最初是 "ggml" 这个 C 库）是 llama.cpp 的地基。它是一个 **通用** 的张量计算库：不感知"Transformer""LLM"这些概念，只提供三样东西：

1. **ggml_tensor** ：张量。形状、类型、数据指针，支持任意维度（不限制在 1-4 维）
2. **ggml_context** ：内存池。所有张量和中间结果都在一个 arena 里分配，减少 malloc 开销
3. **ggml_cgraph** ：计算图。由 GGML_OP 算子组成的 DAG，先构图、统一规划内存、再一次性执行

为什么 llama.cpp 要把"推理"包装成"图"？答案是 **性能** 。一个 Transformer 前向有上百个算子，每个算子输出都是下一层的输入。如果逐个分配/释放中间张量，内存碎片和分配开销都会拖垮性能。构图之后，``ggml_gallocr`` 可以在执行前就精确算出每个中间张量的生命周期，让多个临时张量 **复用同一块内存**——这是 llama.cpp 在内存受限场景下能跑大模型的关键。第 3 章会完整展开这套机制。

后端层：硬件的适配器
========================

GGML 用 ``ggml_backend`` 接口抽象硬件：创建、分配缓冲、执行算子。每个后端只需实现这组接口，就能被 llama.cpp 使用：

- **ggml-cpu** ：默认后端。自动检测 CPU 指令集（AVX2、AVX-512、NEON），用 SIMD 优化矩阵乘和量化内积
- **ggml-cuda** ：NVIDIA GPU。提供量化反量化 + GEMM 的 CUDA kernel，支持 Flash Attention 和多 GPU 分片
- **ggml-metal** ：Apple Silicon（M 系列），通过 Metal API 执行
- **ggml-vulkan / ggml-sycl / ggml-blas** ：分别对应 Vulkan、Intel GPU、BLAS 库
- **ggml-hip / ggml-musa / ggml-cann** ：AMD、摩尔线程、华为昇腾的 GPU/NPU 后端
- **ggml-opencl / ggml-openvino / ggml-rpc / ggml-webgpu** ：移动端 GPU、Intel 推理引擎、远程执行与浏览器后端

所有后端都位于 ``ggml/src/`` 下，用 ``ggml/include/ggml-<backend>.h`` 暴露注册接口。

推理时用户用 ``-ngl`` （GPU offload 层数）参数控制权重放在哪：全部 CPU、全部 GPU、或者按层混合。这个参数背后，就是 GGML 在构图时把不同算子的张量分配到不同后端的缓冲区（第 8 章）。

GGUF：模型的文件格式
========================

GGUF 是 llama.cpp 生态的模型格式，2023 年 8 月由社区贡献者 Kerfuffle（Kawrakow）实现并替代了早期的 ggml/ggjt 格式。设计目标是 **自描述 + 可 mmap** ：

- 文件头部有魔数 ``GGUF`` ，随后是元数据 KV 区（模型超参数、词表、tokenizer 配置）
- 然后是张量信息区与张量数据区
- 因为是定长头 + 固定偏移布局，可以直接用 ``mmap`` 映射文件、按偏移访问任意权重，**不需要把整个模型读进内存**——加载一个 4 GB 的模型，物理内存可能只用几十 MB（按页按需加载）

第 4 章会手把手解析 GGUF 的二进制结构。

推理数据流：prefill 与 decode
================================

分层图讲清了"模块关系"，但一次推理内部还有另一个重要的二分：**prefill（预填充）与 decode（解码）** 。

- **prefill** ：把整个 prompt 一次性喂给模型，并行处理所有 token。特征是计算密集，GPU 利用率高
- **decode** ：逐 token 生成。每次只算 1 个新 token，特征是从 KV Cache 读历史、内存带宽受限

这两个阶段的计算特征完全不同，llama.cpp 的诸多优化（Flash Attention、批量解码、投机解码）本质都是在针对 decode 的带宽瓶颈做文章。这一区分会在第 6、9 章反复出现，先记住这个"两阶段"心智模型。

两个关键设计取舍
====================

理解了分层之后，值得停下来问两个"为什么不"。

**为什么不用现成的深度学习框架（PyTorch 等）？**
llama.cpp 的目标场景是"单机、少依赖、快速启动"。PyTorch 体积大、启动慢、依赖 CUDA 运行时，而且 eager 模式每次算子调用都有解释器开销。llama.cpp 用纯 C/C++ 自建 GGML，换来的是：单一可执行文件、无 Python 依赖、毫秒级启动。代价是需要自己实现算子库——这正是 GGML 存在的理由。

**为什么把"模型语义"和"张量计算"拆成两层？**
因为复用。GGML 不仅服务 llama.cpp，也被 whisper.cpp、stable-diffusion.cpp 等整个 ggml 生态共享。把张量计算下沉为独立库，让"模型层"可以专注模型逻辑，让"张量层"可以服务所有模型。这是典型的关注点分离。

常见陷阱
============

- **把"层"理解成"模块目录"** 。分层是逻辑概念：比如 ``ggml-backend.c`` 只是 GGML 内部的抽象，真正的后端实现在 ``ggml-cpu/`` 等目录里。阅读源码时按逻辑分层走，而不是按目录走。
- **以为量化只影响精度** 。GGUF 里的低比特权重（Q4_K 等）不仅省内存，还因为反量化后仍是低位宽运算而 **变快** （内存带宽瓶颈）。后面第 5 章会解释其中的权衡。
- **用 PyTorch 的思维去套 GGML** 。GGML 没有自动微分、没有广播的 NumPy 语义、张量是"图节点"而非"值"。第一次读 GGML 代码时容易不适应，先接受它的"构图 → 执行"模型。

小结
============

- llama.cpp 是四层依赖链：**应用层 → 库层 → GGML → 后端** ，加上 GGUF 数据层
- **应用层** 只做参数解析与循环调用；**库层** 掌握模型语义（llama_model / llama_context / llama_batch）
- **GGML** 用"构图 → 统一内存规划 → 执行"的方式提供高效张量计算；**后端层** 用 ``ggml_backend`` 屏蔽硬件差异
- **GGUF** 是自描述、可 mmap 的模型格式，支持按需加载
- 推理分 **prefill** （计算密集）与 **decode** （带宽受限）两阶段，后续章节的优化都围绕这一点展开

下一节，我们沿着"一条 prompt 的旅程"深入推理流水线，看看每个阶段到底调用了哪些函数。
