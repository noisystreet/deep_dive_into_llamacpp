.. _chapter-02-repo-structure:

================
源码目录结构
================

.. note::

   本节学习目标：建立一张"源码地图"——知道某个功能大概在哪个目录、哪一类文件里，能在几分钟内定位到
   目标实现，而不是在几百个文件里盲搜。

上一节我们跟着数据流走了一遍推理。但当你真的打开 llama.cpp 仓库，准备对照源码时，会先撞上一堵墙：
顶层四十多个条目、``src/`` 六十多个文件、``ggml/src/`` 十八个后端目录、``tools/`` 十九个子目录。这一节
的任务，是把这堵墙变成一张能用的地图。

先问四个问题
================

与其罗列目录，不如先做几个"定位练习"。下面四个问题，你能在多快的时间里找到答案？

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - 你想找的
     - 答案所在
     - 为什么是这里
   * - ``--temp 0.7`` 是怎么生效的
     - ``src/llama-sampler.cpp``
     - 采样器实现，4,385 行
   * - CUDA 的矩阵乘 kernel
     - ``ggml/src/ggml-cuda/``
     - 后端目录，按硬件分
   * - GGUF 文件头怎么解析
     - ``ggml/src/gguf.cpp``
     - 格式解析属于张量库，不属于模型层
   * - ``/v1/chat/completions`` 路由
     - ``tools/server/``
     - 服务是工具，不是库

四个问题指向四种不同的目录由来：**按功能域分（采样）、按硬件分（后端）、按抽象层分（GGUF）、按程序
形态分（工具）** 。理解了这四条切分逻辑，地图就不用背了。

顶层目录：按"谁会用到"分区
==============================

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - 目录
     - 职责
     - 什么时候需要进去
   * - ``src/``
     - 核心库：模型、上下文、KV Cache、采样、分词、计算图构建
     - 读推理逻辑、改模型支持
   * - ``include/``
     - 唯一的公共头文件 ``llama.h`` （1,638 行）
     - 查 C API 契约
   * - ``ggml/``
     - 张量库与全部后端
     - 读底层算子、写新后端
   * - ``common/``
     - 各工具共享的代码：参数解析、对话模板、下载、日志
     - 查命令行参数定义
   * - ``tools/``
     - 面向用户的程序：cli、server、bench、quantize……
     - 查某个工具的行为
   * - ``app/``
     - 统一入口 ``llama`` 的实现（子命令分发）
     - 查 ``llama cli`` 与 ``llama-cli`` 的差异
   * - ``examples/``
     - 教学示例与废弃程序的归档地
     - 学习用法，找最小可运行例子
   * - ``tests/``
     - 单元测试与后端一致性测试
     - 验证改动、理解边界条件
   * - ``docs/``
     - 官方文档：构建、后端、多 GPU、投机解码
     - 查官方权威说明
   * - ``gguf-py/`` 、 ``conversion/``
     - Python 侧的 GGUF 工具与 HF 模型转换
     - 转换模型、改格式
   * - ``grammars/``
     - GBNF 语法文件
     - 结构化输出
   * - ``vendor/``
     - 第三方依赖（如 httplib、nlohmann_json 等）
     - 一般不用改
   * - ``benches/`` 、 ``pocs/`` 、 ``ci/`` 、 ``scripts/``
     - 性能记录、概念验证、CI 配置、杂项脚本
     - 维护者用

一个容易踩的坑：**``examples/`` 不是"推荐的用法示例"** 。真正在维护的程序都在 ``tools/`` ，``examples/``
里既有教学代码，也有历史遗留（很多已标注 deprecated）。想学 API 用法，先看 ``tools/`` 下的
实现，再看 ``examples/simple`` 这类最小例子。

``src/``：库层的文件分工
============================

``src/`` 有 60 多个文件，但命名非常规律：**``llama-<领域>.cpp`` + 同名 ``.h``** 。先看体量分布：

.. list-table::
   :header-rows: 1
   :widths: 35 12 53

   * - 文件
     - 行数
     - 职责
   * - ``llama-vocab.cpp``
     - 4,440
     - 词表与分词器（SPM / BPE / WPM / RWKV 等）
   * - ``llama-sampler.cpp``
     - 4,385
     - 采样器链：温度、top-k/p、重复惩罚、语法约束
   * - ``llama-context.cpp``
     - 4,298
     - ``llama_context`` ：decode 主流程、KV Cache 调度、状态存取
   * - ``llama-graph.cpp``
     - 3,849
     - 计算图的公共构件：输入、attention、FFN、输出
   * - ``llama-model.cpp``
     - 3,220
     - 模型加载、张量布局、``build_graph`` 分派
   * - ``llama-kv-cache.cpp``
     - 2,852
     - KV Cache 的基础实现与 ubatch 切分
   * - ``llama-model-loader.cpp``
     - 1,744
     - GGUF 读取、mmap、张量分配到后端
   * - ``llama-grammar.cpp``
     - 1,525
     - GBNF 语法解析与约束解码
   * - ``llama-quant.cpp``
     - 1,470
     - 量化算法（Q4_K、IQ 系列等）
   * - ``llama-batch.cpp``
     - 987
     - ``llama_batch`` / ``llama_ubatch`` 的补齐与切分
   * - ``llama.cpp``
     - 619
     - **公共 C API 的门面**，几乎不含算法

注意最后一行，这是个反直觉但很重要的点：**名字叫 ``llama.cpp`` 的文件只有 619 行**。它不是"主文件"，
而是薄薄一层 C API 包装——``llama_model_load_from_file`` 在
`src/llama.cpp:464 <file:///home/gzz/source/llama.cpp/src/llama.cpp#L464>`__ ，内部把工作转交给
``llama_model_loader`` 。真正的主流程在 ``llama-context.cpp`` 。如果你按"主文件一定最大"的直觉去找，
会浪费很多时间。

还有一类文件值得注意：**同一领域的多个实现变体**。

.. code-block:: text
   :caption: KV Cache 的多种实现（src/）

   llama-kv-cache.cpp          基础实现
   llama-kv-cache-dsa.cpp       DeepSeek Sparse Attention
   llama-kv-cache-iswa.cpp      interleaved sliding window attention
   llama-kv-cache-msa.cpp       多序列注意力布局
   llama-kv-cache-dsv4.cpp      DeepSeek V4 专用
   llama-memory-recurrent.cpp   循环状态（Mamba/RWKV 类）
   llama-memory-hybrid*.cpp     混合架构（注意力 + 循环层）

这些文件的存在本身就是一份"现代 LLM 架构演化史"：不同模型对 KV Cache 的组织方式差异太大，无法用一套
实现覆盖，所以按 attention 结构分家，由 ``llama_memory_i`` 接口统一。

``src/models/``：150 多种架构
================================

``src/models/`` 下有 **152 个文件**，一个文件对应一种模型架构，文件名就是架构名（``llama.cpp``、
``qwen3.cpp``、``deepseek2.cpp``、``gemma3.cpp``……）。它们都遵循同一个模式：

.. code-block:: cpp
   :caption: src/models/llama.cpp 的图构建骨架（节选，示意）

   inpL = build_inp_embd(model.tok_embd);      // 查表得到 token embedding
   auto * inp_pos = build_inp_pos();           // 位置序列
   auto * inp_attn = build_attn_inp_kv();      // KV Cache 视图
   auto * inp_out_ids = build_inp_out_ids();   // 需要输出的行

   for (int il = 0; il < n_layer; ++il) {
       ggml_tensor * inpSA = inpL;
       cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
       auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, ...);
       cur = build_attn(inp_attn, model.layers[il].wo, ..., Qcur, Kcur, Vcur, ...);
       cur = ggml_add(ctx0, cur, inpSA);

       ggml_tensor * ffn_inp = cur;
       cur = build_norm(cur, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
       cur = build_ffn(cur, model.layers[il].ffn_up, ..., il);
       cur = ggml_add(ctx0, cur, ffn_inp);
       inpL = cur;
   }

   cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
   res->t_embd = cur;
   res->t_logits = build_lora_mm(model.output, cur, model.output_s);  // lm_head
   ggml_build_forward_expand(gf, cur);

**公共算子组合在 ``llama-graph.cpp`` ，架构差异在 ``src/models/``** 。这解释了为什么新增一个模型通常只要
写几百行：绝大部分 attention / FFN 的通用逻辑已经抽好了，新架构只需要描述"层与层之间怎么连、有哪些
特殊张量"。第 6 章会拿一个具体模型拆解这个模式。

``ggml/``：张量库与后端
==========================

``ggml/`` 分三块：``include/`` （公共头）、``src/`` （核心实现）、``src/ggml-<backend>/`` （后端）。

核心只有一个大文件加几个关键模块：

.. list-table::
   :header-rows: 1
   :widths: 32 12 56

   * - 文件
     - 行数
     - 职责
   * - ``ggml.c``
     - 8,067
     - 张量、上下文、计算图、算子定义（与硬件无关）
   * - ``ggml-quants.c``
     - 5,667
     - 量化块的打包/解包、通用参考实现
   * - ``ggml-backend.cpp``
     - 2,518
     - 后端抽象、缓冲区类型、调度器 ``ggml_backend_sched``
   * - ``gguf.cpp``
     - 1,706
     - GGUF 读写
   * - ``ggml-alloc.c``
     - 1,249
     - 图内存规划：让中间张量复用同一块内存

后端的目录结构统一：每个目录导出一个注册接口，``ggml-backend-reg.cpp`` 在运行时枚举并加载。当前
``ggml/src/`` 下有 18 个后端目录：

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - 后端
     - 目标硬件
     - 备注
   * - ``ggml-cpu``
     - x86 / ARM / RISC-V / LoongArch / s390x
     - 默认后端，内含 SIMD 优化、AMX、KleidiAI、llamafile
   * - ``ggml-cuda``
     - NVIDIA GPU
     - 量化 GEMM、Flash Attention、多卡分片
   * - ``ggml-metal``
     - Apple Silicon
     - macOS/iOS 默认
   * - ``ggml-vulkan``
     - 跨厂商 GPU
     - Windows/Linux 通用方案
   * - ``ggml-sycl`` 、 ``ggml-opencl``
     - Intel GPU 等
     - SYCL 为高性能路径
   * - ``ggml-hip`` 、 ``ggml-musa``
     - AMD、摩尔线程
     - 基于 CUDA 生态迁移
   * - ``ggml-cann``
     - 华为昇腾
     - NPU
   * - ``ggml-blas``
     - 任意 BLAS 库
     - 加速大矩阵乘
   * - ``ggml-rpc``
     - 远程后端
     - 把算子发到另一台机器执行
   * - ``ggml-webgpu``
     - 浏览器
     - WASM 场景
   * - ``ggml-openvino`` 、 ``ggml-zdnn`` 、 ``ggml-zendnn``
     - Intel OpenVINO、IBM zDNN、AMD ZenDNN
     - 厂商推理库接入
   * - ``ggml-hexagon`` 、 ``ggml-virtgpu`` 、 ``ggml-et``
     - Hexagon DSP、虚拟 GPU、ET 加速器
     - 较新的实验性后端

后端目录内部通常按"算子类别"再分文件（``vec.cpp`` 、``mmq.cu`` 、``flash-attn.cu`` ……），第 8 章会
逐个展开。现在只需记住：**换硬件 = 换后端目录，上层代码不动** 。

``tools/`` 与 ``common/``：应用层的两块
==========================================

``tools/`` 下 19 个程序，按用途可以分四类：

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - 类别
     - 程序
     - 用途
   * - 交互与服务
     - ``cli`` 、 ``server`` 、 ``completion``
     - 对话、HTTP API、代码补全
   * - 评测与量化
     - ``llama-bench`` 、 ``perplexity`` 、 ``imatrix`` 、 ``quantize`` 、 ``batched-bench``
     - 性能、困惑度、重要性矩阵、量化
   * - 数据处理
     - ``gguf-split`` 、 ``export-lora`` 、 ``tokenize`` 、 ``results``
     - 模型分片、LoRA 导出、分词调试、结果汇总
   * - 专项与实验
     - ``mtmd`` 、 ``tts`` 、 ``cvector-generator`` 、 ``fit-params`` 、 ``rpc`` 、 ``tuning`` 、 ``ui``
     - 多模态、语音、控制向量、参数拟合、RPC、调优、Web UI

这些程序的体积都不大，因为它们共享 ``common/`` ：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 文件
     - 职责
   * - ``common/arg.cpp``
     - 全部命令行参数的统一定义（``-t``、``-ngl``、``--temp`` 都在这里）
   * - ``common/common.cpp``
     - 模型/上下文初始化、token 化辅助、批量构造
   * - ``common/chat.cpp``
     - 对话模板（ChatML、Llama3、Qwen 等）的加载与应用
   * - ``common/sampling.cpp``
     - 采样器链的工具层封装
   * - ``common/speculative.cpp``
     - 投机解码的公共实现
   * - ``common/json-schema-to-grammar.cpp``
     - JSON Schema → GBNF，结构化输出
   * - ``common/download.cpp`` 、 ``hf-cache.cpp``
     - 实现 ``-hf`` 的下载与缓存

所以当你看到 ``llama-cli --help`` 里某个参数，想查它的定义，第一站永远是
`common/arg.cpp <file:///home/gzz/source/llama.cpp/common/arg.cpp>`__ ，而不是 ``tools/cli/`` 。

``include/llama.h``：唯一的契约
====================================

整个项目对外只暴露一个头文件：``include/llama.h`` （1,638 行）。所有 C API、所有结构体、所有枚举都在
这里。这个设计带来两个后果：

1. **ABI 稳定**：第三方绑定（llama-cpp-python、llama-cpp-rs 等）只需要跟这一个头文件对齐
2. **信息密度极高**：想知道某个函数的语义、某个字段的默认值，答案通常就在头文件的注释里，不用翻实现

例如 ``llama_context_params`` 的默认值，头文件里有完整注释，实现里对应
`llama_context_default_params <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L3592>`__ 。
这两个地方应该始终一致——如果发现不一致，那就是一个值得上报的 bug。

测试与文档
==============

- ``tests/`` ：以 ``test-*.cpp`` 命名，其中最重要的两个是
  ``test-backend-ops.cpp`` （逐算子比对所有后端与 CPU 参考实现的结果，写后端必看）和
  ``test-backend-sampler.cpp``
- ``docs/`` ：官方权威文档。``build.md`` 讲构建，``backend/`` 讲各后端，``multi-gpu.md`` 讲多卡，
  ``speculative.md`` 讲投机解码
- ``benches/`` ：各硬件的实测数据，用于横向对比
- ``ci/`` ：持续集成脚本，可以从中学习"官方怎么构建/测试"

读源码的三条路线
====================

面对这么大的仓库，不要从第一行开始读。按目标选路线：

.. list-table::
   :header-rows: 1
   :widths: 18 40 42

   * - 路线
     - 起点
     - 适合
   * - 自顶向下
     - 从 ``tools/cli`` 的 main 开始，一路跟到 ``llama_decode``
     - 想理解整体流程（推荐第一次通读）
   * - 自底向上
     - 从 ``ggml/src/ggml.c`` 的算子定义出发，看后端怎么实现
     - 想写后端、优化 kernel
   * - 按问题定位
     - 先判断属于哪个功能域，再进对应文件
     - 日常开发最常见

一个实用的技巧是善用 ``git log`` 和 ``git blame``。llama.cpp 迭代极快，很多"为什么这么写"的答案不在
代码注释里，而在对应的 PR 讨论中。文件头部的注释、``TODO`` 和 ``ref:`` 链接往往指向原始 PR。

常见陷阱
============

- **在 ``llama.cpp`` 里找主逻辑**。它只是 API 门面，主流程在 ``llama-context.cpp`` 。
- **以为 ``examples/`` 是推荐用法**。维护中的程序在 ``tools/`` 。
- **把 GGUF 解析当成模型层的事**。它在 ``ggml/src/gguf.cpp`` ，属于张量库。
- **按目录名猜后端是否可用**。目录存在不等于当前构建启用了它；实际启用情况由 CMake 选项决定（下一节）。
- **忽略 ``src/models/`` 的规模**。152 个架构文件意味着"支持某模型"通常只需要新增一个文件，不需要改核心。

小结
============

- 顶层目录按"谁会用到"划分：``src/`` 库、``include/`` 契约、``ggml/`` 张量库、``common/`` 共享、
  ``tools/`` 程序
- ``src/`` 按 ``llama-<领域>.cpp`` 命名；``llama.cpp`` 只有 619 行，是 API 门面而非主文件
- ``src/models/`` 一个文件一种架构（152 个），公共构件在 ``llama-graph.cpp``
- ``ggml/`` 核心是 ``ggml.c`` / ``ggml-backend.cpp`` / ``ggml-alloc.c`` / ``ggml-quants.c`` / ``gguf.cpp`` ，
  外加 18 个后端目录
- ``tools/`` 19 个程序共享 ``common/`` ；命令行参数定义在 ``common/arg.cpp``
- 所有对外契约集中在 ``include/llama.h``

有了地图，下一步是把代码跑起来。下一节讲构建系统：那些 ``-DGGML_*`` 开关到底在控制什么、为什么默认是
Release、第三方项目（比如 Python 绑定）又是怎么把 llama.cpp 编进自己的包的。
