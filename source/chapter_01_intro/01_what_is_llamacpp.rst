.. _chapter-01-what-is-llamacpp:

==================
什么是 llama.cpp
==================

.. note::

   本节学习目标：先不急着看源码，而是回答三个问题——llama.cpp 到底解决什么问题、它和 PyTorch/vLLM 这些
   名字有什么关系、为什么一个"纯 C/C++ 的小项目"能成为本地推理的事实标准。读完本节，你应该能用自己的
   话解释 llama.cpp 的定位。

从一个"不该这么快"的现象说起
================================

假设你要在自己的笔记本上跑一个大语言模型。按常识，这件事至少需要一张显卡、一个 Python 环境、几个 GB 的
深度学习框架。但 llama.cpp 给出的答案是一条命令：

.. code-block:: bash

   llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

没有 ``pip install`` ，没有 CUDA 驱动依赖（CPU 也能跑），下载完模型直接进入对话。第一次见到这个场景的人
通常会有一连串疑问：模型不是要用 PyTorch 加载吗？量化模型为什么能直接跑？一个 C++ 程序怎么做 tokenize、
怎么做采样？这些疑问正好对应 llama.cpp 的三层设计，本节先把"它是什么"讲清楚。

它不是一个框架，而是一个推理引擎
====================================

llama.cpp 的定位可以用一句话概括：**用纯 C/C++ 实现的大语言模型推理引擎**。官方 README 给出的目标也很
克制——"在尽可能广泛的硬件上，以最小的心智负担完成 LLM/VLM 推理"。

理解这个定位，最有效的方式是把它和几个容易混淆的名字放在一起比较：

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - 项目
     - 是什么
     - 与 llama.cpp 的关系
   * - PyTorch
     - 深度学习训练/推理框架
     - llama.cpp 不依赖它；模型权重先从 PyTorch 格式转换成 GGUF 才能被加载
   * - vLLM
     - 面向数据中心的高吞吐推理服务
     - 同样做推理，但 vLLM 依赖 GPU 与 Python 生态，优化目标是吞吐；llama.cpp 优化目标是"单机可跑"
   * - Ollama
     - 面向终端用户的本地模型管理工具
     - 它的推理引擎就是 llama.cpp，可以理解为"llama.cpp + 模型仓库 + 更好用的 CLI"
   * - GGML / GGUF
     - 张量库 / 模型文件格式
     - 都从 llama.cpp 生态中生长出来，前者是计算底座，后者是权重载体

这张表解释了为什么初学者容易"张冠李戴"：llama.cpp 既不是训练框架，也不是一个完整的产品，它处在
**"模型文件 → 硬件计算"** 这一段。也正因为只做这一段，它才能把依赖压到近乎为零。

它为什么会出现
================

llama.cpp 的诞生带着很强的偶然性。2022 年 9 月，Georgi Gerganov 为语音识别项目 ``whisper.cpp`` 写了一个
纯 C 的张量库 **ggml**；2023 年 2 月 Meta 发布 LLaMA，3 月初权重泄露，社区突然有了模型却缺少能在普通电脑上
跑它的工具。Gerganov 在 ggml 之上用几天时间拼出了 LLaMA 的前向计算，这就是 llama.cpp 的第一个版本。

这个"拼"出来的起点决定了它的技术性格：

- **只做推理**，不做训练，因此不需要自动微分、不需要 Python 运行时
- **复用 ggml**，张量计算与模型逻辑从一开始就是两层
- **面向消费级硬件**，CPU、Apple Silicon、后来的各类 GPU 都被当作一等公民

三年后，最初的"几天原型"已经长成一个近四万行的库（``src/llama-*.cpp`` 合计约 39,866 行），但分层没有变。

它在技术上做了什么
====================

如果把 llama.cpp 的能力拆开，会发现它主要解决了四个工程问题，每一个都能在源码里找到对应位置。

**一个稳定的 C API**

所有上层程序（``llama-cli`` 、``llama-server`` ，以及 Ollama 这类下游产品）都只依赖
`include/llama.h <file:///home/gzz/source/llama.cpp/include/llama.h>`__ 暴露的一组 C 函数。C API 的好处是
ABI 稳定、任何语言都能绑定——Python 的 ``llama-cpp-python`` 、Go/Rust 绑定都是这么来的。

**把模型加载与计算拆开**

加载一个模型对应
`llama_model_load_from_file <file:///home/gzz/source/llama.cpp/src/llama.cpp#L464>`__ ，它负责解析 GGUF、
把权重映射进内存；真正的一次前向则走
`llama_decode <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L4212>`__ 。这种拆分让"一个模型、
多个会话"成为可能——模型权重只加载一次，上下文各自维护 KV Cache。

**用计算图换性能**

一个 Transformer 前向有上百个算子。如果每个算子单独分配内存，分配开销和内存碎片会直接吃掉吞吐。
llama.cpp 的做法是先把前向表达成一张计算图，再统一规划内存、一次性执行。这是 ggml 的核心机制，第 3 章会
完整展开。

**量化把"能跑"变成"好用"**

llama.cpp 支持 1.5 到 8 位的整数量化，一个 7B 模型的 Q4_K_M 版本只有 4 GB 左右，能塞进普通笔记本的
内存。量化不只是省内存：decode 阶段是内存带宽瓶颈，权重位宽越低，同样带宽下每秒能读过的参数越多，
生成速度反而更快。这个"反直觉"的结论会在第 5、9 章反复出现。

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - 能力
     - 作用
     - 源码入口
   * - C API
     - 稳定接口，支持多语言绑定
     - ``include/llama.h``
   * - 模型加载
     - 解析 GGUF、映射权重
     - ``src/llama.cpp``
   * - 推理执行
     - 构图、调度、解码
     - ``src/llama-context.cpp`` 、``src/llama-graph.cpp``
   * - 量化
     - 降低位宽、提升带宽利用率
     - ``src/llama-quant.cpp`` 、``ggml/src/ggml-quants.c``

它不是什么
============

- **不是训练框架**。llama.cpp 不能训练模型，也没有反向传播；它只做前向推理。
- **不是"最快的"推理引擎**。在 A100 集群上比吞吐，vLLM、TensorRT-LLM 通常更快；llama.cpp 的优势是
  依赖少、启动快、单机可用。
- **不是模型格式**。GGUF 是模型格式，llama.cpp 是读它的引擎之一；把两者混为一谈会导致很多概念错位。

小结
============

- llama.cpp 是**纯 C/C++ 的 LLM 推理引擎**，位于"模型文件 → 硬件计算"这一段
- 它诞生于 2023 年 3 月的本地推理真空期，复用 ggml，只做推理
- 四项核心能力：**C API、模型与上下文分离、计算图、量化**
- 与 PyTorch（训练框架）、vLLM（高吞吐服务）、Ollama（产品）是不同层次的东西

下一节我们先不写代码分析，先把 llama.cpp 真正跑起来——只有亲手看到 token 一个个冒出来，后面读源码时
才有"对得上"的感觉。
