.. _chapter-01-hello-world:

===================
第一个 Hello World
===================

.. note::

   本节学习目标：从零把 llama.cpp 编译出来、下载一个模型、完成第一次对话，并看懂终端里那几行输出分别
   代表什么。这一节的所有命令都可以直接复制执行。

先看结果
============

一切都装好之后，你要做的只是这一条命令：

.. code-block:: bash
   :caption: 第一次推理

   ./build/bin/llama-cli -hf ggml-org/Qwen3.5-0.8B-GGUF \
       -p "用一句话解释什么是模型量化" -n 64 -no-cnv

终端会先打印模型信息（层数、参数量、量化类型、后端），然后输出一段回答，最后给出两行速度统计。本节剩下
的内容，就是把这条命令背后的每一步拆开：编译、拿模型、运行、读输出。

编译：一个 C/C++ 项目
========================

llama.cpp 没有 Python 依赖，构建流程就是标准的 CMake：

.. code-block:: bash

   git clone https://github.com/ggml-org/llama.cpp
   cd llama.cpp

   # 本书使用的基线版本，保证源码行号与文中引用一致
   git switch --detach 0b5be7e4a

   cmake -B build
   cmake --build build --config Release -j$(nproc)

CMake 会把所有可执行文件放到 ``build/bin/`` （这一路径由
`CMakeLists.txt <file:///home/gzz/source/llama.cpp/CMakeLists.txt#L40>`__ 中的
``CMAKE_RUNTIME_OUTPUT_DIRECTORY`` 决定）。构建完成后可以确认一下：

.. code-block:: bash

   ls build/bin

   # llama          统一入口（llama cli / llama serve 等子命令）
   # llama-cli      交互式命令行
   # llama-server   OpenAI 兼容 HTTP 服务
   # llama-bench    基准测试
   # llama-quantize 量化工具

这里有个容易忽略的细节：``llama`` 是后来引入的**统一入口**，源码在
`app/llama.cpp <file:///home/gzz/source/llama.cpp/app/llama.cpp>`__ ，内部只是把 ``cli``、``serve``、
``bench`` 等子命令转发给对应的实现。``llama-cli`` 等独立可执行文件依然保留，两者等价。本书为了和旧资料
保持一致，默认使用 ``llama-cli`` 这种独立命令，你完全可以把 ``llama-cli`` 换成 ``llama cli`` 。

.. note::

   如果你有 NVIDIA GPU，可以在配置阶段加上 ``-DGGML_CUDA=ON`` ；Apple Silicon 默认启用 Metal，无需额外
   参数。第 8 章会专门讲各后端的构建与差异。

拿一个模型：GGUF 与 ``-hf``
==============================

llama.cpp 只认 **GGUF** 格式的模型，PyTorch 的 ``.safetensors`` 需要先转换（第 4 章）。对第一次上手来说，
最省事的方式是让程序自己去 Hugging Face 下载：

.. code-block:: bash

   llama-cli -hf ggml-org/Qwen3.5-0.8B-GGUF

``-hf`` 的参数格式是 ``<用户名>/<仓库>[:量化类型]`` ，首次运行会下载并缓存，之后直接复用。也可以手动下载
一个 ``.gguf`` 文件，用 ``-m`` 指定路径：

.. code-block:: bash

   llama-cli -m /path/to/model-Q4_K_M.gguf -p "Hello" -n 32

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 方式
     - 适用场景
   * - ``-hf``
     - 快速体验；不关心模型文件放在哪
   * - ``-m``
     - 已有本地模型；需要在脚本或服务中固定路径
   * - ``-m`` + ``--mmproj``
     - 多模态模型（图像/音频输入），需要额外的投影模型

模型大小和量化档位直接相关。以 7B 模型为例，F16 约 13 GB，Q8_0 约 7 GB，Q4_K_M 约 4 GB。第一次体验
建议选 0.5B～1B 的小模型，下载快、CPU 上也能流畅出字。

跑起来：读懂终端输出
========================

执行本节开头那条命令后，输出大体分成四段：

.. code-block:: text
   :caption: 典型输出结构（数值因机器而异）

   load_backend: loaded CPU backend from ...
   llama_model_loader: loaded meta data with 30 key-value pairs ...
   llama_model_loader: - type  f32:   65 tensors
   llama_model_loader: - type q4_K:  154 tensors
   ...
   llm_load_tensors:      CPU buffer size =  494.05 MiB
   ...
   prompt eval time =      12.34 ms /    12 tokens (  1.03 ms per token, 972.5 tokens per second)
   eval time        =     210.56 ms /    32 runs   (  6.58 ms per token, 151.9 tokens per second)

- **加载信息**：元数据键值对数量、各量化类型的张量个数、缓冲区大小。它告诉你模型被放在哪个后端、占多少内存
- **回答正文**：模型生成的 token 逐条打印（流式输出）
- **prompt eval time**：预处理阶段，一次性并行计算整个 prompt，速度快
- **eval time**：逐 token 生成阶段，每次只算一个 token，速度慢得多

这两行速度就是第 1.4 节性能分析的起点：为什么 prefill 能到几百 tokens/s，而生成只有一百多？这个差异会
贯穿全书。

常用参数
============

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - 参数
     - 含义
   * - ``-m`` / ``-hf``
     - 指定模型文件 / 从 Hugging Face 下载模型
   * - ``-p``
     - 单轮 prompt，配合 ``-no-cnv`` 使用
   * - ``-n``
     - 最多生成多少个 token
   * - ``-c``
     - 上下文长度，默认取模型自身的训练上下文
   * - ``-t``
     - CPU 线程数，默认使用物理核心数
   * - ``-ngl``
     - 有多少层权重 offload 到 GPU（``-ngl 99`` 表示尽量全部放到 GPU）
   * - ``-cnv`` / ``-no-cnv``
     - 进入多轮对话模式 / 单轮执行后退出
   * - ``--temp``
     - 采样温度，0 表示贪心解码

这些参数都由 ``common/`` 目录下的参数解析器统一处理，``llama-cli --help`` 可以看到完整列表。

背后发生了什么
================

命令跑通之后，值得回头看一眼这条链路。一次 ``llama-cli`` 推理大致经过四步：

.. code-block:: text

   llama-cli
     ├─ llama_model_load_from_file()   解析 GGUF、加载权重
     ├─ llama_tokenize()               文本 → token id
     ├─ llama_decode()                 构建计算图并执行前向，得到 logits
     └─ llama_sampler_*()              从 logits 采样出下一个 token，循环

对应的源码位置：

.. list-table::
   :header-rows: 1
   :widths: 35 25 40

   * - 步骤
     - 文件
     - 说明
   * - 模型加载
     - ``src/llama.cpp``
     - `llama_model_load_from_file <file:///home/gzz/source/llama.cpp/src/llama.cpp#L464>`__ ，内部解析 GGUF 并创建 ``llama_model``
   * - 分词
     - ``src/llama-vocab.cpp``
     - `llama_tokenize <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L4410>`__ ，按模型词表把文本切成 token
   * - 前向计算
     - ``src/llama-context.cpp``
     - `llama_decode <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L4212>`__ ，构图并交给 GGML 执行
   * - 采样
     - ``src/llama-sampler.cpp``
     - 采样器链，依次做温度、top-k/top-p、重复惩罚等处理

这四步分别对应本书的第 6、7 章；而 ``llama_decode`` 之下的计算图与后端，是第 3、8 章的内容。现在不用
深究细节，只要记住：**你敲下的每个字，最后都会变成 ``llama_decode`` 的一次调用**。

验证与排错
==============

构建完成后可以先跑两个"不依赖模型"的检查：

.. code-block:: bash

   ./build/bin/llama-cli --version
   ./build/bin/llama-bench --help

常见问题：

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - 现象
     - 原因与处理
   * - ``error: unable to load model``
     - 文件不是 GGUF，或下载不完整；确认后缀与文件大小
   * - ``unknown model architecture``
     - 模型架构太新，当前代码分支不支持；换基线版本或换模型
   * - 生成极慢（< 1 token/s）
     - CPU 线程数不对、模型太大、内存不足触发换页；先换更小的量化模型
   * - 显存不足（OOM）
     - 降低 ``-ngl`` ，或减小 ``-c`` 上下文长度
   * - 输出乱码/不停止
     - 缺少 chat template 或 ``-no-cnv`` 使用不当；优先用 ``-cnv`` 交互模式验证

小结
============

- llama.cpp 用标准 CMake 构建，产物在 ``build/bin/`` ，``llama`` 是统一入口
- 模型必须是 GGUF；``-hf`` 可以自动下载，``-m`` 指定本地文件
- 输出里的 **prompt eval** 是并行预填充，**eval** 是逐 token 解码，两者速度差异巨大
- 一次推理的骨架是：**加载 → 分词 → decode → 采样 → 循环**

现在你已经能让模型说话了。但为什么一个纯 C/C++ 项目能在本地推理的真空期引爆整个社区？下一节我们从生态
与历史的角度，回答"llama.cpp 为什么流行"。
