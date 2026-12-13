.. _chapter-04-gguf-overview:

================
GGUF 格式概览
================

.. note::

   本节学习目标：理解 GGUF 要解决的四个问题（自描述、可扩展、可 mmap、单文件）、它如何从 ggml/ggjt 演进
   而来，以及它与 safetensors 的取舍差异。

第 3 章结尾留了一个问题：GGML 张量最终从哪里来？答案是一个文件。当你在第 1 章运行 ``llama-cli`` 时，
终端打印的第一行信息其实是这个文件在"自我介绍"：

.. code-block:: text

   llama_model_loader: loaded meta data with 30 key-value pairs and 291 tensors from model.gguf (version GGUF V3 (latest))

这一行里藏着 GGUF 的核心设计：**文件自己描述自己**。30 个键值对说明了层数、头数、词表、量化类型；
291 个张量给出了名字、形状、类型和偏移。加载器不需要外部的 ``config.json`` ，也不需要猜。

从"只有权重"到"自带说明书"
===============================

要理解 GGUF 为什么长这样，得先看它替代了什么。

2022 年 llama.cpp 刚出现时，模型文件是裸的 **ggml 格式**：文件头只有魔数和少量超参，后面直接跟张量。
问题很快暴露——不同模型的层数、头数、词表都不一样，加载器只能靠"参数个数"猜；只要模型结构稍有变化，
旧二进制就读不了。

随后出现了 **ggjt**：给文件加了版本号和对齐要求，缓解了兼容性问题，但元数据仍然硬编码在代码的读取顺序
里。每支持一个新模型，就要改加载器。

2023 年 8 月，**GGUF** 取代了它们。它的思路很直接：把"加载器需要知道的一切"写进文件，用统一的
键值对（key-value）表达。于是加载器从"按顺序读固定字段"变成"按名字查键"：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:420

   template<typename T>
   bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
       // kv_overrides 允许命令行覆盖
       const struct llama_model_kv_override * override = ...;
       const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

       if (required && !found) {
           throw std::runtime_error(format("key not found in model: %s", key.c_str()));
       }
       return found;
   }

这段代码解释了 GGUF 最大的好处：**新增模型支持时，通常只需要读几个新键，不需要改文件格式**。

四个设计目标
================

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - 目标
     - 做法
     - 收益
   * - 自描述
     - 元数据 KV 区 + 词表打包
     - 单文件即可推理，无需 config/tokenizer 外挂
   * - 可扩展
     - KV 区可任意增删键；未知键被忽略
     - 新模型、新特性不破坏旧加载器
   * - 可 mmap
     - 定长头 + 32 字节对齐的张量数据区
     - 按页加载，4 GB 模型可以只占几十 MB 物理内存
   * - 可分片
     - ``split.count`` / ``split.no`` 元数据
     - 大模型拆成多个文件，加载时透明合并

第三点值得多解释一句。所谓"可 mmap"，前提是**文件里的字节布局和内存里的张量布局完全一致**。GGUF 为此
要求：张量数据区整体按 ``general.alignment`` （默认 32 字节）对齐，每个张量在区内的偏移也按同样规则对齐。
这样 ``mmap`` 之后，只要把基址加上偏移，就能得到一个可以直接参与计算的张量——零拷贝。

版本与兼容性
================

.. code-block:: c
   :caption: ggml/include/gguf.h:41

   #define GGUF_MAGIC   "GGUF"
   #define GGUF_VERSION 3
   #define GGUF_DEFAULT_ALIGNMENT 32

加载器对版本的处理相当严格：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:502

   if (ok && ctx->version == 1) {
       GGML_LOG_ERROR("%s: GGUFv1 is no longer supported, please use a more up-to-date version\n", __func__);
       ok = false;
   }
   if (ok && ctx->version > GGUF_VERSION) {
       GGML_LOG_ERROR("%s: this GGUF file is version %u but this software only supports up to version %d\n", ...);
       ok = false;
   }

也就是说：**v1 直接拒绝，v2/v3 可读，v4 及以后拒绝**。这带来了一个实际的坑——模型文件比代码新时，
只能升级 llama.cpp，不能"凑合读"。反过来，新代码读旧 v2 文件是支持的。

同一段代码里还有一处端序检查：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:497

   if (ok && (ctx->version & 0x0000FFFF) == 0x00000000) {
       // 版本号看起来异常大，很可能是主机与大端/小端不匹配
   }

原理是：版本 3 在小端机器上读成 ``0x03000000`` ，在大端机器上读成 ``0x00000003`` 。如果读出来的低 16 位
全是 0，说明字节序反了。GGUF 本身支持大端文件（转换时加 ``--bigendian`` ），但需要加载器主动识别。

与 safetensors 的取舍
==========================

safetensors 是 HuggingFace 生态的主流格式，两者经常被拿来比较：

.. list-table::
   :header-rows: 1
   :widths: 18 40 42

   * - 维度
     - GGUF
     - safetensors
   * - 内容
     - 超参 + 词表 + 张量
     - 只有张量
   * - 元数据
     - 任意 KV，可嵌套数组
     - 极简 header（仅名字/形状/类型/偏移）
   * - 量化
     - 原生支持 40 多种量化类型
     - 只存原始 dtype，量化是另一个话题
   * - 典型用途
     - 端侧推理的最终产物
     - 训练/转换的中间产物

结论不是"谁更好"，而是**两者处在流水线的不同位置**：训练产出 safetensors，转换工具把它变成 GGUF，
量化工具再把 GGUF 压小。GGUF 选择了"为推理而生"——把配置固化进文件，换来单文件部署的便利；代价是
**改了 ``config.json`` 必须重新转换**，不能像 safetensors 那样换个配置就换行为。

常见陷阱
============

- **以为可以直接改 GGUF 里的超参**。理论上可以，但词表、张量形状与超参必须自洽，手改极易损坏文件。
- **混用不同版本的转换脚本与加载器**。GGUF v3 稳定，但新键（如新的 rope 参数）旧加载器不认识，会静默忽略。
- **把"单文件"理解成"必须单文件"**。大模型用 ``--split-max-size`` 分片后仍是完整的一套 GGUF。
- **以为 ``general.alignment`` 可以随便改**。必须是 2 的幂，且所有张量偏移都要跟着重算。

小结
============

- GGUF 是"自带说明书"的模型格式：元数据 KV + 词表 + 张量数据，单文件即可推理
- 它替代了 ggml/ggjt，核心进步是把硬编码的读取顺序换成了按键查询
- 四个设计目标：自描述、可扩展、可 mmap、可分片
- 版本策略严格：v1 拒绝、v2/v3 可读、更高版本拒绝；另有端序识别
- 与 safetensors 是流水线上下游关系，不是替代关系

概览到此为止。接下来我们拿一个假想的 GGUF 文件，逐字节走一遍它的四段结构，看看那个"30 个键值对、
291 个张量"在二进制里到底怎么排布。
