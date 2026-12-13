.. _chapter-04-conversion-tools:

================
转换工具链
================

.. note::

   本节学习目标：理解从 HuggingFace 权重到可用 GGUF 的完整流水线——转换脚本做了什么、``GGUFWriter``
   如何按状态机写文件、量化工具在哪一步介入，以及常见失败如何排查。

前面四节把 GGUF 拆得足够细了，但文件不会自己出现。这一节看它的来源：一条由 Python 转换脚本和 C++ 工具
组成的流水线。

为什么需要"转换"
====================

HuggingFace 上的模型是 ``safetensors`` + ``config.json`` + ``tokenizer.json`` 三件套。它和 GGUF 至少
有四处对不上：

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 差异
     - 转换时要做什么
   * - 文件组织
     - 多个 safetensors 分片 + 外部配置 → 单个（或分片的）GGUF
   * - 张量命名
     - ``model.layers.0.self_attn.q_proj.weight`` → ``blk.0.attn_q.weight``
   * - 张量布局
     - PyTorch 行主序、``[out, in]`` → GGML 列主序、转置后的形状
   * - 数据类型与词表
     - fp16/bf16 → 统一类型；``tokenizer.json`` → 三个等长数组

其中第三点最容易出错：**转置不是可选项**。第 3 章说过 GGML 的 ``MUL_MAT`` 把权重视为"已转置"，所以转换
脚本必须按约定搬运，否则数值全对、结果全错。

转换脚本的结构
==================

``convert_hf_to_gguf.py`` 本身只有几百行，真正的架构实现搬进了 ``conversion/`` 包：

.. code-block:: text

   convert_hf_to_gguf.py        命令行入口、模型加载、流程编排
   conversion/base.py           ModelBase / TextModel 基类与写文件流程
   conversion/llama.py          Llama 架构（@ModelBase.register("LlamaForCausalLM")）
   conversion/qwen.py           Qwen 架构
   ...                          共 90 个 Python 文件，一个（或一组）架构一个

每个架构类通过装饰器注册自己支持的 HF ``architectures`` 字段：

.. code-block:: python
   :caption: conversion/llama.py:29（节选）

   @ModelBase.register("LlamaForCausalLM", "LlamaForSequenceClassification")
   class LlamaModel(TextModel):
       model_arch = gguf.MODEL_ARCH.LLAMA

       def set_gguf_parameters(self):
           super().set_gguf_parameters()
           self.gguf_writer.add_rope_freq_base(self.hparams["rope_theta"])

注册表让入口脚本可以用"读 config → 查表 → 实例化"的方式支持上百种模型，而不需要一长串 if/else。

写文件：五个步骤
====================

``ModelBase.write()`` 把整个过程拆成固定的五步：

.. code-block:: python
   :caption: conversion/base.py:1071（节选）

   def write(self):
       self.prepare_tensors()                                  # 1. 加载并转置/改名的张量
       self.prepare_metadata(vocab_only=False)                 # 2. 汇总词表与超参
       self.gguf_writer.write_header_to_file(path=self.fname_out)  # 3. 占位文件头
       self.gguf_writer.write_kv_data_to_file()                # 4. 写 KV 区
       self.gguf_writer.write_tensors_to_file(progress=True)   # 5. 写张量数据区
       self.gguf_writer.close()

这个顺序不是随意的：**必须先写 header 和 KV，因为数据区的对齐起点依赖 KV 区的长度** （第 2 节讲过）。
第 3 步"占位"还有个好处——文件头里的张量数、KV 数可以等全部内容确定后再回填。

``GGUFWriter`` 本身是一个状态机（``gguf-py/gguf/gguf_writer.py:65`` ），会拒绝乱序写入：

.. code-block:: python
   :caption: gguf-py/gguf/gguf_writer.py:86（节选）

   class GGUFWriter:
       def __init__(self, path, arch, use_temp_file=False,
                    endianess=GGUFEndian.LITTLE,
                    split_max_tensors=0, split_max_size=0, ...):
           self.data_alignment = GGUF_DEFAULT_ALIGNMENT   # 32
           self.state = WriterState.NO_FILE

也就是说，第 2 节那些"必须 32 对齐""偏移必须连续"的约束，在写入侧由这个类保证——它会记录每个张量
填充后的大小，并在写数据时自动补齐。

常用命令
============

转换一个 fp16 模型：

.. code-block:: bash

   python3 convert_hf_to_gguf.py /path/to/Llama-3.2-1B-Instruct \
       --outfile llama-3.2-1b-f16.gguf \
       --outtype f16

``--outtype`` 可选 ``f32`` / ``f16`` / ``bf16`` / ``q8_0`` / ``tq1_0`` / ``tq2_0`` / ``auto``
（``convert_hf_to_gguf.py:60`` ）。大模型可以一次转成多个分片：

.. code-block:: bash

   python3 convert_hf_to_gguf.py /path/to/Big-Model \
       --outfile big-f16.gguf --outtype f16 --split-max-size 20G

量化：真正的压缩在这里
==========================

转换默认产出 16 bit 的权重，体积和原模型接近。压缩发生在下一步：

.. code-block:: bash

   ./build/bin/llama-quantize llama-3.2-1b-f16.gguf llama-3.2-1b-q4_k_m.gguf Q4_K_M

入口在 ``tools/quantize/main.cpp`` ，核心实现在 ``src/llama-quant.cpp`` ：

.. code-block:: cpp
   :caption: src/llama-quant.cpp:1371

   uint32_t llama_model_quantize(
           const char * fname_inp,
           const char * fname_out,
           const llama_model_quantize_params * params);

它的工作方式很直接：读入 GGUF，逐个张量按目标类型重新编码，再写一个新 GGUF。这个过程不改变文件格式，
只改变张量的 ``type`` 字段与数据字节——所以**量化后的文件仍然是标准 GGUF**，第 2、3 节的解析逻辑完全
适用。

``Q4_K_M`` 里的 ``_M`` 表示混合策略：大部分层用 ``Q4_K`` ，少数敏感层（如 ``attn_v`` 或前几层）用
``Q6_K`` 。这个分配规则写在 ``llama-quant.cpp`` 的 ``quantize`` 函数里，第 5 章会逐条拆解。

如果追求更高质量的 4 bit，可以先生成重要性矩阵再量化：

.. code-block:: bash

   ./build/bin/llama-imatrix -m llama-3.2-1b-f16.gguf -f calibration.txt -o imatrix.dat
   ./build/bin/llama-quantize --imatrix imatrix.dat \
       llama-3.2-1b-f16.gguf llama-3.2-1b-iq4_xs.gguf IQ4_XS

分片与合并
==============

``llama-gguf-split`` 负责大文件的拆分与合并：

.. code-block:: bash

   # 拆分（生成 xxx-00001-of-00003.gguf 等）
   ./build/bin/llama-gguf-split --split --split-max-size 20G big.gguf split

   # 合并
   ./build/bin/llama-gguf-split --merge split-00001-of-00003.gguf merged.gguf

拆分时会重写 ``split.*`` 元数据并重算每个分片的张量偏移；合并则反向操作。因为偏移必须连续（第 2 节），
**不能直接用 ``cat`` 拼接**。

一条完整流水线
==================

.. mermaid::

   graph LR
       HF["HuggingFace<br/>safetensors + config + tokenizer"] -->|convert_hf_to_gguf.py| F16["GGUF F16"]
       F16 -->|llama-quantize| Q4["GGUF Q4_K_M"]
       F16 -->|llama-imatrix| IM["重要性矩阵"]
       IM -->|llama-quantize --imatrix| IQ["GGUF IQ4_XS"]
       F16 -->|gguf-split| SPLIT["分片 GGUF"]
       Q4 --> RUN["llama-cli / llama-server"]

注意中间产物都是 GGUF，只是张量类型不同。这条流水线的每一步都可以单独验证：用 ``llama-cli`` 跑一下
``F16`` 版本作为精度基准，再跑量化版对比输出质量。

常见失败
============

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 现象
     - 原因与处理
   * - ``Model ... is not supported``
     - ``conversion/`` 里没有对应架构；确认 HF ``architectures`` 字段与注册名一致
   * - ``KeyError: 'xxx'``
     - 该架构的 ``set_gguf_parameters`` 读了 config 里不存在的字段；模型版本与脚本不匹配
   * - 转换后输出乱码
     - 词表或 chat template 没转对；检查 ``tokenizer.ggml.model`` 与三个数组长度
   * - 量化后质量骤降
     - 用了过低的类型（如 Q2_K）；换 Q4_K_M，或用 imatrix 提升低比特质量
   * - ``llama-quantize`` 报张量形状不匹配
     - 输入不是 GGUF，或被手工改过；重新转换
   * - 分片加载失败
     - 分片文件名不符合 ``-NNNNN-of-NNNNN`` 约定，或 ``split.count`` 与实际数量不符

小结
============

- 转换要解决四件事：文件组织、张量命名、布局转置、词表编码
- ``conversion/`` 包按架构注册模型类，``convert_hf_to_gguf.py`` 只负责编排
- ``ModelBase.write()`` 固定五步：准备张量 → 准备元数据 → 写头 → 写 KV → 写数据
- ``GGUFWriter`` 是状态机，负责对齐与偏移连续性
- 量化（``llama-quantize`` ）只改张量类型，不改格式；``Q4_K_M`` 是混合策略
- 分片必须用 ``llama-gguf-split`` ，不能手工拼接

第 4 章到此结束。我们已经知道模型怎么存、怎么读、怎么造出来。但那条流水线里最关键的"压缩"一步只是
一笔带过——``Q4_K`` 的 144 字节里到底怎么塞下 256 个权重？为什么 ``Q6_K`` 只多 2 bit 却明显更准？
下一章进入量化。
