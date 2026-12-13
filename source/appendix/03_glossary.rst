.. _appendix-glossary:

==========
术语表
==========

本书使用以下术语，定义与正文保持一致：

.. glossary::

   GGML
      由 llama.cpp 生态孵化的 C 语言张量计算库，提供张量存储、计算图与多后端内核实现。

   GGUF
      llama.cpp 生态的模型文件格式，用于存储模型权重、元数据与分词器信息。

   GGML_TYPE
      张量数据类型枚举，包括浮点（F32/F16/BF16）、整数（I8/I16/I32/I64）与各类量化类型（Q4_0/Q8_0/K-quants 等）。

   K-quants
      GGML 中的分块量化系列（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K），按组（super-block/block）组织权重与缩放因子。

   KV Cache
      键值缓存，保存历史 token 的 Key 与 Value 向量，避免每一步重新计算注意力。

   llama_model
      加载后的模型对象，持有 GGUF 权重、分词器与上下文数据。

   llama_context
      一次推理会话的上下文，包含 KV Cache、Batch 缓冲、采样状态与评估流水线状态。

   llama_batch
      一次推理调用中的 token 批次，支持多序列并发推理与逻辑位置映射。

   Logits 处理器
      在采样前对 logits 向量进行变换的一组组件（如温度缩放、top-k/top-p 截断、惩罚项）。

   采样器
      根据 logits 概率分布选择下一个 token 的策略，如贪心、top-k、top-p、mirostat 等。

   Backend（后端）
      GGML 中负责在特定硬件上执行算子的抽象层，如 ggml-cpu、ggml-cuda、ggml-metal。

   Speculative decoding（投机解码）
      用草稿模型快速生成候选 token，再用目标模型并行验证的加速解码技术。

   Perplexity（困惑度）
      衡量语言模型预测质量的指标，值越低表示模型对文本的拟合越好。
