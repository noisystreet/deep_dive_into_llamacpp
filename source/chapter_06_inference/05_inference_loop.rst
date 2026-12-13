.. _chapter-06-inference-loop:

================
推理主循环
================

.. note::

   本节学习目标：跟着一次 ``llama_decode`` 走完全部阶段，理解 memory context 的"排练—提交"机制、
   计算图复用为什么能成立、logits 的异步拷贝如何影响计时，以及一个健壮的解码循环需要处理哪些
   返回值与边界情况。

前面四节分别准备了模型、分词器、KV Cache、batch 与上下文。这一节把它们串起来：**一次
``llama_decode`` 调用，内部到底按什么顺序做了什么？**

第 2 章已经给过一张流水线图。这里不再重复"有五条 lane"，而是深入每个阶段之间的契约：谁负责校验、
谁负责分配、谁负责提交、失败时状态如何回滚。

入口与返回值
================

``llama_decode`` 只是一层转发（`src/llama-context.cpp:4212 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L4212>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:4212-4220（节选）

   int32_t llama_decode(llama_context * ctx, llama_batch batch) {
       const int ret = ctx->decode(batch);
       if (ret != 0 && ret != 1) {
           LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
       }
       return ret;
   }

注意它把 ``1`` 排除在"错误"之外。完整的返回值语义如下：

.. list-table::
   :header-rows: 1
   :widths: 14 24 62

   * - 返回值
     - 含义
     - 调用方应该怎么做
   * - ``0``
     - 成功
     - 读 logits 或继续下一轮
   * - ``1``
     - 找不到足够的缓存槽位
     - 缩小 batch、清理缓存或重建上下文后重试
   * - ``2``
     - 计算被 abort 回调取消
     - 停止生成
   * - ``-1``
     - 输入非法（空 batch、越界 token 等）
     - 修正输入
   * - ``-2``
     - 内存分配或图构建失败
     - 降低 ``n_ctx`` / ``n_batch`` 或检查后端
   * - ``-3``
     - 计算失败
     - 检查后端日志

``1`` 是"可恢复的失败"，这一点在服务端很重要：不能把它和 ``-1`` 一样直接返回 500，而应该尝试
整理缓存后重试。

阶段一：校验与补全
======================

``decode`` 一开始就做了几项硬检查
（`src/llama-context.cpp:1643 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1643>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1646-1656（节选）

   GGML_ASSERT(batch_inp.token || batch_inp.embd);

   if (!memory) {
       // 编码器模型没有 memory，转走 encode 路径
       return encode(batch_inp);
   }

   if (batch_inp.n_tokens == 0) {
       LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
       return -1;
   }

然后交给 ``llama_batch_allocr::init`` 补全 ``pos`` / ``seq_id`` / ``logits`` ，并统计输出数
（`src/llama-context.cpp:1702 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1702>`__ ）。补全之后
还有两条断言：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1719-1721（节选）

   GGML_ASSERT(n_tokens_all <= cparams.n_batch);
   GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) &&
               "non-causal attention requires n_ubatch >= n_tokens");

第一条是"逻辑 batch 不能超过单次调用上限"；第二条更微妙：**非因果注意力（如 BERT 类编码器）要求
整个输入必须放进一个 ubatch**，因为双向注意力需要看到完整序列，切开就会丢上下文。

阶段二：准备一次调用的状态
==============================

进入主循环前，``decode`` 做了五件"一次性"的事：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1725-1747（节选）

   // sync first so any in-flight async copies into embd_seq complete before it is freed
   if (!embd_seq.empty()) {
       synchronize();
   }
   embd_seq.clear();

   if (t_compute_start_us == 0) {
       t_compute_start_us = ggml_time_us();
   }
   n_queued_tokens += n_tokens_all;

   output_swaps.clear();

   sched_reserve();

   bool did_optimize = false;

   // handle any pending shifts/copies
   memory_update(false);

   llama_memory_context_ptr mctx;

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 动作
     - 为什么必须现在做
   * - ``synchronize``
     - 上一轮的异步拷贝可能还在读 ``embd_seq`` ，先等它完成再清空
   * - ``sched_reserve``
     - 按最坏情况预分配计算图内存，避免运行中重新规划
   * - ``memory_update(false)``
     - 提交上一轮挂起的 ``seq_rm`` / ``seq_add`` 等操作
   * - ``output_swaps.clear()``
     - 清掉上一轮的输出重排记录
   * - ``n_queued_tokens``
     - 累计待处理 token 数，用于区分 prompt eval 与 eval

``sched_reserve`` 值得单独说。它用 ``init_full`` 构造一个"最坏情况"的图并让调度器规划内存：

.. code-block:: cpp
   :caption: src/llama-context.cpp:828-838（节选）

   const auto mctx = memory->init_full();
   // ...
   const uint32_t n_seqs   = cparams.n_seq_max;
   const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
   const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

   auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());

这样后续每个 ubatch 都能在这块预留空间里复用，不必每次重新分配。代价是首次调用会慢一些，收益是
decode 阶段不再有分配抖动。

阶段三：切分与槽位排练
==========================

``memory->init_batch`` 把逻辑 batch 切成 ubatch，并为每个 ubatch 预演槽位
（`src/llama-context.cpp:1747 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1747>`__ ）。上一节
已经讲过切分策略，这里补充"失败之后"的行为：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1762-1784（节选）

   case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
       {
           if (!did_optimize) {
               did_optimize = true;
               if (memory_update(true)) {
                   continue;   // 整理缓存后重试
               }
           }
           return 1;
       }
   case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
       {
           return -2;
       }

注意 ``did_optimize`` 这个标志：整理缓存只尝试一次。如果整理后仍放不下，说明 batch 本身太大，
继续重试没有意义。这种"有限重试"是很多底层库缺省忽略、但实际很重要的健壮性设计。

阶段四：逐个 ubatch 计算
============================

主循环的核心只有几行（`src/llama-context.cpp:1803 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1803>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1803-1824（节选）

   do {
       const auto & ubatch = mctx->get_ubatch();
       // ... 统计本 ubatch 的输出行数
       ggml_status status;
       const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
       // ...
   } while (mctx->next());

``process_ubatch`` （`src/llama-context.cpp:1333 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1333>`__ ）
把"提交缓存"与"执行计算"绑在一起：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1334-1393（节选）

   if (mctx && !mctx->apply()) {
       LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
       return nullptr;
   }

   const auto gparams = graph_params(res, ubatch, mctx, gtype);

   if (!graph_reuse_disable && res->can_reuse(gparams)) {
       n_reused++;
   } else {
       res->reset();
       ggml_backend_sched_reset(sched.get());
       gf = model.build_graph(gparams);
       if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
           return nullptr;
       }
   }

   res->set_inputs(&ubatch);
   const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);

顺序很重要：**先 apply，再构图**。因为构图时需要知道每个 token 写到哪个格子（``k_idxs`` / ``v_idxs`` ），
这些索引来自刚提交的 slot_info。如果顺序反过来，图里写的还是上一轮的槽位。

图复用是 decode 阶段最实际的优化之一。它的前提是"图拓扑完全由 gparams 决定"——同样的层数、同样的
张量形状、同样的后端切分。decode 阶段每步只有 1 个 token，形状天然稳定，所以从第二步开始几乎都能
复用。prefill 阶段 token 数变化，通常会重新构图。

阶段五：图里发生了什么
==========================

图的内容由 ``model.build_graph`` 按架构分派（`src/llama-model.cpp:2652 <file:///home/gzz/source/llama.cpp/src/llama-model.cpp#L2652>`__ ）：

.. code-block:: cpp
   :caption: src/llama-model.cpp:2652-2669（节选）

   std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);
   llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);
   llm->build_sampling();
   llm->build_dense_out(dense_2_out_layers, ...);
   llm->res->set_outputs(params);
   return llm->res->get_gf();

以 LLaMA 架构为例，核心循环在 `src/models/llama.cpp:99 <file:///home/gzz/source/llama.cpp/src/models/llama.cpp#L99>`__ ：

.. code-block:: cpp
   :caption: src/models/llama.cpp:108-126（节选）

   inpL = build_inp_embd(model.tok_embd);

   // inp_pos - contains the positions
   ggml_tensor * inp_pos = build_inp_pos();

   inp_attn_type * inp_attn = nullptr;
   if constexpr (embed) {
       inp_attn = build_attn_inp_no_cache();
   } else {
       inp_attn = build_attn_inp_kv();
   }

   const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
   ggml_tensor * inp_out_ids = build_inp_out_ids();

   for (int il = 0; il < n_layer; ++il) {
       // ...

每一层内部是标准的"norm → QKV → RoPE → attention → 残差 → FFN → 残差"。其中与 KV Cache 直接
相关的是 ``build_attn`` （`src/llama-graph.cpp:2786 <file:///home/gzz/source/llama.cpp/src/llama-graph.cpp#L2786>`__ ）：

.. code-block:: cpp
   :caption: src/llama-graph.cpp:2813-2834（节选）

   // these nodes are added to the graph together so that they are not reordered
   ggml_build_forward_expand(gf, q_cur);
   ggml_build_forward_expand(gf, v_cur);
   ggml_build_forward_expand(gf, k_cur);

   // store to KV cache
   {
       const auto & k_idxs = inp->get_k_idxs();
       const auto & v_idxs = inp->get_v_idxs();
       ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
       ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
   }

   ggml_tensor * kq_mask = inp->get_kq_mask();
   ggml_tensor * q = q_cur;
   ggml_tensor * k = mctx_cur->get_k(ctx0, il);
   ggml_tensor * v = mctx_cur->get_v(ctx0, il);

   ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);

这段代码揭示了一个常被误解的事实：**"写缓存"是计算图的一部分，不是 decode 外面的预处理**。所以
它享受与其它算子相同的调度、融合与异步执行。把 K 写入缓存的节点与后续从缓存读 K 的节点放在同一张
图里，还避免了 CPU 与 GPU 之间的同步。

最后几行是输出层：

.. code-block:: cpp
   :caption: src/models/llama.cpp:229-246（节选）

   cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
   cb(cur, "result_norm", -1);
   res->t_embd = cur;

   if constexpr (!embed) {
       // lm_head
       cur = build_lora_mm(model.output, cur, model.output_s);
       cb(cur, "result_output", -1);
       res->t_logits = cur;
   }

   ggml_build_forward_expand(gf, cur);

``inp_out_ids`` 是这里的关键优化：在最后一层之前，把 ``[n_tokens, n_embd]`` 的隐藏状态按输出行
``ggml_get_rows`` 取出来，再送进 lm_head。**只有需要的行参与十几万维的矩阵乘**，这在 prefill 阶段
能省下大量计算。

阶段六：取回结果
====================

计算图提交后，``decode`` 只拷贝需要的行：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1870-1882（节选）

   if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
       ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
       float * logits_out = logits.data + n_outputs_prev*n_vocab;

       if (n_outputs) {
           ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
       }
   }

``_async`` 意味着函数返回时拷贝可能还没完成。真正的同步发生在你读 logits 的那一刻：

.. code-block:: cpp
   :caption: src/llama-context.cpp:3824（节选）

   float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
       ctx->synchronize();
       // ...
   }

所以"``llama_decode`` 返回 0"只代表**提交成功**，不代表**算完**。如果你想测真实计算时间，必须显式
调用 ``llama_synchronize`` ，否则测到的是提交开销。

输出重排与采样的衔接在循环末尾
（`src/llama-context.cpp:1980-2003 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1980>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1981-2001（节选）

   // set to total number of outputs in the batch, for use in llama_get_logits_ith
   n_outputs = n_outputs_all;

   if (n_outputs > 0) {
       bool sorted_output = true;
       auto & out_ids = balloc->get_out_ids();
       for (int64_t i = 0; i < n_outputs; ++i) {
           int64_t out_id = out_ids[i];
           output_ids[out_id] = i;
           if (out_id != i) {
               sorted_output = false;
           }
       }
       if (!sorted_output && n_outputs > 1) {
           // make the outputs have the same order they had in the user-provided batch
           // ...
       }
   }

之后应用层调用 ``llama_sampler_sample`` ，从选定的 logits 行里选下一个 token。采样器的细节属于
第 7 章；这里只要知道：**decode 负责"算出分布"，采样负责"从分布里挑一个"。**

编码器模型：另一条路径
==========================

如果模型没有 KV Cache（如 BERT 类），``decode`` 会转到 ``encode``
（`src/llama-context.cpp:1648-1650 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1648>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1648-1650

   if (!memory) {
       LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
       return encode(batch_inp);
   }

``encode`` （`src/llama-context.cpp:1405 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1405>`__ ）
的流程与 decode 类似，但没有 memory context，图类型是 ``LLM_GRAPH_TYPE_ENCODER`` ，输出通常是
pooled embedding 而不是 logits。上一节提到"非因果注意力必须整批放进一个 ubatch"，对应的就是这条
路径。

一个健壮的解码循环
======================

把上面的阶段串起来，应用层代码应该长这样：

.. code-block:: cpp
   :caption: 带错误处理的解码循环（骨架）

   // 1. prefill
   int ret = llama_decode(ctx, batch_prompt);
   if (ret == 1) {
       // 缓存放不下：清理或缩小 prompt 后重试
   } else if (ret != 0) {
       // 真正的错误
   }

   // 2. 自回归生成
   for (int n = 0; n < max_new_tokens; ++n) {
       llama_token id = llama_sampler_sample(smpl, ctx, -1);
       if (llama_vocab_is_eog(vocab, id)) {
           break;
       }

       char piece[128];
       int n_piece = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
       fwrite(piece, 1, n_piece, stdout);

       llama_batch one = llama_batch_get_one(&id, 1);
       ret = llama_decode(ctx, one);
       if (ret == 1) {
           // 上下文满了：可以 shift、删除旧位置，或停止生成
           break;
       }
       if (ret != 0) {
           break;
       }
   }

   llama_synchronize(ctx);

这段代码与 ``llama-cli`` 的骨架一致，区别只在于命令行工具会处理上下文移位、交互输入与多模态输入。

``llama_batch_get_one`` 是个小便利函数：它复用一块内部缓冲，避免每步都 ``malloc`` 。在高频 decode
场景下，这种细节会影响可观的开销。

性能观测
============

``llama_perf_context_print`` 会打印四个关键数字
（`src/llama-context.cpp:4239 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L4239>`__ ）：

.. code-block:: text

   load time =     812.34 ms
   prompt eval time =     120.11 ms /   512 tokens (  0.23 ms per token, 4262.71 tokens per second)
   eval time =     980.22 ms /    32 runs   ( 30.63 ms per token,   32.65 tokens per second)
   graphs reused =          31

四个数字分别对应：

- **load time**：模型加载（mmap 下包含首次页错误的摊还）
- **prompt eval**：prefill，按 token 计
- **eval**：decode，按调用次数计
- **graphs reused**：复用次数；如果一直是 0，说明图拓扑每步都在变，值得检查

``prompt eval`` 的分母是 token 数，``eval`` 的分母是调用次数。这两个口径不同，直接比较会得出错误结论
——第 2 章已经强调过，这里再提醒一次，因为它是性能报告最常见的误读。

几个容易踩的坑
==================

- **decode 返回 0 就立刻读 logits 并计时**。异步拷贝尚未完成，测到的是提交时间。
- **把 ``1`` 当成致命错误**。它表示缓存放不下，可以通过整理缓存或缩小 batch 恢复。
- **在每步 decode 前重建 batch**。频繁分配会拖慢 decode；复用 ``llama_batch`` 或
  ``llama_batch_get_one`` 更好。
- **忽略 ``n_outputs`` 与 ``output_ids``** 。多序列或等长切分下，输出行号与输入下标不一致。
- **在 prefill 和 decode 之间改 ``n_threads``**。线程池在上下文创建时确定，运行中修改只对后续
  调用生效，且可能触发重新规划。
- **以为图复用永远有效**。切换 batch 形状、改变输出行数、启用/禁用采样器都可能让拓扑变化。

小结
============

- ``llama_decode`` 的返回值有明确语义：``1`` 可恢复，负值才是错误
- 每次调用先补全 batch、预留输出缓冲、提交挂起的缓存操作，再切分并排练槽位
- ``process_ubatch`` 的顺序是"提交缓存 → 构图/复用 → 设输入 → 执行"，不能颠倒
- 计算图里包含写 KV Cache 的节点；输出层只对需要的行做 lm_head
- logits 拷贝是异步的，读取时才同步；性能计时必须以同步点为准
- 编码器模型走 ``encode`` 路径，没有 KV Cache，要求整批放入一个 ubatch

到这里，一次完整的推理闭环就走通了。但模型输出的只是一行 logits，怎么把它变成"像人说的话"，
取决于下一章的采样器：温度、top-k、top-p、重复惩罚、语法约束，每一个都会改变最终文本的性格。
