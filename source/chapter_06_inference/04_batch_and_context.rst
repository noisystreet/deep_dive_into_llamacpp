.. _chapter-06-batch-and-context:

==================
批处理与上下文
==================

.. note::

   本节学习目标：弄清 ``llama_context`` 的构造参数如何决定内存布局、``llama_batch`` 里哪些字段可以
   省略、batch 为什么还要切成 ubatch，以及"输出顺序"这个看似不起眼的细节为什么需要一张映射表。

模型有了，缓存有了，还差一个"会话"。在 llama.cpp 里，这个角色叫 ``llama_context`` 。它不是模型的一
部分，而是一次推理会话的全部状态：KV Cache、输入缓冲、输出缓冲、采样器、线程池、性能计数。

先看一个最常见的困惑：

.. code-block:: bash

   llama-cli -m model.gguf -p "hello" -n 1 -c 4096 -b 2048 -ub 512

日志里却打印 ``n_batch = 4096`` ，而不是 2048。为什么？

因为对因果注意力模型，``n_batch`` 会被上下文长度截断：

.. code-block:: cpp
   :caption: src/llama-context.cpp:244-247（节选）

   // with causal attention, the batch size is limited by the context size
   cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

   cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

``-c 4096 -b 2048`` 时两者取小是 2048，日志应该显示 2048；只有当 ``-b`` 大于 ``-c`` 时才会被截断。
这个细节说明：**三个参数不是独立的，它们有明确的包含关系**：

.. code-block:: text

   n_ctx      ≥  n_batch  ≥  n_ubatch
   缓存容量      单次调用上限    单次计算图上限

``llama_context`` 构造时把这些关系固化下来
（`src/llama-context.cpp:288 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L288>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:288-303（节选）

   cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

   if (cparams.kv_unified) {
       cparams.n_ctx_seq = cparams.n_ctx;
   } else {
       cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
       cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);
       // ...
   }

``GGML_PAD(..., 256)`` 不是随手写的对齐。KV Cache 的槽位查找、掩码填充、注意力分块都以 256 为
粒度优化过；上下文长度不对齐会浪费一部分容量，也会让某些 kernel 走慢路径。

上下文的默认参数
====================

``llama_context_default_params`` （`src/llama-context.cpp:3592 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L3592>`__ ）
给出的默认值值得逐项看：

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - 参数
     - 默认值
     - 含义
   * - ``n_ctx``
     - 512
     - KV Cache 能容纳的 token 数
   * - ``n_batch``
     - 2048
     - 一次 ``llama_decode`` 接受的 token 上限
   * - ``n_ubatch``
     - 512
     - 一张计算图处理的 token 上限
   * - ``n_seq_max``
     - 1
     - 最大并发序列数
   * - ``type_k`` / ``type_v``
     - ``F16``
     - KV Cache 的数据类型
   * - ``flash_attn_type``
     - ``AUTO``
     - 是否启用 Flash Attention
   * - ``offload_kqv``
     - ``true``
     - KV Cache 是否跟随层放到 GPU
   * - ``kv_unified``
     - ``false``
     - 是否所有序列共享一段缓存

512 的上下文放今天看很小，但它是 API 层的默认值，不是推荐值。命令行工具通常会根据模型训练长度
自动调大；直接调 C API 的人如果忘了改，就会得到"模型明明支持 128K，怎么只能说两句话"的困惑。

构造过程本身只做三件大事：初始化后端、分配输出缓冲、创建 memory 模块
（`src/llama-context.cpp:385-396 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L385>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:386-396（节选）

   if (!hparams.vocab_only) {
       llama_memory_params params_mem = {
           /*.type_k    =*/ params.type_k,
           /*.type_v    =*/ params.type_v,
           /*.swa_full  =*/ params.swa_full,
           /*.ctx_type  =*/ cparams.ctx_type,
           /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
       };

       memory.reset(model.create_memory(params_mem, cparams));
   }

``create_memory`` 按架构分派到不同的缓存实现：普通模型用 ``llama_kv_cache`` ，滑动窗口模型用
``llama_kv_cache_iswa`` ，循环模型用混合缓存，编码器模型甚至没有缓存
（`src/llama-model.cpp:2206 <file:///home/gzz/source/llama.cpp/src/llama-model.cpp#L2206>`__ ）。**"上下文"
不是一张固定的表，而是一个可替换的策略对象。**

这里还埋了一个为投机解码准备的钩子：``mem_other`` 。草稿模型可以共享目标模型的缓存，避免重复
分配一份同样大的 KV Cache。

``llama_batch``：能省则省
==============================

上一章说 batch 携带 token、位置、序列号、输出标记。但 C API 允许你只填 token，其余全部自动补全。
补全逻辑在 ``llama_batch_allocr::init`` （`src/llama-batch.cpp:25 <file:///home/gzz/source/llama.cpp/src/llama-batch.cpp#L25>`__ ）。

**位置**：如果没有给 ``pos`` ，就按"该序列当前最大位置 + 1"递增：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:93-115（节选）

   llama_pos p0[LLAMA_MAX_SEQ];
   for (uint32_t s = 0; s < n_seq_max; ++s) {
       if (!memory) {
           p0[s] = 0;
       } else {
           p0[s] = memory->seq_pos_max(s) + 1;
       }
   }

   for (int32_t i = 0; i < batch.n_tokens; i++) {
       const llama_seq_id seq_id = batch.seq_id[i][0];
       pos[i] = p0[seq_id];
       for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
           const llama_seq_id seq_id = batch.seq_id[i][s];
           p0[seq_id] = pos[i] + 1;
       }
   }

注意它查询了 memory。这意味着**缓存的当前状态参与了位置推断**：如果你刚删除了某段历史，下一批
token 的位置不会自动回退，而是继续从"当前最大位置 + 1"开始。想真正回滚，必须同时调整 ``pos`` 。

**序列号**：默认全部属于序列 0。这对单会话没问题，但服务端多会话必须显式填，否则请求会串台。

**输出标记**：默认只输出最后一个 token：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:120-130（节选）

   if (!batch.logits) {
       if (output_all) {
           output.resize(batch.n_tokens, true);
       } else {
           output.resize(batch.n_tokens, false);
           output[output.size() - 1] = true;
       }
       batch.logits = output.data();
   }

``output_all`` 在 embeddings 模式下为真，此时所有 token 都输出。这也解释了一个常见错误：想取
prompt 中间某个位置的 logits，却没有设置 ``logits[i] = 1`` ，结果拿到空指针。

自动补全之后，``init`` 还做了一件不显眼但很重要的事：**识别耦合序列**。如果一个 token 同时属于
多个 ``seq_id`` ，这些序列就被标记为"耦合"，后续切分必须把它们放在同一个 ubatch 里，否则共享的
token 会被算两次或漏算（`src/llama-batch.cpp:164-181 <file:///home/gzz/source/llama.cpp/src/llama-batch.cpp#L164>`__ ）。

从 batch 到 ubatch
======================

逻辑 batch 可以很大，但一张计算图的 token 数受 ``n_ubatch`` 限制。切分策略由 memory 模块选择
（`src/llama-kv-cache.cpp:703 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L703>`__ ）：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:714

   auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch)
                               : balloc.split_equal(n_ubatch, true, 0);

两种策略的差别不只是"怎么切"，而是"切出来的形状能不能走快路径"。

``split_simple`` 最简单：从第一个未使用的 token 开始，连续取最多 ``n_ubatch`` 个
（`src/llama-batch.cpp:476 <file:///home/gzz/source/llama.cpp/src/llama-batch.cpp#L476>`__ ）：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:488-507（节选）

   std::vector<int32_t> idxs;
   while (true) {
       idxs.push_back(cur_idx);
       used[cur_idx] = true;
       ++n_used;
       ++cur_idx;

       if (cur_idx >= used.size()) break;
       if (idxs.size() >= n_ubatch) break;
   }
   return ubatch_add(idxs, idxs.size(), false);

它适合单序列，因为单序列的 token 本来就是按位置递增的，切片天然保持因果顺序。

``split_equal`` 则要复杂得多。它的目标是让一个 ubatch 内的多个序列**长度相等**：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:573-603（节选）

   while (true) {
       bool can_expand = true;
       for (uint32_t s = 0; s < n_seqs; ++s) {
           if (cur_idx[s] >= (int32_t) seq_set_map[cur_seq_set[s]].size()) {
               can_expand = false;
               break;
           }
       }
       if (!can_expand) break;

       for (uint32_t s = 0; s < n_seqs; ++s) {
           const int32_t idx = seq_set_map[cur_seq_set[s]][cur_idx[s]];
           idxs_per_seq[s].push_back(idx);
           used[idx] = true;
           ++n_used;
           ++cur_idx[s];
       }

       if ((idxs_per_seq[0].size() + 1)*n_seqs > n_ubatch) break;
   }

为什么要等长？因为等长之后，注意力掩码可以写成"密集的块对角因果掩码"，后端 kernel 能一次性处理
整个 ubatch，而不必为每个序列单独构造变长掩码。**这是用一点调度复杂度换 kernel 效率。**

对混合架构（既有注意力层又有循环层），还有第三种策略 ``split_seq`` ：每个 ubatch 只放一个序列
（`src/llama-memory-hybrid.cpp:67 <file:///home/gzz/source/llama.cpp/src/llama-memory-hybrid.cpp#L67>`__ ）。循环层的状态无法像 KV Cache 那样按 token 任意
切分，只能整段处理，所以必须换一种切法。

切出来的 ``llama_ubatch`` 比 ``llama_batch`` 多了形状信息
（`src/llama-batch.h:15-52 <file:///home/gzz/source/llama.cpp/src/llama-batch.h#L15>`__ ）：

.. code-block:: cpp
   :caption: src/llama-batch.h:34-52（节选）

   uint32_t n_tokens;     // total tokens (n_seq_tokens * n_seqs)
   uint32_t n_seq_tokens; // tokens per sequence set
   uint32_t n_seqs;       // sequence sets in the ubatch
   uint32_t n_seqs_unq;   // unique sequence ids in the ubatch
   uint32_t n_pos;        // number of position inputs for each token/embedding

   llama_token  *  token;
   float        *  embd;
   llama_pos    *  pos;
   int32_t      *  n_seq_id;
   llama_seq_id ** seq_id;
   int8_t       *  output;

``n_seqs`` 是"序列组"的数量，``n_seqs_unq`` 是"不重复序列 id"的数量。两者不一定相等：一个序列组
可能包含多个耦合序列。计算图只关心形状，所以用前者；提取 pooled embedding 时关心身份，所以用
后者。

槽位预演：先排练，再开演
============================

切分完还不算完。每个 ubatch 都必须能在 KV Cache 里找到位置，否则就等于演到一半发现舞台不够大。
所以 ``init_batch`` 会先"排练"一遍：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:729-746（节选）

   auto sinfos = prepare(ubatches);
   if (sinfos.empty()) {
       break;
   }

   return std::make_unique<llama_kv_cache_context>(
           this, std::move(sinfos), std::move(ubatches));

``prepare`` 会对每个 ubatch 调 ``find_slot`` ，并且**在没有真正写入的情况下** 模拟 head 的移动，
确保整串 ubatch 都能放进去。只有全部成功，才返回一个可执行的 memory context。

这个设计带来一个很实用的行为：如果放不下，``llama_decode`` 不会"写一半失败"，而是干净地返回
``1`` ，调用方可以缩小 batch 或清理缓存后重试。解码主循环里的重试逻辑
（`src/llama-context.cpp:1762-1776 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1762>`__ ）就是为此准备的：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1762-1776（节选）

   case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
       {
           if (!did_optimize) {
               did_optimize = true;
               if (memory_update(true)) {
                   LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", ...);
                   continue;
               }
           }
           LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", ...);
           return 1;
       }

``memory_update(true)`` 里的 ``optimize`` 会尝试整理缓存（例如消除碎片、复用 SWA 窗口），给这批
token 腾出连续空间。整理后仍失败，才把问题交还给调用方。

输出缓冲与顺序
==================

logits 是一块 ``[n_outputs_max, n_vocab]`` 的浮点缓冲。``n_vocab`` 动辄十几万，所以这块缓冲不能
按 ``n_batch`` 分配，而按"实际需要的输出行数"分配：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1789-1793（节选）

   // reserve output buffer
   if (output_reserve(n_outputs_all) < n_outputs_all) {
       LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
       return -2;
   }

每个 ubatch 只把被标记的输出行异步拷回主存，并累加 ``n_outputs_prev``
（`src/llama-context.cpp:1870-1883 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1870>`__ ）。但这里
有一个问题：ubatch 的切分顺序、以及多序列等长切分，都可能让输出行的顺序与用户 batch 的顺序不一致。

llama.cpp 用一张 ``output_ids`` 映射表解决：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1984-2003（节选）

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

``output_ids[i] = j`` 的含义是"用户 batch 的第 ``i`` 个 token，其 logits 存在第 ``j`` 行"。读取时
先查表再取行（`src/llama-context.cpp:866-872 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L866>`__ ），
所以 ``llama_get_logits_ith(ctx, 7)`` 永远对应 batch 里第 7 个 token，而不是缓冲区里的第 7 行。

这张表还支持负数索引：``-1`` 表示最后一个输出。``llama-cli`` 的主循环就依赖这个约定。

上下文的"体检报告"
======================

``llama_context`` 在构造和首次 decode 时会打印一组参数，值得逐行读懂：

.. code-block:: text

   n_seq_max             = 1
   n_ctx                 = 4096
   n_ctx_seq             = 4096
   n_batch               = 2048
   n_ubatch              = 512
   flash_attn            = auto
   kv_unified            = false
   n_outputs_max         = 2048

如果 ``n_ctx_seq < n_ctx_train`` ，说明你主动缩小了上下文；如果 ``n_ctx_seq > n_ctx_train`` ，
则会有"可能超出训练长度"的警告（`src/llama-context.cpp:320-328 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L320>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:325-328（节选）

   if (cparams.n_ctx_seq > hparams.n_ctx_train) {
       LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n", ...);
   }

"possible" 这个词很准确：位置编码可以外推，但外推到训练分布之外，质量会下降。这不是硬错误，
所以只是警告。

几个容易踩的坑
==================

- **把 ``n_batch`` 当上下文长度**。它只是单次调用的 token 上限；缓存容量是 ``n_ctx`` 。
- **以为 ``n_batch = 2048`` 就一定生效**。因果注意力下会被 ``n_ctx`` 截断，实际取较小值。
- **多序列不填 ``seq_id``**。默认全归序列 0，服务端并发会互相污染缓存。
- **手动填 ``pos`` 但没同步缓存**。位置与 cells 不一致时，注意力会看到错误的距离。
- **解码失败返回 1 就以为程序出错**。``1`` 表示"缓存放不下"，是可以恢复的；负值才是错误。
- **忽略 ``output_ids``** 。按缓冲区行号取 logits，在等长切分或多序列场景下会拿错 token 的输出。

小结
============

- ``llama_context`` 持有 KV Cache、输入/输出缓冲、采样器与后端，构造参数决定内存规模
- ``n_ctx ≥ n_batch ≥ n_ubatch`` ，因果注意力下 ``n_batch`` 会被 ``n_ctx`` 截断
- ``llama_batch`` 的 ``pos`` / ``seq_id`` / ``logits`` 都可省略，由 ``llama_batch_allocr`` 补全
- 切分策略有三种：``split_simple`` 、``split_equal`` 、``split_seq`` ，选择取决于序列数与架构
- 槽位是"预演"出来的；失败返回 ``1`` ，可先整理缓存再重试
- 输出行按 ``output_ids`` 重排，保证 ``llama_get_logits_ith(i)`` 与输入 batch 下标一致

现在，模型、缓存、批次、上下文都就位了。下一节把它们串成一个闭环：一次 ``llama_decode`` 从进入
到返回，内部到底按什么顺序做了什么。
