.. _chapter-09-batched-decoding:

====================
批量解码
====================

.. note::

   本节学习目标：理解 llama.cpp 为什么要把"一次解码"分成逻辑批次（batch）与物理批次（ubatch）两层，
   以及多序列并行在内部到底怎样合并成一次矩阵计算。读完应该能解释：
   ``llama_batch`` 里每个字段的作用；``llama_batch_allocr`` 自动补全和切分批次的三条路径；
   ``llama_decode`` 循环处理多个 ubatch 时如何失败回滚；``kv_unified``、``--parallel``、
   后端采样各自影响什么；以及为什么多条序列同跑能把吞吐拉高而单条延迟只涨一点。

上一节讲的是"一次前向里注意力怎么省内存"。这一节换一个方向：一次前向只算一个 token，太浪费了。
把多个 token、甚至多条序列塞进同一次前向，权重只读一遍，计算密度立刻上去。

一次只算一个 token 的浪费
==========================

先把账算清楚。生成阶段每步只需要算一个 token，此时矩阵乘退化成矩阵乘向量（GEMV）：
模型有 7B 个参数，每个参数在 fp16 下占 2 字节，那么每生成一个 token，至少要把 14 GB 权重从显存/内存读一遍，
只为做 7B 次乘加。算术强度（每读 1 字节做的浮点运算次数）大约是 0.5，远低于 GPU 的算力/带宽平衡点。
换句话说，单序列解码阶段的时间几乎全花在搬运权重上，计算单元大部分时间在等数据。

如果同时有 4 条序列各要生成下一个 token，把这 4 个 token 拼成一个小矩阵，权重仍然只读一遍，
乘法次数变成原来的 4 倍，搬运量却几乎不变。再进一步，预填充 512 个 token 时，同一次权重读取可以服务
512 行输入。代码里对这两种规模的区分，落在两个参数上：

.. code-block:: cpp
   :caption: include/llama.h:359-368（节选）

   struct llama_context_params {
       uint32_t n_ctx;                 // text context, 0 = from model
       uint32_t n_batch;               // logical maximum batch size that can be submitted to llama_decode
       uint32_t n_ubatch;              // physical maximum batch size
       uint32_t n_seq_max;             // max number of sequences (i.e. distinct states for recurrent models)
       ...
       uint32_t n_outputs_max;         // max outputs in a ubatch (0 = n_batch)
       uint32_t n_outputs_max_per_seq; // max outputs per sequence (0 = n_outputs_max)
   };

这里的措辞很关键：``n_batch`` 是"逻辑最大批次"，即一次 ``llama_decode`` 调用里可以提交多少 token；
``n_ubatch`` 是"物理最大批次"，即真正送进计算图的单个 ubatch 最多有多少 token。前者决定调用者怎么组织数据，
后者决定计算缓冲区和图形状怎么预留。命令行上的 ``-b`` 与 ``-ub`` 就是这两个参数：

.. code-block:: cpp
   :caption: common/arg.cpp:1666-1678（节选）

   add_opt(common_arg(
       {"-b", "--batch-size"}, "N",
       string_format("logical maximum batch size (default: %d)", params.n_batch),
       [](common_params & params, int value) {
           params.n_batch = value;
       }
   ).set_env("LLAMA_ARG_BATCH"));
   add_opt(common_arg(
       {"-ub", "--ubatch-size"}, "N",
       string_format("physical maximum batch size (default: %d)", params.n_ubatch),
       [](common_params & params, int value) {
           params.n_ubatch = value;
       }
   ).set_env("LLAMA_ARG_UBATCH"));

为什么不干脆只留一个批次大小？因为 **切分批次不只是为了装下** 。注意力需要知道每个 token 属于哪条序列、
位置是多少；不同序列长度不同、状态回滚的要求不同，切分方式也不同。逻辑批次是调用者的意图，
物理 ubatch 是内部根据内存模块约束切出来的执行单元。本节后面的大部分代码，都在处理这两层之间的转换。

一个 batch 里可以放很多序列
======================================

``llama_batch`` 的接口注释把规则写得很直白：

.. code-block:: cpp
   :caption: include/llama.h:246-271（节选）

   // Input data for llama_encode/llama_decode
   // A llama_batch object can contain input about one or many sequences
   // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
   //
   // - token  : the token ids of the input (used when embd is NULL)
   // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
   // - pos    : the positions of the respective token in the sequence
   //            (if set to NULL, the token position will be tracked automatically by llama_encode/llama_decode)
   // - seq_id : the sequence to which the respective token belongs
   //            (if set to NULL, the sequence ID will be assumed to be 0)
   // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
   //
   typedef struct llama_batch {
       int32_t n_tokens;

       llama_token  *  token;
       float        *  embd;
       llama_pos    *  pos;
       int32_t      *  n_seq_id;
       llama_seq_id ** seq_id;
       int8_t       *  logits;   // TODO: rename this to "output"
   } llama_batch;

数组是"按 token 平铺"的：第 ``i`` 个位置放一个 token，它有自己独立的位置 ``pos[i]``、所属序列
``seq_id[i]`` 和是否需要输出的标志 ``logits[i]``。``n_seq_id[i]`` 表示这个 token 同时属于几条序列——
大多数时候是 1，共享前缀时一个 token 可以同时写进多条序列的 KV，这时就是多个。

注意最后两个字段的关系容易搞混：你只喂 4 条序列各 1 个新 token 时，``n_tokens = 4``，
但通常只需要为每条序列算出一个 logits，所以只把这 4 个位置的 ``logits`` 标成 1；
预填充时可能喂 512 个 token，也只把最后一个（或每条序列的最后一个）标成 1。标 0 的 token 照样参与注意力、
照样写入 KV，只是不输出 logits，省下 ``n_vocab × 输出数`` 的拷贝与存储。

批量接口的分配函数也很朴素：

.. code-block:: cpp
   :caption: include/llama.h:953-963（节选）

   // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
   // Each token can be assigned up to n_seq_max sequence ids
   // The batch has to be freed with llama_batch_free()
   LLAMA_API struct llama_batch llama_batch_init(
           int32_t n_tokens,
           int32_t embd,
           int32_t n_seq_max);

三个参数分别是容量、embedding 维度（纯 token 输入传 0）和每个 token 最多挂多少条序列。
它做的只是按容量分配一组平行数组，字段内容留给你填——这也是 ``common_batch_add`` 这类辅助函数存在的原因。

调用 ``llama_decode`` 之前，返回值语义值得先记住：

.. code-block:: cpp
   :caption: include/llama.h:978-992（节选）

   // Process a batch of tokens.
   // Requires the context to have a memory.
   // Positive return values does not mean a fatal error, but rather a warning.
   // Upon fatal-error or abort, the ubatches that managed to be been processed will remain in the memory state of the context
   //   To handle this correctly, query the memory state using llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
   // Upon other return values, the memory state is restored to the state before this call
   //    0 - success
   //    1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
   //    2 - aborted     (processed ubatches will remain in the context's memory)
   //   -1 - invalid input batch
   // < -1 - fatal error (processed ubatches will remain in the context's memory)
   LLAMA_API int32_t llama_decode(
           struct llama_context * ctx,
             struct llama_batch   batch);

"正数不是致命错误"这一条在多序列场景很实用：返回 1 往往意味着 KV 缓存放不下这么多新 token，
此时可以缩批次重试，而不是把整条序列当作失败。后面看 ``decode`` 的实现时会对应到具体的清理逻辑。

进入模型之前：llama_batch_allocr
=================================

用户填的 batch 往往只有 token、pos、seq_id 和 logits，很多字段没填全，也可能位置不连续。
``llama_batch_allocr`` 负责把输入整理成内部可用的形式，它既是"检查器"也是"补全器"。

校验部分很直接：``token`` 为空指针时跳过，有值就检查每个 id 是否落在词表范围内；
``seq_id`` 有值就检查每个序列 id 是否小于 ``n_seq_max``（``src/llama-batch.cpp:44-67``）。
补全部分才是重点：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:69-146（节选）

   //
   // auto-generate missing fields
   //

   if (!batch.n_seq_id) {
       n_seq_id.resize(batch.n_tokens);
       for (int32_t i = 0; i < batch.n_tokens; i++) {
           n_seq_id[i] = seq_id_0.size();
       }
       batch.n_seq_id = n_seq_id.data();
   }

   if (!batch.seq_id) {
       seq_id.resize(batch.n_tokens + 1);
       seq_id[batch.n_tokens] = NULL;
       for (int32_t i = 0; i < batch.n_tokens; i++) {
           seq_id[i] = seq_id_0.data();
       }
       batch.seq_id = seq_id.data();
   }

   if (!batch.pos) {
       pos.resize(batch.n_tokens);

       // initialize the starting position for each sequence based on the positions in the memory
       llama_pos p0[LLAMA_MAX_SEQ];
       for (uint32_t s = 0; s < n_seq_max; ++s) {
           if (!memory) {
               // if no memory -> start from 0
               p0[s] = 0;
           } else {
               p0[s] = memory->seq_pos_max(s) + 1;
           }
       }

       for (int32_t i = 0; i < batch.n_tokens; i++) {
           const llama_seq_id seq_id = batch.seq_id[i][0];

           pos[i] = p0[seq_id];

           // update the starting position for all sequences that are assigned to the this token
           for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
               const llama_seq_id seq_id = batch.seq_id[i][s];

               p0[seq_id] = pos[i] + 1;
           }
       }

       batch.pos = pos.data();
   }

   if (!batch.logits) {
       if (output_all) {
           // return the output for all tokens
           output.resize(batch.n_tokens, true);
       } else {
           // return the output only for the last token
           output.resize(batch.n_tokens, false);
           output[output.size() - 1] = true;
       }

       batch.logits = output.data();
   }

如果没填 ``pos``，每个序列的起始位置取自 ``memory->seq_pos_max(s) + 1``——也就是接着这条序列
在 KV Cache 里的最大位置继续往后排。新 token 同时属于多条序列时，这几条序列的起始位置会一起推进。
如果没填 ``logits``，非 embedding 场景默认只输出整个 batch 的最后一个 token；这就是很多调用方
"把整段 prompt 一次灌进去，然后取最后一个 logits"能够直接工作的原因。embedding 场景则是全部输出，
若显式传了 ``logits`` 却有些位置为 0，还会发出警告并强制覆盖（``src/llama-batch.cpp:131-146``）。

补全之后是统计与约束检查。每个 token 的所属序列集合会被记录成 ``seq_set``，同一个序列在 batch 内的
位置必须单调不减：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:365-385（节选）

   for (int32_t i = 0; i < batch.n_tokens; ++i) {
       const llama_pos pos = batch.pos[i];

       for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
           const llama_seq_id seq_id = batch.seq_id[i][s];

           cur_seq_set[seq_id] &= seq_set[i];

           if (cur_seq_set[seq_id].none()) {
               LLAMA_LOG_ERROR("%s: sequence %d belongs to incompatible sequence sets (not allowed)\n", __func__, seq_id);
               return false;
           }

           if (pos < cur_seq_pos[seq_id]) {
               LLAMA_LOG_ERROR("%s: sequence %d positions are decreasing (not allowed)\n", __func__, seq_id);
               return false;
           }

           cur_seq_pos[seq_id] = pos;
       }
   }

同一序列的位置如果倒退，会直接报错返回失败。这是调用者自己拼 batch 时最容易踩的坑：
多序列混合时，每条序列有自己的位置计数器，不能拿全局循环下标充当 ``pos``。

整理完逻辑批次后，下一步是把它切成若干个 ``llama_ubatch``。这是物理层的结构：

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 字段
     - 含义
   * - ``b_equal_seqs``
     - 是否每个序列集合包含相同数量的 token（等长切分标志）
   * - ``n_tokens``
     - 总 token 数，等于 ``n_seq_tokens * n_seqs``
   * - ``n_seq_tokens``
     - 每个序列集合的 token 数
   * - ``n_seqs``
     - 本 ubatch 中序列集合的个数
   * - ``n_seqs_unq``
     - 去重后的序列 id 个数
   * - ``n_pos``
     - 每个 token 的位置输入个数（M-RoPE 等 2D/3D 位置场景大于 1）
   * - ``token`` / ``embd`` / ``pos``
     - 按 token 平铺的输入数据
   * - ``n_seq_id`` / ``seq_id``
     - 每个 token 挂的序列 id 列表
   * - ``seq_id_unq`` / ``seq_idx``
     - 去重后的序列 id，及其在 ubatch 内的下标，用于抽取序列级 pooled embedding
   * - ``output``
     - 每个 token 是否需要输出

这张表里有三个概念经常让人困惑：``n_seqs`` 是"序列集合的个数"，不是"序列 id 的最大值"；
``seq_set`` 是把共享同一个 token 的多条序列绑在一起形成的集合；``n_seqs_unq`` 才是所有出现过的
不同序列 id 的数量。等长切分时按序列集合并行推进，图里就能把输入排成规整的
``n_seq_tokens × n_seqs`` 二维形状，这也是多序列并行高效的内部分布方式。

逻辑批切成物理 ubatch
======================

切分由一个具体的内存模块决定。以普通 KV Cache 为例：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:703-738（节选）

   llama_memory_context_ptr llama_kv_cache::init_batch(
           llama_batch_allocr & balloc,
           uint32_t n_ubatch,
           bool embd_all) {
       GGML_UNUSED(embd_all);

       do {
           balloc.split_reset();

           std::vector<llama_ubatch> ubatches;
           while (true) {
               auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

               if (ubatch.n_tokens == 0) {
                   break;
               }

               ubatches.push_back(std::move(ubatch));
           }

           if (balloc.get_n_used() < balloc.get_n_tokens()) {
               // failed to find a suitable split
               break;
           }

           auto sinfos = prepare(ubatches);
           if (sinfos.empty()) {
               break;
           }

           return std::make_unique<llama_kv_cache_context>(
                   this, std::move(sinfos), std::move(ubatches));
       } while (false);

       return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
   }

关键是这两行选择：``n_stream == 1`` 时用 ``split_simple``，否则用 ``split_equal``。
``n_stream`` 由 ``kv_unified`` 决定（统一缓冲时只有一条流）。选完切分策略后会反复调用直到所有 token
都被分配，再交给 ``prepare`` 尝试为每个 ubatch 找到 KV 槽位；只要有一个 ubatch 找不到槽位，
整个批次就返回 ``FAILED_PREPARE``，由调用层决定是优化缓存重试还是报错。

三种切分函数对应不同的调度需求：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:476-508（节选）

   llama_ubatch llama_batch_allocr::split_simple(uint32_t n_ubatch) {
       // find the first unused token
       uint32_t cur_idx = 0;
       while (cur_idx < used.size() && used[cur_idx]) {
           ++cur_idx;
       }

       // we are done
       if (cur_idx >= used.size()) {
           return {};
       }

       std::vector<int32_t> idxs;

       while (true) {
           idxs.push_back(cur_idx);

           used[cur_idx] = true;
           ++n_used;

           ++cur_idx;

           if (cur_idx >= used.size()) {
               break;
           }

           if (idxs.size() >= n_ubatch) {
               break;
           }
       }

       return ubatch_add(idxs, idxs.size(), false);
   }

``split_simple`` 最直白：从前往后顺序抓最多 ``n_ubatch`` 个还没用过的 token，不关心它们是否等长，
``n_seqs`` 直接取 ``idxs.size()`` 且 ``b_equal_seqs = false``。单序列场景（预填充一段长文本）用它就够。

多序列场景用 ``split_equal``，它要保证每条序列在 ubatch 里都贡献同样多的 token，步调一致：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:510-515、573-603（节选）

   llama_ubatch llama_batch_allocr::split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) {
       if (sequential && has_cpl) {
           LLAMA_LOG_ERROR("%s: sequential split is not supported when there are coupled sequences in the input batch (you may need to use the -kvu flag)\n", __func__);

           return {};
       }

       ...

       std::vector<idx_vec_t> idxs_per_seq(n_seqs);

       while (true) {
           // we can only add new n_seq_tokens tokens if all the sequence sets have at least 1 more unused tokens and
           //   if we haven't reached n_ubatch
           bool can_expand = true;

           for (uint32_t s = 0; s < n_seqs; ++s) {
               if (cur_idx[s] >= (int32_t) seq_set_map[cur_seq_set[s]].size()) {
                   can_expand = false;
                   break;
               }
           }

           if (!can_expand) {
               break;
           }

           for (uint32_t s = 0; s < n_seqs; ++s) {
               const int32_t idx = seq_set_map[cur_seq_set[s]][cur_idx[s]];

               idxs_per_seq[s].push_back(idx);

               used[idx] = true;
               ++n_used;

               ++cur_idx[s];
           }

           if  ((idxs_per_seq[0].size() + 1)*n_seqs > n_ubatch) {
               break;
           }
       }

第一段错误提示提到了 ``-kvu``，对应上下文参数 ``kv_unified``。被"耦合"的序列（couple sequences）
指至少有一个 token 同时属于它们两条，典型来源是共享前缀。此时如果还要求按序列 id 递增顺序切分，
多条序列的 token 会交织在一起，无法保持顺序，所以直接拒绝并提示打开统一 KV。

第二段是等长切分的核心循环：每一轮给每个序列集合各挑一个 token。只要有一组已经取完，或者再取一轮
会超过 ``n_ubatch``，循环就停下。这样切出来的 ubatch 满足 ``n_tokens = n_seq_tokens * n_seqs``，
布局规整，方便图里按二维输入处理。

``split_equal`` 还有两个参数值得单独说。``sequential = true`` 要求序列 id 递增；
``n_keep_tail > 0`` 则要求每条序列末尾至少保留这么多 token 在同一个 ubatch 里，不能被拆开：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:605-625（节选）

   // if n_keep_tail > 0, keep only the seqs that either finish in this ubatch or have at least
   //   n_keep_tail tokens remaining for a future ubatch, so that the trailing n_keep_tail tokens
   //   of each seq are never split across ubatches
   if (n_keep_tail > 0) {
       GGML_ASSERT(n_ubatch > n_keep_tail);

       auto n_remaining = [&](uint32_t s) {
           return (uint32_t) (seq_set_map[cur_seq_set[s]].size() - cur_idx[s]);
       };

       // keep the longest prefix of seqs that satisfy the constraint, to preserve sequential seq ids
       uint32_t n_keep = 0;
       while (n_keep < n_seqs) {
           const uint32_t remaining = n_remaining(n_keep);

           if (remaining != 0 && remaining < n_keep_tail) {
               break;
           }

           n_keep++;
       }

这个约束不是给普通注意力准备的，而是给需要状态回滚的模型准备的——例如循环状态或混合架构，
一次前向的尾部状态需要在回滚时整体恢复，把尾部 token 切到不同 ubatch 里会让状态对不上。
普通 KV Cache 的 ``init_batch`` 传的是 0，循环记忆架构则传 ``n_rs_seq > 0 ? n_rs_seq + 1 : 0``
（``src/llama-memory-recurrent.cpp:445``）。

第三种 ``split_seq`` 更保守：一个 ubatch 只包含一个序列集合，不和别的序列集合混切。
它用于需要逐序列推进的混合架构或非等长场景（例如 ``src/llama-memory-hybrid.cpp:79``、
``src/llama-memory-recurrent.cpp:438``）。三种方式可以列成一张表：

.. list-table::
   :header-rows: 1
   :widths: 20 28 52

   * - 切分方式
     - 典型场景
     - 特点
   * - ``split_simple``
     - 单序列、统一 KV
     - 顺序取满 ``n_ubatch``，序列不等长，``b_equal_seqs = false``
   * - ``split_equal``
     - 多序列并行、常规 KV
     - 每个序列集合轮流加 token，保证等长，支持尾部保护
   * - ``split_seq``
     - 混合/循环架构、不可混排
     - 每次只切一个序列集合，最保守

最后一个相关函数是 ``ubatch_reserve``：它不切分，而是凭空造一个形状规整的 ubatch，
用来给计算图预留缓冲区（``src/llama-batch.cpp:393-437``）：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:417-436（节选）

   llama_ubatch res {
       /*.b_equal_seqs =*/ true,
       /*.n_tokens     =*/ n_tokens,
       /*.n_seq_tokens =*/ n_seq_tokens,
       /*.n_seqs       =*/ n_seqs,
       /*.n_seqs_unq   =*/ n_seqs,
       /*.n_pos        =*/ n_pos_per_embd,

       /*.token        =*/ udata->token.data(),
       /*.embd         =*/ nullptr,
       /*.pos          =*/ udata->pos.data(),
       /*.n_seq_id     =*/ udata->n_seq_id.data(),
       /*.seq_id       =*/ udata->seq_id.data(),
       /*.seq_id_unq   =*/ udata->seq_id_unq.data(),
       /*.seq_idx      =*/ udata->seq_idx.data(),
       /*.output       =*/ udata->output.data(),
       /*.data         =*/ std::move(udata),
   };

``graph_reserve`` 里调用它时，会把 token 数向上取整到序列数的倍数，以免预留出来的图比实际需要的还小
（``src/llama-context.cpp:2417-2436``）。CPU 端缓冲区的峰值用量，正是由这种"最坏情况图"决定的。

一次 llama_decode 的完整旅程
=============================

把前面的零件串起来，整个流程都在 ``llama_context::decode`` 里。开头是一串前置检查：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1666-1721（节选）

   // when computing embeddings, all tokens are output
   const bool output_all   = cparams.embeddings;
   const bool has_samplers = !sampling.samplers.empty();

   const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

   ...

   if (has_samplers && (output_all || batch_inp.logits)) {
       std::vector<int32_t> seq_output_count(n_seq_max, 0);

       for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
           if (!output_all && batch_inp.logits[i] == 0) {
               continue;
           }

           const int32_t ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

           for (int32_t s = 0; s < ns; ++s) {
               const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

               if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                   continue;
               }

               seq_output_count[seq_id]++;
               auto sampler = sampling.samplers.find(seq_id);
               if (sampler != sampling.samplers.end() &&
                       seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                   ...
                   return -1;
               }
           }
       }
   }

   if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
       LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
       return -1;
   }

   ...

   GGML_ASSERT(n_tokens_all <= cparams.n_batch);

   GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

这里出现了两条硬约束：逻辑批次不能超过 ``n_batch``；非因果注意力（例如某些 embedding 模型）
不能把一个逻辑批次拆开，所以要求 ``n_ubatch >= n_tokens_all``。另外如果某条序列挂了后端采样器，
它在此次 batch 中的输出个数不能超过 ``n_outputs_max_per_seq``，否则直接报错——这是后面"后端采样"
一节要解释的限制。

之后进入准备阶段与 ubatch 循环。先是初始化内存上下文，处理"找不到 KV 槽位"：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1741-1787（节选）

   // handle any pending shifts/copies
   memory_update(false);

   llama_memory_context_ptr mctx;

   while (true) {
       mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all);
       if (!mctx) {
           return -2;
       }

       switch (mctx->get_status()) {
           case LLAMA_MEMORY_STATUS_SUCCESS:
               {
               } break;
           case LLAMA_MEMORY_STATUS_NO_UPDATE:
               {
                   LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());
                   return -2;
               }
           case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
               {
                   if (!did_optimize) {
                       did_optimize = true;

                       if (memory_update(true)) {
                           LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                           continue;
                       }
                   }

                   LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                   return 1;
               }
           case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
               {
                   LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                   return -2;
               }
       }

       break;
   }

``FAILED_PREPARE`` 意味着按当前切分找不到连续 KV 槽位。代码没有立刻失败，而是先调用
``memory_update(true)``（带 ``optimize = true``）做一次缓存整理——清理无用 cell、合并碎片——
如果整理后能行就重试一次；还不行就返回 1，对应 ``llama.h`` 里"could not find a KV slot"的警告语义。
这个"先整理一次再失败"的设计，让长对话中删除、回滚造成的碎片有机会被回收，而不是每次都要调用者手动处理。

准备成功后，进入真正的工作循环：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1795-1824（节选）

   // start a new sampling transaction for this logical batch
   for (const auto & entry : sampling.samplers) {
       llama_sampler_backend_begin(entry.second);
   }

   int64_t n_outputs_prev = 0;
   int64_t n_tokens_prev  = 0;

   do {
       const auto & ubatch = mctx->get_ubatch();

       // count the outputs in this ubatch
       {
           int32_t n_outputs_new = 0;

           if (n_outputs_all == n_tokens_all) {
               n_outputs_new = ubatch.n_tokens;
           } else {
               for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                   n_outputs_new += (int32_t) (ubatch.output[i] != 0);
               }
           }

           // needs to happen before the graph is built
           n_outputs = n_outputs_new;
       }

       ggml_status status;

       const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

每个 ubatch 交给 ``process_ubatch`` 构建并执行计算图。这里的 ``n_outputs`` 是"当前 ubatch 要输出的个数"，
必须在建图前设好，因为图里的输出张量形状依赖它；而 ``n_outputs_prev`` / ``n_tokens_prev`` 则在跨 ubatch
时累计偏移，让异步拷贝落到输出缓冲区的正确位置（``src/llama-context.cpp:1870-1902``、``1976-1977``）。

失败处理是这个函数里最值得注意的部分：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1826-1855（节选）

   if (!res) {
       // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
       llama_pos pos_min[LLAMA_MAX_SEQ];
       for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
           pos_min[s] = std::numeric_limits<llama_pos>::max();
       }

       for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
           const auto & seq_id = ubatch.seq_id[i][0];

           pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
       }

       for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
           if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
               continue;
           }

           LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

           memory->seq_rm(s, pos_min[s], -1);
       }

       switch (status) {
           case GGML_STATUS_ABORTED:      return  2;
           case GGML_STATUS_ALLOC_FAILED: return -2;
           case GGML_STATUS_FAILED:       return -3;
           case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
       }
   }

如果某个 ubatch 计算失败或被中止，这个 ubatch 里每条序列从该 ubatch 最小位置开始的所有记忆项都要删掉。
前面已经成功的 ubatch 不回滚（这与 ``llama.h`` 的注释一致："processed ubatches will remain"），
调用者如果想继续，需要用 ``llama_memory_seq_pos_min/max`` 查清楚每条序列现在到了哪里。
返回值的区分也对应注释：2 是被中止，-2 是分配失败，-3 是其他失败。

循环结束后还要还原输出顺序：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1999-2027（节选）

   // make the outputs have the same order they had in the user-provided batch
   // note: this is mostly relevant for recurrent models atm
   if (!sorted_output && n_outputs > 1) {
       GGML_ASSERT((size_t) n_outputs == out_ids.size());

       // TODO: is there something more efficient which also minimizes swaps?
       // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
       for (uint32_t i = 0; i < n_outputs - 1; ++i) {
           uint32_t j_min = i;
           for (uint32_t j = i + 1; j < n_outputs; ++j) {
               if (out_ids[j] < out_ids[j_min]) {
                   j_min = j;
               }
           }
           if (j_min == i) {
               continue;
           }
           std::swap(out_ids[i], out_ids[j_min]);

           // remember the swaps and apply them lazily upon logits/embeddings access
           output_swaps.push_back({ i, j_min });
       }

       std::fill(output_ids.begin(), output_ids.end(), -1);

       for (uint32_t i = 0; i < n_outputs; ++i) {
           output_ids[out_ids[i]] = i;
       }
   }

原因在于 ubatch 切分会重排 token 顺序（``split_equal`` 是把各序列轮流拼接起来的），
但调用者希望 ``llama_get_logits_ith(i)`` 拿到的是自己 batch 里第 ``i`` 个输出对应的 logits。
``ubatch_add`` 在组装每个 ubatch 时记录了 ``out_ids``（``src/llama-batch.cpp:800-802``），
循环结束后用 ``output_ids`` 映射回用户原顺序；等长切分下大部分顺序本来就有序，所以只在显式检查出乱序时
才做这次选择排序。注释里说"主要对循环模型相关"，是因为普通注意力的等长切分通常保持顺序，
而逐序列切分更容易打乱输出次序。

多序列的 KV Cache 与内存布局
=============================

多序列解码时，KV Cache 的写入位置由每个 token 的 ``seq_id`` 决定。同一 token 若挂着多个序列 id，
它的 K/V 会写进这些序列的槽位；之后每条序列做注意力时只看到自己序列 id 对应的历史。
这带来几种不同用法：多条独立序列互不干扰；A 序列的 KV 可以复制给 B 序列来实现共享前缀
（示例里留了注释掉的 ``llama_kv_cache_seq_cp`` 调用，见 ``examples/batched/batched.cpp:156-160``）；
一个 token 同时喂给多条序列时它们就成为前面提到的"耦合"序列。

上下文参数里有三个与多序列直接相关的开关：

.. code-block:: cpp
   :caption: include/llama.h:400-408（节选）

   bool offload_kqv; // offload the KQV ops (including the KV cache) to GPU
   bool no_perf;     // measure performance timings
   bool op_offload;  // offload host tensor operations to device
   bool swa_full;    // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
                     // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
                     //       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
   bool kv_unified;  // use a unified buffer across the input sequences when computing the attention
                     // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
                     // ref: https://github.com/ggml-org/llama.cpp/pull/14363

``kv_unified = true`` 时所有序列共用一块统一的 KV 缓冲，注意力按"一条流"算；
``false`` 时按序列分块、分多条流处理。注释给的建议很具体：当多序列之间 **不共享长前缀** 时，
关掉统一缓冲（``--no-kv-unified``）能提升性能；而共享长前缀时统一缓冲能少做重复拷贝。
命令行对应 ``-kvu`` / ``--kv-unified`` 与取反开关（``common/arg.cpp:1721-1727``），
注意它在 server、perplexity、batched、bench、parallel 这些示例里才挂出。

``offload_kqv`` 控制 KQV 运算和 KV Cache 是否卸载到 GPU，对应命令行 ``-nkvo`` / ``--no-kv-offload``
（``common/arg.cpp:2412-2417``）。多序列下 KV Cache 会随序列数与上下文长度线性增长，
显存不够时要么减少 ``-np``，要么减少上下文，要么把 KV 留在 host 内存——代价是每步注意力都要跨总线搬运。

还有一个容易忽略的容量账：序列数会瓜分上下文窗口。``--parallel`` 在 server 示例里表示 slot 数量，
在 batched 示例里表示并行解码的序列数（两处定义见 ``common/arg.cpp:2541-2557``）。
如果模型上下文是 4096、开 4 条并行序列，那么每条序列能用的长度通常只剩约 1024；
示例里显式计算 ``n_kv_req = prompt 长度 + (n_predict - prompt 长度) * n_parallel`` 并检查
``n_kv_req <= n_ctx``（``examples/batched/batched.cpp:62-108``），就是为了避免中途 KV 放不下。

多序列采样：宿主采样与后端采样
==============================

采样有两条路径。传统路径在宿主侧为每条序列维护一条采样链：

.. code-block:: cpp
   :caption: examples/batched/batched.cpp:71-90（节选）

   auto sparams = llama_sampler_chain_default_params();
   sparams.no_perf = false;

   std::vector<llama_sampler_seq_config> sampler_configs;

   for (int32_t i = 0; i < n_parallel; ++i) {
       llama_sampler * smpl = llama_sampler_chain_init(sparams);

       llama_sampler_chain_add(smpl, llama_sampler_init_top_k(params.sampling.top_k));
       llama_sampler_chain_add(smpl, llama_sampler_init_top_p(params.sampling.top_p, params.sampling.min_keep));
       llama_sampler_chain_add(smpl, llama_sampler_init_temp (params.sampling.temp));
       llama_sampler_chain_add(smpl, llama_sampler_init_dist (params.sampling.seed));

       sampler_configs.push_back({ i, smpl });
   }

   if (params.sampling.backend_sampling) {
       ctx_params.samplers   = sampler_configs.data();
       ctx_params.n_samplers = sampler_configs.size();
   }

每条序列都有自己独立的一条链（top-k → top-p → temp → dist），这样各序列的随机状态、重复惩罚等互不干扰。
主循环里 decode 之后，对每条序列用它的采样器去采样（``examples/batched/batched.cpp:185-217``）；
在非后端采样模式下，logits 会先被拷贝回宿主的 ``logits`` 缓冲区，再由采样器在宿主上处理。

新路径是"后端采样"：通过 ``llama_context_params`` 里的 ``samplers`` / ``n_samplers`` 把采样配置挂到
上下文上，让采样在图内或后端完成。它的好处是大词表模型（``n_vocab`` 动辄十万以上）在多序列批量时，
不必把每步所有输出行的整张 logits 都拷回 host，只把采样结果或压缩后的候选拉回来。
相关字段与限制写在头文件里：

.. code-block:: cpp
   :caption: include/llama.h:410-414（节选）

   // [EXPERIMENTAL]
   // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
   // note: the samplers must be sampler chains (i.e. use llama_sampler_chain_init)
   struct llama_sampler_seq_config * samplers;
   size_t                            n_samplers;

实现上，``decode`` 在开始时为每个采样器调用 ``llama_sampler_backend_begin`` 开启事务
（``src/llama-context.cpp:1796-1798``），每个 ubatch 结束后用异步拷贝把
``t_sampled``、``t_sampled_logits``、``t_sampled_probs``、``t_candidates`` 拉回来
（``src/llama-context.cpp:1966-1974``）。限制也随之而来：前面看到每条序列在同一个逻辑 batch 里
最多只能有 ``n_outputs_max_per_seq`` 个输出（默认等于 ``n_outputs_max``，默认又是 ``n_batch``），
因为后端采样通常按序列每步只产出一个采样结果。批量解码是"每序列每步一个 token"，天然满足这个约束；
如果你一次给同一条序列塞多个需要输出的 token，就得注意这个上限。

示例主循环长什么样
==================

把镜头拉远看 ``examples/batched/batched.cpp`` 的主循环。它先处理 prompt，再每步为所有没结束的序列各采样
一个 token，拼成一个小 batch 送进 ``llama_decode``：

.. code-block:: cpp
   :caption: examples/batched/batched.cpp:180-231（节选）

   while (n_cur <= n_predict) {
       // prepare the next batch
       common_batch_clear(batch);

       // sample the next token for each parallel sequence / stream
       for (int32_t i = 0; i < n_parallel; ++i) {
           if (i_batch[i] < 0) {
               // the stream has already finished
               continue;
           }

           const llama_token new_token_id = llama_sampler_sample(sampler_configs[i].sampler, ctx, i_batch[i]);

           // is it an end of generation? -> mark the stream as finished
           if (llama_vocab_is_eog(vocab, new_token_id) || n_cur == n_predict) {
               i_batch[i] = -1;
               ...
               continue;
           }

           ...

           i_batch[i] = batch.n_tokens;

           // push this new token for next evaluation
           common_batch_add(batch, new_token_id, n_cur, { i }, true);

           n_decode += 1;
       }

       // all streams are finished
       if (batch.n_tokens == 0) {
           break;
       }

       n_cur += 1;

       // evaluate the current batch with the transformer model
       if (llama_decode(ctx, batch)) {
           LOG_ERR("%s : failed to eval, return code %d\n", __func__, 1);
           return 1;
       }
   }

几个细节串起了整节的机制：

- ``common_batch_add(batch, new_token_id, n_cur, { i }, true)`` 为序列 ``i`` 添加一个 token，
  位置是全局步数 ``n_cur``——因为所有序列同步推进，所以它们的位置恰好一致。
- ``i_batch[i]`` 记录这条序列上一轮输出在 batch 里的下标，下一轮采样时才知道要从第几行取 logits；
  序列结束后置为 -1，就不再加新 token。
- ``logits`` 参数传 ``true``，因为每条序列的这一个 token 都需要输出 logits 供采样。
- prompt 阶段把多个 token 一次 ``common_batch_add`` 进去，但只在最后一个位置把 ``logits`` 置为 true
  （``examples/batched/batched.cpp:148-149``），一次前向就把前缀的 KV 建好，然后从最后一个 logits 开始生成。

这个示例是"静态批处理"：固定 ``n_parallel`` 条序列、同步步进，某条序列提前结束会让它占着槽位空转，
直到循环结束或别人也结束。真实服务端要处理随时到达、长度不一的请求，会采用 **连续批处理**
（continuous batching）：维护若干个 KV slot，每一步把当前活跃请求各取一个 token 动态组成 batch，
新请求也能在任意一步插入，结束后立刻释放槽位并复用。底层接口完全一样，仍然是 ``llama_batch``
加多序列 ``llama_decode``；服务器只是把"哪条序列这一步要加入 batch"的决策从固定循环变成了调度器。

吞吐与延迟：批量的收益和边界
============================

回到开头的算术强度。单序列 decode 受权重带宽限制，多塞几条序列几乎不增加权重搬运，所以：

- 延迟：每条序列每步的计算量略增（注意力要读更长的 KV、矩阵乘从一个向量变成几个向量），
  但主要成本"读一遍权重"被多条序列分摊，单条序列每步的延迟增长通常远小于序列数增长。
- 吞吐：只要计算单元还没被喂满、KV 显存还够，总 token/s 随并发数近似线性上升，直到撞上算力上限或带宽上限。
- 容量：并行度最终被三件事卡住——KV Cache 容量（每条序列的上下文都要占 cell）、
  上下文窗口的瓜分（``n_ctx`` 被序列数分摊）、以及计算缓冲区。

最后一点需要更仔细地看。开始解码前，``sched_reserve`` 会按"最坏情况"预留计算图：

.. code-block:: cpp
   :caption: src/llama-context.cpp:594-618、629-660（节选）

   const uint32_t n_seqs = cparams.n_seq_max;
   const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

   const size_t max_nodes = this->graph_max_nodes(n_tokens);

   ...

   // avoid reserving graphs with zero outputs - assume one output per sequence
   const int n_outputs = n_seqs;

   ...

   const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

   // reserve pp (prompt processing) graph first so that buffers are only allocated once
   {
       auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
               model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
       ...
   }

   // reserve with tg (token generation) graph to get the number of splits and nodes
   {
       auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
       ...
   }

预留用的参数是 ``n_tokens = min(n_ctx, n_ubatch)``、``n_seqs = n_seq_max``：
前者决定 prefill 图的规模，后者决定 decode 图里最多同时有多少条序列。
这意味着把 ``n_seq_max`` 或 ``n_ubatch`` 调大，不只是运行时多一点开销，而是直接把预留的计算缓冲区抬高。
在显存紧张时，这两项往往比模型量化更早触发 "failed to allocate compute buffers"。

把这些调节手段放到一起，可以按下面的顺序排查多序列性能问题：

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 现象/目标
     - 优先检查
   * - 并发上不去、显存先满
     - 降 ``-np`` 或 ``n_ctx``，检查 ``n_ubatch`` / ``n_seq_max`` 带来的 compute buffer 占用
   * - 多序列但吞吐没涨
     - 看是否已到注意力计算或 KV 带宽瓶颈；序列是否共享长前缀，调整 ``-kvu`` / ``--no-kv-unified``
   * - GPU 显存不够放 KV
     - ``-nkvo`` 把 KV 留 host；或量化 KV（``type_k`` / ``type_v``），代价是精度与带宽
   * - 词表大、批量采样慢
     - 启用后端采样，避免每步把整张 logits 拷回 host
   * - 预填充很慢
     - 增大 ``-b`` / ``-ub`` 让权重读一次服务更多 token（受计算缓冲区约束）
   * - 多序列结果对不上位置
     - 检查每序列 ``pos`` 是否单调递增、共享前缀是否真的用 ``seq_cp`` 或耦合序列表达

小结
====

这一节从"一次只算一个 token 太浪费"出发，拆开了 llama.cpp 的两层批次模型。逻辑批次 ``llama_batch``
是用户意图的容器，按 token 平铺，允许把多个序列、多个位置、部分输出混合提交；``llama_batch_allocr``
负责校验并补全缺失字段；真正的执行单元 ``llama_ubatch`` 由内存模块按 ``n_ubatch`` 切成规整形状，
单序列走 ``split_simple``，多序列走 ``split_equal``（等长轮转、可保护尾部），特殊架构走 ``split_seq``。
``llama_decode`` 按 ubatch 循环执行，失败时回滚当前 ubatch 的位置并区分返回码，结束后把输出顺序映射回
调用者的 batch 顺序。KV Cache 的统一/分块布局、序列数对上下文窗口的瓜分、以及宿主采样与后端采样，
共同决定了多序列并行的容量与速度。

到这里为止，一条前向里处理"多个真实 token"的办法已经讲完。下一节换一种思路：一次前向里塞进
**多个候选 token** ，让模型自己验证哪些能接受——这就是投机解码，也是把解码阶段从"一次一个"
再往前推一步的手段。
