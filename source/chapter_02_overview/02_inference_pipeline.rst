.. _chapter-02-inference-pipeline:

==================
推理流水线
==================

.. note::

   本节学习目标：沿着一次 ``llama_decode`` 调用把数据流走完——batch 怎么组织、为什么切成 ubatch、
   计算图怎么构建与复用、logits 怎么变成下一个 token，以及 prefill 与 decode 为什么是同一个函数。

上一节我们画了一张静态的分层地图。这一节让地图动起来：从你敲下回车，到屏幕上出现第一个字，中间到底
发生了什么。先做一个能"看见"边界的小实验。

一次生成到底调用了几次 decode
==================================

用第 1 章的命令生成两个 token：

.. code-block:: bash

   llama-cli -m model.gguf -p "1+1=" -n 2 -no-cnv

输出里的统计是 ``eval time = ... / 2 runs`` ，但如果你自己用 C API 写同样的循环并计数，会发现
``llama_decode`` 被调用了 **3 次**：

.. list-table::
   :header-rows: 1
   :widths: 12 20 68

   * - 次序
     - 输入 token 数
     - 作用
   * - 第 1 次
     - prompt 的全部 token
     - **prefill**：并行算完整个 prompt，取最后一个位置的 logits
   * - 第 2 次
     - 1
     - **decode**：把刚采样出的 token 喂回去，算它的 logits
   * - 第 3 次
     - 1
     - **decode**：同上，得到第 3 个 token（如果 ``-n 2`` 只输出 2 个，这一次的输出被丢弃）

这个"3 次"揭示了两件事：第一，**prefill 和 decode 走的是同一个 API**，区别只在 batch 里塞了几个
token；第二，模型每一步只"预测下一个 token"，生成长度 N 需要 N 次前向。整本书后续的优化，本质都在
降低这 N 次前向的成本。

流水线的五个阶段
====================

把一次 ``llama_decode`` 拆开，内部是五个阶段：

.. mermaid::

   graph LR
       A["文本 prompt"] -->|llama_tokenize| B["token id 序列"]
       B -->|建立 llama_batch| C["batch:token/pos/seq_id/logits"]
       C -->|切分| D["ubatch 序列"]
       D -->|build_graph| E["ggml_cgraph"]
       E -->|ggml_backend_sched| F["后端执行"]
       F -->|logits 张量| G["llama_get_logits_ith"]
       G -->|llama_sampler_sample| H["下一个 token id"]
       H -->|追加到 batch| C

注意图中有一条回边：采样出的 token 会重新变成 batch 的输入。**推理是一个闭环**，而不是一次单向的
函数调用。理解这一点，就理解了为什么 llama.cpp 的 API 是 ``decode`` 而不是 ``forward`` ——
它的语义是"把这批 token 消化进模型状态（KV Cache），并给出输出"，而不是"算一次前向"。

第一阶段：分词
==================

``llama_tokenize`` 本身只有一行转发：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:4410

   int32_t llama_tokenize(
           const struct llama_vocab * vocab,
                         const char * text,
                            int32_t   text_len,
                        llama_token * tokens,
                            int32_t   n_tokens_max,
                               bool   add_special,
                               bool   parse_special) {
       return vocab->tokenize(text, text_len, tokens, n_tokens_max, add_special, parse_special);
   }

真正的实现在 ``llama_vocab`` 里，并且按 GGUF 元数据中的 ``tokenizer.ggml.model`` 字段分派：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:1928 起的分派逻辑（节选）

   ml.get_key(LLM_KV_TOKENIZER_MODEL, tokenizer_model);
   if (tokenizer_model == "llama") {
       // SentencePiece（SPM），LLaMA / Mistral 系
   } else if (tokenizer_model == "bert") {
       // WordPiece
   } else if (tokenizer_model == "gpt2") {
       // BPE，Qwen / GPT 系
   } else if (tokenizer_model == "t5") { ... }

这解释了一个常见困惑：**为什么同一个 GGUF 换个模型就跑不起来了？** 因为分词规则是随模型一起打包的，
不同模型的分词算法、合并表、特殊 token 完全不同。分词结果直接决定 token id，而 token id 是 embedding
查表的索引——错一个 id，后面全错。分词器细节留到第 6 章。

第二阶段：组织 batch
========================

分词得到一串 ``token id``，但模型还需要知道三件事：每个 token 在序列中的**位置**、属于哪个**序列**、
哪些位置需要**输出 logits**。这就是 ``llama_batch`` 的全部内容：

.. code-block:: cpp
   :caption: include/llama.h:262

   typedef struct llama_batch {
       int32_t n_tokens;

       llama_token  *  token;     // token id
       float        *  embd;      // 或者直接给 embedding（多模态用）
       llama_pos    *  pos;       // 每个 token 的位置
       int32_t      *  n_seq_id;  // 每个 token 属于几个序列
       llama_seq_id ** seq_id;    // 具体是哪些序列
       int8_t       *  logits;    // 该位置是否要输出 logits（源码注释：应改名为 output）
   } llama_batch;

``llama_batch_init`` 只是一次性把这些数组分配好：

.. code-block:: cpp
   :caption: src/llama-batch.cpp:945

   struct llama_batch llama_batch_init(int32_t n_tokens_alloc, int32_t embd, int32_t n_seq_max) {
       // ...
       batch.pos      = (llama_pos *)     malloc(sizeof(llama_pos)      * n_tokens_alloc);
       batch.n_seq_id = (int32_t *)       malloc(sizeof(int32_t)        * n_tokens_alloc);
       batch.seq_id   = (llama_seq_id **) malloc(sizeof(llama_seq_id *) * (n_tokens_alloc + 1));
       for (int i = 0; i < n_tokens_alloc; ++i) {
           batch.seq_id[i] = (llama_seq_id *) malloc(sizeof(llama_seq_id) * n_seq_max);
       }
       batch.logits   = (int8_t *)        malloc(sizeof(int8_t)         * n_tokens_alloc);
       return batch;
   }

为什么不用更简单的 ``std::vector<token>`` ？因为这三个数组分别服务于三种不同的需求：

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - 字段
     - 解决的问题
     - 缺省时会怎样
   * - ``pos``
     - 位置编码（RoPE）与 KV Cache 写入位置
     - 由 ``llama_batch_allocr::init`` 按序列自动递增（src/llama-batch.cpp:25）
   * - ``seq_id``
     - 多序列并发：一个 batch 里混着多个会话的 token
     - 默认全部归属序列 0，服务端多会话就会串台
   * - ``logits``
     - 只对需要的行算输出层，避免 n_vocab 巨大的无效矩阵乘
     - 默认只输出每序列的最后一个 token

这三个字段就是 llama.cpp 能做"多会话并发"和"批量推理"的底层原因，第 6、9 章会展开。现在只要记住：
**batch 不只是 token 列表，它携带了完整的"上下文元信息"** 。

第三阶段：batch 切成 ubatch
===============================

``llama_decode`` 接收 batch 后，并不直接拿去计算，而是先检查并补齐字段，再交给 memory 模块切分成
若干个 **ubatch**：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1702 与 1747

   if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
       LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
       return -1;
   }
   // ...
   mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all);

为什么要切？因为有两个不同的上限：

.. list-table::
   :header-rows: 1
   :widths: 18 12 70

   * - 参数
     - 默认值
     - 含义
   * - ``n_batch``
     - 2048
     - 一次 ``llama_decode`` 最多接受多少 token（逻辑批量）
   * - ``n_ubatch``
     - 512
     - 一次计算图最多处理多少 token（物理批量）

默认值来自 `llama_context_default_params <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L3592>`__ 。
当 ``n_batch > n_ubatch`` 时，一个逻辑 batch 会被拆成多次计算图执行。切分策略由 KV Cache 的实现决定，
例如 `src/llama-kv-cache.cpp:714 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L714>`__ ：

.. code-block:: cpp
   :caption: KV Cache 选择切分策略

   auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch)
                               : balloc.split_equal(n_ubatch, true, 0);

两种策略的差别，是"怎么保证一个 ubatch 内的 attention 掩码是块对角的"：

- ``split_simple`` （src/llama-batch.cpp:476）：按 token 顺序切片，单序列场景最简单
- ``split_equal`` （src/llama-batch.cpp:510）：把多个序列等量拼进同一个 ubatch，使每个 ubatch 内各序列
  长度一致，掩码可以用 ``b_equal_seqs`` 标记成密集的因果掩码，后端 kernel 因此能走最快的分支

切完之后，每个 ubatch 是一个 ``llama_ubatch`` ：

.. code-block:: cpp
   :caption: src/llama-batch.h:15

   struct llama_ubatch {
       uint32_t n_tokens;     // 总 token 数（n_seq_tokens * n_seqs）
       uint32_t n_seq_tokens; // 每个序列的 token 数
       uint32_t n_seqs;       // 序列个数
       llama_token  * token;  // [n_tokens]
       llama_pos    * pos;    // [n_tokens * n_pos]
       int8_t       * output; // [n_tokens]
       // ...
   };

它比 ``llama_batch`` 多了 ``n_seqs`` / ``n_seq_tokens`` 这些"形状"信息——因为计算图需要知道批量维
到底怎么解释。

第四阶段：构图与执行
========================

每个 ubatch 交给 ``process_ubatch`` 处理，这是整条流水线的心脏：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1347

   if (!graph_reuse_disable && res->can_reuse(gparams)) {
       // 复用上一步已经构建好的计算图
       n_reused++;
   } else {
       res->reset();
       ggml_backend_sched_reset(sched.get());
       gf = model.build_graph(gparams);
       if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) { ... }
   }
   res->set_inputs(&ubatch);
   const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);

这里的 **图复用** 值得单独说。decode 阶段每一步的计算图形状完全一样（都是 1 个 token、同样的层数、
同样的张量形状），反复构图会白白浪费 CPU。llama.cpp 的做法是把上一次的图缓存下来，只要
``can_reuse(gparams)`` 判断拓扑没变，就直接复用图结构和已经规划好的内存，只更新输入张量
（``set_inputs``），这是 decode 阶段一项非常实际的优化。

如果拓扑变了（比如 prefill 的 token 数不同），才会重新走 ``build_graph`` ：

.. code-block:: cpp
   :caption: src/llama-model.cpp:2652

   ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
       std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);
       llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);
       llm->build_sampling();
       llm->build_dense_out(dense_2_out_layers, ...);
       llm->res->set_outputs(params);
       return llm->res->get_gf();
   }

``build_arch_graph`` 按模型架构分派到 ``src/models/`` 下对应的实现（当前有 150 多种架构）。所以
"llama.cpp 支持哪些模型"这个问题的答案，就藏在 ``src/models/`` 的目录列表里。每种模型的核心差异
（注意力变体、MoE 路由、位置编码）都在各自的 ``.cpp`` 里，而公共的算子组合由 ``src/llama-graph.cpp``
提供。

图里最先被构建的是输入 embedding：

.. code-block:: cpp
   :caption: src/llama-graph.cpp:2308

   ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd) const {
       inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
       ggml_set_input(inp->tokens);
       // token embedding 路径：一次查表
       cur = ggml_get_rows(ctx0, tok_embd, inp->tokens);
       // 也可以直接喂 embedding（多模态），两条路径二选一
   }

``ggml_get_rows`` 就是"按 id 查表"——这印证了一个常被忽略的事实：**embedding 是一次内存读，不是一次
矩阵乘**。这个设计细节在显存受限时有实际意义（第 3 章讲 GGML 的数据布局）。

图构建完成后，执行只有一行：

.. code-block:: cpp
   :caption: src/llama-context.cpp:2488

   ggml_status llama_context::graph_compute(ggml_cgraph * gf, bool batched) {
       int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
       ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;
       // ...
       auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
       return status;
   }

注意 ``batched`` 这个参数——它决定了用哪套线程池：**prefill 用 ``n_threads_batch`` ，decode 用
``n_threads``** 。为什么需要两套？因为 prefill 是计算密集的矩阵乘，线程越多越好；而 decode 受内存带宽
限制，线程开太多反而因为同步开销掉性能。这也是第 1 章里 ``-t`` 和 ``-tb`` 两个参数存在的原因。

最后一步是把 logits 从后端搬回主存：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1870 附近的 logits 提取

   if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
       ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
       float * logits_out = logits.data + n_outputs_prev*n_vocab;
       ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
   }

两个细节：其一，只有 ``n_outputs`` 行被拷回，不是整个 ``[n_vocab, n_tokens]`` 矩阵；其二，用的是
``_async`` 版本——GPU 上是异步拷贝，真正同步发生在你读 logits 的那一刻（``llama_get_logits_ith`` 内部
先调 ``ctx->synchronize()`` ）。**这就是为什么"decode 返回了"不等于"算完了"** 。

第五阶段：从 logits 到 token
=================================

.. code-block:: cpp
   :caption: src/llama-context.cpp:3824

   float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
       ctx->synchronize();

       float * res = ctx->get_sampled_logits_ith(i);   // 后端采样的结果（如果有）
       if (!res) {
           res = ctx->get_logits_ith(i);               // 普通路径：从 logits 缓冲取
       }
       return res;
   }

然后采样器从这一行 logits 里选一个 token：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:895

   llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx) {
       const llama_token sampled_token = llama_get_sampled_token_ith(ctx, idx);
       if (sampled_token != LLAMA_TOKEN_NULL) {
           // 后端采样器已经选好了，直接返回，跳过 CPU 采样
           llama_sampler_accept(smpl, sampled_token);
           return sampled_token;
       }
       // 否则在 CPU 上跑采样器链：温度 → top-k → top-p → 重复惩罚 ...
   }

token 被 ``llama_token_to_piece`` 转回文本打印，同时追加到下一轮 batch。闭环完成。采样器的细节是
第 7 章的主题，这里只需要知道：**模型只产出概率分布，选哪个 token 是采样器的职责** 。

prefill 与 decode：同一个函数的两副面孔
===========================================

回到开头那个"3 次 decode"。既然代码路径相同，两者的差异只体现在 batch 的 token 数上：

.. list-table::
   :header-rows: 1
   :widths: 16 26 26 32

   * - 维度
     - prefill
     - decode
     - 后果
   * - token 数
     - 整个 prompt（可能上千）
     - 1（投机解码下是几个）
     - 决定计算图形状
   * - 瓶颈
     - 计算（FLOPs）
     - 内存带宽
     - 优化手段完全不同
   * - 线程池
     - ``n_threads_batch``
     - ``n_threads``
     - 分别调优
   * - 图复用
     - 首次构图，之后复用
     - 每步复用
     - 省掉构图与内存规划
   * - 统计字段
     - ``t_p_eval_us``
     - ``t_eval_us``
     - 对应输出的两行速度

计时逻辑在上下文里就能看到：

.. code-block:: cpp
   :caption: src/llama-context.cpp:729 与 3328

   n_eval++;
   // ...
   n_p_eval += n_queued_tokens;
   // ...
   data.t_p_eval_ms = 1e-3 * t_p_eval_us;
   data.t_eval_ms   = 1e-3 * t_eval_us;

``n_p_eval`` 累加的是 token 数，``n_eval`` 累加的是**调用次数**——所以输出的 "prompt eval time per token"
和 "eval time per run" 分母不同，直接比较会得出错误结论。

为什么 decode 慢？做个粗算。以一个 0.8B 参数、Q4_K_M 量化（约 0.5 GB）的模型为例，decode 每生成一个
token 都需要把全部权重从内存读一遍：

.. code-block:: text

   每 token 需读取 ≈ 0.5 GB 权重
   若内存带宽 50 GB/s，则理论上限 ≈ 100 token/s
   实测通常在 50~80 token/s —— 已经贴近带宽上限

这个"带宽天花板"是全书的暗线：Flash Attention、KV Cache 量化、投机解码，都在想方设法减少 decode 阶段
的读写量（第 9 章）。

一张时序图
==============

把上面五个阶段按时序串起来：

.. mermaid::

   sequenceDiagram
       participant App as 应用（llama-cli）
       participant Lib as 库层（llama_context）
       participant G as GGML（cgraph）
       participant BE as 后端（CPU/CUDA）
       App->>Lib: llama_tokenize(prompt)
       Lib-->>App: token ids
       App->>Lib: llama_decode(batch)
       Lib->>Lib: balloc->init（补全 pos/seq_id/logits）
       Lib->>Lib: memory->init_batch 切成 ubatch
       loop 每个 ubatch
           Lib->>G: build_graph（或复用）
           Lib->>G: set_inputs(ubatch)
           Lib->>BE: ggml_backend_sched_graph_compute_async
           BE-->>Lib: logits 张量
       end
       Lib-->>App: 返回 0（异步，尚未同步）
       App->>Lib: llama_get_logits_ith / sampler_sample
       Lib->>BE: synchronize（真正等待 GPU）
       Lib-->>App: 下一个 token
       App->>Lib: llama_decode(单 token batch)
       Note over App,BE: 循环，直到 EOS 或达到 -n

典型解码循环的伪代码
========================

理解了内部结构，再看应用层代码就不再是黑盒：

.. code-block:: cpp
   :caption: 典型的解码循环（各工具共用的模式）

   // 1. prefill
   llama_batch batch = llama_batch_init(n_prompt, 0, 1);
   for (int i = 0; i < n_prompt; ++i) {
       batch.token[i]    = prompt_tokens[i];
       batch.pos[i]      = i;
       batch.n_seq_id[i] = 1;
       batch.seq_id[i][0]= 0;
       batch.logits[i]   = (i == n_prompt - 1);  // 只有最后一个位置需要 logits
   }
   batch.n_tokens = n_prompt;
   llama_decode(ctx, batch);

   // 2. 自回归生成
   for (int n = 0; n < max_new_tokens; ++n) {
       llama_token id = llama_sampler_sample(smpl, ctx, -1);  // -1 表示最后一个输出
       if (llama_vocab_is_eog(vocab, id)) break;

       char piece[128];
       int  n_piece = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
       fwrite(piece, 1, n_piece, stdout);

       batch.token[0]    = id;
       batch.pos[0]      = n_prompt + n;
       batch.n_seq_id[0] = 1;
       batch.seq_id[0][0]= 0;
       batch.logits[0]   = true;
       batch.n_tokens    = 1;
       llama_decode(ctx, batch);
   }
   llama_batch_free(batch);

这段代码和 ``llama-cli`` 内部的逻辑是同一套骨架。``llama-server`` 只是在外面包了 HTTP、排队和
多序列调度（第 10 章），内核没有变。

常见陷阱
============

- **把 ``n_batch`` 当成上下文长度**。``n_ctx`` 是 KV Cache 的容量（默认 512），``n_batch`` 是单次
  decode 的上限（默认 2048），``n_ubatch`` 是单次计算图的上限（默认 512）。三者互不相同。
- **以为 prefill 和 decode 是两条代码路径**。它们共用 ``llama_context::decode`` ，只按 token 数分支
  选择线程池与统计口径。
- **忘记设置 ``batch.logits``** 。不设的话只有每序列最后一个 token 有输出，取前面位置的 logits 会拿到
  空指针。
- **在 GPU 后端上以为 decode 已同步**。``llama_decode`` 返回只代表提交成功，读 logits 时才会真正同步
  等待；如果紧接着做 CPU 侧的大计算，测出来的时间会失真。
- **用 ``n_batch`` 直接喂超长 prompt**。超过 ``n_ubatch`` 会被切成多次执行，速度不会线性下降，但中途
  的 KV Cache 写入顺序需要正确，否则位置会错乱（这正是 ``split_*`` 要解决的问题）。

小结
============

- 生成长度 N 需要 N 次自回归前向，prompt 额外需要 1 次 prefill；**prefill 与 decode 是同一个
  ``llama_decode``** ，按 token 数区分统计与线程池
- ``llama_batch`` 携带 token、位置、序列号、输出标记四类信息，是并发推理的基础
- batch 按 ``n_ubatch`` 切成 ubatch，切分策略由 KV Cache 实现选择（``split_simple`` / ``split_equal``）
- ``process_ubatch`` 复构图与内存规划（graph reuse），prefill 与 decode 都受益
- 计算图由 ``model.build_graph`` 按架构分派到 ``src/models/`` ；执行入口是
  ``ggml_backend_sched_graph_compute_async``
- logits 只拷贝被标记的输出行，且是异步的；真正同步发生在读 logits 时
- decode 的瓶颈是内存带宽，这个事实决定了后面所有优化章节的主题

到这里，你已经知道数据在 llama.cpp 里怎么流动了。但当你打开源码准备对照时，面对 150 多个模型文件、
18 个后端目录、20 个工具，很容易迷路。下一节我们给出一张"源码地图"，告诉你每个目录负责什么、想找
某段实现时该去哪个文件。
