.. _chapter-09-speculative-decoding:

====================
投机解码
====================

.. note::

   本节学习目标：理解投机解码（speculative decoding）为什么能在不改变输出分布的前提下提速，
   以及 llama.cpp 把哪些东西做成了可替换的"投机器"。读完应该能解释：草稿模型与目标模型一次验证的流程；
   贪心与随机两种接受规则各自的依据；期望接受长度与加速比的关系；
   ``common_speculative`` 接口的职责划分；``draft-simple``、n-gram、MTP/EAGLE 几类投机器的区别；
   ``--spec-draft-n-max``、``--spec-draft-p-min`` 等参数怎样影响收益；以及为什么并发一高收益就会变小。

上一节解决的是"一次前向算多条序列"。这一节解决另一个问题：一条序列生成下一个 token 时，
能不能让一次目标模型前向同时验证多个候选 token。答案就是投机解码。

让一次前向多算几个 token
==========================

先回忆生成阶段的瓶颈：单序列每步只算一个 token，矩阵乘退化为 GEMV，时间几乎全花在读取权重上，
算力大量闲置。于是问题变成：既然权重反正要读一遍，能不能顺便多算几个 token？

投机解码把这个想法拆成两个角色：

- **草稿（draft）** ：用一个更小、更快的模型（或者干脆是 n-gram 查表）先自回归地猜出接下来 k 个 token。
  这一步便宜，因为草稿模型小。
- **验证（verify）** ：把"已确认的最后一个 token"和这 k 个草稿 token 拼成一个批次，送进目标模型做一次前向。
  因为模型是因果的，位置 ``i`` 的 logits 恰好能给出对位置 ``i+1`` token 的预测分布。
  一次前向就能同时检查所有草稿 token 是否可接受，并额外多给出一个"如果全接受，下一个 token 该是什么"。

如果草稿质量还行，一次目标模型前向就能产出多个 token（接受若干草稿加一个修正/额外 token），
目标模型调用次数成倍减少；如果草稿质量差，大部分被拒绝，至少也保住了目标模型自己采样的那一个 token。
关键问题是：怎样接受/拒绝才能保证最终输出的分布与目标模型逐个采样完全一致？

猜与验：无损从何而来
====================

先从最简单的情况——贪心解码——看验证规则。假设目标模型在每个位置的贪心 token 已经算出，
草稿 token 依次为 d0、d1、…。我们拿目标模型在对应位置的 logits 做比较：
从左到右逐个比较，相等就接受并继续；第一次不相等就拒绝剩余草稿，改用目标模型的 token 并停止；
如果全部 k 个草稿都被接受，最后再从目标模型多采一个 token。经典示例里的验证循环就是这个结构
（``examples/speculative/speculative.cpp:390-413``）。贪心情况下这个规则显然无损——
目标模型在每个位置的选择就是唯一正确的选择。

随机采样时不能直接比较 argmax，而要使用接受概率。经典做法需要草稿分布和目标分布：
草稿 token ``d`` 以概率

.. math::

   \min\left(1, \frac{p_{\text{tgt}}(d)}{p_{\text{dft}}(d)}\right)

被接受；一旦拒绝，就从残差分布

.. math::

   \operatorname{normalize}\left(\max(0,\ p_{\text{tgt}} - p_{\text{dft}})\right)

中重新采样。这个接受概率之所以能保证无损，是因为"接受草稿"贡献的分布是
``p_dft · min(1, p_tgt/p_dft) = min(p_tgt, p_dft)``，而"拒绝后从残差采样"补上了
``max(p_tgt - p_dft, 0)``，两者相加恰好回到 ``p_tgt``。经典示例在
``examples/speculative/speculative.cpp:297-355`` 实现了这段逻辑：用目标候选分布与草稿候选分布算出
``p_accept = p_tgt / p_dft`` （与 1 取小等价，因为随机数不超过 1），随机数命中就接受，
未命中就把两者差值截断为正的部分归一化后重新采样。

随机情况下还有一点很重要：拒绝后终止验证，但终止位置采出的 token 本身来自修正分布，
它仍要喂回采样器（``common_sampler_accept``），因为重复惩罚等采样器状态与逐 token 解码时必须保持一致。

不过 llama.cpp 现在的统一路径（``common_speculative``）用了另一种更简单、同样可证明无偏的做法：
在验证的每一步直接用目标模型的采样器采样，如果采出的 token 恰好等于草稿 token 就接受并继续，
否则返回目标模型采出的 token 并停止。它的接受概率等于 ``p_tgt(d)`` （而不是上面最优的
``min(1, p_tgt/p_dft)``），所以接受率通常比经典算法低一些，但实现极简，
且不需要保存草稿模型在每个位置的完整分布：

.. code-block:: cpp
   :caption: common/sampling.cpp:678-706（节选）

   std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
       GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

       std::vector<llama_token> result;
       result.reserve(idxs.size());

       size_t i = 0;
       for (; i < draft.size(); i++) {
           const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

           common_sampler_accept(gsmpl, id, true);

           result.push_back(id);

           if (draft[i] != id) {
               break;
           }
       }

       if (i == draft.size()) {
           const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

           common_sampler_accept(gsmpl, id, true);

           result.push_back(id);
       }

       return result;
   }

为什么这样也无偏？因为无论是否命中草稿，最终输出的那个 token 都是目标模型采样器按 ``p_tgt`` 采出来的：
命中时输出草稿 token 等价于"目标模型恰好采样到它"（概率 ``p_tgt(d)``），未命中时输出目标模型的样本
（概率 ``p_tgt(x)``）。草稿只决定这一次前向能连续利用多少个目标样本，不改变每个位置上的边缘分布。
代价是接受率不如最优拒绝采样，而且需要目标模型的采样器状态随接受过程逐步推进。
函数还有一个 ``bool grammar_first`` 参数和两个重载：重载版本用默认下标 ``0..draft.size()``
调用（``common/sampling.cpp:708-715``），正好对应"batch 第 0 行是已确认的最后一个 token，
后面每行对应一个草稿位置"的排布。

期望收益可以粗略估一下。设每个草稿 token 被接受的概率近似独立，均为 ``α``，草稿长度上限为 ``k``。
一轮验证产出的 token 数包括被接受的草稿，以及最后一次采样给出的修正/额外 token，其期望为

.. math::

   E[\text{tokens}] = \sum_{i=0}^{k} \alpha^{i} = \frac{1 - \alpha^{k+1}}{1 - \alpha}.

设目标模型单个 token 的解码时间是 ``T_t`` （解码受带宽限制，验证 k+1 个 token 的一次前向耗时近似不变），
草稿模型每步耗时是 ``T_d = r T_t``，那么一轮的期望加速比约为

.. math::

   S \approx \frac{E[\text{tokens}]}{1 + k r}.

代入几个数：``α = 0.8``、``r = 0.05`` 时，``k = 3`` 的期望 token 数约 2.95，分母 1.15，加速约 2.5 倍；
``k = 5`` 时期望约 3.69，分母 1.25，加速约 3 倍。若草稿质量一般，``α = 0.5``、``k = 3``，
期望只有 1.875，分母 1.15，加速降到 1.6 倍左右。如果草稿模型相对目标模型不够小（``r`` 接近 1），
或者验证批次大到让目标模型从带宽受限转为计算受限，分母涨得比分子快，反而可能变慢。
这正是后面调参时要关注的边界。

llama.cpp 的统一投机接口
========================

早期投机解码只有 ``examples/speculative`` 一个演示，草稿模型固定、使用树状分支验证。现在核心逻辑被抽到
``common/speculative.{h,cpp}``，用一组函数和一个不透明的 ``common_speculative`` 对象统一管理多种"投机器"，
每个投机器实现同一组生命周期方法。类型枚举列出了目前支持的全部来源：

.. code-block:: cpp
   :caption: common/common.h:171-184（节选）

   enum common_speculative_type {
       COMMON_SPECULATIVE_TYPE_NONE,

       // draft model
       COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE,
       COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,
       COMMON_SPECULATIVE_TYPE_DRAFT_MTP,
       COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
       COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,

       // ngram
       COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE,
       COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
       COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V,
       COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
       COMMON_SPECULATIVE_TYPE_NGRAM_CACHE,

       COMMON_SPECULATIVE_TYPE_COUNT,
   };

前五类是"模型类草稿"：一个独立的小模型（``DRAFT_SIMPLE``），或者 EAGLE3/MTP/DFlash/DSpark 这类
附加预测头/结构；后五类是"n-gram 自查"：不加载额外模型，直接在历史文本或 n-gram 表里找续写。
对外接口是函数式的（``common/speculative.h:53-93``），核心几个调用各司其职：

- ``common_speculative_get_draft_params(spec, seq_id)`` ：拿到该序列的草稿参数槽位，
  调用方填入 ``id_last``、``n_past``、``n_max``、``result`` 等。
- ``common_speculative_begin(spec, seq_id, prompt)`` ：告诉投机器这条序列的初始提示，
  给 n-gram 这类需要全量文本的实现建索引。
- ``common_speculative_process(spec, batch)`` ：在目标模型解码一个 batch 之后调用，
  让草稿模型/MTP/EAGLE 的 KV 或内部状态跟上目标模型的进展；返回 ``bool``，失败表示这批不能再继续。
- ``common_speculative_draft(spec)`` ：为所有标记为 "drafting" 的序列生成下一轮候选 token。
- ``common_speculative_accept(spec, seq_id, n_accepted)`` ：告知接受数量，用于更新接受率统计和内部缓存。

``common_speculative`` 会把所有启用的投机器按优先级串成一条链。``common_speculative_draft``
依次调用每个实现的 ``draft``，谁先给出非空草稿就采用谁，并记在 ``impl_last[seq_id]`` 里。
初始化时的优先级在代码里写死（``common/speculative.cpp:2657-2669``）：n-gram 系列排在最前，
依次是 simple、map_k、map_k4v、mod、cache；随后才是 draft-simple、EAGLE3、MTP、DFlash、DSpark，
且后四个要求提供了草稿上下文 ``params.draft.ctx_dft`` 才会启用。
延迟到实际 draft 时才裁剪超长结果、并记录选中的实现（``common/speculative.cpp:2853-2893``）。
接受时则先给选中实现记统计，再以 ``is_other == true`` 通知其他实现（``common/speculative.cpp:2915-2941``），
让不需要草稿的 n-gram 缓存也能从确认文本中学习。

启用哪些类型由参数决定：``--spec-type`` 可以列出多个类型，若指定了 ``-md`` （draft model）
又没有显式指定类型，则按模型元数据自动推断（``common/arg.cpp:563-570``）；
``--spec-default`` 会给出一组推荐的默认配置（``common/arg.cpp:4722-4737``）。
参数结构分成草稿类、n-gram 类和总控三层：

.. code-block:: cpp
   :caption: common/common.h:324-350（节选）

   // draft-model-based speculative decoding parameters
   struct common_params_speculative_draft {
       int32_t n_max = 3; // maximum number of tokens to draft during speculative decoding
       int32_t n_min = 0; // minimum number of draft tokens to use for speculative decoding

       float p_split = 0.1f; // speculative decoding split probability
       float p_min   = 0.0f; // minimum speculative decoding probability (greedy)

       bool backend_sampling = true; // offload draft sampling to the backend (default: on)

       common_params_model mparams;

       llama_context * ctx_tgt = nullptr;
       llama_context * ctx_dft = nullptr;

       int32_t n_gpu_layers = -1; // number of layers to store in VRAM for the draft model (-1 - use default)

       ggml_type cache_type_k = GGML_TYPE_F16; // KV cache data type for the K
       ggml_type cache_type_v = GGML_TYPE_F16; // KV cache data type for the V

       common_cpu_params cpuparams;
       common_cpu_params cpuparams_batch;

       std::vector<ggml_backend_dev_t> devices; // devices to use for offloading

       std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;
   };

对应命令行在 ``common/arg.cpp:4139-4211``：``--spec-draft-n-max``、``--spec-draft-n-min``、
``--spec-draft-p-min``、``--spec-draft-p-split``、``--spec-draft-backend-sampling`` 等；
``--spec-type`` 与 ``-md/--model-draft`` 在 ``common/arg.cpp:4240-4265``。
注意 ``backend_sampling`` 默认打开，意味着草稿模型也算走 9.3 节的后端采样路径。

验证阶段还需要更大的输出上限。一条序列要在一次前向里输出 ``n_draft + 1`` 个位置的采样结果，
因此投机解码会向上下文申请：

.. code-block:: cpp
   :caption: common/speculative.cpp:2629-2638（节选）

   common_speculative_output_limits common_speculative_get_output_limits(
           int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
       const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
       const int64_t total   = (int64_t) n_parallel * per_seq;

       return {
           /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
           /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
       };
   }

调用方把它填进 ``n_outputs_max`` 与 ``n_outputs_max_per_seq`` （``examples/speculative-simple/speculative-simple.cpp:33-36``）。
这里的 ``n_draft`` 来自 ``common_speculative_n_max``：它遍历启用的类型，取各自配置里最大的草稿长度
（draft 模型取 ``draft.n_max``，n-gram 取 ``size_m`` 或各自上限，``common/speculative.cpp:2369-2403``）。
这正好接上 9.3 节后端采样的那条限制：每条序列一次逻辑 batch 内能产出的采样结果数有上限，
而验证一批 ``k`` 个草稿需要每条序列产出 ``k + 1`` 个位置的结果。

还有一个与 9.3 节呼应的接口：初始化草稿上下文时，代码把草稿上下文的 ``n_ctx`` 设成与目标上下文相同，
并把 ``ctx_other`` 指向目标上下文；如果是 MTP，则直接用目标模型创建一个 ``LLAMA_CONTEXT_TYPE_MTP`` 上下文，
不加载第二份权重：

.. code-block:: cpp
   :caption: common/speculative.cpp:2560-2612（节选）

   const bool has_draft = params.speculative.has_dft();
   const bool spec_mtp = std::find(params.speculative.types.begin(),
                                   params.speculative.types.end(),
                                   COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

   auto mparams = common_model_params_to_llama(params);
   auto cparams = common_context_params_to_llama(params);

   if (spec_mtp) {
       cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
   }

   // the draft context holds as many tokens per sequence as the target context
   cparams.n_ctx = llama_n_ctx(ctx_tgt);

   cparams.n_rs_seq  = 0;
   cparams.ctx_other = ctx_tgt;

   std::string model_path;
   if (has_draft) {
       model_path = params.speculative.draft.mparams.path;
       ...
       llama_model * model_dft = llama_model_load_from_file(params.model.path.c_str(), mparams);
       ...
       llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
       ...
   } else if (spec_mtp) {
       model_path = params.model.path;
       ...
       llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
       ...
   }

而带循环状态/附加头的模型类投机器需要目标模型为它们预留循环序列数，这就是
``common_params_speculative::need_n_rs_seq``：

.. code-block:: cpp
   :caption: common/common.h:394-400（节选）

   uint32_t need_n_rs_seq() const {
       bool needs_rs_seq = std::any_of(types.begin(), types.end(), [&](auto t) {
           return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 || t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
       });

       return needs_rs_seq ? draft.n_max : 0u;
   }

返回值会写进目标上下文的 ``n_rs_seq``，配合 9.3 节某个内存模块的 ``n_keep_tail``，
确保 MTP/EAGLE 草稿用到的循环状态在"部分接受"时能整段回滚。两节在这里接上了。

一次完整的草稿-验证循环
========================

看 ``speculative-simple`` 就足够理解完整流程。准备阶段先处理 prompt：目标模型与草稿模型都要把 prompt
（除最后一个 token 外）解码一遍，建立各自的 KV；最后一个 token 单独保留为 ``id_last``，
作为第一轮草稿的起点，并通过 ``common_speculative_process`` 让投机器看到这段 prompt
（``examples/speculative-simple/speculative-simple.cpp:123-150``）。每轮开始时，如果上下文只支持整段删除，
就先保存检查点：

.. code-block:: cpp
   :caption: examples/speculative-simple/speculative-simple.cpp:198-219（节选）

   if (draft.empty()) {
       // create a new draft
       ...
       common_speculative_begin(spec, seq_id, prompt_tgt);

       // save the checkpoints
       if (use_ckpt_tgt || use_ckpt_dft) {
           ckpt.update_tgt(...);
           ...
           if (use_ckpt_tgt) {
               ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
           }
       }

       // reset the draft context to the checkpoint before verification
       if (ctx_dft) {
           if (use_ckpt_dft) {
               ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
           }

           llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
       }
   } else {
       // we have a previous (partial) draft to reuse from checkpoint restoration
       if (use_ckpt_tgt) {
           GGML_ASSERT(!ckpt.empty());
       }
   }

真正起草发生在此之前：代码取 ``common_speculative_get_draft_params`` 填好 ``id_last``、位置与结果容器，
调用 ``common_speculative_draft(spec)`` （``examples/speculative-simple/speculative-simple.cpp:188-196``）。
拿到草稿后构造验证批次：

.. code-block:: cpp
   :caption: examples/speculative-simple/speculative-simple.cpp:221-240（节选）

   // always have a token to evaluate from before - id_last
   common_batch_clear(batch_tgt);
   common_batch_add  (batch_tgt, id_last, n_past++, { seq_id }, true);

   // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
   {
       for (size_t i = 0; i < draft.size(); ++i) {
           common_batch_add(batch_tgt, draft[i], n_past + i, { seq_id }, true);
       }

       llama_decode(ctx_tgt, batch_tgt);
   }

   // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
   if (!common_speculative_process(spec, batch_tgt)) {
       LOG_ERR("%s", "failed to process speculative batch\n");
       break;
   }

这里有几个值得注意的动作：

- 验证批次包含 ``id_last`` 加全部草稿 token，位置从 ``n_past`` 连续排到 ``n_past + k``，
  并且每个位置的 ``logits`` 都标成 ``true``，因为每个位置都可能成为采样点。
- ``n_past++`` 在加入 ``id_last`` 时就把位置推进了一位，所以草稿位置写成 ``n_past + i``；
  等接受结束再按实际接受数量推进。
- 目标模型解码成功后立刻调 ``common_speculative_process``，把同一个验证批次喂给草稿模型，
  让草稿模型的 KV 与目标模型对齐到"已确认 + 待定"的状态；草稿模型自己的采样在下一轮从正确位置继续。
- 采样调用 ``common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft)`` 不传下标，
  隐含使用 ``0..k`` 行：第 0 行对应 ``id_last`` 之后的预测，第 i 行对应第 i 个草稿位置的预测。
  返回列表至少含 1 个 token：前若干个是命中的草稿，最后一个要么是"全命中后多采的额外 token"，
  要么是"第一次不匹配时目标模型的修正 token"，所以接受数量是 ``ids.size() - 1``。

提交这轮结果分两种情况。如果目标上下文不支持部分移除（``use_ckpt_tgt``），
部分接受时要把上下文回滚到检查点，并把已经接受的 ids 当作下一轮的部分草稿继续验证：

.. code-block:: cpp
   :caption: examples/speculative-simple/speculative-simple.cpp:264-290（节选）

   // check for partial draft acceptance:
   // if the context doesn't support partial sequence removal, restore the checkpoint
   // and make the accepted tokens the new partial draft for the next iteration
   if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
       LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

       draft = std::move(ids);

       {
           ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

           llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
       }

       if (ctx_dft) {
           ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

           llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
       }

       prompt_tgt.resize(ckpt.n_tokens);
       smpl = std::move(smpl_save);

       n_past = (int) prompt_tgt.size();

       continue;
   }

这里 ``use_ckpt_tgt`` 由 ``common_context_can_seq_rm`` 的返回值决定：
普通 KV Cache 返回 ``PARTIAL``，可任意区间删除；循环/混合架构返回 ``FULL``，
只能整段移除，此时就退回检查点方案（``examples/speculative-simple/speculative-simple.cpp:69-74``）。
注意循环体开头还保存了采样器副本 ``smpl_save``；恢复检查点时采样器状态也要一起回滚，
否则被拒绝位置的重复惩罚等历史会留在采样器里，导致输出分布偏移。

支持部分移除时，正常路径直接提交接受结果并清理多余 KV：

.. code-block:: cpp
   :caption: examples/speculative-simple/speculative-simple.cpp:292-337（节选）

   common_speculative_accept(spec, seq_id, ids.size() - 1);

   // full acceptance: consume the draft and commit accepted tokens
   n_past    += ids.size() - 1;
   n_drafted += n_draft; // note: we ignore the discarded small drafts
   n_accept  += ids.size() - 1;
   n_predict += ids.size();

   // process the accepted tokens and update contexts
   ...
   for (size_t i = 0; i < ids.size(); ++i) {
       prompt_tgt.push_back(id_last);

       id_last = ids[i];

       if (llama_vocab_is_eog(vocab, id_last)) {
           has_eos = true;
           break;
       }

       const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

       ...
   }

   // clear the draft since it has been consumed
   draft.clear();

   {
       LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

       llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);

       if (ctx_dft) {
           llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
       }
   }

被拒绝的草稿 token 已经写进了目标模型和草稿模型的 KV，必须用
``llama_memory_seq_rm(..., n_past, -1)`` 从确认位置之后一直删到末尾。
``n_predict += ids.size()`` 则补偿了"多出来的 token 也消耗生成预算"，配合循环条件控制总长度。
每轮结束还会打印本轮接受了多少个草稿、最后确认的目标 token 是谁（``examples/speculative-simple/speculative-simple.cpp:324``）。
循环结束时打印整体统计：接受草稿数、接受率、平均接受长度以及各位置的接受成功率
（``examples/speculative-simple/speculative-simple.cpp:344-366``）。

草稿从哪来：draft_simple 与 n-gram
====================================

``draft-simple`` 是最标准的"小模型草稿"实现。构造函数里做三件关键的事：
把草稿批次大小设成草稿上下文的 ``n_batch``；为每条序列建一个很窄的草稿采样器（只做 top-k=10），
符合"草稿只要够快够合理，不需要高质量"的定位；检查词表与序列数是否兼容：

.. code-block:: cpp
   :caption: common/speculative.cpp:226-251（节选）

   smpls.resize(n_seq);
   for (auto & smpl : smpls) {
       common_params_sampling params;
       params.no_perf = false;
       params.top_k = 10;
       params.samplers = {
           COMMON_SAMPLER_TYPE_TOP_K,
       };

       smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
   }

   const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
   SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

   if (!vocab_cmpt) {
       SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

       throw std::runtime_error("draft model vocab type must match target model to use speculation");
   }

   if (n_seq != llama_n_seq_max(ctx_dft)) {
       SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

       throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
   }

词表兼容是硬要求：如果草稿模型与目标模型的分词不落在同一套词表上，草稿 token 在目标模型里含义不同，
验证无从谈起。序列数也必须匹配，因为 ``draft_simple`` 为每条序列预先分配了一个草稿采样器。

``process`` 则负责把目标模型的验证结果同步回草稿模型：复制目标 batch、清空 ``logits`` 指针，
再用草稿模型解码，只更新 KV 而不需要草稿模型输出：

.. code-block:: cpp
   :caption: common/speculative.cpp:262-277（节选）

   bool process(const llama_batch & batch) override {
       auto * ctx_dft = params.ctx_dft;

       llama_batch batch_dft = batch;
       batch_dft.logits = nullptr;

       const int ret = llama_decode(ctx_dft, batch_dft);

       if (ret != 0) {
           SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

           return false;
       }

       return true;
   }

起草时，草稿模型先把每条还在 drafting 的序列的 ``id_last`` 放进 batch 解码一次，
得到第一批候选，然后循环采样：如果最高概率候选低于 ``p_min``，终止这条序列的起草；
如果达到 ``n_max`` 或序列自己的 ``dp.n_max``，也停止；否则接受该草稿并加进下一轮草稿 batch，
继续预测下一个 token：

.. code-block:: cpp
   :caption: common/speculative.cpp:333-373（节选）

   // add drafted token for each sequence
   const llama_token id = cur_p->data[0].id;

   // only collect very high-confidence draft tokens
   if (cur_p->data[0].p < params.p_min) {
       drafting[seq_id] = false;
       n_drafting--;

       continue;
   }

   common_sampler_accept(smpl, id, true);

   auto & dp = dparams.at(seq_id);
   auto & result = *dp.result;

   result.push_back(id);

   if ((params.n_max <= (int) result.size()) ||
       (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
       drafting[seq_id] = false;
       n_drafting--;
       continue;
   }

   common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
   ...
   // evaluate the drafted tokens on the draft model
   ret = llama_decode(ctx_dft, batch);
   ...
   ++i;

起草结束后，短于 ``n_min`` 的草稿会被清空（``common/speculative.cpp:375-383``），
避免收益不够覆盖验证开销。注意这里草稿模型自己的采样器也随候选逐步 ``accept``，
与目标模型一样，它的采样状态需要和草稿文本保持一致。

除了草稿模型，llama.cpp 还内置了五种不额外加载模型的 n-gram 投机器：

- ``ngram_simple`` ：在当前提示文本里找与结尾匹配的 n-gram，直接把后续片段当草稿
  （``common/speculative.cpp:1804-1847``，核心调用 ``common_ngram_simple_draft`` 在第 1840 行）。
- ``ngram_map_k`` / ``ngram_map_k4v`` ：用哈希表统计历史 n-gram 映射，
  按 ``min_hits`` 阈值决定是否启用，``key_only`` 控制键值压缩方式（``common/speculative.cpp:1849-1880``）。
- ``ngram_mod`` ：在模组/结构化输出场景常用，带占用重置与动态回退（``common/speculative.cpp:1903`` 起）。
- ``ngram_cache`` ：静态与动态两种缓存，静态来自提示文本，动态来自生成过程；
  ``draft`` 直接调用 ``common_ngram_cache_draft`` 查缓存得到候选（``common/speculative.cpp:2182-2191``），
  常配合 ``examples/lookup`` 做"查表式投机"。

这些 n-gram 方案零权重开销、零显存开销，适合重复性强的文本（代码、模板、长上下文问答），
但在自然语言开放生成上命中率低，草稿会很快被拒绝。
再往上走是"模型自带草稿头"的一类：``draft-mtp`` 用目标模型创建 MTP 上下文，
不加载第二份完整模型（``common/speculative.cpp:2568-2570``、``2600-2611``）；
``draft-eagle3``、``draft-dflash``、``draft-dspark`` 各自实现 ``process``/``draft`` 生命周期方法
（分别在 ``common/speculative.cpp:426``、``910``、``1364``、``1804`` 起）。

什么时候值得开，怎么调
======================

投机解码不是"开了就快"的开关，它的收益完全取决于草稿质量与模型大小比。可以按下面的顺序判断与调参：

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - 观察/问题
     - 含义与调整
   * - 接受率（``n_accept / n_drafted``）
     - 低于三四成说明草稿质量差或任务太难；先换更匹配的草稿模型（同族、同训练数据）或改用 n-gram
   * - 每位置接受分布
     - 统计会打印各位置的接受率，通常越靠后越低；把 ``n_max`` 降到接受率明显下降前的长度
   * - 草稿太短（``n_min``）
     - 草稿经常只出 1 个 token 时验证不划算，提高 ``n_min`` 或调整 ``p_min`` 过滤低置信草稿
   * - 目标模型太忙
     - 大并发下批量已喂满算力，验证 k+1 个 token 不再"免费"；投机的主要收益在单序列/低并发
   * - 显存/内存不够
     - 草稿模型额外占一份权重与 KV，且草稿上下文长度与目标一致（``n_ctx = llama_n_ctx(ctx_tgt)``）；
       可以给草稿单独设 GPU 层数、用更小/量化的草稿，或给草稿配低精度 KV
   * - 混合/循环架构回滚异常
     - 检查是否触发了 ``use_ckpt_tgt`` 检查点路径、MTP/EAGLE 是否让目标预留了 ``need_n_rs_seq``
   * - 不知道选哪种
     - 有现成同族小模型用 ``-md`` + ``--spec-type draft-simple``；没有小模型先试 ``--spec-default`` 的 n-gram 路线

为什么高并发下收益会变小？用 9.3 节的模型就能解释：单序列时权重带宽是瓶颈，验证 k+1 个 token 的耗时
与 1 个 token 几乎一样，所以"多算几个"很划算；但在多序列批量下，权重读取已经分摊到很多序列上，
矩阵乘从 GEMV 变成 GEMM，计算单元开始成为瓶颈，这时把验证批次扩大到 ``n_parallel × (k+1)``
会让目标模型每步的计算量真正按 token 数增长。同时草稿模型还要抢一份计算和显存。
因此服务端通常是在低并发、延迟敏感的请求上开投机，高并发时靠批处理提吞吐——这两节讲的是同一条
"搬运 vs 计算"曲线的两端。

另一个边界是"无损性"的适用条件。接受规则的前提是草稿 token 用的是目标模型同一套 tokenizer 与词表，
且采样器状态被正确推进。如果草稿模型词表不兼容，初始化时就会报错；
如果换了采样配置却忘了同步草稿模型的采样参数，接受率会掉得很快。
基于经典拒绝采样的例子和统一路径的逐位采样虽然接受率不同，但都保持了目标分布；
前提是接受/修正逻辑写对——这也是为什么统一接口把 ``sample_and_accept_n`` 收拢到公共代码里，
而不是每个示例各写一份。

小结
====

这一节围绕"用便宜草稿换目标模型一次前向多出几个 token"展开。贪心验证逐位比较直到不匹配，
随机验证用接受概率与残差分布（经典算法）或者直接让目标采样器逐位采样并比较（llama.cpp 统一路径）来保持无损；
期望产出是截断几何级数 ``(1-α^{k+1})/(1-α)``，加速比还要除以草稿成本 ``1+kr``。
实现上，``common_speculative`` 用一组函数统一了草稿小模型、n-gram 系列以及 MTP/EAGLE 等结构，
``speculative-simple`` 展示了从批量验证、部分接受到 KV 回滚的完整循环，
输出上限、尾部保护与后端采样分别接到 9.2、9.3 节的约束上。

到这里，优化手段（内存映射、Flash Attention、批量解码、投机解码）已经讲完。最后留一个问题：
这些手段到底有没有效、快了还是慢了、快了多少？下一节讲 llama.cpp 的计时与性能评估接口，
以及怎样设计一组能说明问题的基准测试。
