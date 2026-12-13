.. _chapter-06-kv-cache:

============
KV Cache
============

.. note::

   本节学习目标：理解 KV Cache 的张量布局与"格子"元数据、缓存槽位如何查找与复用、多序列与
   滑动窗口如何共享同一块缓存，以及为什么"上下文长度"这个参数最终会变成实打实的显存占用。

上一节结束时，prompt 已经变成一串 token id。模型本可以每生成一个 token 就把整个前文重算一遍，
但它没有——它把每一层已经算好的 Key 与 Value 存了下来。这个"存"的动作，就是 KV Cache。

先用一个数字感受它为什么重要。假设一个 32 层、8 个 KV 头、头维度 128 的 8B 模型，上下文 8192：

.. code-block:: text

   每个 token 每层的 K 或 V 元素数 = 8 头 × 128 = 1024
   F16 下每 token 每层占用     = 1024 × 2 字节 × 2（K 和 V）= 4 KiB
   全模型每 token 占用         = 4 KiB × 32 层 = 128 KiB
   8192 token 的 KV Cache      = 128 KiB × 8192 ≈ 1 GiB

1 GiB 只是缓存，还不含权重。如果每步都重算前文，计算量会随上下文长度平方增长；有了缓存，每步
只需算新 token 的 K/V 并与历史做注意力。**这就是自回归推理能从"不可用"变成"可用"的原因。**

缓存长什么样：每层两个三维张量
==================================

KV Cache 的主体在 ``llama_kv_cache`` 的构造函数里创建
（`src/llama-kv-cache.cpp:66 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L66>`__ ）：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:210-250（节选）

   const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
   const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

   ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
   ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

   has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
   has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

   for (uint32_t s = 0; s < n_stream; ++s) {
       k_stream.push_back(ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]));
       v_stream.push_back(ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]));
   }

三个维度分别是：

- 第 0 维 ``n_embd_k_gqa`` ：所有 KV 头拼起来的宽度。GQA 下它等于 ``n_head_kv × n_embd_head_k`` ，
  而不是 ``n_head × n_embd_head_k`` ——这就是 GQA 省显存的直接来源。
- 第 1 维 ``kv_size`` ：能放多少个 token，数值来自上下文的 ``n_ctx_seq``。
- 第 2 维 ``n_stream`` ：缓存被切成几个"流"。单序列时是 1，多序列时等于 ``n_seq_max``。

注意 ``k_stream`` / ``v_stream`` 只是**视图**，不复制数据。它们的用途是让多序列可以各自持有一段
连续区间，同时底层仍是一整块缓冲区，便于按后端设备分配与迁移。

设备选择很直接：开了 ``offload_kqv`` 就跟着层所在设备走，否则留在 CPU
（`src/llama-kv-cache.cpp:215-222 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L215>`__ ）：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:215-222（节选）

   ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
   if (offload) {
       auto * dev = model.dev_layer(il);
       buft = ggml_backend_dev_buffer_type(dev);
       dev_name = ggml_backend_dev_name(dev);
   }

这解释了一个常见现象：``-ngl`` 把层放到 GPU 后，KV Cache 也自动跟过去；如果显存不够，可以
单独用 ``--no-kv-offload`` 把缓存留在内存，代价是每层注意力都要跨 PCIe 读 K/V。

每个 token 一个格子
======================

光有张量还不够，还得知道"第几个位置有数据、属于哪个序列"。这部分信息不在 K/V 张量里，而在
``llama_kv_cells`` 中：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:143-156（节选）

   v_cells.resize(n_stream);
   for (uint32_t s = 0; s < n_stream; ++s) {
       v_cells[s].resize(kv_size);
   }

   // by default, all sequence ids are mapped to the 0th stream
   seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

   if (n_stream > 1) {
       seq_to_stream.resize(n_stream, 0);
       for (uint32_t s = 0; s < n_stream; ++s) {
           seq_to_stream[s] = s;
       }
   }

``v_cells[s][i]`` 记录第 ``s`` 个流中第 ``i`` 个格子：是否为空、位置是多少、被哪些序列引用。
K/V 张量只负责"数据"，cells 负责"元数据"。**两者分离** 是 KV Cache 能做删除、复制、移位、序列
共享的前提。

槽位查找是缓存的第一个核心算法，在
`src/llama-kv-cache.cpp:899 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L899>`__ ：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:1002-1070（节选）

   uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

   // if we have enough unused cells before the current head ->
   //   better to start searching from the beginning of the cache, hoping to fill it
   if (head_cur > cells.get_used() + 2*n_tokens) {
       head_cur = 0;
   }
   // ...
   bool can_use = cells.is_empty(idx);
   if (!can_use && cells.seq_count(idx) == 1) {
       const llama_pos pos_cell = cells.pos_get(idx);
       const llama_seq_id seq_id_cell = cells.seq_get(idx);
       if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
           can_use = true;
       }
   }

这里有三层策略：

1. **环形扫描**。``v_heads`` 记住每个流上次写到哪里，从那里往后找空位，避免每次从头扫描。
2. **回绕优化**。如果 head 前面有大量空位，就主动回到 0，先把前面的洞填满，减少缓存碎片。
3. **SWA 复用**。滑动窗口外的旧格子即使被占，也可以安全覆盖——因为注意力本来就不会看那么远。

``cont`` 参数决定"是否要求连续"：prefill 时希望一批 token 落在连续格子里，注意力掩码更简单、
kernel 更快；不要求连续时则逐格找，能塞得更满
（`src/llama-kv-cache.cpp:1064-1079 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L1064>`__ ）。

写入：先改元数据，再写张量
==============================

找到槽位后，``apply_ubatch`` 负责更新 cells
（`src/llama-kv-cache.cpp:1098 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L1098>`__ ）：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:1117-1157（节选）

   auto & cells = v_cells[sinfo.strm[s]];
   const auto idx = sinfo.idxs[s][ii];

   if (!cells.is_empty(idx)) {
       const llama_seq_id seq_id = cells.seq_get(idx);
       const llama_pos    pos    = cells.pos_get(idx);
       seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
       cells.rm(idx);
   }

   cells.pos_set(idx, ubatch.pos[i]);

   if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
       llama_kv_cell_ext ext;
       if (ubatch.is_pos_2d()) {
           ext.x = ubatch.pos[i + ubatch.n_tokens*2];
           ext.y = ubatch.pos[i + ubatch.n_tokens];
       }
       if (ubatch.token) {
           ext.tok = ubatch.token[i];
       }
       cells.ext_set(idx, ext);
   }

   for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
       cells.seq_add(idx, ubatch.seq_id[i][s]);
   }

注意那个 ``llama_kv_cell_ext`` ：除了位置，格子还可能记录 token id 与二维位置（M-RoPE 的图像
坐标）。这些扩展信息用于多模态与 n-gram embedding，不是每个模型都需要，所以按需存储。

真正的 K/V 数据写入发生在计算图里，而不是这里。``apply_ubatch`` 只"占位"，随后构图时
``cpy_k`` / ``cpy_v`` 把当前 token 的 K/V 写进对应格子：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:1332-1351（节选）

   // we can merge dims 0 and 1
   k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

   if (n_stream > 1) {
       k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
   }

   // store the current K values into the cache
   return ggml_set_rows(ctx, k, k_cur, k_idxs);

``ggml_set_rows`` 是"按行散射写"：``k_idxs`` 里每个元素给出目标行号，``k_cur`` 的每一行写到对应
位置。这个算子把"写缓存"变成计算图里的一个普通节点，于是它能被后端调度、能和注意力融合，甚至
能直接写进量化缓存。

V 的处理多一个分支：不用 Flash Attention 时，V 以转置形式存储，以适配传统注意力的内存访问模式；
开 FA 后则保持与 K 相同的布局：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:1372-1376（节选）

   // take this branch when FA is enabled (the V cache is not transposed)
   if (!v_trans) {
       v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);
   }

构造函数里的 ``v_trans`` 参数就是 ``!cparams.flash_attn`` 。这解释了一个容易困惑的现象：**同一个
模型，开不开 FA，KV Cache 的内存布局不同**，所以不能把两种模式下的 session 文件混用。

读出：视图 + 掩码
====================

注意力需要的是"当前 token 对所有历史 token 的 K/V 视图"。``get_k`` / ``get_v`` 返回的正是视图：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:1279-1284（节选）

   return ggml_view_4d(ctx, k,
           hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
           ggml_row_size(k->type, hparams.n_embd_head_k(il)),
           ggml_row_size(k->type, n_embd_k_gqa),
           ggml_row_size(k->type, n_embd_k_gqa*kv_size),
           ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);

四个维度是"头维度 × KV 头数 × 历史长度 × 流数"。``n_kv`` 不是直接用 ``kv_size`` ，而是按实际
使用量并向上取整：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:1251-1262（节选）

   const uint32_t n_pad_cur = std::max(n_pad, 256u);
   for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
       const auto & cells = v_cells[sinfo.strm[s]];
       result = std::max(std::min(cells.size(), std::max(n_pad_cur, GGML_PAD(cells.used_max_p1(), n_pad_cur))), result);
   }

为什么要取整到 256？因为计算图的形状必须稳定，才能复用图与内存规划；同时注意力 kernel 对
长度对齐后的形状通常有更好的分块效率。**用一点"可能浪费"换"每步都能复用同一张图"**，这是
decode 阶段非常划算的交易。

有了 K/V 视图，还需要一个掩码告诉注意力"哪些位置可见"。这个掩码由 ``set_input_kq_mask``
逐元素填充（`src/llama-kv-cache.cpp:1743 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L1743>`__ ），
它同时处理三件事：

- **因果掩码**：当前 token 不能看未来
- **空位掩码**：未使用的格子置为不可见
- **SWA 掩码**：滑动窗口外的位置置为不可见

.. code-block:: cpp
   :caption: set_input_kq_mask 的参数打包（src/llama-kv-cache.cpp:1758-1768 节选）

   const args_set_input_kq_mask args = {
       /*.hparams          =*/ hparams,
       /*.ubatch           =*/ ubatch,
       /*.v_cells          =*/ v_cells,
       /*.seq_to_stream    =*/ seq_to_stream,
       /*.n_swa            =*/ n_swa,
       /*.swa_type         =*/ swa_type,
       /*.n_kv             =*/ n_kv,
       /*.n_stream         =*/ n_stream,
       /*.n_tps            =*/ n_tps,
   };

掩码是一个 ``[n_kv, n_tokens, 1, n_stream]`` 的浮点张量，值是 ``0`` 或负无穷（或一个很大的负数）。
它每步都要重新填充，是 CPU 侧不可忽略的开销；这也是为什么代码对 ``F16`` 掩码单独做了一条路径
（`src/llama-kv-cache.cpp:1770-1774 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L1770>`__ ）。

多序列与统一缓存
====================

``n_stream`` 的取值有两种模式：

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - 模式
     - ``n_stream``
     - 行为
   * - 分序列（默认）
     - ``n_seq_max``
     - 每个序列独占一段缓存，互不干扰，但总容量要乘以序列数
   * - 统一（``--kv-unified``）
     - 1
     - 所有序列共享一段缓存，按需占格，显存利用率高，但需要更复杂的掩码

统一模式的实现线索就在 ``seq_to_stream`` ：默认所有 ``seq_id`` 都映射到流 0
（`src/llama-kv-cache.cpp:148-149 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L148>`__ ）。
此时 ``find_slot`` 会为不同序列在同一片格子里找空位，掩码负责把不同序列隔开。

``llama_context`` 里的 ``n_ctx`` 与 ``n_ctx_seq`` 关系也随之不同：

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

所以 ``-c 8192 -np 4`` 在非统一模式下，每个序列只有 2048 个位置；很多"上下文突然变短"的
困惑都来自这里。

上下文的生命周期操作
========================

KV Cache 不只是"写和读"，还要支持会话管理。``llama_memory_i`` 接口
（`src/llama-memory.h:110 <file:///home/gzz/source/llama.cpp/src/llama-memory.h#L110>`__ ）定义了五个操作：

.. list-table::
   :header-rows: 1
   :widths: 20 24 56

   * - 操作
     - 语义
     - 典型用途
   * - ``seq_rm``
     - 删除某序列的某个位置区间
     - 回滚到某个检查点
   * - ``seq_cp``
     - 把一段位置复制给另一个序列
     - 分支生成、beam search
   * - ``seq_keep``
     - 只保留某序列，其余清空
     - 多会话切换
   * - ``seq_add``
     - 平移某序列的位置
     - 上下文移位（context shift）
   * - ``seq_div``
     - 把位置按比例缩小
     - 压缩历史、RoPE 重标定

这些操作只改元数据，不改 K/V 数据——除了 ``seq_add`` 会触发一次"RoPE 重算"。原因很微妙：位置
变了，但 K 向量里已经编码了旧位置的旋转信息，必须重新旋转。这段逻辑在 ``build_rope_shift``
（`src/llama-kv-cache.cpp:1963 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L1963>`__ ）。

状态的保存与恢复也在这里实现。``state_write`` 不是简单地把整个 K/V 张量倒出来，而是只导出
非空格子，并按连续区间合并：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:2104-2160（节选）

   for (uint32_t s = 0; s < n_stream; ++s) {
       cell_ranges_t cr { s, {} };
       uint32_t cell_count = 0;
       // ... 扫描 cells，收集 [begin, end) 区间
       io.write(&cell_count, sizeof(cell_count));
       if (cell_count == 0) {
           continue;
       }
       state_write_meta(io, cr, seq_id);
       state_write_data(io, cr);
   }

只写有效格子，session 文件就小得多；按区间写，又避免了逐格系统调用。恢复时反过来，先按区间
找位置，再读数据（`src/llama-kv-cache.cpp:2168 <file:///home/gzz/source/llama.cpp/src/llama-kv-cache.cpp#L2168>`__ ）。

几个容易踩的坑
==================

- **把 ``n_ctx`` 当成免费参数**。它线性决定 KV Cache 大小；8K 到 32K 是 4 倍显存，往往直接决定
  模型能不能跑。
- **以为 KV Cache 只存 K 和 V**。每层还有 cells 元数据与（可选）扩展信息，多序列下还有掩码缓冲。
- **混用不同 FA 模式的 session**。V 的转置布局不同，恢复后数值会错，且不一定报错。
- **在统一缓存下假设序列互不影响**。共享格子意味着掩码必须正确；自己改 ``seq_id`` 很容易串台。
- **频繁 ``seq_rm`` 后不做整理**。删除会留下空洞，连续大块越来越少，prefill 可能找不到连续槽位，
  触发 ``return 1`` （详见下一节）。
- **忽略 SWA 的覆盖语义**。滑动窗口外的格子会被复用，读旧数据得到的是"已被覆盖"的内容，这不是
  缓存损坏。

小结
============

- KV Cache 是每层一对三维张量 ``[n_embd_k_gqa, kv_size, n_stream]`` ，GQA 直接减少第 0 维
- cells 保存位置、序列、扩展信息，与 K/V 数据分离，支撑删除/复制/移位
- 槽位查找用环形 head + 回绕 + SWA 复用；连续槽位让掩码与 kernel 更简单
- 写入通过计算图里的 ``ggml_set_rows`` 完成，V 的布局随 Flash Attention 开关而变
- 掩码同时编码因果、空位与 SWA 三种约束，长度按 256 对齐以复用计算图
- ``--kv-unified`` 用共享格子换显存利用率；非统一模式下每个序列的上下文会被均分

缓存准备好了，但一次 decode 可能带来成百上千个 token。它们如何被组织、切分、排队进入这张缓存？
下一节从 ``llama_context`` 与 ``llama_batch`` 讲起。
