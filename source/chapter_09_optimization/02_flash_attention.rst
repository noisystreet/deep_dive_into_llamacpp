.. _chapter-09-flash-attention:

====================
Flash Attention
====================

.. note::

   本节学习目标：理解 Flash Attention 在 llama.cpp 里究竟替换了哪一步计算、省掉了哪一块内存。读完应该能解释：
   标准注意力为什么必须把 ``n_kv × n_tokens`` 的分数矩阵写进内存；在线 softmax 如何在不落地整个矩阵的情况下
   得到精确结果；CPU 后端为什么要为"预填充"和"逐 token 解码"写两条并行的切分路径；以及哪些情况下
   ``--flash-attn`` 会被迫关闭或被迫打开。

上一节算的是"内存怎么放"。这一节算"内存为什么要放那么多"。

注意力机制的公式很短： ``softmax(Q·Kᵀ / √d) · V`` 。短到让人忘了它的中间结果是多大。对一个 32 层、
32 个注意力头的模型，上下文长度 8192、一次预填充 512 个 token，那个分数矩阵是
``8192 × 512 × 32`` 个浮点数，正好 512 MB——而且它只是 **一层** 的临时结果。如果再加上计算这个矩阵时要
写一遍、读一遍，softmax 再写一遍、读一遍，这几遍显存流量就超过了 KV Cache 本身。

Flash Attention 干的事，就是 **不把这个矩阵完整地放进内存** 。它用的是分块计算加在线 softmax，结果与标准
实现数学上等价（在浮点舍入意义上），内存却从"与 n_kv 成正比"降到"与块大小成正比"。

标准注意力的三个浪费
======================

先看看没有 Flash Attention 时，图里长什么样。打开注意力构建函数，``else`` 分支就是经典路径：

.. code-block:: cpp
   :caption: src/llama-graph.cpp:2606-2652（节选）

   } else {
       ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
       cb(kq, "kq", il);
       ...
       ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
       ...
       kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
       ggml_soft_max_add_sinks(kq, sinks);
       cb(kq, "kq_soft_max", il);
       ...
       ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
       cb(kqv, "kqv", il);
       ...
   }

四个算子、一条链：``mul_mat`` 算 ``KᵀQ`` ，``scale`` / ``tanh`` （某些模型）调 logits，
``soft_max_ext`` 做带掩码的归一化，再 ``mul_mat`` 乘 ``V`` 。每一步的输入输出都是完整的张量：

.. list-table::
   :header-rows: 1
   :widths: 22 26 52

   * - 浪费
     - 表现
     - 代价
   * - 中间矩阵落地
     - ``kq`` 形状是 ``n_kv × n_tokens × n_head``
     - 显存/内存与序列长度成平方关系
   * - 多趟读写
     - 写 ``kq`` → 读 ``kq`` 做 softmax → 写 ``kq`` → 读 ``kq`` 乘 V
     - 带宽受限的阶段反复走内存
   * - 全局归一化
     - softmax 需要整行最大值与整行和
     - 必须等整行算完才能开始乘 V

第一项最容易量化。``kq`` 的元素个数是 ``n_kv × n_tokens × n_head`` ：长度翻倍，激活峰值翻四倍。这就是
为什么不开 Flash Attention 时，长上下文往往不是被权重压垮，而是被计算缓冲区压垮——第 9.1 节里
``sched_reserve`` 预留的那块内存会直接报"failed to allocate compute pp buffers"。

后两项则是硬件特性决定的：GPU 的算力增长速度远快于显存带宽，中间结果多读写一遍，算力就在等带宽。Flash
Attention 的核心动机恰恰是"把矩阵乘法拆成块，让每块的结果只留在寄存器或片上存储里，不回到显存"。

但在 CPU 上情况有一点不同。CPU 没有大片片上 SRAM，缓存层级也浅得多，所以 llama.cpp 的 CPU 实现并没有
照搬 GPU 的 tile 化方案，而是走了另一条路线——这一点留到第四节再讲。

一个算子代替一个子图
======================

启用 Flash Attention 后，上面那条四算子链被 **一个算子** 替换：

.. code-block:: cpp
   :caption: src/llama-graph.cpp:2564-2586（节选）

   const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
   if (use_flash_attn) {
       GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

       if (v_trans) {
           v = ggml_transpose(ctx0, v);
       }

       // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
       if (k->type == GGML_TYPE_F32) {
           k = ggml_cast(ctx0, k, GGML_TYPE_F16);
       }

       if (v->type == GGML_TYPE_F32) {
           v = ggml_cast(ctx0, v, GGML_TYPE_F16);
       }

       cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                 hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
       res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il});

       ggml_flash_attn_ext_add_sinks(cur, sinks);
       ggml_flash_attn_ext_set_prec (cur, GGML_PREC_F32);

``ggml_flash_attn_ext`` 的接口定义把张量布局写得一清二楚：

.. code-block:: cpp
   :caption: ggml/include/ggml.h:2422-2440（节选）

   // q:    [n_embd_k, n_batch, n_head,    ne3 ]
   // k:    [n_embd_k, n_kv,    n_head_kv, ne3 ]
   // v:    [n_embd_v, n_kv,    n_head_kv, ne3 ] !! not transposed !!
   // mask: [n_kv,     n_batch, ne32,      ne33]
   // res:  [n_embd_v, n_head,  n_batch,   ne3 ] !! permuted !!
   //
   // broadcast:
   //   n_head % n_head_kv == 0
   //   n_head % ne32      == 0
   //   ne3    % ne33      == 0
   //
   GGML_API struct ggml_tensor * ggml_flash_attn_ext(
           struct ggml_context * ctx,
           struct ggml_tensor  * q,
           struct ggml_tensor  * k,
           struct ggml_tensor  * v,
           struct ggml_tensor  * mask,
           float                 scale,
           float                 max_bias,
           float                 logit_softcap);

把三个标量参数对比一下普通实现就懂了：

- ``scale`` 就是 ``1/√d`` ，对应非 FA 路径里单独的一个 ``ggml_scale`` 节点
- ``max_bias`` 对应 ALiBi 的斜率参数，非 FA 路径里由 ``soft_max_ext`` 接收
- ``logit_softcap`` 对应 Gemma 2 等模型在 softmax 前套的 ``tanh`` 软截断，非 FA 路径里是两个 ``scale``
  夹一个 ``tanh``

**融合的意义不只是少几个节点** ：``softmax`` 的中间结果不必离开计算内核，mask 也能在读取 K 的循环里顺手
加上，不需要先广播成一个大张量。

还有几处配套改动值得注意。第一， **掩码类型变了** ：只要启用 Flash Attention，掩码就建成 FP16 而不是
FP32（``src/llama-graph.cpp:2680`` 处的注释写着 "flash attention requires an f16 mask"，带 KV cache
的路径在 ``974`` 行有同样的判断）。第二， **V 必须是未转置的形状** ，如果发现 ``v_trans`` 成立就先转置
回来；K/V 如果还是 FP32，要显式 ``ggml_cast`` 成 FP16——因为 FA 内核的内层循环只处理 FP16（或量化）的
键值，FP32 留给"非 FA 兜底路径"。第三，``set_prec(GGML_PREC_F32)`` 指定累加用 FP32：K·Q 的点积、指数
求和、V 的加权累加都在 FP32 里做，只有在乘 Y 的路径上允许 FP16——这是"精度不能省的地方绝不省"。

源码里还多了一行 ``res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il})`` ，它把"这个节点是融合后的
注意力"登记到图结果里。这不是计算必需的信息，而是给上层用的——比如统计时把 FA 算子单独计数，或者让
MTP/后端了解某段图里有融合算子。 **这类附加记录往往在排查"到底走了哪条路径"时最有用** 。

在线 softmax：不落地整个矩阵怎么算
======================================

这是 Flash Attention 的理论核心，也是整套实现里唯一需要一点推导的地方。先看目标：

.. math::

   \text{out} = \frac{\sum_j \exp(s_j - m) v_j}{\sum_j \exp(s_j - m)}

其中 :math:`s_j = q \cdot k_j / \sqrt{d}` ， :math:`m = \max_j s_j` 。分母与最大值这两个量，按定义都要
遍历完整一行才能知道。若非要等整行算完才能写结果，那动态规划就做不了——只能先把整行存下来。

在线 softmax 的突破口是： **指数函数满足** :math:`\exp(a) = \exp(a - m)\exp(m)` ，所以把某个旧的最大值
换成新的最大值，只需要乘一个因子。于是可以逐块处理：每处理一个块，维护三个量——当前看到的局部最大值
:math:`M` 、按 :math:`M` 归一化后的指数和 :math:`S` 、以及同样归一化过的加权输出
:math:`\text{VKQ}` 。新块进来后，若出现了更大的 :math:`s` ，就把旧的三者统一乘
:math:`\exp(M_{\text{old}} - M_{\text{new}})` ，再累加新块的结果。

CPU 实现把这三个量写成了三个标量/数组：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:8574-8586（节选）

   float S = 0.0f;      // sum
   float M = -INFINITY; // maximum KQ value

   float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
   float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
   ggml_fp16_t * VKQ16 = (ggml_fp16_t *) (VKQ32 + 1*DV); // (temporary) FP16 VKQ accumulator
   ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

   if (v->type == GGML_TYPE_F16) {
       memset(VKQ16, 0, DV*sizeof(ggml_fp16_t));
   } else {
       memset(VKQ32, 0, DV*sizeof(float));
   }

注意这里的内存布局是"每个线程一块私有工作区"，大小固定为 ``DK + 2*DV`` 个 float 再加一个缓存行对齐的
填充（``CACHE_LINE_SIZE_F32`` ，防止不同线程的工作区共享缓存行产生伪共享）。这块内存 **与 n_kv 无关** ，
这就是 Flash Attention 省内存的直接来源。

内层循环的更新逻辑是整套算法的全部：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:8614-8669（节选）

   kq_vec_dot(DK, &s, 0, k_data, 0, Q_q, 0, 1);

   s = s*scale; // scale KQ value

   if (logit_softcap != 0.0f) {
       s = logit_softcap*tanhf(s);
   }

   s += mv; // apply mask

   const float Mold = M;

   float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
   float vs = 1.0f; // post-softmax KQ value, expf(s - M)

   const char * v_data = ((const char *) v->data + (ic*nbv1 + iv2*nbv2 + iv3*nbv3));

   if (v->type == GGML_TYPE_F16) {
       if (s > M) {
           // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
           M = s;
           ms = expf(Mold - M);

           // V = V*expf(Mold - M)
           ggml_vec_scale_f16(DV, VKQ16, ms);
       } else {
           // no new maximum, ms == 1.0f, vs != 1.0f
           vs = expf(s - M);
       }

       // V += v*expf(s - M)
       ggml_vec_mad_f16(DV, VKQ16, (const ggml_fp16_t *) v_data, vs);
   } else {
       ...
   }

   S = S*ms + vs; // scale and increment sum with partial sum

逐行读：

- ``s`` 是当前 token 的分数，先乘 ``scale``，过 ``logit_softcap`` 的 ``tanh`` ，最后 **加上掩码**
- ``mv`` 来自 F16 掩码张量，被遮住的位置是 ``-INFINITY`` ，循环开头直接 ``continue`` 跳过（省掉一次点积
  与一次累加）
- 如果 ``s > M``，说明遇到了新最大值：更新 ``M`` ，并用 ``expf(Mold - M)`` 把已有累加器整体 **缩小**
- 如果 ``s <= M``，只需算出 ``vs = expf(s - M)`` ，它是一个小于 1 的数
- 最后用一次向量乘加（``ggml_vec_mad`` ）把 ``v`` 按权重累进累加器，同时更新 ``S``

这里有两个容易忽略的细节。 **第一是重缩放落在哪个类型上** ：当 V 是 F16（常见情况）时，重缩放可以直接调 ``ggml_vec_scale_f16`` 在 F16 上做，
累加器也是 F16，max 更新的重缩放直接在 F16 上做；若 V 是 F32（或量化但能反量化到 F32），累加器就是
F32。两条代码路径几乎对称，分支只是为了性能。 **第二是 query 的转换只做一次** ：进入内层循环前，先调用
``q_to_vec_dot`` （见 8599 行）把 query 转成与 K 相同的量化格式，之后每个 K token 的 ``kq_vec_dot`` 都
直接消费它。这与第 8 章 CPU 后端点积的套路完全一致—— **激活先量化、权重保持量化** 。

再看两个嵌在循环外的特殊项。 **ALiBi 斜率** 在进入内层循环前就算好了：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:8549-8553（节选）

   const uint32_t n_head      = neq2;
   const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

   const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
   const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

真正的斜率在 8572 行按头号算：前一半头用 ``powf(m0, h + 1)`` ，后一半用 ``powf(m1, 2*(h - n_head_log2) + 1)``
——这就是 ALiBi 原文里"每个头几何递减、分两段"的公式。掩码值 ``mv`` 就是 ``slope * mask`` 。

**attention sink** （StreamingLLM 里提出的，用来缓解长上下文首 token 被挤出时的性能崩塌）在循环结束后处
理：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:8678-8694（节选）

   // sinks - apply only on the first kv-chunk
   if (sinks && ic_start == 0) {
       const float s = ((float *)((char *) sinks->data))[h];

       float ms = 1.0f;
       float vs = 1.0f;

       if (s > M) {
           ms = expf(M - s);
           M = s;
           ggml_vec_scale_f32(DV, VKQ32, ms);
       } else {
           vs = expf(s - M);
       }

       S = S*ms + vs;
   }

把 sink 当成一个"虚拟的 K token"：它有自己的分数 ``s`` ，会参与最大值竞争和分母求和，但 **不贡献 V**
——所以只更新 ``M`` 和 ``S`` ，不碰 ``VKQ`` 。"only on the first kv-chunk" 这个条件是分块并行之后才
需要的：如果 K 被切成多块、多个线程各算一块，sink 必须只加一次，否则分母会多算几份。

最后一步归一化与写回：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:8703-8715（节选）

   } else {
       // V /= S
       const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
       ggml_vec_scale_f32(DV, VKQ32, S_inv);

       // dst indices
       const int i1 = iq1;
       const int i2 = iq2;
       const int i3 = iq3;

       // permute(0, 2, 1, 3)
       memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
   }

``S == 0`` 时特判分母为零，返回全零输出而不是 NaN——被完全掩码的 query 行（比如 padding token）会走到
这里。末尾那行注释里的 ``permute(0, 2, 1, 3)`` 对应接口注释里 ``res`` 的 "permuted"：输出的维度顺序是
``[n_embd_v, n_head, n_batch, ne3]`` ，与非 FA 路径最后那个 ``ggml_permute`` 节点等价，只是省掉了一个
实际的置换拷贝。

CPU 上的并行：两条切分路线
============================

理解了单个 query 行的算法，剩下的问题就是"几十个线程怎么分这块活"。直接的做法是按 query 行切：一共有
``nr = neq1 * neq2 * neq3`` 个 (q 行 × head) 组合，每个线程分一段，各自完整扫一遍 n_kv。这就是
``ggml_compute_forward_flash_attn_ext_f16_one_chunk`` 的参数 ``ir0`` / ``ir1`` / ``ic_start`` /
``ic_end`` 的来历——它对外表现为"处理 q 行 [ir0, ir1) 的 KV 片段 [ic_start, ic_end)"。

但 **逐 token 解码** 时 ``neq1 == 1``（一个 batch 只有一个新 token），``nr`` 就等于头数，32 个线程如果
按头分，只能分到 32 份，而且每份的循环长度都是整条 n_kv。真正的并行度不在头数上，而在 KV 长度上。于是
代码里多了一条"split-KV"路径：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:9127-9158（节选）

   const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
   const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16 && (k->type == v->type) && q->type == GGML_TYPE_F32 && nek1 >= 512;

   if (use_split_kv_path) {
       const int64_t chunk_size = (nek1 + nth - 1) / nth;

       // Partials buffer layout: [q_head][kv_chunk][M, S, VKQ]
       const int64_t partial_size  = 2 + DV;
       float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

       const int64_t ic_start = ith * chunk_size;
       const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);

       const int64_t partial_stride = nth * partial_size;
       float *       chunk_partials = partials_base + ith * partial_size;

       if (ic_start < nek1) {
           for (int64_t q_head = 0; q_head < neq2; q_head++) {
               ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                   params, dst, q_head, q_head + 1, ic_start, ic_end,
                   chunk_partials, partial_stride);
           }
       } else {
           for (int64_t q_head = 0; q_head < neq2; q_head++) {
               float * q_partials = chunk_partials + q_head * partial_stride;
               q_partials[0] = -INFINITY;  // M
               q_partials[1] = 0.0f;       // S
           }
       }

       ggml_barrier(params->threadpool);
       ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
   } else {

条件写得很明确：只处理真正的解码（``neq1 == 1 && neq3 == 1`` ）、KV 是 FP32/FP16、K 和 V 同类型、
Q 是 FP32、且 ``nek1 >= 512`` （否则划分太细、归约开销超过收益）。每个线程分到一段 KV，算完后 **不写
最终输出，而是把三个量写进 partials** ：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:8696-8702（节选）

   if (write_partials) {
       // Write M, S, VKQ to partials for later reduction
       // partials layout: [M, S, VKQ[DV]] per query head
       float * partial = partials + ir * partial_stride;
       partial[0] = M;
       partial[1] = S;
       memcpy(partial + 2, VKQ32, DV * sizeof(float));
   } else {
       ...

线程各自写完、barrier 之后，归约步骤用同样的"换最大值、重缩放"公式把各段的局部结果合并：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:9047-9067（节选）

   // Combine partials from all chunks
   for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
       const int64_t ic_start = chunk_idx * chunk_size;
       if (ic_start >= nek1) continue;

       const float * partial   = partials_base + (q_head * n_chunks + chunk_idx) * partial_size;
       const float   M_chunk   = partial[0];
       const float   S_chunk   = partial[1];
       const float * VKQ_chunk = partial + 2;

       if (S_chunk == 0.0f) continue;

       const float M_new     = fmaxf(M_final, M_chunk);
       const float scale_old = expf(M_final - M_new);
       const float scale_new = expf(M_chunk - M_new);

       for (int64_t d = 0; d < DV; ++d) {
           VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
       }
       S_final = S_final * scale_old + S_chunk * scale_new;
       M_final = M_new;
   }

**同一个公式在两级上出现了两次** ：一次在内层循环里合并单个 token，一次在归约里合并整段 KV。这说明在线
softmax 本质上是可结合的（associative）——把一段段结果按同样规则合并，与从头算到尾完全等价。
也正因为可结合，才能把 KV 切成任意段并行，再拼回来。

归约时每个线程负责一部分头（``for (int64_t q_head = ith; q_head < n_q_heads; q_head += nth)`` ），
所以这个阶段本身也是并行的，不需要再串行一遍。

至于预填充路径，因为 ``neq1`` 往往很大（几百个 token），按 query 行切已经有足够的并行度，走的就是
``else`` 分支：把 ``nr`` 切成"线程数的 4 倍"那么多块，用线程池的动态取块循环（``ggml_threadpool_chunk_add``）
分配。为什么要切成 4 倍而不是恰好 nth 份？为了负载均衡：不同 query 行的有效 KV 长度可能差很多（因果掩
码下最后一行要扫全部 KV，第一行只扫一个），静态均分会让某些线程先干完等着，动态抢块能把尾部抹平。
NUMA 系统上会关掉这个分块（``ggml_is_numa()`` 时 ``disable_chunking = true`` ），因为跨节点搬运权重
的开销会超过均衡带来的收益。

此外，当 query 行很多时还有一条 tile 化的实现（``ggml_compute_forward_flash_attn_ext_tiled`` ）：
它要求 Q 是 FP32、K/V 同类型、``neq1 >= Q_TILE_SZ`` 且 ``DV`` 是 SIMD 粒子宽度的整数倍，目的是让
多个 query 行复用同一遍 K/V 的加载。是否走 tiled 是运行时判断的：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ops.cpp:9184-9197（节选）

   static constexpr int64_t Q_TILE_SZ  = ggml_fa_tile_config::Q;
   bool use_tiled = !use_ref &&
                          (q->type == GGML_TYPE_F32 &&
                           kv_is_f32_or_f16 &&
                           k->type == v->type &&
                           neq1 >= Q_TILE_SZ);
   #ifdef GGML_SIMD
   #if defined(__ARM_FEATURE_SVE)
   const int64_t f32_epr = svcntw();
   #else
   const int64_t f32_epr = GGML_F32_EPR;
   #endif
   use_tiled &= (DV % f32_epr == 0);
   #endif

这里出现了 SVE 的判断：ARM 的可缩放向量扩展指令集没有固定的向量宽度，得用 ``svcntw()`` 在运行时查。
而 ``use_ref`` 是一个测试用开关——强制走最朴素的参考实现，方便在单元测试里对照数值正确性。 **每个被优化
过的算子旁边最好都留一条参考路径** ，这里就是例子。

内存账本：省下来的到底是什么
================================

把两边的临时内存摆在一起算一遍。设模型 ``n_head = 32``、头维度 ``d = 128``、上下文 ``n_kv = 8192``
、一次预填充 ``n_tokens = 512``：

- **非 Flash Attention** ：需要物化 ``kq`` ，即 ``8192 × 512 × 32`` 个 FP32，约 **512 MB** ；此外经过
  softmax 后是第二个同形状的临时张量，加上最后的输出。
- **Flash Attention** ：没有 ``kq`` 张量。输出本身是 ``512 × 32 × 128`` 个 FP32，约 **8 MB** ；每个线程
  的工作区 ``DK + 2*DV`` 约 1.5 KB，乘以线程数几乎可以忽略；解码的 split-KV 路径多一块 partials
  缓冲区，大小是 ``nth × n_q_heads × (2 + DV)`` 个 float，仍只有几百 KB。

这才是 Flash Attention 对内存的贡献—— **它省的不是 KV Cache，而是计算过程中的激活** 。KV Cache 的大小
只取决于 ``n_ctx × n_layer × n_head × d × sizeof(kv_type)`` ，与是否用 FA 无关。很多人误以为开了 FA
上下文长度就能"免费加长"，实际加长的是 KV Cache 的显存占用，FA 只是把另一个同样平方增长的量给按住了。

从另一个角度看，FA 还改变了"计算和内存的耦合方式"：非 FA 路径下，``softmax`` 必须等整行矩阵算完才能
开始，所以它天然是"写出来、再读进去"的两阶段；FA 把两阶段融合成一个循环，算子之间的依赖被"流式"地解
决了。这也解释了为什么 FA 之后能用 **量化过的 V 缓存** ：非 FA 路径要对 V 做 ``mul_mat`` ，量化 V 就得
先反量化成一个完整的 FP32 V 张量；FA 在累加时逐行读取 V，顺手做反量化，不需要物化——正是这一点让
``-ctv q8_0`` 这类参数变得可行。

什么时候开着、什么时候被强制
==============================

Flash Attention 在 llama.cpp 里不是一个纯粹的开关，而是一个三态参数：

.. code-block:: cpp
   :caption: include/llama.h:190-194（节选）

   enum llama_flash_attn_type {
       LLAMA_FLASH_ATTN_TYPE_AUTO     = -1,
       LLAMA_FLASH_ATTN_TYPE_DISABLED = 0,
       LLAMA_FLASH_ATTN_TYPE_ENABLED  = 1,
   };

命令行是 ``-fa`` / ``--flash-attn`` ，取 ``on`` 、``off`` 、``auto`` （``common/arg.cpp:1751-1760`` ）。
``auto`` 在 ``llama_context`` 创建时被解析成一串规则（``src/llama-context.cpp:3654-3704`` ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:3654-3684（节选）

   if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
       LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
       params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
   }

   if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
       if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
           LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
           params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
       }
       if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
           LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
           return nullptr;
       }
   }
   ...
   if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
       if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
           LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
           params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
       }
       if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
           LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
           return nullptr;
       }
   }

这几条规则背后的逻辑各不相同：

.. list-table::
   :header-rows: 1
   :widths: 26 28 46

   * - 情况
     - 处理
     - 原因
   * - Grok 架构
     - 强制关闭，仅警告
     - 该架构的注意力预处理与 FA 内核不兼容
   * - 张量并行（tensor split）
     - 强制开启，关掉则报错
     - FA 内核是唯一支持把 KV 按头切分到多卡的注意力实现
   * - V 缓存量化
     - 强制开启，关掉则报错
     - 非 FA 路径需要先反量化出完整的 V 张量（见上一小节）
   * - K 缓存量化
     - 不强制，但检查块大小整除头维度
     - 量化块（如 32 个元素）必须能被 ``n_embd_head_k`` 整除，否则无法按行对齐
   * - 存在 ``kq_b`` 偏置
     - 回退到非 FA 路径
     - 构建函数里那句 ``use_flash_attn = cparams.flash_attn && kq_b == nullptr``

K 缓存量化的检查在 ``src/llama-context.cpp:3686-3704`` ：遍历所有层，若 ``n_embd_head_k % blck_size != 0``
就直接报错退出。这类检查放在上下文创建阶段而不是首次推理时很关键—— **能提前失败的配置错误，就不该等到
运行到一半才失败** 。

最后要说的是"与后端的关系"。前一节（第 8 章第三节）我们看过 CUDA 后端的注意力白名单：头维度、GQA
比例、dtype 都要落在支持的表里，否则即使全局开启了 Flash Attention，CUDA 那边也会回退到别的路径（或
在构建图时就选不了 FA 内核）。同一个 ``ggml_flash_attn_ext`` 算子，CPU、CUDA、Metal、Vulkan 各有各的
实现和各自的适用条件，llama.cpp 用 **能力探测 + 白名单** 来处理这种差异，而不是要求所有后端行为一致。
读这些代码时要有心理准备：``--flash-attn`` 这一条参数在不同后端上的实际效果可能不同，而 ``GGML_SCHED_DEBUG``
或日志里的实际路径，是唯一可靠的确认方式。

小结
============

- 标准注意力物化 ``n_kv × n_tokens × n_head`` 的分数矩阵，内存与序列长度平方相关，且要来回读写多趟
- Flash Attention 用单个 ``ggml_flash_attn_ext`` 算子替换 ``KᵀQ → softmax → V`` 整条链，并把 mask、
  ALiBi 斜率、logit softcap、sink 都融进内核
- 在线 softmax 用 ``M`` / ``S`` / ``VKQ`` 三个量维护"当前最大、归一化和、加权输出"，遇到更大值时整体
  乘 ``exp(M_old - M_new)`` 重缩放，从而无需物化整行
- 该算法可结合，因此既能在内层逐 token 合并，也能在跨线程时合并 partials；CPU 后端据此为解码写了
  按 KV 切分的 split-KV 路径，为预填充写了按 query 行切分的 tiled 路径
- 省下的是计算激活而不是 KV Cache；同时因为无需物化 V，量化 V 缓存才变得可行
- ``auto`` 模式按架构、split mode、KV 量化类型等规则决定开关；``kq_b`` 偏置会让构建阶段就退回非 FA

下一节把目光从"算得省"转到"算得满"：一次只处理一个 token 的解码让 GPU 的几千个核心大部分时间在等
内存，怎么通过批处理把计算单元填满——这既是吞吐量的来源，也是 ``llama-server`` 能同时服务多个请求的
基础。
