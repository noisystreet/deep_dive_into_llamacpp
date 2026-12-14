.. _chapter-08-cuda-backend:

================
CUDA 后端
================

.. note::

   本节学习目标：弄清 CUDA 后端在"框架"和"内核"之间补了什么。具体说，要能解释：同一个矩阵乘为什么有
   五条实现路径、凭什么选这一条；CUDA graph 为什么要在第二次调用时才捕获；Flash Attention 为什么是一张
   白名单而不是一个开关；多卡分片为什么有三种模式而不是一种。

上一节的 CPU 后端有个隐含前提：权重就在内存里，想读就读。GPU 上没有这个前提。一块 24 GB 的卡装不下
32 层、每层一亿多参数的模型；装得下的部分，也得用 DMA 搬过去、用几千个线程同时算。于是 CUDA 后端要解
决两个 CPU 上不存在的问题： **放不下怎么办** （切分与 offload），以及 **喂不饱怎么办** （选出真正能跑满的
内核）。这一节就围绕这两件事展开。

一个后端，一条流
==================

CUDA 后端在框架层看起来平平无奇，因为它几乎是 CPU 后端的翻版——同样的 device/buffer/backend 三件套，
只是把"进程内存"换成了"显存"：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/ggml-cuda.cu:4306-4316（节选）

   static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
       ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

       CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
   }

   static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
       ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

       if (ggml_backend_is_cuda(backend)) {
           CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
       } else {
           ...

这两段代码正好接上第一节讲的事件机制：调度器在每段结束时调 ``event_record`` ，下一段开始前调
``event_wait`` 。CUDA 后端的实现就是把它们映射到 ``cudaEventRecord`` 与 ``cudaStreamWaitEvent`` ——一行业务
逻辑，两次驱动调用。

值得注意的是， **后端持有的不是一张卡的抽象，而是一条流** 。结构体里有 ``device`` 、``stream`` 和 ``pool``
三个字段，没有"kernel 队列"之类的东西。这意味着一件事：在 CUDA 后端内部，图是 **严格按拓扑序提交** 的，
并行只来自 GPU 自身。而调度器之所以要切段，本质上就是在给"多条流"制造交错的机会。

五条路径
==========

打开 ``ggml_backend_cuda_graph_compute`` 的分派表，``MUL_MAT`` 只对应一行：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/ggml-cuda.cu:2249-2251（节选）

   case GGML_OP_MUL_MAT:
       ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
       break;

但这一行背后藏着五条完全不同的实现路径：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/ggml-cuda.cu:1816-1870（节选）

   static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
       ...
       // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
       // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
       // Therefore, in such cases use cuBLAS.
       const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
           && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
       if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
           ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
           return;
       }

       const int cc        = ggml_cuda_info().devices[ctx.device].cc;
       const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

       if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
           // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
           // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
           ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
           return;
       }
       ...
       if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
           ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
           return;
       }
       if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
           ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
           return;
       }
       if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
           ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
           return;
       }
       ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
   }

一口气读下来会发现，这是一个"从专用到通用"的阶梯：

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - 路径
     - 适用形态
     - 为什么存在
   * - ``mmvf`` / ``mmvq``
     - 矩阵 × 向量（decode 单 token）
     - 内存带宽受限，专用 kernel 避免通用 GEMM 的额外开销
   * - ``mmf``
     - 小批量浮点矩阵乘
     - 张量核（Tensor Core）在特定形状上明显优于 cuBLAS
   * - ``mmq``
     - 小批量量化矩阵乘
     - 权重以量化格式直接参与计算，避免反量化后再算
   * - ``cublas``
     - 大批量、非 F32 输入、或形状怪异
     - 兜底：通用、正确，但不一定最快

这个阶梯的排布顺序本身就是一份经验总结。 **越靠前的路径越专用、越靠后的越通用** ；能走专用就走专用，
走不了才退回通用。有意思的是最后那句兜底——它不是因为"没得选了"，恰恰相反，是因为前面那些专用内核
各有各的适用边界，边界之外强行用会出错（比如注释放量的那个 padding 问题），所以必须留一条"永远正确"
的路。

为什么 padding 会逼着代码退回 cuBLAS？因为 ``mmq`` 和 ``mmvq`` 要求权重的每一行都按 256 字节对齐，而一个
由计算图临时产生、又被 view 出来的张量，其尾部 padding 可能落在另一块合法数据上。清掉 padding 就会写坏
别的张量，不清就会算错。与其在 kernel 里加一堆边界判断，不如直接交给 cuBLAS——它是黑盒，但它永远对。
**正确性优先于一点性能，这是整个后端里反复出现的取舍。**

``mmq`` 的判据：一张硬件条件表
================================

五条路径里最值得细读的是 ``mmq`` 的选择函数，因为它把"GPU 型号差异"这件事摊得最开：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/mmq.cu:259-310（节选）

   bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
   #ifdef GGML_CUDA_FORCE_CUBLAS
       return false;
   #endif // GGML_CUDA_FORCE_CUBLAS

       bool mmq_supported;

       switch (type) {
           case GGML_TYPE_Q4_0:
           ...
           case GGML_TYPE_Q6_K:
           ...
           case GGML_TYPE_IQ4_NL:
           ...
               mmq_supported = true;
               break;
           default:
               mmq_supported = false;
               break;
       }

       if (!mmq_supported) {
           return false;
       }

       // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
       {
           const int    id    = ggml_cuda_get_device();
           const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
           if (smpbo < 48 * 1024) {
               return false;
           }
       }

第一层判断是"这个量化类型有没有对应的 kernel 实例"，第二层是"这块卡的共享内存够不够"——48 KiB 的
门槛，是老架构（比如 Maxwell）被排除在外的直接原因。再往下才进入真正的性能判断：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/mmq.cu:312-328（节选）

       if (turing_mma_available(cc)) {
           return true;
       }

       if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
           // for MoE, mmq is faster even without native dp4a
           // TODO: check if cards older than pascal might benefit from this as well
           return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
       }

   #ifdef GGML_CUDA_FORCE_MMQ
       return true;
   #endif //GGML_CUDA_FORCE_MMQ

       if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
           return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
       }

图灵及以后的 NVIDIA 卡直接返回 ``true`` ，因为 ``mmq`` 在这些卡上可以用整数张量核指令（``mma`` 的 int8
变体）把量化权重的点积做到接近浮点 GEMM 的速度。再老的卡要看有没有 ``dp4a`` （Pascal 起）。
"for MoE, mmq is faster even without native dp4a" 这句注释透露了一个反直觉的事实： **没有专用指令时，
``mmq`` 在 MoE 场景下仍然更快** ，因为 cuBLAS 那条路要为每个专家单独发一次 GEMM，同步开销把收益吃光了。

AMD 那半边更精彩，几乎每一条分支都挂着一个 PR 链接：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/mmq.cu:330-347（节选）

       if (amd_mfma_available(cc)) {
           // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
           // performs better but is currently suffering from a crash on this architecture.
           // TODO: Revisit when hipblaslt is fixed on CDNA3
           if (GGML_CUDA_CC_IS_CDNA3(cc)) {
               return true;
           }
           if (n_experts > 64 || ne11 <= 128) {
               return true;
           }
           ...

"某个版本的 rocBLAS 在某个架构上表现很差，另一个库更好但它会崩"——这种知识不可能从文档里学到，只能靠
实测。它也不是永久真理：注释里的 TODO 就是在提醒后来者，等上游修好了就该重新测一遍。 **这类代码是最
诚实的性能工程记录** ：没有理论，只有测量和日期。

用宏做 A/B 测试
=================

上面两段代码里出现了两个宏：``GGML_CUDA_FORCE_CUBLAS`` 与 ``GGML_CUDA_FORCE_MMQ`` 。它们的作用是 **强制
走某一条路径** ，把选择函数短路掉。这在做性能对比时非常好用：想验证"这台机器上 mmq 到底比 cuBLAS 快多少"，
只要重新编译并打开对应的宏，其他变量全都不变。

这种"留一个编译期开关给未来做实验"的习惯，在整套代码里反复出现。它不是给用户用的功能，而是给维护者的
工具。读源码时看到这类宏，往往意味着"这里曾经有过争议，结论是靠测出来的"。

一次 ``mmq`` 调用发生了什么
=============================

选定了路径，接下来看 ``mmq`` 具体怎么跑。它的入口是一张按量化类型展开的模板分派表：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/mmq.cu:8-46（节选）

   static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
       switch (args.type_x) {
           case GGML_TYPE_Q4_0:
               mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
               break;
           ...
           case GGML_TYPE_Q4_K:
               mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
               break;
           case GGML_TYPE_Q5_K:
               mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
               break;
           case GGML_TYPE_Q6_K:
               mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
               break;
           ...

这和 CPU 后端那张 ``type_traits_cpu`` 表是同一个思想的两个版本：CPU 在运行时查函数指针，CUDA 在编译期
用模板特化把类型变成常量。后者能生成"每个类型一份、循环完全展开"的 kernel，代价是编译时间和二进制体积
随类型数量线性增长——这也是为什么 ``ggml-cuda`` 的编译要花很久。

调用前还有一步准备工作，和 CPU 上"把激活量化成 Q8"如出一辙：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/mmq.cu:205-235（节选）

       const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block +
           ggml_cuda_mmq_get_J_max(src0->type, fallback, cc, ne11) * sizeof(block_q8_1_mmq);
       ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
       ...
       } else if (dedup_bcast) {
           quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                   /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
       } else {
           ...

注意 ``quantize_scatter`` 这个名字：它不只做量化，还顺手把 token 按专家"散射"到各自的位置上。这是 MoE
专用的融合——如果分成"先量化、再 gather、再算"三步，光中间结果的搬运就够呛。CPU 后端在 MoE 上的做法是
"少拷点权重"（第一节讲过的只拷被激活的专家），GPU 后端的做法是"少搬点激活"。两者都对，因为瓶颈不同：
CPU 那边卡在内存带宽，GPU 这边卡在 kernel 之间的延迟。

显存：为什么不用裸 ``cudaMalloc``
====================================

后端里所有临时显存都通过一个池子分配：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/ggml-cuda.cu:420 与 537 与 690（节选）

   struct ggml_cuda_pool_leg : public ggml_cuda_pool {
   ...
   struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
   ...
           return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));

注意这里有 **两个实现** ：``leg`` （legacy）和 ``vmm`` （virtual memory management）。后者用
``cuMemAddressReserve`` 预留一大段虚拟地址，再按需映射物理页。为什么不直接用 ``cudaMalloc`` ？原因有三：

1. ``cudaMalloc`` 是同步的，会阻塞主机线程，和"提交即返回"的异步流水线冲突
2. 驱动会做隐式序列化，频繁分配释放会拖慢整个流
3. 更重要的一条：CUDA graph 捕获要求 **地址稳定**

第三条值得展开。CUDA graph 的原理是把一串 kernel launch 录成一张静态图，之后每次回放只提交一次。回放
时所有指针必须是录制时的值——它不会重新计算参数。所以只要中间某次分配换了地址，整张图就废了。池化分配
让地址可预测、可复用，才让 graph 捕获成为可能。

Graph 的启用逻辑也很有意思：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/ggml-cuda.cu:4256-4299（节选）

   #ifdef USE_CUDA_GRAPH
       graph_key = ggml_cuda_graph_get_key(cgraph);

       ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

       ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
       if (graph->is_enabled()) {
           const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
           if (graph_compatible) {
               const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

               if (!graph->warmup_complete) {
                   // Warmup: need at least 2 calls with no property change on the 2nd call
                   if (!properties_changed) {
                       graph->warmup_complete = true;
                       GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                       use_cuda_graph = true;
                       cuda_graph_update_required = true;
                   }
                   ...
   #endif // USE_CUDA_GRAPH

       if (use_cuda_graph && cuda_graph_update_required) {
           // Start CUDA graph capture
           ...
           CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
       }

为什么第一次调用不捕获？注释给的理由是"warmup: need at least 2 calls with no property change on the 2nd
call"。第一，capture 之前的 kernel 编译、内存分配还没完成，地址不稳定；第二，也是更本质的原因——
**图的形状本身要稳定** 。第一次调用往往带着"试探性"的 batch 大小或序列长度，等第二次确认参数没变，才值得
花几百微秒去录一张图。

这也解释了一个被无数人问过的问题：为什么 llama.cpp 的第一次推理特别慢？除了 kernel 编译和权重上传，
还有这条"等两拍再录制"的逻辑。稳定之后，每个 token 的计算从几十次 launch 压缩成一次图回放，这才是长
对话里那种"越跑越顺"的手感来源。

有一处副作用需要留意：graph 捕获期间，任何 host 同步操作（比如 ``cudaMemcpy`` 或查询）都会让捕获失败。
这就是为什么代码里对 ``mul_mat_id`` 那条"需要同步的兜底路径"专门打了标记
（``ggml_cuda_mul_mat_id_needs_sync`` ，``ggml-cuda.cu:1874`` ），并检查图是否兼容——不兼容就丢弃 graph，
老老实实逐条 launch。 **性能优化永远是"有条件生效"，不是"无条件更快"。**

Flash Attention：白名单，不是开关
====================================

第 6 章讲 KV Cache 时提到 ``-fa`` 开关，很多文档把它写成"打开就更快"。读过这段源码就会知道，它更接近
一张白名单——进入内核前先过三道检查：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/fattn.cu:393-440（节选）

       switch (K->ne[0]) {
           case  40:
           case  64:
           case  72:
           case  80:
           case  96:
           case 128:
           case 112:
           case 256:
               if (V->ne[0] != K->ne[0]) {
                   return BEST_FATTN_KERNEL_NONE;
               }
               break;
           case 192:
               if (V->ne[0] != 128 || !gqa_opt_applies) {
                   return BEST_FATTN_KERNEL_NONE;
               }
               if (gqa_ratio % 8 != 0) {
                   return BEST_FATTN_KERNEL_NONE;
               }
               break;
           case 320:
               if (V->ne[0] != 256 || !gqa_opt_applies) {
                   return BEST_FATTN_KERNEL_NONE;
               }
               if (gqa_ratio % 32 != 0) {
                   return BEST_FATTN_KERNEL_NONE;
               }
               break;
           ...
           default:
               return BEST_FATTN_KERNEL_NONE;
       }

这段 switch 就是一张"头维度 → 是否支持"的表。默认分支直接返回"没有可用内核"，意味着任何不在名单里的
模型都会 **静默退回** 到非 Flash Attention 的路径。为什么不能做得通用？因为 FA 内核把 ``head_dim`` 编进了
模板参数——它决定了共享内存的大小、循环展开的次数、寄存器分配的方式。写一个"任意 head_dim"的版本，就等于
放弃所有优化。

名单之外还有形态约束：``192`` 和 ``320`` 这两个"非对称"头维度（Q/K 与 V 的宽度不同）要求 GQA 比例能被
8 或 32 整除，因为内核会把多个 query 头打包成一个 tile 来复用 K/V。``gqa_opt_applies`` 那几行判断
（``fattn.cu:376-389`` ）就是在确认"能不能打包"：必须有 mask、不能用 ALiBi、KV 长度得是 ``FATTN_KQ_STRIDE``
的整数倍。

过了白名单，还要在三种内核里再选一次：

.. code-block:: cpp
   :caption: ggml/src/ggml-cuda/fattn.cu:456-483（节选）

       // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
       // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
       const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

       // If Turing tensor cores are available, use them:
       if (turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
           if (can_use_vector_kernel) {
               if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                   if (cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 && !(gqa_ratio > 4 && K->ne[1] >= 8192)) {
                       return BEST_FATTN_KERNEL_VEC;
                   }
               } else {
                   ...
               }
           }
           return BEST_FATTN_KERNEL_MMA_F16;
       }

判据是 ``Q->ne[1]`` ，也就是 **这一批有多少个 query** 。逐 token 生成时它等于 1，此时向量内核（``vec`` ）
更合适——它把 KV 沿序列方向切块，一个 warp 处理一块，不需要凑出矩阵形状；处理 prompt 时它可能是几百，
此时张量核内核（``mma_f16`` ）才能发挥威力，因为它可以像普通 GEMM 一样把 QK^T 做成大块矩阵乘。

同一个模型，prefill 阶段和 decode 阶段跑的是 **不同的 attention kernel** 。这句话解释了两个常见困惑：为什么
``-fa`` 打开后 prompt 处理加速明显、但单 token 生成提升有限（甚至有时更慢）；为什么不同长度的对话在
同一台机器上表现差异很大。

那个 ``cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && ... && !(gqa_ratio > 4 && K->ne[1] >= 8192)``
的条件更是把"边际情况"写成了代码：Ada 之后的卡、单 token、且不是"GQA 比例大于 4 且上下文超 8192"的极端
场景，才走 vec。换句话说， **即便在最优硬件上，也存在一个让 vec 内核反而变慢的临界点** ，而且这个临界点是被
测出来的。

多卡：三种切法
================

最后回到"装不下怎么办"。llama.cpp 的答案不是一种，而是三种：

.. code-block:: cpp
   :caption: src/llama-model.cpp:1087-1093（节选）

   // GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
   static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
       buft_list_t buft_list;

       // add the device split buffer type if requested and available
       if (split_mode == LLAMA_SPLIT_MODE_ROW) {
           ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
           auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
               ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");

注意这里又是一个 ``get_proc_address`` ——和 CPU 后端设线程数用的是同一套机制。llama.cpp 的上层并不
``#include`` CUDA 的头文件，它只知道"如果这个后端提供了 ``ggml_backend_split_buffer_type`` ，那它支持
把一个大张量摊到多张卡上"。

三种模式的差别，可以用一个 32 层的模型来说明：

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - 模式
     - 做法
     - 代价
   * - ``layer`` （默认）
     - 前 16 层放卡 0，后 16 层放卡 1
     - 层边界处传一次 hidden state；后面的卡大部分时间在等
   * - ``row``
     - 每个权重矩阵按行切开，两张卡各算一半
     - 每层都要 all-reduce 一次部分和；通信量大但负载均衡
   * - ``tensor``
     - 更细的张量并行（实验性）
     - 通信更密集，对架构有额外要求

``layer`` 模式的低效源于流水线本身：卡 1 必须等卡 0 算完第 16 层才能开工，于是同一时刻只有一张卡在忙。
``row`` 模式让两张卡同时干活，但每次矩阵乘后都要把两半结果加起来——在 NVLink 上还好，走 PCIe 就未必
划算。所以默认值是 ``layer`` ，不是因为它最好，而是因为它的通信量最小、最不容易出问题。

这也解释了为什么多卡配置里 ``--tensor-split`` 参数那么重要：它控制"每个矩阵按什么比例切"。如果两张卡
显存不对等（比如 24 GB + 12 GB），默认对半分就会在小的那张上 OOM，必须手动调成 2:1。

小结
============

- CUDA 后端持有的是"一条流 + 一个显存池"，图严格按拓扑序提交，并行来自切段与 GPU 自身
- ``MUL_MAT`` 有五条路径：``mmvf``/``mmvq``/``mmf``/``mmq``/``cublas``，按"专用到通用"排序，cuBLAS 兜底保证正确
- 路径选择是一张硬件条件表：量化类型、共享内存、``dp4a``/``mma`` 能力、batch 大小，甚至具体到 RDNA3 的
  某个量化格式该用哪个阈值
- ``GGML_CUDA_FORCE_MMQ`` / ``GGML_CUDA_FORCE_CUBLAS`` 这类宏是给维护者做 A/B 实验的开关
- 显存走池化分配，地址稳定是 CUDA graph 能工作的前提；graph 要"等两拍"再录制，形状变化就作废
- Flash Attention 有一张显式白名单（头维度 + GQA 比例 + KV 类型），名单外静默退回普通实现
- prefill 与 decode 走不同的 attention 内核，所以 ``-fa`` 的收益随场景剧烈变化
- 多卡有三种切法，默认 ``layer`` 是因为通信最少；不均衡的显存要靠 ``--tensor-split`` 手动分配

CUDA 这条线到此为止。但它不是唯一的硬件：Apple 的 Metal、跨厂商的 Vulkan、Intel 的 SYCL 各自有一套完全
不同的约束，而它们维护的活跃度相差极大。下一节我们把这几条线放在一起看，重点回答一个实用问题： **当你的
显卡不在 NVIDIA 的名单里，到底能期待什么** 。
