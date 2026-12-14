.. _chapter-08-cpu-backend:

================
CPU 后端
================

.. note::

   本节学习目标：把 CPU 后端当成一个完整的参考实现来读。读完应该能解释：为什么量化权重在 CPU 上要做一次
   "重排"才能快起来，``vec_dot`` 这个只有七个参数的函数凭什么能跑满 AVX-512 的乘法吞吐，一张图里的算子
   是怎么被切成若干块分给多个线程的，以及同一个 ``ggml-cpu`` 为什么能编译出十几个不同指令集的版本。

GPU 章节通常是这类书的重点，但先读 CPU 后端反而是更好的选择。原因很朴素：GPU 后端里几乎所有技巧——量化
权重参与计算的格式、点积如何分块、多线程如何划分任务——在 CPU 后端里都有对应物，只是用 C 和 SIMD 写成
了，没有 kernel launch、没有 stream、没有显存，干扰项最少。等你把这一节的模式认熟了，再去看 CUDA 的
``mmq`` 内核，会发现它不过是把同样的东西搬到了另一块芯片上。

CPU 后端为什么值得认真读
==========================

先摆一个数量级。一台普通的 x86 服务器，8 个物理核、不开 GPU，跑一个 7B 的 Q4_K_M 模型，token 生成大约在
每秒几到十几个 token 之间。这个数字离"能用"很近，离"好用"很远——而决定它的是同一段代码：矩阵乘向量。
一个 7B 模型每生成一个 token，要做约 70 亿次乘加，其中 99% 集中在 ``MUL_MAT`` 上。所以 CPU 后端的性能故
事，本质上就是"如何让量化权重的矩阵乘向量跑得再快一点"。

还有一个不那么显眼的原因：CPU 后端是 **兜底后端** 。上一节看过，调度器要求最后一个后端必须是 CPU，凡是
GPU 不支持的算子都会被丢回来。MoE 模型的专家权重也常常刻意留在内存里，让 CPU 帮忙算。所以一个 GPU
用户其实一直在用 CPU 后端，只是没有察觉。

"内存"不止一种
================

从 ``ggml_backend_cpu_get_extra_buffer_types`` 开始，因为它暴露了 CPU 后端最反直觉的一面——同一个 CPU 上，
竟有好几种互不兼容的 buffer 类型：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/ggml-cpu.cpp:42-74（节选）

   std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types() {
       static std::vector<ggml_backend_buffer_type_t> bufts = []() {
           std::vector<ggml_backend_buffer_type_t> bufts;

   #if defined(__AMX_INT8__) && defined(__AVX512VNNI__)
           if (ggml_backend_amx_buffer_type()) {
               bufts.push_back(ggml_backend_amx_buffer_type());
           }
   #endif

   #ifdef GGML_USE_CPU_RISCV64_SPACEMIT
           ...
   #endif

   #ifdef GGML_USE_CPU_KLEIDIAI
           ...
   #endif

   #ifdef GGML_USE_CPU_REPACK
           if (ggml_backend_cpu_repack_buffer_type()) {
               bufts.push_back(ggml_backend_cpu_repack_buffer_type());
           }
   #endif

           return bufts;
       }();

       return bufts;
   }

为什么需要"额外的"buffer 类型？因为普通主机内存里存放的是 **文件格式的量化块** ——GGUF 里一行行紧凑排列的
``block_q4_0`` 。这种布局适合存储、适合随机访问、适合流式加载，但对 SIMD 内核并不友好。若想让内核跑得快，
得换一种内存布局。而 GGML 的答案不是"加载后统一换布局"，而是 **新增一种 buffer 类型，让张量从世界诞生的
那一刻起就躺在特殊布局里** 。

这个思路的优雅之处在于，它对上层的侵入几乎为零：类型系统、调度器、图构建全都不变，只是张量的 ``buffer``
字段指向了另一种 buffer type，于是 ``supports_op`` 会给出不同的答案，于是调度器自动把算子分给会算这种布局
的实现。后面 CUDA 那节的 ``mmq`` 走的是另一条路（在 kernel 内部反量化），而 CPU 这里走的是"预重排"，两条
路线的对比本身就很有教学价值。

先看最通用的那一种：``CPU_REPACK`` 。

从一次点积说起
================

要理解重排解决了什么问题，得先看没有重排时 CPU 是怎么算的。``ggml_compute_forward_mul_mat`` 的开头
几行把整个算法交代得很清楚：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:1272-1274（节选）

   enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
   ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;
   int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

这三行来自一张覆盖所有类型的表，表项长这样：

.. code-block:: c
   :caption: ggml/include/ggml-cpu.h:114-122

   typedef void (*ggml_vec_dot_t)  (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT x, size_t bx,
                                      const void * GGML_RESTRICT y, size_t by, int nrc);

   struct ggml_type_traits_cpu {
       ggml_from_float_t        from_float;
       ggml_vec_dot_t           vec_dot;
       enum ggml_type           vec_dot_type;
       int64_t                  nrows; // number of rows to process simultaneously
   };

注意 ``vec_dot_type`` 这个字段。它说的是："我的类型不直接和 float 做点积，而是先把对方转成 ``vec_dot_type`` ，
再和它算。"对 ``Q4_0`` 来说，这个值是 ``Q8_0`` 。也就是说，量化权重的矩阵乘向量，实际是 **Q4 权重 × Q8
激活** ——两个都是整数，点积用整数指令完成，只在最后一步乘回 scale。这正是第 5 章讲分块量化时埋下的伏笔。

于是整个 ``MUL_MAT`` 的流程是：

1. 把 ``src1`` （激活，通常是 F32）逐行量化成 ``vec_dot_type`` ，写进 work buffer
2. 按行切块，每块交给 ``vec_dot`` 算出一列结果
3. 多线程按 chunk 抢任务

第一步的代码是这样的：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:1322-1357（节选）

   if (src1->type != vec_dot_type) {
       char * wdata = params->wdata;

       const size_t nbw0 = ggml_type_size(vec_dot_type);
       const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
       ...
       for (int64_t i13 = 0; i13 < ne13; ++i13) {
           for (int64_t i12 = 0; i12 < ne12; ++i12) {
               for (int64_t i11 = 0; i11 < ne11; ++i11) {
                   size_t bs = ggml_blck_size(vec_dot_type);
                   int64_t ne10_block_start = (ith * ne10/bs) / nth;
                   int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                   from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                              (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                              (ne10_block_end - ne10_block_start) * bs);
               }
           }
       }
   }

这里有个小细节值得留意：量化本身也被按线程切分了（``ne10_block_start`` 到 ``ne10_block_end`` ），因为对长
上下文的大 batch 来说，把几百行激活量化成 Q8 也是一笔可观的开销。但紧接着有一句 ``ggml_barrier`` ——所有
线程必须等全部量化完成，才能开始点积。 **这就是"量化再点积"方案的结构性代价** ：两个阶段无法重叠。

现在看真正的内层循环：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:1201-1251（节选）

   // block-tiling attempt
   const int64_t blck_0 = 16;
   const int64_t blck_1 = 16;
   ...
   float tmp[32];

   for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
       for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
           for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
               ...
               for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                   vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
               }
               ...
           }
       }
   }

``blck_0`` 和 ``blck_1`` 都是 16，意味着每次处理权重矩阵的 16 行 × 激活的 16 列。这个 16×16 的块不是随便选
的：它要在"缓存局部性"和"内核启动开销"之间取平衡。块太大，权重的 16 行放不进 L1；块太小，``vec_dot`` 的
调用次数暴涨。``float tmp[32]`` 则是这一块的累加器——注释里那句 "attempt to reduce false-sharing" 说明它
还兼着避免伪共享的作用。

而 ``vec_dot`` 的签名里藏着一个玄机：``nrc`` ，即 "number of rows per call"。默认实现只能一次算 1 行，但
某些架构（比如 ARM 的 mmla 指令）一次能吃 2 行。于是循环步长写成 ``num_rows_per_vec_dot`` ，把"硬件能并行
多少行"这个信息通过一个整数传进了内核。这就是为什么表里有个 ``nrows`` 字段。

重排：让一次加载喂饱八列
==========================

上面那个循环在概念上是对的，但在 x86 上有一个致命缺陷。

回顾量化块的结构：``block_q4_0`` 是 32 个权重共享一个 scale，权重本身以 4 bit 打包，32 个权重占 16 字节。
如果一次只算一列激活，那么内核的处理模式是"读 16 字节权重 → 取出 32 个 4 bit → 扩展成 32 个 int8 → 与 32
个 int8 激活做点积"。而 x86 从 AVX2 开始有一条非常适合这个场景的指令：``vpmaddubsw`` / ``vpdpbusd`` ，
一次能吃 32 个 int8。

问题在于，一条 256 位指令的吞吐是固定的，你喂给它 32 个数，它就处理 32 个数。 **一列一列地算，乘法单元的
利用率被"32 个"这个粒度锁死了** ，剩下的并行度只能靠多线程和乱序执行去补。而内存带宽又恰好是瓶颈——读进来
的权重只用一次，浪费掉了。

解法是改变权重的内存布局，让 **一次加载的权重可以同时服务八列激活** 。GGML 用的手段叫 interleave（交错），
定义在 ``repack.h`` 里：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/repack.h:23-41（节选）

   template <int K, int N> struct block {
       ggml_half d[N];                         // deltas for N qK_0 blocks
       int8_t    qs[(QK_0<K>() * N * K) / 8];  // quants for N qK_0 blocks
   };

   // control size
   static_assert(sizeof(block<4, 4>) == 4 * sizeof(ggml_half) + QK8_0 * 2, "wrong block<4,4> size/padding");
   ...
   using block_q4_0x8 = block<4, 8>;

对比一下：原来的 ``block_q4_0`` 是"32 个权重共用一个 scale"；重排后的 ``block_q4_0x8`` 是"8 个原始块
（共 256 个权重）放在一起，每个块保留自己的 scale，而权重按 8 路交错排列"。数学上一模一样，二进制布局完全
不同。字段名 ``K`` 是每个权重的位数（4 或 8），``N`` 是交错的路数。

交错之后，同一个字节里装的是"8 个不同权重行的同一个位置"的 4 bit。于是内核可以：

1. 一次 load 拿到 8 行权重
2. 一次广播拿到 1 列激活
3. 做 8 次乘加，得到 8 个输出

权重只读了一遍，却服务了 8 列。这就是 repack 的全部动机—— **提高算术强度，减少权重读取次数** 。

重排在什么时候发生？答案是"加载的时候"，而不是每次计算：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/repack.cpp:4726-4743（节选）

   static enum ggml_status ggml_backend_cpu_repack_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
       tensor->extra = (void *) const_cast<ggml::cpu::tensor_traits *>(ggml_repack_get_optimal_repack_type(tensor));

       GGML_UNUSED(buffer);
       return GGML_STATUS_SUCCESS;
   }

   static void ggml_backend_cpu_repack_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                                                          const void * data, size_t offset, size_t size) {
       GGML_ASSERT(offset == 0);
       GGML_ASSERT(size == ggml_nbytes(tensor));

       auto tensor_traits = (ggml::cpu::repack::tensor_traits_base *) tensor->extra;
       auto OK            = tensor_traits->repack(tensor, data, size);

       GGML_ASSERT(OK == 0);
       GGML_UNUSED(buffer);
   }

这段代码很值得玩味。``init_tensor`` 决定"这个张量该重排成哪种布局"，把结果塞进 ``tensor->extra`` ；
``set_tensor`` 被调用时， **顺手把数据重排了** ——上层以为自己在往张量里写原始 GGUF 数据，实际上写进去的已经
是交错后的格式。对调用方完全透明。

于是我们得到一个漂亮的结论： **repack 的成本被摊到了模型加载阶段，推理期间零开销** 。这也是为什么切换
``--no-repack`` 之后，长 prompt 的处理速度会明显下降：每一次前向都要用低效布局重算。

选哪种布局，取决于三件事：权重量化类型、CPU 指令集、以及一个容易被忽略的整除条件：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/repack.cpp:4573-4588（节选）

   if (cur->type == GGML_TYPE_Q4_0) {
       if (ggml_cpu_has_avx2() || (ggml_cpu_has_sve() && ggml_cpu_has_matmul_int8() && ggml_cpu_get_sve_cnt() == QK8_0)) {
           if (cur->ne[1] % 8 == 0) {
               return &q4_0_8x8_q8_0;
           }
       }
       if (ggml_cpu_has_neon() && ggml_cpu_has_matmul_int8()) {
           if (cur->ne[1] % 4 == 0) {
               return &q4_0_4x8_q8_0;
           }
       }
       ...
   }

``cur->ne[1] % 8 == 0`` 这个条件是"行数能被 8 整除"。因为 8 路交错的块必须整组存放，行数不整除就没法切。
一个 4096×4096 的权重矩阵当然满足，但如果你用的是某个隐藏维度是 11008 而不是 8 的倍数的模型……实际上
11008 = 8 × 1376，所以大多数主流模型都能过关。这个细节说明： **量化格式的选择不只由模型质量决定，还被
硬件布局"卡"住了** 。

内核长什么样
==============

布局改好了，内核算起来就自在多了。以 Q4_K 的 8x8 GEMV 为例，它的主干是这样：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/arch/x86/repack.cpp:1505-1540（节选）

   // Process Q8_K blocks one by one
   for (int64_t y = 0; y < nr; y++) {

       // Pointers to LHS blocks of block_q8_K format
       const block_q8_K * a_ptr = a_ptr_start + (y * nb);

       // Take group of eight interleaved block_q4_K structures at each pass of the loop and perform dot product operation
       for (int64_t x = 0; x < nc / 8; x++) {

           // Pointers to RHS blocks
           const block_q4_Kx8 * b_ptr = b_ptr_start + (x * b_nb);

           // Master FP accumulators
           __m256 acc_row = _mm256_setzero_ps();
           __m256 acc_min_rows = _mm256_setzero_ps();

           for (int64_t b = 0; b < nb; b++) {
               ...

注意 ``__m256 acc_row`` 这个累加器：它是 **8 个 float 的向量** ，对应 8 个输出列，而不是一个标量。整个循环
从头到尾都在往这 8 个 lane 里累加，中途不写内存。这就是"一次加载权重、服务八列激活"在代码上的样子——它
不是一句口号，而是"累加器是向量而非标量"这个具体选择。

与之配套的还有一套"向下兼容"的写法：

.. code-block:: cpp
   :caption: ggml/src/ggml-cpu/arch/x86/repack.cpp:1448-1462（节选）

   void ggml_gemv_q4_0_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc) {
   #if defined(__AVX2__) || defined(__AVX512F__)
       {
           // Lookup table to convert signed nibbles to signed bytes
           __m256i signextendlut = _mm256_castsi128_si256(_mm_set_epi8(-1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0));
           signextendlut = _mm256_permute2f128_si256(signextendlut, signextendlut, 0);

           gemv_q4_b32_8x8_q8_0_lut_avx<block_q4_0x8>(n, s, bs, vx, vy, nr, nc, signextendlut);

           return;
       }
   #endif

       ggml_gemv_q4_0_8x8_q8_0_generic(n, s, bs, vx, vy, nr, nc);
   }

每个内核都有一份 generic 版本垫底，编译期没有对应指令集就走它。这里的 ``signextendlut`` 是一个查表技巧：
4 bit 是有符号的（-8 到 7），而 ``vpmaddubsw`` 要求一边是无符号、一边是有符号，于是用一张 16 字节的查找表
把 nibble 转成 int8，省掉一串移位与掩码。

这些内核之所以能存在，靠的是构建系统的一手安排——同一个源文件用不同指令集编译多次：

.. code-block:: cmake
   :caption: ggml/src/CMakeLists.txt:492-515（节选）

   ggml_add_cpu_backend_variant(x64)
   ggml_add_cpu_backend_variant(sse42              SSE42)
   ggml_add_cpu_backend_variant(sandybridge        SSE42 AVX)
   # ... 中间省略若干档
   ggml_add_cpu_backend_variant(haswell            SSE42 AVX F16C FMA AVX2 BMI2)
   ggml_add_cpu_backend_variant(skylakex           SSE42 AVX F16C FMA AVX2 BMI2 AVX512)
   ggml_add_cpu_backend_variant(icelake            SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI)
   # ... 中间省略若干档
   ggml_add_cpu_backend_variant(sapphirerapids     SSE42 AVX F16C FMA AVX2 BMI2 AVX512 AVX512_VBMI AVX512_VNNI AVX512_BF16 AMX_TILE AMX_INT8)

打开 ``GGML_CPU_ALL_VARIANTS=ON`` 后，``haswell`` 、``icelake`` 、``sapphirerapids`` 会各自编译成一个独立的动态库，
文件名里带着指令集代号。运行时由上一节讲过的 ``ggml_backend_load_best`` 逐个加载、调用 ``ggml_backend_score``
打分，选一台机器真正能跑的最高档那个。这就是为什么官方预编译包能"一次发布、处处运行"——不是靠运行时
分支预测，而是靠 **编译期生成多份、加载期挑一份** 。

对普通用户，这条机制的直接含义是：自己编译时若加了 ``-DGGML_NATIVE=ON`` ，得到的库只能在这台机器上跑；
用发行版给的包则不会有这个问题。

线程池：把图切成块
====================

CPU 后端最容易被低估的部分是线程调度。它不像 GPU 那样"一个 kernel 一堆线程"，而是把整张图交给一个线程池，
逐节点推进。

第一步是规划阶段，算出每个算子用几个线程、需要多少临时内存：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:2810-2880（节选）

   // thread scheduling for the different operations + work buffer size estimation
   for (int i = 0; i < cgraph->n_nodes; i++) {
       struct ggml_tensor * node = cgraph->nodes[i];

       const int n_tasks = ggml_get_n_tasks(node, n_threads);

       max_tasks = MAX(max_tasks, n_tasks);

       size_t cur = 0;

       if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
           switch (node->op) {
               ...
               case GGML_OP_MUL_MAT:
                   {
                       const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;

                       if (node->src[1]->type != vec_dot_type) {
                           cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                       }
                   } break;
               ...

``ggml_get_n_tasks`` 是一张两百多行的 switch，为每种算子硬编码"能用满几个线程"。其中最有意思的是
``GET_ROWS`` ：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:2336-2343

   case GGML_OP_GET_ROWS:
   case GGML_OP_SET_ROWS:
       {
           // FIXME: get_rows can use additional threads, but the cost of launching additional threads
           // decreases performance with GPU offloading
           //n_tasks = n_threads;
           n_tasks = 1;
       } break;

``GET_ROWS`` （按 token id 取 embedding 行）本来可以并行，但被强制设为单线程。注释给的理由是"在 GPU offload
场景下，多线程唤醒的开销超过收益"——因为这些小算子经常夹在两个 GPU 段之间，为了它把 8 个线程全叫醒，
性价比太低。这是一个典型的 **为混合推理让路** 的决策：单独的 CPU 推理和"GPU 为主、CPU 补刀"的推理，最优
参数并不相同。

第二步是执行。所有线程跑同一个函数，靠节点级的 barrier 对齐：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:3094-3124（节选）

   for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
       struct ggml_tensor * node = cgraph->nodes[node_n];
       ...
       if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
           continue;
       }

       // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
       // Try fused ops, fall back to normal compute
       const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
       if (n_fused > 0) {
           node_n += n_fused;
       } else {
           ggml_compute_forward(&params, node);
       }
       ...
       if (node_n + 1 < cgraph->n_nodes) {
           ggml_barrier(state->threadpool);
       }
   }

结构非常朴素：每个节点算完，全员 barrier，再进下一个节点。没有任务队列、没有依赖图调度——因为计算图本身
就是拓扑序，barrier 天然满足了所有数据依赖。代价是 **节点之间存在同步开销** ，所以图越"碎"（小算子越多），
CPU 推理越吃亏。这也解释了为什么融合算子（``ggml_cpu_try_fuse_ops`` ，比如 RMSNorm 后接 MUL）对 CPU 后端
特别重要：省下的不只是计算，还有一次 barrier。

节点内部的并行方式各不相同。以 ``MUL_MAT`` 为例，它把输出矩阵切成 16×16 的块，然后让线程 **抢** ：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:1423-1451（节选）

   // The first chunk comes from our thread_id, the rest will get auto-assigned.
   int current_chunk = ith;

   while (current_chunk < nchunk0 * nchunk1) {
       ...
       ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

       if (nth >= nchunk0 * nchunk1) {
           break;
       }

       current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
   }

这叫动态任务分配（work stealing 的简化版）。每个线程先认领自己编号对应的块，做完再用原子加法抢下一块。
好处是负载自动均衡：即使某些块因为缓存命中而更快，也不会出现"一个线程早干完在旁边等"的局面。上面还有一段
更细的考量：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:1410-1417（节选）

   // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
   //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
   //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
   if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
       // distribute the thread work across the inner or outer loop based on which one is larger
       nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
       nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
   }

注释里那句 "testing disagreed with that" 很难得——它诚实地记录了"理论最优"和"实测最优"的分歧。在 NUMA
机器上跨节点抢任务会让数据跑到远端内存去，所以干脆改成静态按线程切分。这种注记比任何性能博客都有价值。

超线程的坑
============

既然讲线程，就顺手澄清一个高频问题：``-t 16`` 在 8 核 16 线程的机器上通常比 ``-t 8`` 慢。

原因不难从上面的结构推出来：每个计算节点结束时都要全线程 barrier，而 barrier 的代价随线程数上升；同时
矩阵乘是 **计算密集型** 而非访存阻塞型，两个超线程共享同一个乘法单元和 L1，并不能带来吞吐翻倍。所以物理
核数往往就是最优点。llama.cpp 里把线程数分成两套参数，也正是为了区分场景：

.. code-block:: cpp
   :caption: src/llama-context.cpp:2491-2492（节选）

   int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
   ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

prompt 处理（``batched`` ）是真正的矩阵乘矩阵，并行度高，可以多给线程；逐 token 生成是矩阵乘向量，瓶颈
在内存带宽，多给线程反而添乱。所以 ``-t`` 和 ``-tb`` 分开设是有道理的，不是历史包袱。

顺带说一句，这两个值最终并不直接传到 ``ggml-cpu.c`` ，而是通过注册表的扩展函数名转一手：

.. code-block:: cpp
   :caption: src/llama-context.cpp:2494-2505（节选）

   if (backend_cpu != nullptr) {
       auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
       auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
       if (set_threadpool_fn) {
           set_threadpool_fn(backend_cpu, tp);
       }
   }

   // set the number of threads for all the backends
   for (const auto & set_n_threads_fn : set_n_threads_fns) {
       set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
   }

为什么要绕这么一圈？因为 llama.cpp 编译时并不知道 CPU 后端是静态链接还是动态加载的，后者只能通过
``get_proc_address`` 拿函数指针（实现见 ``ggml-cpu.cpp:651-690`` ）。同一套机制也被其他后端复用：谁实现了
``ggml_backend_set_n_threads`` ，谁就会被调用。这是个很小但很典型的 **解耦设计** ——上层不需要认识具体
后端类型，只按约定名取函数。

小结
============

- CPU 后端是兜底后端，也是 MoE 部分 offload 的主力；它的性能几乎等同于 ``MUL_MAT`` 的性能
- 量化权重的点积是"先量化激活到 Q8，再用整数指令算"，``vec_dot_type`` 与 ``nrows`` 两个字段驱动整套分派
- 默认布局一次只能服务一列激活；repack 通过 8 路交错，让一次权重加载服务八列，代价转移到了加载期
- 是否 repack 由量化类型、指令集和行数整除共同决定，``CPU_REPACK`` 是一种独立的 buffer 类型
- 线程模型是"逐节点推进 + barrier"，节点内部按块动态抢任务；小算子多、节点碎时 barrier 会成为瓶颈
- 同一个 CPU 后端可编译成多个指令集变体，运行时按 ``ggml_backend_score`` 择优加载
- 超线程通常帮不上忙；prompt 处理与逐 token 生成应使用不同的线程数

到这里，CPU 这条路走完了：数据在原地被重排、被整数指令消费、被多个线程分块推进。但即使做足这些，一块
消费级 CPU 也只能给出每秒十几个 token。下一节换一块芯片——那里有几千个核、有专门的张量指令、也有自己的
显存层级，而 llama.cpp 要在上面解决一个 CPU 上不存在的问题： **权重放不下怎么办** 。
