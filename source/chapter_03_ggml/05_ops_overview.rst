.. _chapter-03-ops-overview:

============
算子体系
============

.. note::

   本节学习目标：理解 101 个 ``GGML_OP`` 如何被组织、参数为什么塞进一个固定 64 字节的数组、形状与广播
   规则如何约束构图，以及「融合算子」为什么是性能关键。

前两节我们有了张量和图。但图里的节点到底是什么？在 GGML 里，每个节点都是一次"算子调用"的结果。这一节
回答三个问题：算子长什么样、参数存在哪、以及为什么有些算子看起来"一个顶五个"。

算子函数是"节点工厂"
========================

先看 ``ggml_add`` 和 ``ggml_rope_ext`` 这两个签名，感受一下差异：

.. code-block:: c

   // 两个输入，没有额外参数
   struct ggml_tensor * ggml_add(ctx, a, b);

   // 两个输入 + 一长串参数
   struct ggml_tensor * ggml_rope_ext(
           ctx, a, b, c,
           int   n_dims,
           int   mode,
           int   n_ctx_orig,
           float freq_base,
           float freq_scale,
           float ext_factor,
           float attn_factor,
           float beta_fast,
           float beta_slow);

这些参数不能丢——执行时必须知道"旋转多少维、基频是多少"。但张量结构体里并没有为每个算子预留字段。
答案是统一的 ``op_params`` ：

.. code-block:: c
   :caption: ggml/include/ggml.h:673（节选）

   int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];  // 64 字节

构图时，算子实现把参数按约定的布局拷进去：

.. code-block:: c
   :caption: 典型的参数写入（ggml_set_op_params 系列）

   ggml_set_op_params_i32(result, 0, dim);         // 第 0 个 int32
   ggml_set_op_params(result, &params, sizeof(params));  // 或整块 memcpy

这是一个典型的"用一点类型安全换零分配"的设计：

- **固定 64 字节**，足够放下 RoPE 的 11 个参数、reshape 的 4 个维度、卷积的步长与填充
- **不需要额外 malloc**，参数跟着张量一起躺在 arena 里
- **约定式布局**，读取时由算子实现自己解释（``ggml_get_op_params_i32(t, 0)`` ）

代价是容易写错：没有编译器帮你检查"第 3 个参数是 float 还是 int"。所以 GGML 在内部提供了一组读写辅助
函数（``ggml_get_op_params_i32`` / ``ggml_set_op_params_f32`` 等，定义在 ``ggml-impl.h:153`` ），并在每个
算子实现的入口用断言校验形状。

形状与广播
==============

GGML 的广播规则比 NumPy 严格得多：**不存在隐式广播**。两个形状不同的张量相加会直接断言失败，除非其中一个
能被"重复"到另一个的形状：

.. code-block:: c
   :caption: ggml/src/ggml.c:1588

   bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
       // t0 的每一维要么与 t1 相同，要么为 1
       ...
   }

需要广播时必须显式调用 ``ggml_repeat`` 或 ``ggml_repeat_4d`` ，在图中插入一个真实的"复制"节点。为什么
不自动做？因为自动广播会掩盖形状错误，而且"复制"在 GPU 上是真实的内存带宽开销——显式化让开发者看得见
代价。

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 规则
     - 说明
   * - 维度数
     - 最多 4 维（``GGML_MAX_DIMS``）
   * - 输入个数
     - 最多 10 个（``GGML_MAX_SRC``）
   * - 广播
     - 只有"某维为 1"才能 repeat，且必须显式建节点
   * - 量化约束
     - ``ne[0]`` 必须是块大小的整数倍

算子分类
============

101 个算子看起来多，但按职责可以分成几组（每类举两三个代表）：

.. list-table::
   :header-rows: 1
   :widths: 18 38 44

   * - 类别
     - 代表算子
     - 特点
   * - 逐元素
     - ``ADD`` / ``MUL`` / ``UNARY`` （含 GELU、SILU）
     - 形状不变，最容易并行
   * - 矩阵乘
     - ``MUL_MAT`` / ``MUL_MAT_ID`` / ``OUT_PROD``
     - 计算主力；``_ID`` 用于 MoE 路由
   * - 归一化
     - ``NORM`` / ``RMS_NORM`` / ``GROUP_NORM``
     - 沿行统计，需要两遍扫描
   * - 位置编码
     - ``ROPE`` / ``ROPE_BACK``
     - 参数多，融合了旋转与频率计算
   * - 注意力
     - ``FLASH_ATTN_EXT`` / ``SOFT_MAX``
     - 最复杂的融合算子
   * - 布局变换
     - ``RESHAPE`` / ``PERMUTE`` / ``VIEW`` / ``CONT`` / ``CPY``
     - 多数零拷贝，``CONT`` 会物化
   * - 量化
     - ``QUANTIZE`` / ``DEQUANTIZE``
     - 精度转换，常出现在量化模型的图里
   * - 索引与掩码
     - ``GET_ROWS`` / ``SUM_ROWS`` / ``ARGSORT``
     - 查表、归约、排序

这张表里最值得单独说的是 ``MUL_MAT`` 和 ``FLASH_ATTN_EXT`` ——它们承载了 LLM 推理绝大部分算力。

矩阵乘：``MUL_MAT`` 为什么这么特殊
======================================

.. code-block:: c
   :caption: ggml/src/ggml.c:3278

   struct ggml_tensor * ggml_mul_mat(
           struct ggml_context * ctx,
           struct ggml_tensor  * a,   // 权重，类型可能是 Q4_K
           struct ggml_tensor  * b);  // 激活，通常是 F32

它不是简单的 ``C = A @ B`` ，而是承担了三件事：

1. **类型转换**：``a`` 是量化类型而 ``b`` 是 float 时，kernel 内部会做反量化（或把 ``b`` 量化成
   ``Q8_0`` 再点积，见上一节的 ``vec_dot_type`` ）
2. **转置约定**：GGML 的 ``MUL_MAT`` 默认按 ``a`` 的转置来算，这与 PyTorch 的 ``torch.matmul`` 不同，
   是权重转换时最常见的错位来源
3. **批量维**：``ne[2]`` / ``ne[3]`` 参与批量矩阵乘，多个 head、多个 token 一次算完

因此后端对 ``MUL_MAT`` 的优化是最多的：量化 GEMM、分块、共享内存、Tensor Core……第 8 章会专门拆 CUDA
版本的实现。

融合算子：一个顶五个
========================

``FLASH_ATTN_EXT`` 是最典型的融合算子：

.. code-block:: c
   :caption: ggml/src/ggml.c:5434

   struct ggml_tensor * ggml_flash_attn_ext(
           ctx, q, k, v, mask,
           float scale, float max_bias, float logit_softcap);

如果不融合，一次注意力需要这些节点：

.. code-block:: text

   KQ      = MUL_MAT(K, Q)        // QK^T
   KQ      = SCALE(KQ, scale)
   KQ      = ADD(KQ, mask)
   KQ      = SOFT_MAX(KQ)
   KQV     = MUL_MAT(V, KQ)       // PV

五个节点意味着四份中间结果要写回内存再读出。而 attention 的中间矩阵是 ``[n_head, n_kv, n_tokens]`` ，
在长上下文下非常可观。``FLASH_ATTN_EXT`` 把这五步合成一个 kernel，中间结果留在片上（寄存器/共享内存），
**省掉的是内存带宽，不是计算量**——这正是 decode 阶段的瓶颈所在。

同一思路还体现在 ``ROPE`` （把频率计算与旋转融合）、``RMS_NORM`` （把平方和、归一化、缩放融合）上。
判断一个算子是否"融合"的标志很简单：它的参数里出现了本该属于后续算子的东西（比如 ``scale``、``mask``）。

执行：从 op 到 kernel
==========================

图执行到某个节点时，CPU 后端用一个巨大的 ``switch`` 分派：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:1711（节选）

   static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
       if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
           return;
       }
       switch (tensor->op) {
           case GGML_OP_ADD:   ggml_compute_forward_add(params, tensor);   break;
           case GGML_OP_MUL_MAT: ggml_compute_forward_mul_mat(params, tensor); break;
           ...
       }
   }

``params`` 里带着多线程的信息：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu-impl.h:18

   struct ggml_compute_params {
       int ith, nth;      // 当前线程编号 / 总线程数
       size_t wsize;      // 工作区大小
       void * wdata;      // 工作区指针
       ...
   };

每个算子自己决定怎么切分。矩阵乘通常按输出行切分（第 ``ith`` 个线程算第 ``ith``、``ith+nth``、
``ith+2*nth``… 行），逐元素算子按元素区间切。这种"算子自治"的设计让不同算子可以采用最适合自己的并行
策略，代价是每个算子都要自己写线程协调代码。

在 GPU 后端上，同样的 ``switch`` 仍然存在，只是每个 ``case`` 变成一次 kernel launch。而"这个后端能不
能算这个 op"，由设备接口的 ``supports_op`` 回答（见第 6 节）。

常见陷阱
============

- **以为不同形状会自动广播**。不会，必须显式 ``ggml_repeat`` ；否则在断言处崩溃。
- **搞错 ``MUL_MAT`` 的转置约定**。GGML 的 ``a`` 被视为"已转置"的权重矩阵，从 PyTorch 转权重时最容易
  在这里出问题。
- **以为所有后端都支持所有算子**。``supports_op`` 返回 false 的算子会被调度到其它设备或回退 CPU。
- **忽略 ``op_params`` 的类型**。``ggml_get_op_params_f32`` 读 int 位置会得到无意义的值，且不会报错。
- **在自定义算子里省掉形状断言**。GGML 的错误处理以断言为主，缺少校验会变成难以定位的越界。

小结
============

- 算子函数是"节点工厂"：创建张量、设 ``op``、把参数打包进 64 字节的 ``op_params``
- 形状规则严格：最多 4 维、最多 10 个输入、广播必须显式
- 101 个算子按职责分八类，计算主力是 ``MUL_MAT`` 和 ``FLASH_ATTN_EXT``
- 融合算子的价值在省内存带宽，而非减少计算量
- CPU 用一个大 ``switch`` 分派，每个算子自己按 ``ith/nth`` 切分工作

到这里，GGML 内部的四块拼图——张量、类型、图、算子——都齐了。但它们都还"不属于任何硬件"。下一节看最后
一层抽象：后端如何把同一张图映射到 CPU 和 GPU 上，以及调度器如何在多个设备之间切分计算图。
