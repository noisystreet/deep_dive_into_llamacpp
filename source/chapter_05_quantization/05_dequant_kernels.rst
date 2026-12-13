.. _chapter-05-dequant-kernels:

================
反量化 Kernel
================

.. note::

   本节学习目标：理解"融合反量化"为什么比"先解压再计算"快、CPU 的 ``vec_dot`` 如何用一条 AVX2 指令
   完成 32 个权重的点积、GPU 上反量化发生在哪一步。

前面四节都在讲"怎么把权重压小"。但推理时要的是浮点结果，压缩必须被解开。这一节回答：解压在什么时候、
以什么方式发生？

三种做法，三种代价
======================

假设要算 ``y = W · x`` ，其中 ``W`` 是 Q4_K 权重。

**做法一：先整体反量化。**

.. code-block:: text

   反量化 W 到 float[K×N]（几百 MB）→ 再调用通用 GEMM

代价是要额外分配一份和 F16 模型差不多大的临时缓冲区，并把权重读两遍、写一遍。显存直接翻倍，完全不可行。

**做法二：逐块反量化到小缓冲。**

.. code-block:: text

   对每个 32 元素的块：解包到 float[32] → 与对应激活段点积 → 累加

临时缓冲只有几十字节，但每个元素都要做一次"存储-读取"往返，反量化的中间结果仍然要过一遍寄存器/栈。

**做法三：融合进点积。** 不解出完整浮点数组，而是**在寄存器里就地解包并直接参与乘加**：

.. code-block:: text

   载入 16 字节 → 拆 nibble → 减 8 → int8 乘加 → 乘 scale → 累加

没有中间数组，没有额外内存流量。llama.cpp 走的就是这条路：CPU 上叫 ``vec_dot`` ，GPU 上叫 MMQ。

CPU：``vec_dot`` 的一次块循环
================================

.. code-block:: c
   :caption: ggml/src/ggml-cpu/arch/x86/quants.c:723（AVX2 分支）

   for (; ib < nb; ++ib) {
       // 两个块的 scale 相乘：d = d_x * d_y
       const __m256 d = _mm256_set1_ps(
           GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));

       // 16 字节 → 32 个 int8（低/高 nibble 分别展开）
       __m256i qx = bytes_from_nibbles_32(x[ib].qs);

       // [0,15] → [-8,7]
       qx = _mm256_sub_epi8(qx, _mm256_set1_epi8(8));

       __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

       // int8 × int8 → int16 → int32 的成对乘加
       const __m256 q = mul_sum_i8_pairs_float(qx, qy);

       acc = _mm256_fmadd_ps(d, q, acc);
   }

这段代码有几个值得停下来看的地方：

1. **中间没有 float 数组**。``qx`` 是 32 个 int8 的向量寄存器值，直接参与乘加。反量化的"乘 d"被推迟到
   最后一步，与累加合并。
2. **两个 scale 相乘**。``d_x * d_y`` 提到循环外算一次，因为点积是线性的：``Σ(d_x q_x)(d_y q_y) =
   d_x d_y Σ q_x q_y`` 。这省掉了 32 次乘法。
3. **交错打包在这里兑现**。``bytes_from_nibbles_32`` 之所以能一条指令展开 32 个值，正是因为第 2 节气
   讲的"前后两半交错"布局——低 nibble 对应前 16 个元素，高 nibble 对应后 16 个，展开后天然是连续顺序。
4. **``y`` 已经是 ``block_q8_0``** 。激活不是 float，而是事先量化好的 int8 块——这就是第 3 章
   ``vec_dot_type`` 的用处。点积之所以能用整数指令，前提是两边都是整数。

CPU 上的调用链是：``MUL_MAT`` → ``ggml_compute_forward_mul_mat`` → 按 ``vec_dot_type`` 把激活量化成
Q8_0 → 逐块调用 ``vec_dot`` 。所以"量化推理"在 CPU 上其实包含两步量化：权重早已量化，激活即时量化。

GPU：反量化到共享内存
==========================

GPU 的情况更复杂，因为要考虑 Tensor Core。主流做法是把量化块先"解到共享内存里的小块"，再用
``mma`` 指令做矩阵乘：

.. code-block:: text
   :caption: ggml/src/ggml-cuda/ 下的相关文件

   dequantize.cuh      反量化函数：dequantize_block_q4_K 等
   mmq.cuh             matrix-matrix quantized：加载 tile 时反量化
   mmq-load-tiles.cuh  按架构特化的 tile 加载
   mmq-vec-dot.cuh     小批量（decode）走向量点积
   convert.cu          F16/F32/BF16 之间的转换

两条路径按 batch 大小切换：

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - 场景
     - 路径
     - 原因
   * - prefill（token 多）
     - ``mmq`` + Tensor Core
     - 矩阵足够大，摊薄反量化开销
   * - decode（token 少）
     - ``mmq-vec-dot`` 或 dequant+GEMM
     - 矩阵退化成向量，Tensor Core 利用率低

这也回扣了第 2 章的 prefill/decode 二分：**同一个 ``MUL_MAT`` 在两种阶段会落到不同的 kernel**。

其他后端只是同一思想的变体：Metal 用 ``simdgroup`` 加载时解包，Vulkan 在 compute shader 里做
``dequantize`` 到 shared memory。它们的共同点是——**反量化永远嵌在"读权重"和"算乘加"之间，绝不单独
落一块内存**。

一个直觉：反量化是"用计算换带宽"
====================================

回到第 2 章那个带宽估算。4 bit 权重的读取量是 F16 的四分之一，但每个权重多做几次位运算。在 decode 阶段
（每 token 要把全部权重读一遍），省下的带宽远大于增加的计算，所以量化**确实更快**。而在 prefill 阶段，
计算本来就密集，反量化的开销占比上升，加速比就没有 decode 那么明显。

这解释了一个常见困惑："为什么我的量化模型 prefill 提升不多，但生成快了很多？"

常见陷阱
============

- **以为反量化会先还原成完整 float 张量**。融合 kernel 不会；只有 ``dequantize_row_*`` 这类参考函数
  才那样做（它们主要用于测试与转换）。
- **忽略激活也要量化**。CPU 上的 ``vec_dot`` 要求激活是 Q8_0，这一步的开销算在 ``MUL_MAT`` 里。
- **在 GPU 上混用不同量化类型的 kernel**。``Q4_K`` 与 ``IQ4_XS`` 走的是不同模板实例，性能特征不同。
- **用反量化函数测性能**。``dequantize_row_q4_K`` 只是参考实现，不代表实际推理速度。

小结
============

- 反量化必须融合进点积：先整体解压会带来一份与模型等大的临时内存
- CPU 的 ``vec_dot`` 在寄存器里解包、int8 乘加、最后乘两个 scale 的乘积
- 交错打包让一条指令展开 32 个 nibble；激活预先量化成 Q8_0 使整数指令可用
- GPU 按 batch 大小在 ``mmq`` 与 ``vec_dot`` 路径间切换
- 量化的速度收益本质是"省带宽 > 多算"，所以 decode 阶段提升最明显

算法和实现都清楚了。最后一个问题：怎么判断一个量化版本"够不够好"？下一节讲评测方法与工具。
