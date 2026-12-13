.. _chapter-05-iq-quants:

================
IQ 量化
================

.. note::

   本节学习目标：理解 2 bit 级别为什么必须放弃"均匀档位"、码本（codebook）如何用 256 个码字表示
   8 维向量、以及重要性矩阵（imatrix）为什么成了 IQ 量化的标配。

K-quants 把 4 bit 做到了接近无损。但如果目标是"7B 模型塞进 2 GB 显存"，就必须往 2 bit 走。而 2 bit
只有 4 个档位——均匀量化在这个比特率下几乎必然崩溃。IQ 系列的答案是不再用均匀档位。

4 个档位能做什么
====================

一张 2 bit 的表最多表示 4 个值。如果按均匀间隔取 ``{-3, -1, 1, 3}`` （单位化后），一个 8 维向量只能
落在 4⁸ = 65 536 个格点中的 4 个独立维度上——表达能力极其有限。

但如果允许**这 8 维共享一个码字**，情况就不同了：预先定义 256 个 8 维向量（每个元素取值在 0~127 的
小整数），用一个 8 bit 索引去选其中一个，那么 8 个权重总共只花 1 字节，正好 2 bit/weight，却能表示
256 种**联合**模式。这就是码本（codebook / grid）。

.. code-block:: text

   均匀 2 bit：每维独立选 4 档 → 只能表达"每维各自接近 0 或 ±d"
   码本 2 bit：8 维联合选 256 个模板 → 能表达"这 8 个数的相对形状"

代价是量化时必须搜索"哪个码字最接近"，而且码本要固化在代码里（``ggml-common.h`` 中的 ``iq2xxs_grid``
等常量表）。

IQ2_XXS：2.0625 bpw 的实现
==============================

.. code-block:: c
   :caption: ggml/src/ggml-common.h:381

   // (Almost) "true" 2-bit quantization.
   // 由于 ggml 要求 256 元素一块，每块一个 16 bit scale，实际是 2.0625 bpw
   typedef struct {
       ggml_half d;
       uint16_t qs[QK_K/8];   // 32 个 uint16 = 64 字节
   } block_iq2_xxs;

64 字节 + 2 字节 scale = 66 字节 / 256 权重 = 2.0625 bpw。反量化是本节的精华：

.. code-block:: c
   :caption: ggml/src/ggml-quants.c:2499（节选）

   for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
       memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t));

       // 高 4 位是这一组 32 个权重的子 scale
       const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;

       for (int l = 0; l < 4; ++l) {
           const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
           const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];

           for (int j = 0; j < 8; ++j) {
               y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
           }
           y += 8;
       }
   }

一个 32 元素的子块被编码成 8 字节，每字节干一件事：

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - 字段
     - 作用
   * - ``aux8[0..3]``
     - 4 个 grid 索引，各对应 8 个无符号幅值（共 32 个）
   * - ``aux32[1]`` 低 28 位
     - 4 组 7 bit 符号索引，指向 ``ksigns_iq2xs`` 的 128 种符号组合
   * - ``aux32[1]`` 高 4 位
     - 这个 32 元素子块的 4 bit 相对 scale

注意这里的三个技巧：**幅值用码本、符号用另一张小码本、子块 scale 只给 4 bit**。符号索引只用了 7 bit
（128 种组合）而不是 8 bit，这是一处刻意的取舍——把省下的比特让给幅值码本，整体误差反而更小。

IQ4_XS：非均匀电平
======================

4 bit 的 IQ 版本不需要码本（16 个档位够用），但它放弃了等间距：

.. code-block:: c
   :caption: ggml/src/ggml-quants.c:2757（节选）

   for (int j = 0; j < 16; ++j) {
       y[j+ 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
       y[j+16] = dl * kvalues_iq4nl[qs[j] >>  4];
   }

``kvalues_iq4nl`` 是一张 16 项的常量表，取值不是 ``-8, -7, ..., 7`` 这样的等距序列，而是按权重分布的
实际形状（中间密、两端疏）排列。这样 16 个档位在"最常出现的数值区间"里更密集，等效精度更高。

``block_iq4_xs`` 大小是 136 字节 / 256 权重 = 4.25 bpw，比 ``Q4_K`` 还省 0.25 bit，而质量接近——
这就是"电平分布贴合数据"带来的收益。

imatrix：让量化知道"哪些权重重要"
======================================

到 2 bit 这个级别，另一个因素变得决定性：**不是所有权重同等重要**。

同一个权重矩阵里，某些列对应的输入激活值很大、方差很高，量化误差会被放大；另一些列几乎不起作用，
量化得粗糙也无所谓。如果量化时按"最小化全体误差"来优化，就会把比特平均分配，浪费在无关紧要的地方。

解决方法是先跑一遍校准语料，统计每个权重列的激活平方和，得到一张**重要性矩阵**（imatrix）：

.. code-block:: bash

   ./build/bin/llama-imatrix -m model-f16.gguf -f calibration.txt -o imatrix.dat
   ./build/bin/llama-quantize --imatrix imatrix.dat model-f16.gguf model-iq2.gguf IQ2_XXS

量化算法在搜索 scale 时，把每个权重的误差乘以它的重要性权重：

.. code-block:: c
   :caption: ggml/src/ggml-quants.c:1553（quantize_row_q4_K_impl 的签名）

   static void quantize_row_q4_K_impl(
           const float * x, block_q4_K * y,
           int64_t n_per_row,
           const float * quant_weights);   // imatrix 提供的逐列权重

``make_qkx2_quants`` 的目标函数因此从"平方误差最小"变成"**加权** 平方误差最小"。效果是：重要的列
分到更细的 scale，不重要的列被牺牲。

这也是为什么社区里"带 imatrix 的 IQ2"和"不带的 IQ2"质量差距明显——**在 2 bit 这个比特预算下，分配
策略比量化公式本身更重要**。

IQ 家族一览
================

.. list-table::
   :header-rows: 1
   :widths: 16 12 72

   * - 类型
     - bpw
     - 特点
   * - ``IQ1_S``
     - 1.5625
     - 极限压缩，质量损失明显，通常需 imatrix
   * - ``IQ1_M``
     - 1.75
     - 1 bit 幅值 + 码本，略有改善
   * - ``IQ2_XXS``
     - 2.0625
     - 8 维 grid 码本，本节重点
   * - ``IQ2_XS``
     - 2.3125
     - 增加子块 scale（每 32 元素 4 bit）
   * - ``IQ3_XXS``
     - 3.0625
     - 3 bit 码本
   * - ``IQ3_S``
     - 3.4375
     - 更细的子块 scale
   * - ``IQ4_NL``
     - 4.500
     - 非均匀 16 电平（与 ``Q4_0`` 同体积）
   * - ``IQ4_XS``
     - 4.250
     - 非均匀电平 + 更省的 scale，接近 ``Q4_K`` 质量

常见陷阱
============

- **以为 IQ 一定比 K 好**。同为 4 bit，``IQ4_XS`` 与 ``Q4_K`` 各有胜负；IQ 的优势主要在 2~3 bit。
- **不带 imatrix 用 IQ2**。质量会明显低于预期，这是最常见的"量化翻车"原因。
- **以为码本是运行时学的**。码本是编译期固化的常量表，量化只是查表选最接近的项。
- **在小模型上用 IQ1/IQ2**。小模型冗余少，极低比特会让输出迅速退化成重复或无意义文本。

小结
============

- 2 bit 下均匀档位失效，IQ 改用"8 维联合码本"，1 字节表示 8 个权重
- ``IQ2_XXS`` = 66 字节 / 256 权重 = 2.0625 bpw，幅值查 grid、符号查 signs、子块 4 bit scale
- ``IQ4_XS`` 用非均匀 16 电平表 ``kvalues_iq4nl`` ，4.25 bpw 接近 ``Q4_K``
- imatrix 把"最小化总误差"改成"最小化加权误差"，在低比特下收益巨大

格式和算法都讲完了，但还有一个问题：这些 4 bit 的块在计算时怎么用？总不能每算一次就去解包吧。下一节
看反量化 kernel 如何把解包和矩阵乘融合在一起。
