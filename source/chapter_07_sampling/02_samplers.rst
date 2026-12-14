.. _chapter-07-samplers:

============
采样器族
============

.. note::

   本节学习目标：理解 ``llama_sampler`` 这个"带状态的函数对象"接口，逐个看明白 top-k、
   top-p、min-p、dist 各自改的是候选数组的哪一部分，以及默认链的顺序为什么是那个样子。

上一节把"处理"与"采样"统一成了一条链，但没讲链上每个节点的内部。这一节从接口开始，
把最常用的几个采样器拆开。看完全节，你应该能回答三个问题：为什么 top-p 比 top-k 更"自适应"、
为什么 min-p 只需要一个相对阈值、以及为什么同样的参数换个顺序就得到不同的文本。

统一接口：一个函数对象加上一份状态
======================================

所有采样器的公共结构只有两个字段
（`include/llama.h:1322-1330 <file:///home/gzz/source/llama.cpp/include/llama.h#L1322>`__ ）：

.. code-block:: cpp
   :caption: include/llama.h:1322-1330（节选）

   struct llama_sampler {
       struct llama_sampler_i * iface;
       llama_sampler_context_t ctx;
   };

``iface`` 是虚函数表，``ctx`` 是任意类型的私有状态指针。虚表里的前六个函数就是全部必需的能力
（`include/llama.h:1279-1285 <file:///home/gzz/source/llama.cpp/include/llama.h#L1279>`__ ）：

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - 方法
     - 何时被调用
     - 典型实现
   * - ``apply``
     - 每步采样，按链顺序
     - 改 ``logit`` / 截断 ``size`` / 写 ``selected``；**唯一必需的方法**
   * - ``accept``
     - 每步采样完成、token 确定后
     - 更新历史窗口（``penalties``）、推进语法状态机（``grammar``）
   * - ``reset``
     - 新一轮生成开始
     - 清空历史、重置 RNG、重建语法
   * - ``clone``
     - 复制采样器（多序列并发时）
     - 复制状态，保证两条序列互不影响
   * - ``free``
     - 释放
     - 删除 ``ctx``
   * - ``name``
     - 打印配置、调试
     - 返回固定字符串或带参数的描述

这种"接口 + 状态指针"的写法在 C 库里很常见，但这里有一点值得注意：``apply`` 的参数是
``llama_token_data_array *``，也就是说 **采样器就地修改调用者的数组**，不返回新数组。
考虑到候选数组可能有十几万项，每步拷贝一份显然不现实；而就地修改又要求所有节点对"数组当前
处于什么状态"有共识——这正是上一节 ``sorted`` 标志存在的原因。

链本身也只是个采样器，它的 ``ctx`` 是一个采样器列表
（`src/llama-sampler.h:10-34 <file:///home/gzz/source/llama.cpp/src/llama-sampler.h#L10>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.h:10-20（节选）

   struct llama_sampler_chain {
       llama_sampler_chain_params params;
       bool is_init = false;
       uint32_t n_nodes = 0;
       struct info {
           bool is_backend;
           llama_sampler * ptr;
       };
       std::vector<info> samplers;
       // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
       std::vector<llama_token_data> cur;
       // ...
   };

``cur`` 这个成员是给 ``llama_sampler_sample`` 复用的缓冲区。上一节看到的那次 ``cur.resize(n_vocab)``
如果每步都重新分配，在 decode 阶段就是 15 万个元素的反复 ``malloc/free``——放在几千步的生成里，
足以在 profile 里显示出来。把缓冲区挂在链上，等于给"每步一次全词表打包"这件事配了一块常驻内存。

``apply`` 的顺序执行没有玄机，就是从头到尾调用
（`src/llama-sampler.cpp:681-701 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L681>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:686-700（节选）

   bool is_backend = chain->is_init;

   for (auto & smpl : chain->samplers) {
       if (is_backend && smpl.is_backend) {
           continue;
       }
       is_backend = false;

       if (smpl.ptr->iface->apply == nullptr) {
           continue;
       }

       llama_sampler_apply(smpl.ptr, cur_p);
   }

这里跳过 ``is_backend`` 节点的逻辑，对应上一节讲的"链前缀可以在后端执行"：这些节点已经在图里
算过了，CPU 端不再重复。``is_backend`` 一旦被置为 ``false``，后续节点就都属于 CPU 段。

top-k：最简单的截断
======================

``top-k`` 的语义是"只保留分数最高的 k 个候选"。实现短得可以整段读完
（`src/llama-sampler.cpp:321-338 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L321>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:321-338（节选）

   static void llama_sampler_top_k_impl(llama_token_data_array * cur_p, int32_t k) {
       if (k <= 0) {
           return;
       }

       k = std::min(k, (int) cur_p->size);

       // Sort scores in descending order
       if (!cur_p->sorted) {
           llama_token_data_array_partial_sort_inplace(cur_p, k);
       }

       cur_p->size = k;
   }

三个细节：

- ``k <= 0`` 直接返回。命令行里 ``--top-k -1`` 表示关闭，靠的就是这一行，而不是特判在参数解析层。
- ``partial_sort_inplace`` 只保证前 k 个有序，剩余部分不保证顺序——但因为紧接着就 ``size = k`` 截断了，
  没人会看后半段。
- 截断时不置 ``-INFINITY``，而是直接缩小 ``size``。这两种"裁剪"语义不同：缩小 ``size`` 意味着这些
  候选彻底消失，后续节点看不到；置 ``-INFINITY`` 则保留在数组里，概率为零但仍可被 ``top_p`` 的
  累积和遍历到（虽然不影响结果）。``top-k`` 用前者，因为它没有任何"以后可能还要看"的需求。

``top-k`` 的老问题是 k 不随分布变化：分布很尖时 k=40 保留了大量几乎不可能的 token；分布很平时
k=40 又可能把合理的候选砍掉。

top-p：累积概率到 p 为止
==========================

``top-p`` （核采样）换成"按累积概率截断"。它的实现比 top-k 长，但主干只有三步：softmax、
累积、找截断点
（`src/llama-sampler.cpp:1549-1602 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1549>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:1573-1601（节选）

   // Compute the cumulative probabilities
   float cum_sum = 0.0f;
   size_t last_idx = cur_p->size;

   for (size_t i = 0; i < cur_p->size; ++i) {
       cum_sum += pdata[i].p;

       // Check if the running sum is at least p or if we have kept at least min_keep tokens
       if (cum_sum >= ctx->p && i + 1 >= ctx->min_keep) {
           last_idx = i + 1;
           break;
       }

       // we exceeded the current top-k heuristic -> increase k and continue
       if (!cur_p->sorted && i == k - 1) {
           k = cur_p->size;
           llama_token_data_array_partial_sort(*cur_p, k, buf_sort);
           pdata = buf_sort.data();
       }
   }

   cur_p->size = last_idx;

``min_keep`` 是那个容易被忽略的参数：即使 ``cum_sum`` 已经超过 ``p``，也至少保留 ``min_keep`` 个候选。
它的作用是保证分布不会退化成单点——当第一个 token 的概率就大于 ``p`` （比如 0.95）时，如果不加
保护，数组会只剩一个元素，采样等价于贪心。

真正有意思的是中间那段自适应排序。``top-p`` 必须按概率降序才能累积，但如果数组还没排序，
全部排序要 O(n log n)。代码的折中是：**先按 256 个候选排序并尝试累积，不够再扩展到全部**
（`src/llama-sampler.cpp:1563-1571 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1563>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:1563-1571（节选）

   // if not sorted, try adaptive top-k sorting
   if (!cur_p->sorted && cur_p->size > 1024) {
       k = std::min<size_t>(256, cur_p->size);
       llama_token_data_array_partial_sort(*cur_p, k, buf_sort);
       pdata = buf_sort.data();
   } else if (!cur_p->sorted) {
       // small candidates -> sort inplace
       llama_token_data_array_partial_sort_inplace(cur_p, k);
   }

这个启发式成立的前提是：**典型分布的尾部质量很小**。前 256 个候选通常已经覆盖了 0.99 以上的
概率，``p`` 再大也不会超出这个范围。只有分布极其平坦（例如高温下的模型、或词表里大量同义 token）
时才会触发扩展，而那种情况下确实需要看全量。

这也是 ``top-p`` 与 ``top-k`` 的本质区别：截断点由 **分布形状** 决定，而不是预先固定的数量。
分布尖时可能只留 3 个，分布平时可能留几百个。

min-p：一个相对阈值
======================

``min-p`` 的思路更激进：不累积概率，直接要求"候选概率不低于最大概率的 p 倍"。听起来要算概率，
但代码在 logit 空间里用一次比较完成
（`src/llama-sampler.cpp:1749-1801 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1749>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:1762-1771（节选）

   float max_logit = -FLT_MAX;
   for (size_t i = 0; i < cur_p->size; ++i) {
       max_logit = std::max(max_logit, cur_p->data[i].logit);
   }
   const float min_logit = max_logit + logf(ctx->p); // min logit for p_i >= p * p_max

   for (size_t i = 0; i < cur_p->size; ++i) {
       if (cur_p->data[i].logit >= min_logit) {
           filtered_tokens.push_back(cur_p->data[i]);
       }
   }

推导很短：若要求 ``p_i >= p * p_max``，两边取自然对数并代入
``log(p_i) = logit_i - log(Z)``，配分项 ``log(Z)`` 直接抵消，剩下
``logit_i >= logit_max + log(p)``。

这个等价关系带来两个实际好处：

- **不需要 softmax**。整段只用加法、比较和一次 ``logf``，比 ``top-p`` 省一遍指数运算。
- **未排序也能做**。只需要最大值，扫一遍即可，不必先排序。

代码里那条"未排序快路径"就是这个优势的落地：先在原数组上过滤，如果留下的数量满足 ``min_keep``
就直接采用；否则才退回排序版本
（`src/llama-sampler.cpp:1775-1800 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1775>`__ ）。

``min-p`` 的参数语义也与 ``top-p`` 相反：``p`` 越小越严格。常见的 0.05 意味着"概率低于最大值
5% 的候选全部丢弃"。它的支持者认为这比 ``top-p`` 更稳定——阈值是相对的，模型置信度变化时
保留的候选数量会自动跟着变。

dist：单趟完成采样与归一化
==============================

所有裁剪之后，最终要按概率抽一个 token。教科书实现是"先归一化，再累积采样"，两趟遍历。
这里有趟小优化
（`src/llama-sampler.cpp:1178-1208 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1178>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:1190-1208（节选）

   const double rnd = dist(ctx->rng);

         double sum_run = 0.0f;
   const double sum_tgt = sum_cum*rnd;

   bool found = false;
   for (size_t i = 0; i < cur_p->size; ++i) {
       if (!found) {
           // accumulate probs until we reach the target sum
           sum_run += cur_p->data[i].p;
           if (sum_run >= sum_tgt) {
               cur_p->selected = i;
               found = true;
           }
       }

       // normalize probs
       cur_p->data[i].p /= sum_cum;
   }

把"目标值"从"随机数"换算成"未归一化的累积和阈值"（``sum_cum * rnd``），就不必先做一趟归一化
——采样循环本身在累积，归一化也在同一趟里完成。源码注释给出的实测是"在 Mac 上对完整 gpt-oss
词表约快 3 倍"
（`src/llama-sampler.cpp:1186-1189 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1186>`__ ）。

顺带一提 ``size == 1`` 的特殊分支
（`src/llama-sampler.cpp:1163-1168 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L1163>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:1163-1168（节选）

   if (cur_p->size == 1) {
       // keep the RNG state aligned with backend sampling, which draws once per output
       dist(ctx->rng);
       cur_p->data[0].p = 1.0f;
       return;
   }

只有一个候选时 **仍然消耗一次随机数**。这不是浪费，而是为了与后端采样的 RNG 消耗节奏保持一致——
否则同一条链在 CPU 与后端上运行时，遇到退化情况会从同一种子出发却得到不同结果。

随机种子的初始值处理在 ``get_rng_seed``
（`src/llama-sampler.cpp:340-351 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L340>`__ ）：
传 ``LLAMA_DEFAULT_SEED`` 时优先用 ``std::random_device``；如果实现是确定性的 PRNG（熵为 0），
退回时钟。这个判断只做一次并缓存在静态变量里。

默认链的顺序
================

``common`` 层给 ``llama-cli`` 等工具准备的默认序列是
（`common/common.h:261-271 <file:///home/gzz/source/llama.cpp/common/common.h#L261>`__ ）：

.. code-block:: cpp
   :caption: common/common.h:261-271

   std::vector<enum common_sampler_type> samplers = {
       COMMON_SAMPLER_TYPE_PENALTIES,
       COMMON_SAMPLER_TYPE_DRY,
       COMMON_SAMPLER_TYPE_TOP_N_SIGMA,
       COMMON_SAMPLER_TYPE_TOP_K,
       COMMON_SAMPLER_TYPE_TYPICAL_P,
       COMMON_SAMPLER_TYPE_TOP_P,
       COMMON_SAMPLER_TYPE_MIN_P,
       COMMON_SAMPLER_TYPE_XTC,
       COMMON_SAMPLER_TYPE_TEMPERATURE,
   };

这个顺序不是随手排的，它遵循一条原则：**先改分布，再裁剪，最后选**。

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - 阶段
     - 节点
     - 为什么在这个位置
   * - 改分布
     - ``penalties``、``DRY``
     - 惩罚会破坏排序，越早做，后面的排序只需要做一次
   * - 粗裁剪
     - ``top-n-sigma``、``top-k``
     - 廉价地砍掉明显不可能的候选，为后续节点减小数组
   * - 精裁剪
     - ``typical-p``、``top-p``、``min-p``
     - 需要概率或排序，放在粗裁剪之后能显著减少计算量
   * - 扰动
     - ``xtc``
     - 主动排除最可能的候选，必须在裁剪之后，否则会把"高概率"的判断依据改掉
   * - 调温
     - ``temperature``
     - 温度改变的是分布的"陡峭度"，放在裁剪之后意味着 **裁剪用的是原始分布**
   * - 选择
     - ``dist`` （或 ``mirostat`` / ``adaptive-p``）
     - 必须最后，且必须写 ``selected``

``temperature`` 放在裁剪之后是这份顺序里最容易被质疑的一点。直觉上"先调温再 top-p"似乎更自然，
事实上有相当多的推理框架就是那样做的。两种顺序的差别在于：先调温时，``top-p`` 面对的是已经被
锐化或平滑过的分布，同样的 ``p`` 值保留的候选数量会随温度变化；后调温时，``top-p`` 面对的是
模型的原始分布，温度只影响"在保留的候选里怎么抽"。

后者（llama.cpp 的默认）让两个参数 **解耦**：调 ``top-p`` 只影响候选集大小，调 ``temperature``
只影响采样随机性。这更符合"参数各自负责一件事"的设计直觉，但如果你习惯了别的框架，
同样的数值配置在这里可能表现得不一样。

两个实现层面的提醒：

- ``common`` 在链尾无条件补 ``dist``，除非用户显式用了 ``adaptive-p``
  （`common/sampling.cpp:394-400 <file:///home/gzz/source/llama.cpp/common/sampling.cpp#L394>`__ ）。
  原因在上一节说过：链必须有人写 ``selected``。
- 用户可以用 ``--samplers "top_k;top_p;min_p;temp"`` 这类参数完全替换默认序列
  （`common/arg.cpp:1986-2001 <file:///home/gzz/source/llama.cpp/common/arg.cpp#L1986>`__ ）。这时如果忘了
  在尾部加选择型采样器，运行时会撞上断言。

小结
========

- ``llama_sampler`` 是"虚表 + 状态指针"，``apply`` 就地改数组，``accept`` 更新历史
- 链的 ``cur`` 缓冲区让"每步全词表打包"不必反复分配内存
- ``top-k`` 靠部分排序 + 直接截断 ``size``；``k <= 0`` 表示关闭
- ``top-p`` 用累积概率定截断点，未排序时先按 256 个候选试探，不够再扩展；``min_keep`` 防止退化成贪心
- ``min-p`` 在 logit 空间比较，等价于"概率不低于最大值的 p 倍"，不需要 softmax，也不需要排序
- ``dist`` 把归一化与采样合并成一趟，且在小数组时仍消耗一次随机数以对齐后端 RNG
- 默认链遵循"改分布 → 粗裁剪 → 精裁剪 → 扰动 → 调温 → 选择"，``temperature`` 在裁剪之后使两个参数解耦

到这里，所有采样器都在"合法的概率分布"里挑 token。可如果我们要的是 **结构化的输出**——一段
合法的 JSON、一个符合函数签名的参数列表——概率分布本身就不该允许任意 token。下一节看
``grammar`` 如何用一份语法把候选空间压缩到只剩合法选项。
