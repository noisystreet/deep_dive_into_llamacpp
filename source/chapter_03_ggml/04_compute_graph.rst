.. _chapter-03-compute-graph:

================
计算图
================

.. note::

   本节学习目标：理解 ``ggml_cgraph`` 的数据结构、图是怎么从"一个输出张量"反向遍历构建出来的、
   ``ggml_gallocr`` 如何通过生命周期分析让中间张量复用内存，以及静态图带来的复用能力。

上一节我们知道了每个张量长什么样。但一堆张量还构不成计算——必须说明"谁先算、谁后算、中间结果放哪"。
这就是计算图要解决的问题。先看一个具体的疑问：第 1 节那个程序里只做了一次加法，为什么还要专门建图？

图里到底存了什么
====================

``ggml_cgraph`` 的结构比想象中朴素：

.. code-block:: c
   :caption: ggml/src/ggml-impl.h:329

   struct ggml_cgraph {
       int size;    // 最大节点数
       int n_nodes; // 已用节点数
       int n_leafs; // 已用叶子数

       struct ggml_tensor ** nodes;      // 需要计算的张量（有 op）
       struct ggml_tensor ** grads;      // 梯度（训练用）
       struct ggml_tensor ** grad_accs;  // 梯度累加器（训练用）
       struct ggml_tensor ** leafs;      // 叶子张量（无 op，如权重、输入）

       int32_t * use_counts;
       struct ggml_hash_set visited_hash_set;  // 去重用的哈希表
       enum ggml_cgraph_eval_order order;      // 执行顺序
       uint64_t uid;                            // 图标识，用于判断能否复用
   };

核心只有两组数组：``nodes`` 和 ``leafs``。区分标准很简单——**有没有 ``op``** 。``a``、``b`` 是
``GGML_OP_NONE`` ，是叶子；``c`` 是 ``GGML_OP_ADD`` ，是节点。执行时按 ``nodes`` 的顺序依次调用
``ggml_compute_forward`` ，叶子只提供数据。

``nodes`` 的顺序不是插入顺序，而是**拓扑序**：每个节点都排在它的所有 ``src`` 之后。这是图能"一次遍历
就执行完"的前提。

从输出反向遍历
==================

你只调用了一次 ``ggml_build_forward_expand(gf, c)`` ，并没有逐个声明 ``a`` 和 ``b`` 。GGML 是怎么找到
它们的？答案是从 ``c`` 出发，沿 ``src[]`` 递归向上：

.. code-block:: c
   :caption: ggml/src/ggml.c:7204

   static void ggml_build_forward_impl(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor, bool expand, bool compute) {
       ...
       ggml_visit_parents_graph(cgraph, tensor, compute);

       const int n_new = cgraph->n_nodes - n_old;
       if (n_new > 0) {
           // the last added node should always be starting point
           GGML_ASSERT(cgraph->nodes[cgraph->n_nodes - 1] == tensor);
       }
   }

``ggml_visit_parents_graph`` 做的是深度优先遍历：先递归处理 ``src[]`` ，再把自己追加到 ``nodes`` 。
因为是后序追加，天然得到拓扑序。遍历过程中用 ``visited_hash_set`` 去重——这也是为什么共享的中间张量
（比如 residual 连接里的 ``inpSA`` ）不会被算两遍。

最后一个断言值得注意：**输出张量必须是最后一个节点**。这不是"顺手加的检查"，而是执行约定——后端的
调度器依赖"图的末尾就是结果"来切分和回收内存。

为什么要"显式建图"
======================

回到开头的疑问。如果只是想算 ``c = a + b`` ，直接算确实更简单。图的价值在规模变大后才显现：

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - 能力
     - 说明
     - 依赖图的什么
   * - 内存复用
     - 中间张量共享同一块内存
     - 完整的 ``nodes`` 顺序（生命周期分析）
   * - 后端切分
     - 不同算子放不同设备，自动插入拷贝
     - ``src[]`` 依赖关系
   * - 图复用
     - decode 每步复用同一张图与内存规划
     - 拓扑稳定 + ``uid``
   * - 算子融合
     - 把多个算子合成一个 kernel
     - 能看到相邻节点

第三项是 llama.cpp 性能的关键。LLM 一次前向有几百个节点，如果每一步都重新分析依赖、重新规划内存，
CPU 开销会非常可观。静态图让"分析一次、执行千次"成为可能。

内存规划：gallocr 做了什么
==============================

``nodes`` 数组只说明了顺序，没说明中间结果放在哪。这一步由 ``ggml_gallocr`` 完成：

.. code-block:: c
   :caption: ggml/src/ggml-alloc.c:718

   static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
       // ...
   }

它的思路可以概括成三步：

1. **算生命周期**：对每个张量，从它在 ``nodes`` 中第一次出现到最后一次被引用，得到一个区间
   ``[first_use, last_use]``
2. **按区间复用**：区间不重叠的张量可以放进同一块内存（经典的区间调度问题）
3. **写入偏移**：把结果记录成每个张量的 ``data`` 指针，图执行时直接用

举个直观的例子。假设有 ``t0 = a*b``、``t1 = t0+c``、``t2 = t1*d`` ，那么 ``t0`` 在 ``t1`` 算完后
就可以被覆盖。对一个上百层 Transformer，这种复用能把峰值内存压到"所有张量之和"的几分之一。

另外还有一个相关优化：``ggml_op_can_inplace`` （``ggml-impl.h:355`` ）标记某些算子可以原地写入输入。
比如 ``ggml_add_inplace`` 在 residual 连接里很常见——结果直接覆盖 ``a`` 的数据，省下一份内存。

分配与执行是分开的
======================

注意 ``gallocr`` 只负责"算偏移"，真正申请内存仍是后端的事。在单后端场景下，典型顺序是：

.. code-block:: text

   ggml_gallocr_new(buft)             创建规划器（绑定缓冲类型）
     ↓
   ggml_gallocr_alloc_graph(...)      为图分配缓冲区并写 data 指针
     ↓
   ggml_graph_compute(cgraph, cplan)  逐节点执行

而在多后端场景（llama.cpp 的实际用法）里，这两步由调度器统一接管：

.. code-block:: c
   :caption: ggml/src/ggml-backend.cpp:1995 与 2020

   bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
   enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

``sched`` 内部会先把图按后端切成若干段（split），每段各自做内存规划，再按顺序提交。第 6 节会展开。

CPU 上的一次执行
====================

不管谁来调度，CPU 的最终执行入口都是 ``ggml_graph_compute`` ：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.c:3356（节选）

   enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
       ggml_cpu_init();
       ...
       // 每个线程循环取节点，执行 ggml_compute_forward
   }

它接收一个 ``ggml_cplan`` ，后者由 ``ggml_graph_plan`` （``ggml-cpu.c:2781`` ）生成。plan 里最关键的是
``work_size`` ：每个算子执行时需要多少临时工作区，以及每线程的工作量如何切分。这解释了第 1 节程序里
``ggml_backend_cpu_graph_compute`` 为什么先算 plan、再复用 ``work_data`` 缓冲——**工作区也是一次分配、
反复复用的**。

图复用：为什么 decode 不需要重新构图
========================================

第 2 章提到 llama.cpp 的 graph reuse：decode 时形状不变，直接复用上一张图。GGML 层面提供的支撑是
``uid`` 与 ``can_reuse`` ：

.. code-block:: text

   同一组 gparams（batch 形状、ubatch 大小、attention 类型……）
     ↓
   生成的图在拓扑上完全一致
     ↓
   复用 nodes 数组与内存规划，只重新 set_inputs

这要求构图过程是**确定性**的：同样的输入参数必须生成同样的节点序列。llama.cpp 的
``llm_graph_params`` 就是为此设计的——所有影响拓扑的参数都被收进结构体里参与比较。

静态图的代价
================

静态图换来性能，也带来限制：

- **不能有数据相关的控制流**。无法"如果 logits 最大值超过阈值就早退"。
- **形状必须提前确定**。于是有了 ``n_ubatch`` 固定切分（第 2 章），以及 pad 到固定长度的做法。
- **MoE 需要专门算子**。专家路由不能用 if/else，只能用 ``GGML_OP_MUL_MAT_ID`` 把"按 id 选行"编码进
  矩阵乘的语义里。
- **调试更麻烦**。图是静态的，断点打不到"某次计算"，只能 dump 整张图（``ggml_graph_dump_dot`` ）看结构。

常见陷阱
============

- **以为 ``ggml_build_forward_expand`` 会清空旧图**。它的语义是"追加"，所以可以多次调用把多个输出
  合并进同一张图（多输出推理就是这么做的）。
- **忘记叶子与节点的区别**。权重是叶子，不会出现在 ``nodes`` 里，因此不会被"执行"。
- **以为 gallocr 会申请内存**。它只计算偏移；真正的 ``malloc``/``cudaMalloc`` 在后端缓冲区里。
- **修改图结构后复用内存规划**。节点数或生命周期变了就必须重新 ``alloc_graph`` ，否则会踩内存。

小结
============

- ``ggml_cgraph`` 本质是两组数组：``nodes`` （有 op、按拓扑序）与 ``leafs`` （无 op、提供数据）
- 建图是从输出张量出发的 DFS 后序遍历，哈希表去重，输出必为最后一个节点
- ``ggml_gallocr`` 通过生命周期分析复用内存，``ggml_op_can_inplace`` 进一步允许原地写
- 分配（后端缓冲区）与执行（``graph_compute``）分离；多后端时由 ``ggml_backend_sched`` 统一协调
- 静态图带来内存复用、后端切分、图复用三大能力，代价是舍弃动态控制流

图有了、内存规划好了，但 ``nodes`` 里的每个节点到底是"什么运算"？101 个算子如何组织、参数放在哪、
形状怎么检查？下一节进入算子体系。
