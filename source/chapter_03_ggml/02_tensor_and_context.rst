.. _chapter-03-tensor-and-context:

================
张量与上下文
================

.. note::

   本节学习目标：读懂 ``ggml_tensor`` 的 336 个字节——``ne``/``nb`` 如何描述内存布局、为什么
   ``ne[0]`` 是最内层维度、arena 内存池怎么分配对象，以及 view 为什么能做到零拷贝。

上一节那个程序里，三个张量各占 16 字节数据，却用掉了 83,760 字节内存。这个反差是理解 GGML 内存模型的
入口。我们先从一个更小的问题开始：一个 float 数组，GGML 是怎么描述它的？

一个张量要回答的四个问题
============================

假设有一块 4×3 的 float 矩阵。要访问第 ``(i, j)`` 个元素，程序至少需要知道四件事：元素类型（占几字节）、
每一维有多少元素、每一维之间隔多少字节、数据从哪开始。``ggml_tensor`` 的核心字段就是对这四个问题的回答：

.. code-block:: c
   :caption: ggml/include/ggml.h:673

   struct ggml_tensor {
       enum ggml_type type;          // 元素类型
       struct ggml_backend_buffer * buffer;  // 数据所在的后端缓冲区

       int64_t ne[GGML_MAX_DIMS];    // number of elements，每一维的元素个数
       size_t  nb[GGML_MAX_DIMS];    // stride in bytes，每一维的步长

       enum ggml_op op;              // 这个张量由哪个算子产生
       int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];  // 算子参数
       int32_t flags;
       struct ggml_tensor * src[GGML_MAX_SRC];   // 输入张量（最多 10 个）

       struct ggml_tensor * view_src; // 如果是视图，指向源张量
       size_t               view_offs;

       void * data;                  // 数据指针
       char name[GGML_MAX_NAME];
       void * extra;
       char padding[8];
   };

在 x86_64 上 ``sizeof(struct ggml_tensor) == 336`` 。注意这 336 字节里**没有元素数据**，只有描述。

``ne`` 和 ``nb``：布局的全部秘密
====================================

``ne`` 好理解，``nb`` 需要一点推导。创建张量时，GGML 按固定规则填 ``nb``：

.. code-block:: c
   :caption: ggml/src/ggml.c:1820 附近（ggml_new_tensor_impl 节选）

   result->nb[0] = ggml_type_size(type);
   result->nb[1] = result->nb[0]*(result->ne[0]/ggml_blck_size(type));
   for (int i = 2; i < GGML_MAX_DIMS; i++) {
       result->nb[i] = result->nb[i - 1]*result->ne[i - 1];
   }

以 ``F32`` 的 4×3 矩阵为例：``nb[0] = 4`` （一个 float 4 字节），``nb[1] = 4 * 4 = 16`` （一行 4 个
float 共 16 字节），``nb[2] = 16 * 3 = 48`` （整个矩阵 48 字节）。于是 ``(i, j)`` 的地址就是
``data + i*nb[0] + j*nb[1]`` 。

这段代码透露了 GGML 的第一个"反直觉"设计：**``ne[0]`` 是最内层、连续存储的维度**。用数学写法，
GGML 把张量存成列主序（column-major），而 PyTorch / NumPy 默认是行主序。所以一个形状为 ``[4, 3]`` 的
GGML 张量，对应 PyTorch 里的 ``[3, 4]`` 再转置。第一次读 GGML 代码时看到 ``ne[0] = n_embd`` 却对应
"特征维"，往往就是在这里绕晕的。

为什么 ``nb[1]`` 要除以 ``ggml_blck_size`` ？因为**量化类型的一个"元素"其实是若干权重打包成的块**。
比如 ``Q4_0`` 的块大小是 32，``nb[1]`` 算的是"一行有多少个字节"，而行内是 ``ne[0]/32`` 个块，每块 18
字节。这个除法不是可选的优化，而是量化布局的硬约束（下一节展开）。

不连续的张量
================

上面的规则只在"紧凑连续"时成立。一旦做过 ``permute`` （转置）或 ``view`` ，``nb`` 就不再满足
``nb[i] = nb[i-1] * ne[i-1]`` ，而可能"倒挂"。GGML 因此提供了一组判断函数：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 函数
     - 含义
   * - ``ggml_is_contiguous``
     - 元素可以按扁平索引连续遍历（无空洞、无置换）
   * - ``ggml_is_contiguous_1`` / ``_2``
     - 从第 1 / 2 维起连续（高维连续，低维可能不连续）
   * - ``ggml_is_permuted``
     - 发生过维度置换
   * - ``ggml_is_transposed``
     - 前两维被交换

后端的 kernel 往往只支持某几种连续性，这就是为什么图里会出现 ``GGML_OP_CONT`` （把张量物化成连续布局）
这种"看起来什么都没做"的算子。

上下文：一块 arena，一次 bump 分配
=======================================

``ggml_context`` 的内部结构极其简单：

.. code-block:: c
   :caption: ggml/src/ggml.c:974

   struct ggml_context {
       size_t mem_size;
       void * mem_buffer;
       bool   mem_buffer_owned;
       bool   no_alloc;

       int    n_objects;
       struct ggml_object * objects_begin;
       struct ggml_object * objects_end;
   };

它就是"一块内存 + 一个对象链表"。所有分配都发生在这块内存内部，方式是纯粹的 bump 指针：

.. code-block:: c
   :caption: ggml/src/ggml.c:1707（ggml_new_object 节选）

   const size_t cur_offs = obj_cur == NULL ? 0 : obj_cur->offs;
   const size_t cur_size = obj_cur == NULL ? 0 : obj_cur->size;
   const size_t cur_end  = cur_offs + cur_size;

   size_t size_needed = GGML_PAD(size, GGML_MEM_ALIGN);   // 16 字节对齐

   if (cur_end + size_needed + GGML_OBJECT_SIZE > ctx->mem_size) {
       // 放不下了
       return NULL;
   }

   *obj_new = (struct ggml_object) {
       .offs = cur_end + GGML_OBJECT_SIZE,
       .size = size_needed,
       ...
   };

三个关键事实：

1. **没有 free**。释放只能整个 context 一起 ``ggml_free`` 。这让分配退化成"指针加法"，单次开销是几个
   纳秒——对比 ``malloc`` 的几十到几百纳秒，这是 LLM 推理里上千次张量创建的可行前提。
2. **每个对象有 32 字节头** （``struct ggml_object`` on x86_64），加上 16 字节对齐的填充。所以一个张量
   实际占用 ``336 + 数据 + 对齐损耗`` 。
3. **内存不够不会自动扩容**，只会返回 ``NULL`` 或直接 abort。这就是 ``mem_size`` 必须提前估好的原因，
   也是很多新手第一次用 GGML 时遇到 ``not enough space in the context's memory pool`` 的来源。

回到开头那个 83,760 字节：三个 16 字节张量本身只占约 1 KB，剩下的大头是**计算图**。``ggml_new_graph``
按 ``GGML_DEFAULT_GRAPH_SIZE = 2048`` 预分配了若干组指针数组和去重哈希表——即使图里只有一个节点，也要
先占下这些位置。这解释了"为什么小例子也要 16 MB 池子"：池子是预留上限，不是实际用量。

``no_alloc``：推理时的关键开关
==================================

``ggml_init_params`` 里有一个常被忽略的字段：

.. code-block:: c
   :caption: ggml/include/ggml.h 中的 ggml_init_params

   struct ggml_init_params {
       size_t mem_size;    // 元信息内存池大小
       void * mem_buffer;  // 外部提供的内存（NULL 则内部申请）
       bool   no_alloc;    // true = 只分配张量元信息，数据留空
   };

当 ``no_alloc = true`` 时，``ggml_new_tensor_impl`` 只分配 336 字节的结构体，``data`` 保持 ``NULL``：

.. code-block:: c
   :caption: ggml/src/ggml.c:1789 附近

   if (view_src == NULL && !ctx->no_alloc) {
       // allocate tensor data in the context's memory pool
       obj_alloc_size = data_size;
   }

推理时几乎总是这样用：先用一个小 context 建好上千个张量的"骨架"，再由后端一次性分配 GPU 缓冲区，把
``data`` 指针挂上去。这样一来，**元信息在主机内存，数据在显存**，两者解耦。第 6 节会看到后端如何完成
这步挂载。

view：零拷贝的形状变换
==========================

``ggml_view_tensor`` 只做一件事：复制源张量的描述，改掉 ``view_src`` 和 ``view_offs`` ：

.. code-block:: c
   :caption: ggml/src/ggml.c:1962

   struct ggml_tensor * ggml_view_tensor(
           struct ggml_context * ctx,
           struct ggml_tensor * src) {
       struct ggml_tensor * result = ggml_new_tensor_impl(ctx, src->type, GGML_MAX_DIMS, src->ne, src, 0);
       // ...
       return result;
   }

注意传给 ``ggml_new_tensor_impl`` 的是 ``src`` 本身作为 ``view_src`` ，并且 ``obj_alloc_size`` 为 0——
**没有分配任何数据**。之后可以在这个视图上继续 ``ggml_reshape`` （改 ``ne`` 和 ``nb`` ）、
``ggml_permute`` （重排 ``ne``/``nb`` 的顺序）、``ggml_view_2d`` （带偏移的切片），全都是零拷贝。

代价是视图的布局可能不再连续，后端 kernel 未必支持；必要时用 ``ggml_cont`` 花一次拷贝把它物化。这个
"视图 vs 物化"的取舍在图优化里反复出现。

常见陷阱
============

- **用行主序思维读 ``ne``**。GGML 的 ``ne[0]`` 连续，PyTorch 的最后维连续。转换权重时搞反会得到
  "数值正确但结果全错"的诡异现象。
- **假定 ``nb`` 满足递推关系**。permute 之后不满足，必须用 ``ggml_is_contiguous`` 系列函数判断。
- **在循环里反复 ``ggml_init`` / ``ggml_free``**。arena 的正确用法是"一个大池子，全程复用"；频繁
  创建销毁反而比 malloc 更慢。
- **``no_alloc = true`` 后直接读 ``tensor->data``**。此时它是 ``NULL``，需要先让后端分配并 ``set_tensor`` 。
- **忘记 ``GGML_MAX_DIMS = 4``**。GGML 张量最多 4 维；更高维要被压平（这正是 ``ggml_reshape_4d`` 存在
  的原因）。

小结
============

- ``ggml_tensor`` 是 336 字节的**描述**：``ne`` 存元素数、``nb`` 存字节步长，元素数据在别处
- ``ne[0]`` 是最内层连续维度（列主序），与 PyTorch 相反；``nb`` 的递推只在连续布局下成立
- ``ggml_context`` 是 arena：bump 分配、整体释放、不自动扩容；每个对象带 32 字节头
- ``no_alloc`` 把"元信息"与"数据"解耦，是推理场景的默认姿势
- view / reshape / permute 都是零拷贝，靠 ``view_src`` + ``view_offs`` 实现
- 那 83 KB 主要花在图的预分配数组上，不是张量数据

下一节我们进入 ``nb[0]`` 里那个 ``ggml_type_size``——为什么它可以不是 4，而是 18 字节对应 32 个权重？
这就是量化类型的世界。
