.. _chapter-03-ggml-intro:

===============
GGML 是什么
===============

.. note::

   本节学习目标：用一个 20 行的 C 程序把 GGML 跑起来，通过"看得见的输出"理解它的三个核心对象
   （张量、上下文、计算图），以及它与 llama.cpp 的边界在哪里。

前两章里，GGML 一直是个黑盒：``llama_decode`` 说"构图并执行"，然后就把活交给了它。从这一章开始，
我们拆开这个黑盒。但先别急着看结构体定义——先跑一个最小程序，让自己"看见" GGML 在做什么。

一个能跑的最小例子
======================

下面这段 C 代码不加载任何模型，只做一件事：把两个长度为 4 的向量相加。

.. code-block:: c
   :caption: ggml_demo.c —— 最小的 GGML 程序

   #include "ggml.h"
   #include "ggml-cpu.h"
   #include <stdio.h>

   int main(void) {
       struct ggml_init_params params = {
           /*.mem_size   =*/ 16*1024*1024,
           /*.mem_buffer =*/ NULL,
           /*.no_alloc   =*/ false,
       };
       struct ggml_context * ctx = ggml_init(params);

       struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
       struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);

       float * pa = (float *) a->data;
       float * pb = (float *) b->data;
       for (int i = 0; i < 4; ++i) {
           pa[i] = (float) i;
           pb[i] = 10.0f * (float) i;
       }

       struct ggml_tensor * c = ggml_add(ctx, a, b);

       struct ggml_cgraph * gf = ggml_new_graph(ctx);
       ggml_build_forward_expand(gf, c);

       ggml_backend_t backend = ggml_backend_cpu_init();
       ggml_backend_graph_compute(backend, gf);

       printf("a + b =");
       for (int i = 0; i < 4; ++i) {
           printf(" %.1f", ((float *) c->data)[i]);
       }
       printf("\n");
       printf("used mem = %zu bytes, graph nodes = %d\n",
              ggml_used_mem(ctx), ggml_graph_n_nodes(gf));

       ggml_backend_free(backend);
       ggml_free(ctx);
       return 0;
   }

编译时只需要链接 ggml 的三个库（以本书的构建方式为例）：

.. code-block:: bash

   gcc -O2 -I ggml/include ggml_demo.c \
       -L build/bin -lggml -lggml-base -lggml-cpu \
       -Wl,-rpath,$PWD/build/bin -o ggml_demo
   ./ggml_demo

在基线版本上，输出是：

.. code-block:: text

   a + b = 0.0 11.0 22.0 33.0
   used mem = 83760 bytes, graph nodes = 1

两行输出，两个值得追问的数字：**为什么一次加法要申请 16 MB 内存池、实际用掉 83 KB？为什么图里只有 1 个
节点，却需要显式 ``build_forward`` ？** 这两个问题分别指向 GGML 的两个核心设计：arena 内存管理，和
静态计算图。

三个核心对象
================

把上面的程序按对象拆开，GGML 的世界里其实只有三样东西：

.. list-table::
   :header-rows: 1
   :widths: 20 46 34

   * - 对象
     - 是什么
     - 在本例中的角色
   * - ``ggml_context``
     - 一块 arena 内存池 + 对象链表
     - 所有张量、图的元信息都从这 16 MB 里切
   * - ``ggml_tensor``
     - 一段数据的描述：形状、步长、类型、op
     - ``a`` / ``b`` / ``c``，各 4 个 float
   * - ``ggml_cgraph``
     - 由张量节点组成的有向无环图
     - 只有一个节点 ``c = add(a, b)``

注意一个反直觉的点：**``ggml_add`` 并没有做加法**。它只是创建了一个 ``op = GGML_OP_ADD`` 的张量节点，
把 ``a``、``b`` 记进 ``src[]``。加法真正发生在 ``ggml_backend_graph_compute`` 里。这是理解 GGML 的第一道
门槛：**这里的"函数调用"是"构图"，不是"计算"** 。

.. mermaid::

   graph LR
       A["ggml_new_tensor_1d"] --> T1["tensor a"]
       A --> T2["tensor b"]
       T1 --> ADD["ggml_add<br/>只建节点，不算"]
       T2 --> ADD
       ADD --> C["tensor c<br/>op=ADD, src={a,b}"]
       C --> G["ggml_cgraph"]
       G --> E["graph_compute<br/>真正执行"]
       E --> R["c->data 被写入"]

对应的源码位置很清楚：``ggml_add`` 在
`ggml/src/ggml.c:2073 <file:///home/gzz/source/llama.cpp/ggml/src/ggml.c#L2073>`__ ，函数体转给
``ggml_add_impl`` ，后者只做两件事——新建一个结果张量，把 ``result->op`` 置为 ``GGML_OP_ADD`` ，并把
``a``、``b`` 记进 ``src[]``；而真正的执行入口 ``ggml_backend_cpu_graph_compute`` 在
`ggml/src/ggml-cpu/ggml-cpu.cpp:170 <file:///home/gzz/source/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.cpp#L170>`__ 。

为什么值得这么绕？
======================

如果只是做一次向量加法，直接写 ``for`` 循环显然更简单。GGML 选择"先构图、再执行"，是为了解决三个在 LLM
推理里绕不开的问题。

**第一，内存复用。** Transformer 前向有上百个算子，中间张量的生命周期高度重叠。建成图之后，
``ggml_gallocr`` 可以在执行前精确算出每个张量的存活区间，让互不重叠的张量复用同一块显存。这在 8 GB
显存跑 7B 模型时是决定性的（第 4 节展开）。

**第二，后端无关。** 图是对计算的抽象描述，同一张图可以交给 CPU、CUDA、Metal 执行。后端只需要实现
"某个 op 怎么算"，不需要知道模型结构。

**第三，执行优化。** 图是静态的，因此可以复用：形状不变的 decode 步骤可以反复用同一张图、同一份内存
规划，省掉重复的构图开销（第 2 章讲过的 graph reuse，其底层就是这个能力）。

代价也很明确：**静态图无法表达动态控制流**。所以像 MoE 这种"按 token 选专家"的逻辑，不能用 if/else
表达，只能引入 ``GGML_OP_MUL_MAT_ID`` 这种"带索引的矩阵乘"算子，把路由编码进算子语义（第 5 节）。

与 llama.cpp 的边界
========================

一个常被混淆的问题：GGML 和 llama.cpp 到底谁是谁？看目录就清楚了：

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 目录
     - 内容
   * - ``ggml/``
     - 通用张量库：张量、图、算子、后端。**完全不知道"Transformer"是什么**
   * - ``src/``
     - llama.cpp 库：模型语义、KV Cache、采样、分词。**不知道"算子怎么在 GPU 上实现"**

``ggml/`` 里的代码没有一行提到 attention、RoPE 之外的模型概念（RoPE 作为通用算子保留是历史原因）。
反过来，``src/`` 里的代码没有任何 CUDA API 调用。两边通过 ``ggml_tensor`` / ``ggml_cgraph`` 这一组
数据结构通信。

这种切分让 GGML 能被其它项目复用——whisper.cpp、stable-diffusion.cpp 等都在用它，而 llama.cpp 也能
自由更换后端。第 2 章的分层图在这里得到了源码级的印证。

三个容易犯的错
==================

- **以为 ``ggml_add`` 会立刻算出结果**。它只建节点；不 ``build_forward`` 就执行，什么都不会发生。
- **以为 ``ggml_tensor->data`` 一定有效**。在 ``no_alloc = true`` 模式下（推理时的常用模式），``data``
  为 ``NULL``，数据要等后端分配缓冲区后才挂上。
- **用 PyTorch 的维度顺序去理解 GGML**。GGML 的 ``ne[0]`` 是最内层维度（类似列主序），和 PyTorch 的
  最后一维连续恰好相反。下一节会专门讲这个坑。

小结
============

- GGML 是一个通用张量库，核心只有三个对象：``ggml_context`` （arena）、``ggml_tensor`` （数据描述）、
  ``ggml_cgraph`` （计算图）
- 算子函数**只构图不计算**；真正的执行在 ``graph_compute``
- 选择静态图换来三件事：内存复用、后端无关、图复用
- 代价是无法表达动态控制流，MoE 这类逻辑要靠专门算子编码
- ``ggml/`` 与 ``src/`` 的边界是"张量计算"与"模型语义"

现在你已经能让 GGML 做一次加法了。但那个"83,760 字节"的内存开销、以及 ``a->data`` 到底指向哪里，
还没有解释。下一节我们打开 ``ggml_tensor`` 和 ``ggml_context`` ，看这 336 字节的结构体里到底装了什么。
