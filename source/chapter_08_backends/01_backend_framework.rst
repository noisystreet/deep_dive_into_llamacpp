.. _chapter-08-backend-framework:

================
后端框架
================

.. note::

   本节学习目标：把 ``ggml_backend_sched`` 从"一个黑盒"拆成可以逐行读的状态机。读完之后，你应该能回答三个
   问题：一张图里的每个算子，最终由谁决定跑在哪个设备上；图为什么会被切成好几段，切点由什么条件触发；段
   与段之间的数据拷贝，为什么不能省略、又是怎么被排进异步流水线的。

第 3 章的第六节给过一张后端抽象的全景图：设备、执行流、缓冲区三层，各自一张虚函数表。那张图回答了"接口
长什么样"，但没有回答"接口是怎么被调用的"。同一张计算图，在只有 CPU 的机器上跑一遍，和在一块 RTX 4090
上跑一遍，中间发生的调用序列完全不同——而调用序列的编排者，就是本节的主角：后端调度器。

一次 ``llama_decode`` 的栈
============================

与其从结构体定义讲起，不如先看一次推理到底调了什么。在 ``llama_context`` 的构造函数里，调度器被创建出来：

.. code-block:: cpp
   :caption: src/llama-context.cpp:597-604（节选）

   const size_t max_nodes = this->graph_max_nodes(n_tokens);

   LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

   gf_res_prev.reset(new llm_graph_result(max_nodes));
   gf_res_reserve.reset(new llm_graph_result(max_nodes));

   sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));

这里的 ``backend_ptrs`` 不是"一个后端"，而是按优先级排好的一个数组：GPU 在前，CPU 在最后。最后一个参数
``op_offload`` 对应命令行里的 ``--no-op-offload`` 取反，它决定调度器有没有权力把"权重在 CPU 上、但适合在
GPU 上算"的算子硬拉到 GPU 执行。这几个参数的含义，稍后会逐个对上源码。

创建完调度器，构造函数紧接着做了一件看起来很奇怪的事—— **构造一张"最坏情况"的图，但并不真的跑它** ：

.. code-block:: cpp
   :caption: src/llama-context.cpp:631-648（节选）

   // reserve pp (prompt processing) graph first so that buffers are only allocated once
   {
       auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
               model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
       ...
       n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
       n_nodes_pp  = ggml_graph_n_nodes(gf);
   }

``n_tokens`` 是上下文窗口大小（比如 4096），也就是说它按"一次前向处理 4096 个 token"的极端规模建图。为什么要先
走一遍这个流程？因为显存分配是这一层最贵、最不可预测的操作。如果每来一个 batch 就现分配，长上下文场景下
会反复触发重分配甚至 OOM。先按最坏规模把 buffer 量出来、一次性备好，之后真实推理就只在这块"预留地"里
切分地址，不再向驱动要内存。

这段预留逻辑的具体入口在 ``graph_reserve`` 的尾部：

.. code-block:: cpp
   :caption: src/llama-context.cpp:2448-2459（节选）

   // initialize scheduler with the specified graph
   if (split_only) {
       if (sizes) {
           ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
       } else {
           ggml_backend_sched_split_graph(sched.get(), gf);
       }
   } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
       GGML_ASSERT(!sizes);
       LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
       return nullptr;
   }

注意 ``split_only`` 这条分支：它 **只切图、不分配** 。这就是 ``llama_model`` 在 ``no_alloc`` 模式下量算每个后端
需要多少 buffer 的手段——先把图切一遍，看每个设备被分到多少节点，再据此预算。这说明切图和分配是两件可以
分开做的事，而它们共享同一套状态。理解这一点，后面读源码时就不会把 ``split_graph`` 和 ``alloc_graph``
混在一起。

调度器的状态
================

``ggml_backend_sched`` 是个相当"重"的结构体，但真正需要记住的只有四组字段：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:785-812（节选）

   struct ggml_backend_sched {
       bool is_reset; // true if the scheduler has been reset since the last graph split
       bool is_alloc;

       int n_backends;

       ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
       ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
       ggml_gallocr_t galloc;

       // hash map of the nodes in the graph
       struct ggml_hash_set  hash_set;
       int                 * hv_tensor_backend_ids; // [hash_set.size]
       struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

       int * node_backend_ids; // [graph_size]
       int * leaf_backend_ids; // [graph_size]
       ...
       // graph splits
       struct ggml_backend_sched_split * splits;
       int n_splits;
       int splits_capacity;
       ...
   };

四组字段分别是：后端列表（``backends`` 与 ``bufts``）、 **归属表** （``hv_tensor_backend_ids``，记录每个张量
被判定属于哪个后端）、 **副本表** （``hv_tensor_copies``，三维：张量 × 后端 × 副本序号）、以及 **切段结果**
（``splits``）。归属表和副本表都用同一个哈希集合索引，宏定义写得很直白：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:842-845

   #define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
   #define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
   #define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]

副本表的维度里出现了 ``copy_id``，它是第 9 章讲 pipeline parallel 时才会用到的"多副本"机制，也就是同一份
输入在每个后端上各存一份，让相邻两个 micro-batch 的计算可以重叠。默认情况下 ``n_copies`` 为 1
（``ggml-backend.cpp:1875``），副本这一维退化成常数，可以暂时忽略。

``splits`` 数组的每个元素描述"图里连续的一段节点"：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:774-783

   struct ggml_backend_sched_split {
       int backend_id;
       int i_start;
       int i_end;
       struct ggml_tensor ** inputs;
       int n_inputs;
       int inputs_capacity;
       // graph view of this split
       struct ggml_cgraph graph;
   };

``i_start`` 与 ``i_end`` 是拓扑序里的节点下标，``inputs`` 是"这一段需要从外面喂进来的张量"。注意最后那个
``ggml_cgraph graph``：它不是一个指针，而是 **内嵌的图视图** ——每个 split 会被包装成一张独立的小图，交给对应
后端执行。所以对 CUDA 来说，它看到的从来不是"整个模型的图"，而是一张只包含自己那段算子的图。这个设计
非常关键：后端实现者完全不需要理解调度，只要实现"给我一张图，我算完"。

五个 pass：谁决定算子归属
============================

``ggml_backend_sched_split_graph`` 是整个框架里最长的一个函数（``ggml-backend.cpp:1065`` 起，超过 500 行），
但它的结构是清晰的五段式。先看骨架：

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - pass
     - 做什么
   * - 1
     - 给"已经有 buffer 的张量"和"权重读者"直接定归属，其余留空
   * - 2
     - 沿拓扑序向上下扩展，把归属"传染"给相邻节点
   * - 3
     - 把能升级的节点升级到更高优先级后端；仍未归属的按"支持最多输入"兜底
   * - 4
     - 用 dst 与 view_src 反向补齐剩余张量，保证每个张量都有归属
   * - 5
     - 按归属差异切段，并为跨段张量建副本

**pass 1** 是唯一真正"看内容"的一步。它只认三条规则：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:920-948（节选）

   static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
       // assign pre-allocated nodes to their backend
       int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
       if (cur_backend_id != -1) {
           SET_CAUSE(tensor, "1.dst");
           return cur_backend_id;
       }
       ...
       // graph input
       if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
           cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
           SET_CAUSE(tensor, "1.inp");
           return cur_backend_id;
       }
       ...

规则一：张量已经在某个 buffer 里了，就去问"哪个后端同时支持这种 buffer 类型和这个算子"。注意这里的
"同时"——``ggml_backend_sched_backend_from_buffer`` 里的判断是 ``supports_buft && supports_op``
（``ggml-backend.cpp:894-899``）。权重是这一规则的典型受益者：Q4_K 权重躺在 CPU 内存里，那么读它的
``MUL_MAT`` 自然归 CPU；若权重已被 offload 到显存，就归 CUDA。 **权重的位置，就是算子归属的第一推动力。**

规则二：图输入统一给最后一个后端，也就是 CPU。这符合直觉：用户往 ``llama_batch`` 里填的 token id 本来就
在主机内存里，没必要先搬到 GPU 再读。

规则三藏在中间那段循环里，也是最容易被忽略的一条：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:950-980（节选）

   // operations with weights are preferably run on the same backend as the weights
   bool allow = true;

   // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
   allow = allow && tensor->op != GGML_OP_ROPE;

   // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
   allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

   if (allow) {
       for (int i = 0; i < GGML_MAX_SRC; i++) {
           ...
           if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
               int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
               // check if a backend with higher prio wants to offload the op
               if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                   for (int b = 0; b < src_backend_id; b++) {
                       if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                           SET_CAUSE(tensor, "1.off");
                           return b;
                       }
                   }
               }
               SET_CAUSE(tensor, "1.wgt%d", i);
               return src_backend_id;
           }
       }
   }

这段代码里有两个很"工程"的细节。第一，``ROPE`` 和 ``FLASH_ATTN_EXT`` 被显式排除在外——原因是它们身上挂着
一个特别小的权重张量（rope 的频率表只有几十 KB，attention sinks 更是每头一个数），如果按"权重在哪就去哪"
判断，会因为一个巴掌大的张量把整个算子钉在 CPU 上，得不偿失。第二，``op_offload`` 那条分支是给
"权重留在内存、但计算值得上 GPU"的场景准备的：它要求后端自己通过 ``offload_op`` 表态，而不是调度器替它
做主。这是一种 **能力下沉** ——调度器不懂硬件，硬件自己说"这个我能占便宜"。

**pass 2** 做的是"传染"：从已归属的节点出发，沿拓扑序向前、向后各扫一遍，只要邻居算子也被该后端支持，
就跟着归过去。

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1123-1148（节选）

   // pass 2: expand current backend assignments
   // assign the same backend to adjacent nodes
   // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
   // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
   ...
   // expand gpu down
   {
       int cur_backend_id = -1;
       for (int i = 0; i < graph->n_nodes; i++) {
           ...
           if (*node_backend_id != -1) {
               if (*node_backend_id == sched->n_backends - 1) {
                   // skip cpu (lowest prio backend)
                   cur_backend_id = -1;
               } else {
                   cur_backend_id = *node_backend_id;
               }
           } else if (cur_backend_id != -1) {
               ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
           }
       }
   }

注释写得比代码更值钱：CPU 是"最低优先级后端"，扩展时会被主动跳过。效果是 GPU 的归属会一路蔓延，把夹在
两个 GPU 算子之间的、自己没有强归属的算子（比如 RMSNorm、RoPE、逐元素加）全都吞进 GPU 段；而 CPU 只在
"权重真的在内存里"或者"两边都是 CPU 算子"时才保留自己的地盘。 **这让段数尽量少** ——每多一段就多一次设备
同步，代价可能比算子本身还高。

这里有个重要的工程取舍值得说明：为什么不干脆"谁支持就给谁"，而要先传染再补漏？因为归属的目标不是
"每个算子跑在最快的设备上"，而是"整体段数最少、拷贝最少"。一个 RMSNorm 在 GPU 上算和 CPU 上算的绝对
时间差可能只有几微秒，但把它判给 CPU 就会把一段 GPU 计算劈成两半，多出一次同步和一次拷贝。传染机制
本质上是在做 **局部性优化** 。

**pass 3** 处理两类遗留问题：还没归属的，以及"归属对了但可以更好"的。

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1239-1261（节选）

   } else {
       // assigned node: upgrade to higher prio backend if possible
       for (int b = 0; b < *node_backend_id; b++) {
           if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
               bool supported = true;
               for (int j = 0; j < GGML_MAX_SRC; j++) {
                   struct ggml_tensor * src = node->src[j];
                   if (src == NULL) {
                       continue;
                   }
                   if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                       supported = false;
                       break;
                   }
               }
               if (supported) {
                   *node_backend_id = b;
                   SET_CAUSE(node, "3.upg");
                   break;
               }
           }
       }
   }

升级的条件里那句 ``sched->bufts[b] == sched->bufts[*node_backend_id]`` 很有意思：只有当两个后端 **共用同一种
buffer 类型** 时才允许升级。为什么？因为共用 buffer 类型意味着数据不用搬——指针换个解释方式而已。典型的
例子是 BLAS 后端和 CPU 后端都用普通主机内存：一个矩阵乘法判给了 CPU，但 BLAS 也能算且更快，那就可以原地
升级，零拷贝成本。反过来，若要从主机内存"升级"到显存，就必须插一次真实拷贝，这时候宁可让它在 CPU 上算。

**pass 4** 是收尾：视图张量跟随它的 ``view_src``，其余未归属的源张量跟随消费者，最后再兜底扫一遍。
这一步结束时有一句断言，它划定了整个框架的底线：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1289-1293

   // if the node is still unassigned, assign it to the first backend that supports it
   for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
       ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
   }
   GGML_ASSERT(*cur_backend_id != -1);

每个节点都必须有归属，否则直接崩。而"总有一个后端能接住它"这件事，是靠 ``ggml_backend_sched_new`` 里的
一句断言保证的：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1851-1860（节选）

   ggml_backend_sched_t ggml_backend_sched_new(
           ggml_backend_t * backends,
           ggml_backend_buffer_type_t * bufts,
           int n_backends,
           size_t graph_size,
           bool parallel,
           bool op_offload) {
       GGML_ASSERT(n_backends > 0);
       GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
       GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);
       ...
   }

最后一个后端必须是 CPU，这不是建议，是硬约束。它是整个调度算法的"兜底设备"，也是 pass 1 里图输入的默认
归宿。写第三方后端时若把 CPU 拿掉，第一张图就会在断言上炸掉。

切段：三个触发条件
====================

归属确定之后，pass 5 把它翻译成段。直觉上"归属变化就切"，但真实代码里还有两个额外条件：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1323-1372（节选）

   // check if we should start a new split based on the sources of the current node
   bool need_new_split = false;
   if (node_backend_id == cur_backend_id && split->n_inputs > 0) {
       for (int j = 0; j < GGML_MAX_SRC; j++) {
           struct ggml_tensor * src = node->src[j];
           ...
           // check if a weight is on a different and incompatible backend
           // by starting a new split, the memory of the previously offloaded weights can be reused
           if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
               int src_backend_id = tensor_backend_id(src);
               if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                   need_new_split = true;
                   break;
               }
           }
           // check if the split has too many inputs
           if (split->n_inputs >= split->inputs_capacity) {
               ...
           }
       }
   }

   if (node_backend_id != cur_backend_id || need_new_split) {
       split->i_end = i;
       i_split++;
       ...
   }

三个触发条件是：

1. **后端不同** 。最常见，也是最直觉的。
2. **权重来自不兼容的后端** 。即使算子本身归属没变，只要它读的权重躺在一个当前段用不了的 buffer 里，
   也要断开。注释里那句"by starting a new split, the memory of the previously offloaded weights can be
   reused"点出了动机：切段之后，上一段的临时显存可以被复用，而不用把一大块权重搬过来。
3. **输入张量太多** 。``GGML_SCHED_MAX_SPLIT_INPUTS`` 默认是 30，超了就只能断开。

这里需要澄清一个常见误解：很多资料说"部分 offload 会在每个层边界切段"，这只在"层与层之间设备不同"时成立。
如果一段连续的层都在 GPU 上，它们会合并成一个巨大的 split，中间不产生任何拷贝。真正决定速度的，是
**设备切换的次数** ，而不是层的数量。

段间拷贝：为什么省不掉
========================

每一段的 ``inputs`` 记录着"从别的段借来的张量"。执行时，这些张量必须当场出现在当前设备上：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1678-1698（节选）

   // copy the input tensors to the split backend
   for (int input_id = 0; input_id < split->n_inputs; input_id++) {
       ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
       struct ggml_tensor * input = split->inputs[input_id];
       struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

       if (input->flags & GGML_TENSOR_FLAG_INPUT) {
           // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
           ...
           ggml_backend_tensor_copy(input, input_cpy);
       } else {
           // wait for the split backend to finish using the input before overwriting it
           ...
       }
   }

注意 ``input_cpy`` 是从副本表里取的。也就是说，拷贝的目标不是"临时变量"，而是 **预先分配在目标后端上的
常驻副本** 。这些副本在切图时就已经建好（``ggml-backend.cpp:1409-1420`` 那段），因此运行时没有分配开销，
只有一次 DMA。

更值得看的是中间那段 MoE 的特殊处理，它是"框架为性能让步"的典型：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1700-1710（节选）

   // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
   ggml_tensor * node = split->graph.nodes[0];
   if (split->graph.n_nodes > 0 &&
       ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
       ggml_backend_buffer_is_host(input->buffer) && (
       (node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID)
       )) {

       const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
       ...

MoE 模型的专家权重在 CPU 内存里可能有几十 GB，而一个 token 只激活其中几个。如果整块拷过去，收益就被
拷贝吃光了。所以调度器在这里"偷看"了第一个节点：如果是 ``MUL_MAT_ID`` （按 id 取专家的矩阵乘），就先
读一遍 ids 张量，找出被激活的专家， **只拷这些专家的权重** 。这段代码把"调度器"和"算子语义"耦合在了一起，
算不上优雅，但它换来的是 MoE 部分 offload 从"不可用"变成"勉强可用"。

事件与异步：流水线是怎么搭起来的
================================

最后一个问题：既然 ``graph_compute`` 是异步的，那多个 split 之间怎么保证顺序？答案在循环末尾和开头的一对
操作：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1668-1676 与 1840-1845（节选）

   // ensure the previous split's async work has completed before we start
   // this split, the allocator may have reused buffer regions across splits
   if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
       if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
           ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
       } else {
           ggml_backend_synchronize(sched->backends[prev_backend_id]);
       }
   }
   ...
   // record the event of this split
   if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
       ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
   }

每段执行完立刻在它所属后端上记一个事件，下一段开始前按需等待。注释里给出的理由是"allocator 可能跨段复用
了 buffer 区间"——如果后端支持事件，等待只发生在相关流上；不支持就退化成整设备同步。这就是为什么
``ggml_backend_dev_caps`` 里专门有一个 ``events`` 能力位（``ggml/include/ggml-backend.h:148-159``）。

.. mermaid::

   sequenceDiagram
       participant CPU as CPU 后端
       participant GPU as CUDA 后端
       participant S as 调度器
       S->>CPU: split 0：embedding + GET_ROWS
       CPU-->>S: event_record(cpu)
       S->>S: 等待 event(cpu)，拷贝 hidden 到显存
       S->>GPU: split 1：20 层 attention + FFN
       GPU-->>S: event_record(cuda)
       S->>S: 等待 event(cuda)，拷贝 logits 到内存
       S->>CPU: split 2：output norm + LM head

把这张图和 pass 2 的"传染"机制放在一起看，就能理解为什么全量 offload 通常只有两三个 split，而部分 offload
的 split 数会随层数线性增长——增长的不是"层"，而是"设备切换点"。

调试手段
==========

框架再复杂，也有现成的观察窗口。设置环境变量 ``GGML_SCHED_DEBUG=1`` 会打印每段的概况，``=2`` 还会打印每个
节点的归属、大小和判定原因（就是源码里那些 ``SET_CAUSE`` 埋点）：

.. code-block:: cpp
   :caption: ggml/src/ggml-backend.cpp:1017-1031（节选）

   if (sched->debug > 1) {
       ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
       GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
           fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
           graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
       ...
   }

输出里的 ``1.wgt3``、``2.sup``、``3.upg`` 这些标记，正好对应前面讲的 pass 编号。遇到"性能不符合预期"的
问题时，先看一遍这张表，通常比读代码更快定位——你会立刻发现是某个小算子把切段搞碎了，还是权重意外留在了
CPU 上。

小结
============

- 调度器在 ``llama_context`` 构造时创建，参数里藏着后端优先级、pipeline parallel 与 op offload 三个开关
- 图会被"预演"一遍做预留：先切图量尺寸，再一次性分配，避免运行时反复申请显存
- 归属由五个 pass 决定：先按权重与输入定锚点，再向邻接传染，然后升级与补漏，最后必须人人有归属
- 切段有三个触发条件：后端变化、权重 buffer 不兼容、单段输入过多；设备切换次数才是性能关键
- 段间拷贝目标是预先在目标后端建好的常驻副本，运行时无分配开销；MoE 场景只拷被激活的专家
- 同步靠每段结束时记录的事件，能力位 ``events`` 决定是流级等待还是整设备同步
- ``GGML_SCHED_DEBUG=2`` 能直接告诉你每个算子的归属与判定原因

框架这一层讲完了，但框架本身不产生任何计算。下一节我们钻进最"不起眼"却最常被使用的那一端：CPU 后端。
它既是所有平台的兜底实现，也是理解"量化权重怎么参与点积"的最佳样本——毕竟 CUDA 的 ``mmq`` 内核，做的事
和 CPU 上的 ``vec_dot`` 内核在数学上完全一样，只是搬到了另一块芯片上。
