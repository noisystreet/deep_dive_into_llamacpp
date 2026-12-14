.. _chapter-07-logits-processing:

================
Logits 处理
================

.. note::

   本节学习目标：弄清楚 ``decode`` 交出来的那一行 logits 是怎么变成"可采样的候选数组"的，
   为什么"处理"和"采样"在现在的 llama.cpp 里是同一套接口，以及在 15 万行候选上做变换时
   代码用了哪些手法避免每步都付出全额开销。

上一节结束时，``decode`` 把一行长度为 ``n_vocab`` 的 ``float`` 拷贝回 CPU。这一行就是模型对
"下一个 token"的原始打分：数值可正可负、没有归一化、顺序是 token id 顺序。最直接的做法是取
最大值——那就是贪心解码。可一旦我们想要"不那么死板"的输出，就必须在取最大值之前对这份分数
做点什么。

问题在于"做点什么"远不止一种：调温度、惩罚重复、屏蔽非法 token、按语法过滤、按概率截断……
如果每加一个功能就改一次 ``decode``，这个函数会膨胀成几十个布尔参数。llama.cpp 早年的做法是
一套独立的 ``llama_logits_processor`` 回调链，而在当前版本里它已经整体消失，被并进了采样器链。
这一节要讲的，就是这条链的入口：原始分数如何被装进一个带状态的候选数组，又是谁在改它。

从 float 数组到候选数组
==========================

采样的入口是 ``llama_sampler_sample``
（`src/llama-sampler.cpp:895 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L895>`__ ）。
它的注释把它自己描述成五步的简写（`include/llama.h:1532-1538 <file:///home/gzz/source/llama.cpp/include/llama.h#L1532>`__ ），
其中第一步就是把裸 ``float`` 数组"打包"成 ``llama_token_data``：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:938-952（节选）

   } else {
       const auto * logits = llama_get_logits_ith(ctx, idx);
       GGML_ASSERT(logits != nullptr);
       cur.resize(n_vocab);
       for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
           cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
       }
   }

   llama_token_data_array cur_p = {
       /* .data       = */ cur.data(),
       /* .size       = */ cur.size(),
       /* .selected   = */ -1,
       /* .sorted     = */ false,
   };

``llama_token_data`` 只有三个字段：``id``、``logit``、``p``
（`include/llama.h:229-233 <file:///home/gzz/source/llama.cpp/include/llama.h#L229>`__ ）。看着像是
把 ``float`` 数组换了个壳，其实多了两样关键的东西：

- ``id`` **跟着数据走**。原始数组的下标即 token id，一旦某个采样器想重排、截断数组，下标就失去
  意义了。把 id 嵌进元素里，后续所有就地操作都不必回头维护"下标 → token"的映射。
- ``p`` **有独立存放位置**。logit 和概率是两个阶段的值：裁剪类采样器只动 logit，选择类采样器才
  算概率。分开存，意味着 softmax 可以反复做而不污染原始分数。

``cur_p`` 还有两个字段决定了整条链的契约：``selected`` 初始化为 ``-1``，``sorted`` 为 ``false``。
它们不是内部实现细节，而是 **采样器之间约定俗成的握手协议**：

.. list-table::
   :header-rows: 1
   :widths: 16 40 44

   * - 字段
     - 语义
     - 为什么不能省
   * - ``selected``
     - 被选中元素在数组中的下标，``-1`` 表示尚未选择
     - 选择型采样器（greedy/dist/mirostat）只写这个字段，不返回 token；由调用方统一取
   * - ``sorted``
     - 数组是否已按 logit 降序排列
     - 排序是链上最贵的操作之一，靠这个标志避免重复排；任何破坏顺序的变换必须把它置回 ``false``

``sorted`` 这个标志在头文件里还专门写了警告："不要假设数据已排序——永远检查这个标志"
（`include/llama.h:240 <file:///home/gzz/source/llama.cpp/include/llama.h#L240>`__ ）。原因是链上
不同节点的行为不一致：``top-k`` 会排好再截断，``penalties`` 会改 logit 但明确把 ``sorted`` 置回
``false`` （`src/llama-sampler.cpp:2979 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2979>`__ ），
而 ``dist`` 根本不关心顺序。任何"上游保证有序"的假设都会在某个组合下失效。

填好数组后，调用就进入了两段式：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:954-962（节选）

   llama_sampler_apply(smpl, &cur_p);

   GGML_ASSERT(cur_p.selected >= 0 && cur_p.selected < (int32_t) cur_p.size);

   auto token = cur_p.data[cur_p.selected].id;

   llama_sampler_accept(smpl, token);

   return token;

``apply`` 负责"改分布"，``accept`` 负责"通知所有节点：这个 token 已经产生了"。
后者是状态型采样器能工作的前提——``penalties`` 要知道历史，``DRY`` 要维护后缀窗口，
``grammar`` 要推进状态机。它们不读 logits 的历史，只读"我接受过的 token"。

.. note::

   ``apply`` 断言了 ``selected`` 必须有效。这意味着 **链的最后一个节点必须会做选择**。
   如果你自己拼了一条只有 ``top-k`` 的链，调用会在断言处崩溃。``common`` 的实现之所以在链尾
   无条件补一个 ``dist`` （`common/sampling.cpp:394-400 <file:///home/gzz/source/llama.cpp/common/sampling.cpp#L394>`__ ），
   就是为了满足这个契约。

三类变换：数值、裁剪、选择
==============================

把链上现有的节点按"对数组做了什么"分类，会发现它们只有三种动作：

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - 类别
     - 代表
     - 对 ``cur_p`` 的影响
   * - 数值变换
     - ``temp``、``penalties``、``logit_bias``、``xtc``
     - 逐元素改 ``logit``，不改变 ``size``；破坏排序
   * - 裁剪
     - ``top-k``、``top-p``、``min-p``、``top-n-sigma``、``typical-p``
     - 把不合格元素的 ``logit`` 置为 ``-INFINITY``，或直接缩小 ``size``
   * - 选择
     - ``greedy``、``dist``、``mirostat``、``adaptive-p``
     - 只写 ``selected``，可能顺带算 ``p``

这个分类解释了为什么"处理"和"采样"能共用一套接口：它们都是"输入候选数组、输出候选数组"
的纯变换，差别只在于最后谁写了 ``selected``。早年 ``logits processor`` 与 ``sampler`` 分成两套
API，导致同一个功能（比如重复惩罚）要在两处各实现一遍；合并之后，``grammar`` 这种既需要看
历史（``accept``）又需要改分数（``apply``）的组件，终于不需要跨 API 传递状态了。

惩罚项：把历史压进一次 O(候选数) 的遍历
==========================================

``penalties`` 是数值变换里最有代表性的一个。它要解决的是"模型倾向于重复自己"，做法是对
出现过的 token 打折。难点在于既要看历史，又不能每步扫一遍全文。

它的状态只有两个容器
（`src/llama-sampler.cpp:2878-2883 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2878>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2878-2883（节选）

   ring_buffer<llama_token>        prev;
   std::unordered_map<llama_token, int> token_count;

   int32_t penalty_last_n;
   float   penalty_repeat;
   float   penalty_freq;
   float   penalty_present;

``prev`` 是长度固定为 ``penalty_last_n`` 的环形缓冲，``token_count`` 是窗口内每个 token 的出现次数
——用哈希表而不是长度为 ``n_vocab`` 的数组，因为窗口通常只有几十到几百个 token，而词表是十几万。

``accept`` 里维护这两个结构的代价是 O(1)
（`src/llama-sampler.cpp:2919-2948 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2919>`__ ）：
新 token 计数加一；如果缓冲已满，先取出将被覆盖的旧 token，把它的计数减一，减到零就删除条目。
这样哈希表的大小始终不超过窗口长度，不会随着生成变长而膨胀。

``apply`` 只遍历候选数组，而不是遍历历史
（`src/llama-sampler.cpp:2950-2980 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2950>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2958-2977（节选）

   for (size_t i = 0; i < cur_p->size; ++i) {
       const auto token_iter = ctx->token_count.find(cur_p->data[i].id);
       if (token_iter == ctx->token_count.end()) {
           continue;
       }

       const int count = token_iter->second;

       // The academic publication that described this technique actually just only divided, but that would cause tokens with negative logits to become more likely, which is obviously wrong.
       // This is common fix for this problem, which is to multiply by the penalty instead of dividing.
       if (cur_p->data[i].logit <= 0) {
           cur_p->data[i].logit *= ctx->penalty_repeat;
       } else {
           cur_p->data[i].logit /= ctx->penalty_repeat;
       }

       cur_p->data[i].logit -= float(count) * ctx->penalty_freq + float(count > 0) * ctx->penalty_present;
   }

   cur_p->sorted = false;

这段代码有两个值得停下来看的地方。

第一是那个注释。"重复惩罚"的原始论文写法是"把 logit 除以惩罚系数"，但 logit 可以为负——
负数除以大于 1 的数会 **变大**，于是被惩罚的 token 反而更可能被选中。源码的修法是按符号分支：
正数除以惩罚，负数乘以惩罚，保证"惩罚"在两侧都是往同一个方向推。

第二是三种惩罚的叠加方式。``repeat`` 是乘性缩放，``freq`` 与 ``present`` 是加性平移，后者按
出现次数线性增长、前者只看"是否出现过"。三者共享同一份 ``token_count``，所以一起启用不会带来
额外遍历。

代价也很直白：遍历范围是候选数组。如果链的前面没有裁剪过，候选数就是 ``n_vocab``。头文件因此在
``llama_sampler_init_penalties`` 上留了一句提醒
（`include/llama.h:1453 <file:///home/gzz/source/llama.cpp/include/llama.h#L1453>`__ ）：
"避免在全词表上使用，例如先做 top-k 或 top-p"。这与直觉相反——通常我们以为惩罚应该最先做，
但在候选没裁剪之前做，等于为 15 万个 token 各查一次哈希表。

``logit_bias`` 走的是另一条路：它连历史都不看，只拿一张"token → 偏置"的表做加法
（`src/llama-sampler.cpp:3902-3938 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3902>`__ ）。
在 ``common`` 层，用户偏置与模型自带的 suppress tokens（通常是 ``<unk>``、无效控制符之类）
会被合并成同一张表，负无穷的偏置就是"永久屏蔽"
（`common/sampling.cpp:325-338 <file:///home/gzz/source/llama.cpp/common/sampling.cpp#L325>`__ ）。

温度与 softmax：两个容易写错的数值细节
==========================================

温度本身只有一行"除以"：``logit /= temp``。但实现里有两个分支不能省
（`src/llama-sampler.cpp:265-291 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L265>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:270-290（节选）

   if (temp <= 0.0f) {
       // find the token with the highest logit and set the rest to -inf
       size_t max_i = 0;
       float  max_l = cur_p->data[0].logit;

       for (size_t i = 1; i < cur_p->size; ++i) {
           if (cur_p->data[i    ].logit > max_l) {
               cur_p->data[max_i].logit = -INFINITY;
               max_i = i;
               max_l = cur_p->data[i].logit;
           } else {
               cur_p->data[i].logit = -INFINITY;
           }
       }

       return;
   }

   for (size_t i = 0; i < cur_p->size; ++i) {
       cur_p->data[i].logit /= temp;
   }

``temp <= 0`` 被定义成"退化成贪心"，而不是"除零"。这样命令行工具可以用一个参数统一表达
"关闭采样"这件事，也避免了下游 softmax 出现 ``inf`` 或 ``NaN``。

第二个细节在 softmax 里
（`src/llama-sampler.cpp:293-319 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L293>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:301-318（节选）

   float max_l = cur_p->data[0].logit;
   if (!cur_p->sorted) {
       for (size_t i = 1; i < cur_p->size; ++i) {
           max_l = std::max(max_l, cur_p->data[i].logit);
       }
   }

   float cum_sum = 0.0f;

   for (size_t i = 0; i < cur_p->size; ++i) {
       float p = expf(cur_p->data[i].logit - max_l);
       cur_p->data[i].p = p;
       cum_sum += p;
   }

减去最大值是标准的溢出防护：logits 数量级可以到几十，``expf(80)`` 已经超出 ``float`` 范围。
注意这里 **顺便** 利用了 ``sorted``：如果数组已经降序，最大值必然在第 0 位，那个找最大值的循环
就可以跳过。

排序：为什么不是 std::sort
==============================

链上好几个节点都要"取最大的若干个"，标准做法是 ``std::sort`` 后截断，代价 O(n log n)。
但候选数可能到 15 万，而实际只需要前 40 个。llama.cpp 为此写了一个分桶的近似部分排序
（`src/llama-sampler.cpp:135-190 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L135>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:140-167（节选）

   constexpr int   nbuckets     = 128;
   constexpr float bucket_low   = -10.0f;
   constexpr float bucket_high  =  10.0f;
   constexpr float bucket_scale = nbuckets/(bucket_high - bucket_low);
   constexpr float bucket_inter = -bucket_low * bucket_scale;

   for (int i = 0; i < (int)cur.size; ++i) {
       const float val = cur.data[i].logit;
       int ib = int(bucket_scale * val + bucket_inter);
       ib = std::max(0, std::min(nbuckets - 1, ib));
       bucket_idx.push_back(ib);
       ++histo[ib];
   }
   int nhave = 0;
   int ib = nbuckets - 1;
   for ( ; ib >= 0; --ib) {
       nhave += histo[ib];
       if (nhave >= npartial) {
           break;
       }
   }

思路是直方图排序：先把 logits 按数值落入 128 个桶（范围 ``[-10, 10]``，超出部分夹到首尾桶），
从高桶往低桶累加计数，直到够数为止。只有"边界桶"需要真正的 ``partial_sort``，比它高的桶
整体有序，比它低的桶直接丢弃
（`src/llama-sampler.cpp:182-189 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L182>`__ ）。

这份实现有两点取舍：

- **桶外的值被夹住**。logits 超出 ``[-10, 10]`` 的 token 会和桶边界上的值混在一起，排序结果在
  极值附近不完全精确。但对采样而言，前几名之间的微小次序错误几乎不影响最终分布。
- ``npartial`` 小于 128 时走原生 ``partial_sort`` （`src/llama-sampler.cpp:198-205 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L198>`__ ）。
  分桶的固定开销（建直方图 + 两次遍历）在小 k 时不划算。

历史视角：为什么 logits processor 消失了
============================================

如果你读过一年前的 llama.cpp 代码，会记得一套独立的 **Logits 处理器** —— 由 ``llama_logits_processor``、
``llama_logits_processor_context`` 以及 ``llama_sample_top_k`` 这一族函数组成。在当前代码里，它们一个都不剩：
``grep`` 整个 ``include/`` 目录找不到 ``logits_processor``。

这不是改名，而是接口合并。合并带来的最直接好处是 **状态有了统一的归属**：在旧设计里，
``grammar`` 必须作为一个"处理器"插在 logits 处理阶段，但它的状态推进依赖"上一个 token 是什么"，
而这个事件发生在采样之后，两套 API 之间只能用外部回调传递。现在 ``accept`` 是每个节点的必备
方法，``grammar``、``penalties``、``DRY`` 各自持有自己的状态，互不干扰。

第二个好处是 **可组合性从"固定顺序"变成了"用户可编排"**。旧 API 的处理顺序被写死在
``llama_sample_token`` 里；现在是显式的链，顺序即语义。这也意味着"先 top-p 再调温"与
"先调温再 top-p"会得到不同结果，而两者都是合法配置——这个自由度是真需求，第 2 节会细讲。

后端采样：把整条链搬进计算图
================================

到这里为止的讨论都默认"logits 已经拷回 CPU，采样在 CPU 上做"。这个假设在前几年是合理的：
词表几万，一次遍历不算什么。但现在的词表动辄 15 万，而且 decode 每步只产出一个 token，
CPU 上的一次全词表遍历可能与 GPU 上一步 decode 的计算时间同量级。

llama.cpp 的应对是把采样器链 **编译进计算图**。接口在
`include/llama.h:1287-1315 <file:///home/gzz/source/llama.cpp/include/llama.h#L1287>`__ ，标着
``[EXPERIMENTAL]``：每个节点可以实现 ``backend_init`` / ``backend_apply`` / ``backend_accept``，
把"softmax、排序、累积分布、取 argmax"这些操作表达成 ggml 算子。

接线在上下文一侧。应用层用 ``llama_set_sampler`` 给某个序列注册采样器
（`src/llama-context.cpp:3894 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L3894>`__ ），
构图时 ``build_sampling`` 把采样算术追加到 logits 之后
（`src/llama-graph.cpp:3711-3778 <file:///home/gzz/source/llama.cpp/src/llama-graph.cpp#L3711>`__ ）：

.. code-block:: cpp
   :caption: src/llama-graph.cpp:3742-3777（节选）

   for (const auto & entry : samplers) {
       if (entry.second->iface->backend_reset) {
           entry.second->iface->backend_reset(entry.second);
       }
   }

   for (const auto & [seq_id, sampler] : samplers) {
       const auto it = sampling_rows.find(seq_id);
       // inactive samplers always work on the first row
       const bool active = it != sampling_rows.end();
       const auto & rows = active ? it->second : dummy_row;

       for (uint32_t i = 0; i < rows.size(); ++i) {
           ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], rows[i] * logits_t->nb[1]);
           struct llama_sampler_data data = { /* ... */ };
           sampler->iface->backend_apply(sampler, ctx0, gf, &data);
           if (data.sampled != nullptr) {
               // ...
           }
       }
   }

一旦所有序列都注册了后端采样器，那一大块 logits 就 **不需要拷回 CPU 了**
（`src/llama-context.cpp:1626-1641 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L1626>`__ ）：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1632-1641（节选）

   // Check if the output token has at least one sequence without a backend sampler.
   for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
       llama_seq_id seq_id = ubatch.seq_id[i][j];
       if (samplers.find(seq_id) == samplers.end()) {
           return true;
       }
   }
   return false; // all sequences use backend sampling

这条优化与第 6 节的"logits 异步拷贝"是同一件事的两端：第 6 节讲的是拷贝本身是异步的，
这里讲的是 **在某些配置下这趟拷贝可以完全省掉**。

但后端采样有三个硬性限制，读源码时值得记住。

- **只有链的前缀能上后端**。``llama_sampler_chain_backend_init`` 从链头开始逐个尝试，
  一旦某个节点返回 ``false``，后面的节点就都留在 CPU 上
  （`src/llama-sampler.cpp:746-765 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L746>`__ ）。
- **必须整条链注册**，不能只注册单个节点
  （`src/llama-context.cpp:261 <file:///home/gzz/source/llama.cpp/src/llama-context.cpp#L261>`__ 会抛出
  "the backend samplers must be of type llama_sampler_chain"）。
- **与 grammar 不兼容**，``common`` 层会打印警告并自动关闭
  （`common/sampling.cpp:415-419 <file:///home/gzz/source/llama.cpp/common/sampling.cpp#L415>`__ ）。

第三条限制很好理解：语法约束是数据相关的字符串状态机，没法表达成静态的 ggml 图。

小结
========

- ``llama_sampler_sample`` 把一行 logits 打包成 ``llama_token_data`` 数组，``id`` 随元素走，``p`` 单独存放
- ``selected`` 与 ``sorted`` 是节点之间的契约：前者标记选择结果，后者避免重复排序，任何破坏顺序的变换都要清零
- 链上的节点只有三类动作：改数值、裁剪候选、写 ``selected``；最后必须有一个节点做选择
- 惩罚项用"环形缓冲 + 计数哈希"把历史压缩成 O(1) 更新，``apply`` 只遍历候选而不遍历历史
- 温度 ``<= 0`` 退化为贪心；softmax 减最大值既防溢出又顺带利用了 ``sorted``
- 大候选集的部分排序用 128 桶直方图，只在边界桶里做真正的 ``partial_sort``
- logits processor 已被合并进采样器链，换来状态的统一归属与可编排顺序
- 整条链可以在后端执行，代价是受限的前缀支持、必须整链注册、与 grammar 互斥

下一节把这套接口逐个拆开：``top-k``、``top-p``、``min-p`` 到底在改数组的哪一部分，
``dist`` 为什么能用单趟遍历同时完成采样与归一化，以及默认链的顺序为什么是这样排的。
