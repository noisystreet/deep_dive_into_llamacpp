.. _chapter-06-model-loading:

================
模型加载
================

.. note::

   本节学习目标：跟着 ``llama_model_load_from_file`` 走完一次完整的模型加载——GGUF 元数据怎么变成
   ``llama_hparams`` ，权重张量怎么按设备分配缓冲区，``mmap`` 为什么能让 13 GB 的模型"瞬间"加载，
   以及量化类型在加载阶段到底被做了什么处理。

第 4 章我们逐字节拆开了 GGUF，第 5 章看完了量化数据怎么排布。现在，文件躺在磁盘上，我们敲下
``llama-cli -m model.gguf`` 。从这一刻到第一个 token 输出，中间发生了什么？这一章就从这个入口开始。

先做一个能"看见"边界的实验：用 ``-v`` 打开日志，观察加载阶段的输出顺序：

.. code-block:: bash

   llama-cli -m model.gguf -p "hello" -n 1 -v 2>&1 | head -40

你会看到 ``llama_model_loader: loaded meta data with ... key-value pairs and ... tensors`` 这样的行，
随后是一串 ``load_tensors: layer ... assigned to device ...`` ，最后才是 ``llama_context: n_ctx = ...`` 。
日志的顺序，就是加载流程的顺序。

一条调用链
================

入口在 `src/llama.cpp:464 <file:///home/gzz/source/llama.cpp/src/llama.cpp#L464>`__ ：

.. code-block:: cpp
   :caption: src/llama.cpp:379（节选）

   static struct llama_model * llama_model_load_from_file_impl(...) {
       // ...
       const auto [status, model] = llama_model_load(metadata, set_tensor_data, set_tensor_data_ud,
                                                     path_model, splits, file, params);
       // ...
   }

真正的流程集中在 ``llama_model_load`` （`src/llama.cpp:315 <file:///home/gzz/source/llama.cpp/src/llama.cpp#L315>`__ ），
它只有五步：

.. code-block:: cpp
   :caption: src/llama.cpp:318-370（节选）

   llama_model_loader ml(metadata, ..., fname, splits, file, params.load_mode, ...);

   ml.print_info();
   std::unique_ptr<llama_model> model_ptr(llama_model_create(ml, params));
   // ...
   model->load_hparams(ml);
   model->load_vocab(ml);
   model->load_stats(ml);
   model->print_info();
   // ...
   if (!model->load_tensors(ml)) {
       return {-2, nullptr};
   }

把这五步画成图，就是下面这样：

.. mermaid::

   graph TD
       A["llama_model_load_from_file"] --> B["llama_model_loader 构造：解析 GGUF 元数据与张量索引"]
       B --> C["llama_model_create：按 general.architecture 选择模型实现"]
       C --> D["load_hparams：超参数"]
       D --> E["load_vocab：词表与分词器"]
       E --> F["load_stats：张量元素数/字节数"]
       F --> G["load_tensors：建张量、分配缓冲区、读权重"]
       G --> H["llama_model 可用"]

注意第三步：**先有 loader，后有 model**。loader 负责"文件里有什么"，model 负责"这些内容怎么解释"。
两者分离的好处是，同一个 loader 既能加载主模型，也能被 ``--mmproj`` 这类多模态投影文件复用。

第一步：把文件变成索引
========================

``llama_model_loader`` 的构造函数（`src/llama-model-loader.cpp:532 <file:///home/gzz/source/llama.cpp/src/llama-model-loader.cpp#L532>`__ ）
只做三件事，但每一件都决定了后面能走多快。

**其一，读元数据。** 它调用 ``gguf_init_from_file`` ，并传 ``no_alloc = true`` ：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:564-574

   struct gguf_init_params params = {
       /*.no_alloc = */ true,
       /*.ctx      = */ &ctx,
   };
   metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));

``no_alloc = true`` 意味着 GGUF 解析器只读文件头、元数据和张量信息，**一个字节的权重都不读**。
这正是加载阶段能"先打印模型信息、再决定要不要读权重"的原因，也是 ``vocab_only`` 模式能只花几十
毫秒就完成的基础。

**其二，记下每个张量在文件里的位置。** 这是 ``llama_tensor_weight`` 的职责：

.. code-block:: cpp
   :caption: src/llama-model-loader.h:33-49（节选）

   struct llama_tensor_weight {
       uint16_t  idx;  // source file index
       size_t   offs;  // tensor data offset in the original file
       ggml_tensor * tensor;

       llama_tensor_weight(const llama_file * file, uint16_t idx,
                           const struct gguf_context * gguf_ctx, ggml_tensor * tensor) {
           const int tensor_idx = gguf_find_tensor(gguf_ctx, ggml_get_name(tensor));
           // ...
           offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
           // ...
       }
   };

``offs`` 是"文件绝对偏移 = 数据区起点 + 张量相对偏移"。记住这个值，后面 ``mmap`` 时就能直接算出
指针；不走 ``mmap`` 时，也能直接 ``seek`` 到正确位置。**加载器从不把整个文件读进内存**，它只维护
一张"名字 → 偏移"的表。

这张表用了一个自定义比较器，按层号排序：

.. code-block:: cpp
   :caption: src/llama-model-loader.h:53-64

   struct weight_name_comparer {
       bool operator()(const std::string & a, const std::string & b) const {
           int a_layer = -1;
           int b_layer = -1;
           sscanf(a.c_str(), "blk.%d.", &a_layer);
           sscanf(b.c_str(), "blk.%d.", &b_layer);
           if (a_layer != b_layer) {
               return a_layer < b_layer;
           }
           return a < b;
       }
   };

按层排序不是审美需求。权重最终要放进按层划分的缓冲区，按层遍历能让内存访问保持顺序，减少页错误和
缓存抖动；对机械硬盘尤其明显。

**其三，处理分片。** 70B 级别的模型常被切成多个 GGUF。构造函数读 ``split.count`` ，校验文件名
序号，再把各分片的张量索引合并进同一张 ``weights_map`` ，最后用 ``split.tensors.count`` 做一次总数
核对（`src/llama-model-loader.cpp:665-671 <file:///home/gzz/source/llama.cpp/src/llama-model-loader.cpp#L665>`__ ）：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:663-670（节选）

   get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), n_tensors);
   const int n_tensors_loaded = (int) weights_map.size();
   if (n_tensors != n_tensors_loaded) {
       throw std::runtime_error(format("corrupted model: %d tensors expected but %d found", ...));
   }

这一步是廉价的完整性检查：缺一个分片、或者分片顺序错了，都会在这里立刻失败，而不是等到推理时
才出现莫名其妙的数值错误。

第二步：元数据怎么变成超参数
================================

loader 只提供 ``get_key`` 这类"按键取值"的接口，真正决定模型形状的是 ``load_hparams``
（`src/llama-model.cpp:1196 <file:///home/gzz/source/llama.cpp/src/llama-model.cpp#L1196>`__ ）。它的写法
非常直白：

.. code-block:: cpp
   :caption: src/llama-model.cpp:1219-1229（节选）

   ml.get_key(LLM_KV_CONTEXT_LENGTH,       hparams.n_ctx_train);
   ml.get_key(LLM_KV_EMBEDDING_LENGTH,     hparams.n_embd);
   ml.get_key(LLM_KV_ATTENTION_CAUSAL,     hparams.causal_attn, false);
   ml.get_key(LLM_KV_BLOCK_COUNT,          hparams.n_layer_all);
   ml.get_key(LLM_KV_EXPERT_COUNT,         hparams.n_expert,      false);
   ml.get_key(LLM_KV_EXPERT_USED_COUNT,    hparams.n_expert_used, false);

第三个参数 ``required`` 很关键。上下文长度、嵌入维度、层数是**必需** 的，没有就无法构建模型；而
``causal_attn`` 、专家数、RoPE 参数是**可选** 的，缺失时保留默认值。这解释了一个常见现象：同一个
llama.cpp 能加载不同年代、不同厂商的模型，因为绝大多数新字段都是可选的，老模型不需要补。

注意 ``n_layer_all`` 这个名字。它表示"文件里一共有多少层"，而不是"模型实际用多少层"。某些模型
（如带 MTP/NextN 头的模型）会在末尾多存一层草稿头，推理时未必全部启用。类似地，``n_head`` 、
``n_head_kv`` 、``n_ff`` 都用 ``get_key_or_arr`` 读取：

.. code-block:: cpp
   :caption: src/llama-model.cpp:1285-1294（节选）

   ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer(), false);
   ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer(), false);

   // n_head_kv is optional, default to n_head
   hparams.n_head_kv_arr = hparams.n_head_arr;
   ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer(), false);

为什么允许"每层一个值"？因为混合架构越来越多：滑动窗口层与全注意力层交替、MoE 层与稠密层混排，
每层的头数或 FFN 宽度可能不同。把标量读成数组，是一种向后兼容的扩展方式——老文件里是标量，新代码
把它广播到所有层。

第三步：张量怎么落到设备上
==============================

``load_tensors`` （`src/llama-model.cpp:1390 <file:///home/gzz/source/llama.cpp/src/llama-model.cpp#L1390>`__ ）
是加载阶段最长的一段，核心是回答两个问题：**每个张量放在哪块内存里？数据怎么进去？**

先看"放在哪"。llama.cpp 把张量分成三类：输入层（token embedding）、重复层（每个 transformer
block）、输出层（final norm 与 lm_head）。层与设备的映射由 ``n_gpu_layers`` 和显存比例决定：

.. code-block:: cpp
   :caption: src/llama-model.cpp:1467-1479（节选）

   const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
   const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);

   auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
       if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
           return {cpu_dev, &pimpl->cpu_buft_list};
       }
       const int layer_gpu = std::upper_bound(splits.begin(), ...) - splits.begin();
       return {devices.at(layer_gpu).dev, &pimpl->gpu_buft_list.at(dev)};
   };

这段代码解释了两个常见参数的行为：``-ngl N`` 不是"前 N 层上 GPU"，而是"最后 N 层上 GPU"
（因为 ``i_gpu_start`` 是从末尾往前数的）；多卡时，层按空闲显存比例切分，而不是平均分。

再看"怎么放"。真正的张量创建发生在各架构的 ``load_arch_tensors`` 里，但所有架构最终都调用同一个
``create_tensor`` （`src/llama-model-loader.cpp:1073 <file:///home/gzz/source/llama.cpp/src/llama-model-loader.cpp#L1073>`__ ）。
它做了三件容易被忽略的事：

1. **校验形状**。``check_tensor_dims`` 会比对文件里的 ``ne[]`` 与代码期望的维度，不一致就报错。
   这挡住了"拿 7B 的代码去加载 13B 权重"这类错误。
2. **选择缓冲区类型**。同一个张量可能因为算子支持情况被放到 CPU，而不是它所属层默认的 GPU
   （`src/llama-model-loader.cpp:1210-1225 <file:///home/gzz/source/llama.cpp/src/llama-model-loader.cpp#L1210>`__ ）。
   日志里的 ``cannot be used with preferred buffer type ... using ... instead`` 就来自这里。
3. **每种缓冲区类型一个 ggml context**。张量元数据先分配在 ``ggml_context`` 里，但**数据区不分配**：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1086-1092（节选）

   const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;
   ggml_init_params params = {
       /*.mem_size   =*/ ctx_size,
       /*.mem_buffer =*/ NULL,
       /*.no_alloc   =*/ true,
   };

``no_alloc = true`` 又一次出现。此时 ``ggml_tensor`` 只有形状、类型、步长和名字，``data`` 还是空
指针。真正的内存要等所有张量都创建完，再按缓冲区类型一次性分配：

.. code-block:: cpp
   :caption: src/llama-model.cpp:1747-1767（节选）

   buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
   // ...
   ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

为什么先创建、后分配？因为只有等所有张量都创建完，才知道每种缓冲区需要多大；一次大块分配也比
几百次小分配快得多，且更容易满足 GPU 的对齐要求。

第四步：数据怎么进去
========================

分配完缓冲区，``load_all_data`` （`src/llama-model-loader.cpp:1448 <file:///home/gzz/source/llama.cpp/src/llama-model-loader.cpp#L1448>`__ ）
逐张量把文件里的字节搬进缓冲区。它支持两条完全不同的路径。

**路径 A：不用 mmap。** 文件是普通 ``FILE *`` ，按偏移 ``seek`` + ``read`` 。如果目标是 GPU，
还会走"分块读到 pinned memory，再异步拷到显存"的优化：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1465-1476（节选）

   // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
   constexpr size_t n_buffers = 4;
   // ...
   const size_t buffer_size = alignment != 1 ? 64 * 1024 * 1024 + 2 * alignment : 1 * 1024 * 1024;

异步上传需要设备支持 host buffer、event 与 async 能力，代码会逐项检查
（`src/llama-model-loader.cpp:1508-1514 <file:///home/gzz/source/llama.cpp/src/llama-model-loader.cpp#L1508>`__ ）。
不满足就退回同步读。这段"探测—回退"逻辑是 llama.cpp 能在各种显卡和驱动上稳定工作的原因之一。

**路径 B：用 mmap。** 文件被映射到进程地址空间，张量直接指向映射区，**没有拷贝**：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1578-1604（节选）

   if (use_mmap) {
       const auto & mapping = mappings.at(weight->idx);
       uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;
       // ...
       if (buf_mmap && cur->data == nullptr) {
           ggml_backend_tensor_alloc(buf_mmap, cur, data);
       } else {
           ggml_backend_tensor_set(cur, data, 0, n_size);
       }
   }

``ggml_backend_tensor_alloc`` 的意思是"把张量直接绑定到这块已经存在的内存"，而不是"分配并复制"。
于是加载时间几乎只有解析元数据的时间——**权重的页错误被推迟到第一次访问时发生**。

mmap 的细节在 `src/llama-mmap.cpp:468 <file:///home/gzz/source/llama.cpp/src/llama-mmap.cpp#L468>`__ ：

.. code-block:: cpp
   :caption: src/llama-mmap.cpp:471-481（节选）

   int flags = MAP_SHARED;
   if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) { ... }
   // MAP_POPULATE would fault in the lazy ranges too
   if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
   addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);

三个选择值得解释：

- ``MAP_SHARED`` 而不是 ``MAP_PRIVATE`` ：多个进程加载同一个模型时，物理页可以共享，显存之外的
  内存占用不会翻倍。
- ``POSIX_FADV_SEQUENTIAL`` ：告诉内核"我会顺序读"，内核据此调整预读窗口。
- ``MAP_POPULATE`` ：一次性建立页表并触发预读，适合"马上要用全部权重"的常规推理；如果启用了
  lazy 读取或 NUMA 模式，这个标志会被关掉，避免把不该读的页也拉进来。

``llama_mmap`` 还维护一份"已映射片段"列表，并支持 ``unmap_fragment``
（`src/llama-mmap.cpp:529 <file:///home/gzz/source/llama.cpp/src/llama-mmap.cpp#L529>`__ ）。这不是为了
省地址空间，而是为了在部分权重被移到 GPU 后，把 CPU 侧的页释放掉，给 KV Cache 腾内存。

量化模型在加载阶段做了什么
==============================

答案是：**几乎什么都没做**。文件里存的是 ``Q4_K`` ，加载后张量的 ``type`` 仍然是 ``Q4_K`` ，字节
原样映射，不会反量化成 F16。这一点可以用日志验证：

.. code-block:: text

   llama_model_loader: - tensor  blk.0.attn_q.weight ... type = q4_K
   llm_load_tensors:      CPU model buffer size =  4096.00 MiB

反量化只发生在计算时：CPU 后端在矩阵乘里即时把 4 bit 权重还原成浮点并累加（第 5 章的
``dequantize_row_q4_K`` ）；GPU 后端则使用专门的 MMQ kernel，在片上完成同样的事。**权重始终以压缩
形式驻留内存**，这正是 4 bit 模型能装进消费级显卡的根本原因。

唯一的"类型处理"发生在缓冲区选择阶段：某些后端不支持某种量化类型的算子，加载器会把该张量改放到
CPU 缓冲区。日志里的 ``tensor 'xxx' cannot be used with preferred buffer type CUDA0, using CPU instead``
就是这条路径。

几个容易踩的坑
==================

- **把加载时间当成模型质量指标**。mmap 下加载只要几百毫秒，但第一次推理会因为页错误明显变慢；
  第二次才是真实速度。
- **在容器里用 mmap 读网络文件系统**。``MAP_SHARED`` 依赖文件系统支持，NFS 或某些 overlayfs 上
  可能退化为同步读，甚至失败；这类环境建议 ``--load-mode none`` 。
- **以为 ``-ngl`` 越大越好**。输出层与 KV Cache 也要占显存；层全部上卡后显存不足，反而会触发
  缓冲区回退，速度可能不如少放几层。
- **忽略 ``check_tensors``**。它会在加载时校验每行数据是否落在该量化类型的合法范围内，能发现
  下载损坏或转换错误，代价是多花一遍 CPU。
- **用 ``vocab_only`` 测速**。这个模式只读元数据与词表，不读权重，不能用来估算完整加载时间。

小结
============

- 加载分五步：loader 解析索引 → 按架构创建 model → 读超参数 → 读词表 → 建张量并加载数据
- ``no_alloc = true`` 出现两次：第一次只读元数据，第二次只建张量元信息
- 张量按其"层角色"分配到 CPU/GPU 缓冲区，``-ngl`` 从最后一层往前数
- mmap 路径是零拷贝，页错误推迟到首次访问；非 mmap 路径用 pinned memory 异步上传
- 量化模型加载时不反量化，压缩字节原样驻留内存，反量化发生在 kernel 内

模型已经装进内存，但 token id 还没有来源。下一节我们打开词表，看一段文本如何被切成 token，以及
为什么同一个句子在不同模型上会得到完全不同的 id 序列。
