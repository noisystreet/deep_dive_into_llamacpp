.. _chapter-04-tensor-storage:

================
张量存储
================

.. note::

   本节学习目标：掌握"文件绝对偏移 = 数据区起点 + 张量 offset"这条公式、理解 mmap 与显式读取两条加载
   路径的区别，以及分片文件如何被透明合并成一个模型。

上一节读完了"说明书"，现在打开真正的货舱。GGUF 的数据区里只有连续排列的字节，没有任何索引；索引全在
张量信息区的 ``offset`` 字段里。这一节讲清楚这些偏移怎么用。

一条公式
============

回顾第 2 节的两个事实：数据区起点记录在 ``ctx->offset`` （由对齐算出），每个张量的 ``info.offset``
相对于这个起点。于是任意张量在文件里的绝对位置是：

.. code-block:: text

   文件绝对偏移 = gguf_get_data_offset(ctx) + info.offset
                = ctx->offset + info.offset

加载器把它封装进 ``llama_tensor_weight`` ，并在构造时顺手做一次越界检查：

.. code-block:: cpp
   :caption: src/llama-model-loader.h:45

   offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
   if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
       throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ...));
   }

注意 ``offs + nbytes < offs`` 这个看起来多余的判断——它在检查 **整数溢出**。（``size_t`` 是无符号数，
溢出后会回绕成小值，从而绕过上界检查。）这类防御在解析不可信文件时很常见。

还有一个隐含条件：``ggml_nbytes(tensor)`` 依赖第 3 章讲过的类型与块大小。对 ``Q4_K`` 张量，它算的是
"块数 × 144 字节"，而不是元素数 × 4。

两条加载路径
================

拿到偏移之后，llama.cpp 有两种方式把数据变成可计算的张量。

**路径一：mmap（默认）** 。把整个文件映射到进程地址空间，然后把映射基址加上偏移直接当成张量指针：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1578（节选）

   if (use_mmap) {
       const auto & mapping = mappings.at(weight->idx);
       uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

       if (buf_mmap && cur->data == nullptr) {
           ggml_backend_tensor_alloc(buf_mmap, cur, data);  // 直接把这块内存当作张量的缓冲区
       } else {
           ggml_backend_tensor_set(cur, data, 0, n_size);   // 否则拷贝到目标缓冲区
       }
   }

这里有个关键分支。如果目标后端支持"用主机内存当缓冲区"（CPU 后端就是），走 ``tensor_alloc`` ——
**零拷贝**，张量数据就是文件映射的那几页。如果目标后端是 GPU 且不能直接访问主机内存，才走
``tensor_set`` 拷贝。

mmap 的收益可以用一个数字说明：加载 4 GB 的模型，物理内存并不会立刻涨 4 GB。操作系统按页懒加载，
只有真正被访问（前向计算读到）的权重才会进入内存；没被用到的层甚至可能被换出。这让"内存比模型小"的
机器也能跑起来，只是会变慢。

**路径二：显式读取（``--no-mmap``）** 。按偏移 ``seek`` 再 ``read`` ：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1606（节选）

   } else {
       const auto & file = files.at(weight->idx);
       if (ggml_backend_buffer_is_host(cur->buffer)) {
           file->seek(weight->offs, SEEK_SET);
           file->read_raw(cur->data, n_size);
       }
   }

什么时候需要关掉 mmap？典型场景是：模型放在网络文件系统上（mmap 的随机访问可能极慢）、需要锁定内存
防止换页（``--mlock``）、或者在容器里 mmap 受限。当平台不支持 mmap 时，加载器就走这条路径。

分片：多个文件，一个模型
============================

大模型动辄几十 GB，单个文件不方便传输。GGUF 用元数据描述分片：

.. code-block:: text

   split.no            当前是第几片（从 0 开始）
   split.count         一共几片
   split.tensors.count 本片包含多少张量

加载时，主文件（第 0 片）提供全部元数据，其余分片只贡献张量数据。加载器为每个分片建立独立的
``llama_file`` 与 ``mmap`` ，然后用 ``llama_tensor_weight::idx`` 记住"这个张量来自第几个文件"：

.. code-block:: cpp
   :caption: src/llama-model-loader.h:33

   struct llama_tensor_weight {
       uint16_t idx;   // 源文件序号
       size_t   offs;  // 在源文件内的绝对偏移
       ggml_tensor * tensor;
   };

于是"分片"对上层完全透明：读权重时按 ``idx`` 选对应的映射，加上各自的 ``offs`` 即可。第 2 节那条
"偏移必须连续"的约束在这里发挥了作用——它保证了每个分片内部的数据区可以独立 mmap，不需要跨文件拼接。

分片由 ``llama-gguf-split`` 工具生成（``tools/gguf-split`` ），也可以由转换脚本直接产出
（``--split-max-size`` ）。

用完就还：映射的释放
========================

对 GPU 推理来说，mmap 往往只是"中转站"：数据从文件映射读到主机内存，再拷到显存，之后那几页映射就没用了。
llama.cpp 因此提供了 ``unmap_fragment`` ，在拷贝完成后把对应区间从地址空间里释放掉：

.. code-block:: cpp
   :caption: src/llama-mmap.cpp:529

   void unmap_fragment(size_t first, size_t last) {
       // 仅释放 [first, last) 区间，其余映射保留
   }

加载器在 GPU 缓冲区就绪后调用它（``src/llama-model-loader.cpp:1423`` ），并把实际用到的区间记录在
``mmaps_used`` 里。这样"加载 30 GB 模型到 24 GB 显卡"的场景才可行：主机侧不会同时驻留全部权重。

配合 ``posix_madvise`` （``src/llama-mmap.cpp:494`` ），还可以告诉内核这片映射的访问模式（顺序/随机），
影响预读策略。

常见陷阱
============

- **混用两个偏移**。``info.offset`` 是相对数据区的，用之前必须加 ``ctx->offset`` 。
- **以为 mmap 后 ``data`` 一定可写**。映射通常是只读的（``PROT_READ`` ），量化、微调这类需要写权重的
  操作必须走显式读取并另分配内存。
- **忽略分片的 ``split.no``**。手工拼接分片文件会破坏元数据与偏移的对应关系，必须用官方工具。
- **在 GPU 上误用主机指针**。``tensor->data`` 在 CUDA 后端上是设备指针，主机侧解引用会段错误，必须用
  ``ggml_backend_tensor_get`` 。
- **以为越界检查多余**。损坏或截断的 GGUF 很常见，那行检查是防止段错误的第一道防线。

小结
============

- 张量的文件偏移恒等于 ``gguf_get_data_offset() + info.offset``
- 加载器在构造 ``llama_tensor_weight`` 时做越界与溢出检查
- mmap 路径把映射内存直接当张量缓冲区（零拷贝），必要时才 ``tensor_set`` 拷贝
- 显式读取路径用 ``seek`` + ``read`` ，适用于网络文件系统或禁用 mmap 的环境
- 分片靠 ``split.*`` 元数据 + 每个分片独立的映射，对上层透明
- 权重拷入显存后，``unmap_fragment`` 会释放主机侧映射，避免两份数据同时驻留

文件格式到这里就讲完了：结构、元数据、数据区。但一个 GGUF 不会凭空出现——它是从 HuggingFace 的
safetensors 转换来的，还会经过量化。最后一节看这条工具链。
