.. _chapter-09-mmap-and-memory:

====================
mmap 与内存优化
====================

.. note::

   本节学习目标：把"加载一个几十 GB 的模型"从一条命令行参数还原成进程与操作系统之间的一次交易。读完应该能
   解释：``--load-mode mmap`` 究竟映射了什么；为什么加载 40 GB 权重时进程 RSS 只涨了一点点；什么条件会让
   零拷贝失效；加载完成后为什么还要主动 ``munmap`` 掉一段；以及 KV Cache 与计算缓冲区这两笔内存，分别在
   哪一刻、按什么粒度被定下来。

上一章讲调度器时，我们反复提到"权重躺在哪块内存里"。判断算子归属、决定是否走 ``buffer_from_host_ptr`` 、
在 MoE 层里只拷贝被激活的专家——这些动作的前提都是"已知权重在某个后端缓冲区里"。但缓冲区本身是怎么凭空
出现的？一个 40 GB 的 GGUF 文件从磁盘到达 GPU 或 CPU 内存，中间拷了几次、占了多少物理内存、什么时候可以
还给系统？答案全在加载路径里。

先看一个和直觉相反的现象。

40 GB 的模型，为什么没有吃掉 40 GB 内存
==========================================

在内存不够的机器上跑过大模型的人大概都见过这样的场景：模型文件 40 GB，机器 32 GB 内存，按理说根本装不下，
可 ``llama-cli`` 偏偏起来了，而且 ``free -m`` 显示可用内存还剩不少。反过来，用了 ``--load-mode none``（以前
的 ``--no-mmap``）之后，同样的文件，加载更慢，占用的内存却实打实地逼近文件大小。

差别的源头是一行赋值：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:559-560（节选）

   this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
   this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

``load_mode`` 是这一版 llama.cpp 新整合的加载模式枚举（``include/llama.h:205-212``），把过去散落的
``--mmap`` / ``--mlock`` / ``--direct-io`` 三个开关收成了一个：

.. code-block:: cpp
   :caption: include/llama.h:205-212（节选）

   enum llama_load_mode {
       LLAMA_LOAD_MODE_AUTO       = -1, // auto-detect based on device capabilities
       LLAMA_LOAD_MODE_NONE       =  0, // no special loading mode
       LLAMA_LOAD_MODE_MMAP       =  1, // memory map the model
       LLAMA_LOAD_MODE_MLOCK      =  2, // force system to keep model in RAM rather than swapping or compressing
       LLAMA_LOAD_MODE_MMAP_MLOCK =  3, // mmap + force system to keep model in RAM rather than swapping or compressing
       LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
   };

命令行入口是 ``-lm`` / ``--load-mode`` （``common/arg.cpp:2712-2726``）。默认是 ``auto``，而 ``auto`` 在
加载时还会再确认一遍设备能力：

.. code-block:: cpp
   :caption: src/llama-model.cpp:1402-1411（节选）

   if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
       for (const auto & dev : devices) {
           ggml_backend_dev_props props;
           ggml_backend_dev_get_props(dev.dev, &props);
           if (!props.caps.mmap_support) {
               ml.use_mmap = false;
               break;
           }
       }
   }

一旦某个设备的 ``caps.mmap_support`` 为假，整个模型就退回普通读取。这个能力位为什么存在，后面讲到张量
上传路径时会清楚。

现在说那"一行赋值"为什么能省内存。普通读取是"申请一块 40 GB 堆内存，再把文件内容 ``read`` 进去"，这块
内存是进程私有的匿名页；而 mmap 是把文件直接映射进进程地址空间， **页表指向的就是文件页** 。读权重时如果
那一页还没进内存，触发缺页中断，内核从磁盘读一页放进页缓存，再把页表指过去。进程的 RSS 只统计真正被碰过
的页；没碰过的部分，虚拟地址空间占着，物理页一个也没分配。

更妙的是，同一份权重被多个进程加载时，它们映射的是同一个文件的同一批页，页缓存里只有一份。所以起一个
``llama-server`` 加一个临时跑的 ``llama-bench`` ，物理内存并不需要翻倍。这也是为什么"模型加载很快"和
"模型很省内存"这两件事在 mmap 下同时成立——加载时压根没读数据。

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - 行为
     - ``mmap``
     - ``none`` （普通读取）
   * - 加载耗时
     - 秒级，只解析元数据、建映射
     - 分钟级，受磁盘读带宽限制
   * - 物理内存
     - 按实际访问的页增长，可被页缓存回收
     - 一次性占满整个模型（或拷贝到显存后释放）
   * - 多进程共享
     - 共享同一批文件页
     - 各自一份
   * - 拷贝次数（CPU 权重）
     - 0（张量直接指向映射地址）
     - 1（磁盘 → 匿名页）

映射这一步做了什么
====================

对 mmap 有个常见误解：以为 ``mmap`` 系统调用会把文件读进内存。实际上它只建立"文件偏移 → 虚拟地址"的
对应关系，读取发生在第一次访问时。但 llama.cpp 并不完全放任缺页中断，它在建立映射时做了几件调度上的
手脚：

.. code-block:: cpp
   :caption: src/llama-mmap.cpp:468-515（节选）

   impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
       size = file->size();
       int fd = file->file_id();
       int flags = MAP_SHARED;
       if (numa) { prefetch = 0; }
   #ifdef __linux__
       if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
           LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                   strerror(errno));
       }
       // MAP_POPULATE would fault in the lazy ranges too
       if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
   #endif
       addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
       if (addr == MAP_FAILED) {
           throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
       }
       ...
       if (prefetch > 0) {
           for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {
               advise(range.first, range.second, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
           }
       }
       for (const auto & range : lazy_ranges) {
           advise(range.first, range.second, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
       }
       if (numa) {
           if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
               ...

这段代码里有三个值得停下来看的决定：

**第一，``POSIX_FADV_SEQUENTIAL``** 。它告诉内核"这个文件会被顺序读"，内核于是放大预读窗口——本来每次
缺页读几页，现在一次读更多。模型权重的访问模式确实近似顺序（按层依次计算），这个提示能显著减少缺页中断
的次数。

**第二，``MAP_POPULATE``** 。它让 ``mmap`` 在返回前就把所有页建好页表，把缺页成本从推理时转移到加载时。
但注意条件 ``lazy_ranges.empty()`` ：如果存在惰性区域，就绝不能用 ``MAP_POPULATE`` ，因为它会把惰性区域
一起 fault 进来，让"按需读取"的设计当场失效。注释写得很直白——"MAP_POPULATE would fault in the lazy
ranges too"。于是有惰性区域时，改用逐段的 ``POSIX_MADV_WILLNEED`` ，只对"惰性范围之外"的那些区间发出预读
请求（``ranges_complement`` 就是求补集）。

**第三，``POSIX_MADV_RANDOM``** 。对惰性区域和 NUMA 场景，反过来告诉内核"别预读了，我会随机访问"。对于
"按 token 查一行 embedding"这种用法，顺序预读纯属浪费，还可能把有用的页挤出去。

这三个提示共同说明了一件事： **mmap 的性能取决于你有没有把访问模式告诉内核** 。裸 ``mmap`` 的行为在顺序
和随机两种场景下都不算最优，llama.cpp 是在用 ``madvise`` 补齐这层信息。

那映射是在哪一步真正建立的？在模型张量全部创建完之后、数据加载之前：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1382-1392（节选）

   const auto it_lazy = lazy_tensor_ranges.find(idx);
   static const llama_mmap::ranges no_lazy_ranges;

   std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch ? -1 : 0, is_numa,
           it_lazy != lazy_tensor_ranges.end() ? it_lazy->second : no_lazy_ranges);
   mmaps_used.emplace_back(mapping->size(), 0);
   if (mlock_mmaps) {
       std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
       mlock_mmap->init(mapping->addr());
       mlock_mmaps->emplace_back(std::move(mlock_mmap));
   }
   mappings.emplace_back(std::move(mapping));

``prefetch ? -1 : 0`` 里的 ``-1`` 是个"全部"的意思：``llama_mmap`` 的构造函数把 ``prefetch`` 当作预读的
字节上限，而后面用 ``std::min(file->size(), prefetch)`` 截断。传 ``(size_t)-1`` 就等价于"预读到文件末尾"。

还有一处细节：每个文件单独一张映射。GGUF 分片模型（``split.count > 1``）会有多个 ``llama_file`` ，于是
``mappings`` 是个向量，下标 ``idx`` 就是分片序号。后面所有查地址的函数都带着这个 ``idx`` ，不是多余的。

从映射地址到后端缓冲区：零拷贝的条件
========================================

映射建立后，张量数据在内存里有了确定的地址 ``addr + offset`` 。但 ggml 的张量并不直接持有裸指针，它必须
挂在一个 ``ggml_backend_buffer_t`` 上，调度器和后端算子才认它。最理想的情况是： **直接把缓冲区建在映射
出来的那块地址上** ，中间一次拷贝都不做。

.. code-block:: cpp
   :caption: src/llama-model.cpp:1718-1745（节选）

   if (ml.use_mmap && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
       GGML_ASSERT(!ml.no_alloc);
       for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
           // only the mmap region containing the tensors in the model is mapped to the backend buffer
           // this is important for metal with apple silicon: if the entire model could be mapped to a metal buffer,
           //     then we could just use metal for all layers
           // this allows using partial offloading when the model size exceeds the metal buffer size, but not the RAM size
           void * addr = nullptr;
           size_t first, last; // NOLINT
           ml.get_mapping_range(&first, &last, &addr, idx, ctx);
           if (first >= last) {
               continue;
           }
           const size_t max_size = ggml_get_max_tensor_size(ctx);
           ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + first, last - first, max_size);
           if (buf == nullptr) {
               throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
           }
           bufs.emplace_back(buf);
           buf_map.emplace(idx, buf);
       }
   } else {
       ...
       buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
       ...
   }

注意那个循环：它 **不是** 为整个文件建一个缓冲区，而是按"这个 backend context 里用到的张量所覆盖的字节
区间"来建。``get_mapping_range`` （``llama-model-loader.cpp:1404-1419``）遍历该 context 下的所有张量，
取最小的起始偏移和最大的结束偏移。这解释了一段容易被忽略的话：同一个 GGUF 文件里，如果一部分层在 CPU、
一部分在 GPU，那么它们分属不同的 buffer type、不同的 ``ggml_context`` ，各自从文件里"切"走自己需要的那
一段。文件被切成多少段，就有多少个缓冲区。

注释里那段关于 Metal 的话尤其值得读：Apple 芯片的统一内存让整个文件原则上都能映射进 Metal 缓冲区，但
那样会强制所有层都跑在 Metal 上；按区间切分之后，超出 Metal 可用内存的部分仍然可以留在 mmap 里由 CPU
计算。 **同一个机制同时服务了两个目的** ：零拷贝，以及部分 offload。

零拷贝并非总是可用，它依赖四个条件同时成立：

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 条件
     - 含义
   * - ``ml.use_mmap``
     - 加载模式允许映射（即不是 ``none`` 或 ``dio``）
   * - ``props.caps.buffer_from_host_ptr``
     - 后端能把"外部已有的主机指针"包装成自己的缓冲区
   * - ``is_default_buft``
     - 用的是该设备的默认 buffer type，而不是 repack 之类的特殊布局
   * - 张量本身不是 ``no_alloc`` 模拟模式
     - 模拟模式只建元数据，不碰真实数据

只要有一条不成立，就落到 ``else`` 分支：老老实实分配缓冲区，再把文件内容拷进去。CPU 后端在开启了权重重排
（第 8 章第二节的 repack）时就会走这里——因为重排后的布局跟文件里的布局不同，映射过来的字节根本不能直接
用。这也是为什么加 ``-nr`` / ``--no-repack`` 有时能让加载变快：省掉了这次重排拷贝，代价是推理时要点积慢
一些。

非 mmap 路径也不是简单的 ``read`` 。它一边读一边往设备上传，中间用了一组 pinned 缓冲区做异步流水：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1450-1486（节选）

   // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
   // NVMe raid configurations might require more / larger buffers.
   constexpr size_t n_buffers = 4;

   ...
   // Buffer size: balance between memory usage and I/O efficiency
   // 64MB works well for NVMe drives
   const size_t buffer_size = alignment != 1 ? 64 * 1024 * 1024 + 2 * alignment : 1 * 1024 * 1024;
   ...
   ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
       if (use_mmap || check_tensors) {
           return nullptr;
       }
       // When not using mmaped io use async uploads from pinned memory to GPU memory.
       ...

为什么要 4 块而不是 1 块？因为主机到设备的拷贝是异步的：CPU 用一块的同时，GPU 正在消费上一块。四块缓冲区
让"读文件—拷到设备—设备端计算"三个动作能重叠起来。注释甚至指明了调参依据——单块 NVMe 盘 1 MB 足够，
NVMe RAID 阵列则可能需要更多更大。这种细节没法从文档推出，只能在特定机器上测出来。

顺带一提，mmap 模式下还有一条保护规则：如果某个张量的缓冲区原本是设备的 host buffer（比如 GPU 的 pinned
内存），在 mmap 时会被强制换成 CPU 后端缓冲区：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1217-1226（节选）

   // avoid using a host buffer when using mmap
   auto * buft_dev = ggml_backend_buft_get_device(buft);
   if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
       auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
       if (!cpu_dev) {
           throw std::runtime_error("no CPU backend found");
       }
       buft = ggml_backend_dev_buffer_type(cpu_dev);
   }

原因很直接：host buffer 是设备侧可访问的锁页内存，把它和"文件页"混在一起会破坏缓冲区管理的假设。一旦
张量应该在这种 buffer 上，就直接放弃 mmap 零拷贝。

加载完成后：把没用到的页还回去
================================

到这里，零拷贝已经让张量指向了映射地址。但权重不全是留在 CPU 上的：offload 到 GPU 的那部分，在
``load_all_data`` 里已经被拷进显存了。映射里对应的那一段文件页，对进程来说已经没有用处——可它还挂在
地址空间里，页缓存也未必会立刻回收。于是加载过程中顺带记录"每个文件里哪些字节区间真正被用到"：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1593-1602（节选）

   if (buf_mmap && cur->data == nullptr) {
       ggml_backend_tensor_alloc(buf_mmap, cur, data);
       if (lmlocks) {
           const auto & lmlock = lmlocks->at(weight->idx);
           lmlock->grow_to(weight->offs + n_size);
       }

       auto & mmap_used = mmaps_used[weight->idx];
       mmap_used.first  = std::min(mmap_used.first,  weight->offs);
       mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
   } else {
       ggml_backend_tensor_set(cur, data, 0, n_size);
   }

``buf_mmap`` 非空意味着张量被直接挂在映射上（留在 CPU 计算），这时才更新 ``mmaps_used`` ；如果走了
``else`` ，说明数据已经拷进了别的缓冲区（比如显存），这一页文件数据以后再也用不到。等所有文件都加载完，
最后一段清理就是按用到的区间把两端砍掉：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1711-1720（节选）

   // unmap offloaded tensors and metadata
   if (use_mmap) {
       for (uint32_t idx = 0; idx < mappings.size(); idx++) {
           const auto & mmap_used = mmaps_used.at(idx);
           auto & mapping = mappings.at(idx);
           mapping->unmap_fragment(0, mmap_used.first);
           if (mmap_used.second != 0) {
               mapping->unmap_fragment(mmap_used.second, mapping->size());
           }
       }
   }

注意这里只砍两头，不砍中间。因为 ``mmaps_used`` 记录的是"最小偏移到最大偏移"的包络，中间可能夹着被
offload 的张量空洞，但把中间挖掉需要按页对齐地切碎映射，收益不大。而头部（GGUF 元数据等）和尾部（未使用
区域）通常占得最多。

``unmap_fragment`` 本身要做页对齐，因为 ``munmap`` 只接受页对齐的地址和长度：

.. code-block:: cpp
   :caption: src/llama-mmap.cpp:517-546（节选）

   static void align_range(size_t * first, size_t * last, size_t page_size) {
       size_t offset_in_page = *first & (page_size - 1);
       size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
       *first += offset_to_page;

       *last = *last & ~(page_size - 1);

       if (*last <= *first) {
           *last = *first;
       }
   }

   void unmap_fragment(size_t first, size_t last) {
       int page_size = sysconf(_SC_PAGESIZE);
       align_range(&first, &last, page_size);
       size_t len = last - first;

       if (len == 0) {
           return;
       }
       ...
       void * next_page_start = (uint8_t *) addr + first;
       if (munmap(next_page_start, len)) {
           LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
       }

对齐规则是"向内收缩"：起点向上取整，终点向下取整。这样只会解除完全落在目标区间里的页，不会误伤边界
页——边界页上还有留着的张量。对齐后长度为零就直接返回，避免调用 ``munmap`` 报错。这一段几十行全是页对齐
的边界计算，是典型的"看起来枯燥、错一行就段错误"的系统代码。

那如果某个张量真的需要用时再读呢？加载路径里还有一个惰性模式：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:1289-1299（节选）

   if ((flags & TENSOR_READ_LAZY) && use_mmap && lazy_mode != LLAMA_LAZY_MODE_OFF) {
       // in auto mode, small tensors are cheap enough to keep resident
       constexpr size_t auto_lazy_min_size = 4ull * 1024 * 1024 * 1024;
       if (lazy_mode == LLAMA_LAZY_MODE_ON || ggml_nbytes(cur) > auto_lazy_min_size) {
           const auto & w = require_weight(tn.str().c_str());
           lazy_tensor_ranges[w.idx].emplace_back(w.offs, w.offs + ggml_nbytes(cur));

           LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                   __func__, tn.str().c_str(), ggml_nbytes(cur)/1024/1024);
       }
   }

哪些张量可以惰性？由模型实现者用 ``TENSOR_READ_LAZY`` 标记，而且目前是少数架构的"逐层 embedding"
（例如 ``src/models/gemma4.cpp:53`` 的 ``per_layer_tok_embd`` 、``src/models/qwen4exp.cpp:140`` ）。这
类张量的特点是行数极多、每步只查其中一行——整张表载入内存纯属浪费。默认的 ``auto`` 模式只在张量大于
4 GiB 时才启用惰性，避免小表因为多一次缺页而变慢。命令行开关是 ``--lazy-mode`` （``off`` / ``auto`` /
``on`` ，见 ``common/arg.cpp:2732-2744`` 和 ``include/llama.h:218-222`` ）。

除了加载阶段，量化工具里也会主动解除映射：``llama-quant.cpp:1321`` 处理完一个张量后调用
``llama_model_loader::unmap_weight`` （``llama-model-loader.cpp:1421-1424``），把源文件里那一块映射掉，
腾出页缓存给输出文件做缓冲。量化一个大模型时同时要读源、写目标，省下的这些页很关键。

mlock：把页钉在内存里
========================

mmap 的代价前面已经埋下伏笔：文件页随时可能被内核回收。内存紧张时，正在推理的权重页被换出（或者在
zram 上被压缩），下一秒计算又把它换进来——于是出现"跑着跑着突然卡一下，然后恢复"的诡异现象。极端情况下
还会陷入抖动：算一层、换出、再算一层、再换入。

``--load-mode mlock`` 与 ``mmap+mlock`` 解决的就是这个问题，对应的实现是 ``llama_mlock`` ：

.. code-block:: cpp
   :caption: src/llama-mmap.cpp:789-803（节选）

   void grow_to(size_t target_size) {
       GGML_ASSERT(addr);
       if (failed_already) {
           return;
       }
       size_t granularity = lock_granularity();
       target_size = (target_size + granularity - 1) & ~(granularity - 1);
       if (target_size > size) {
           if (raw_lock((uint8_t *) addr + size, target_size - size)) {
               size = target_size;
           } else {
               failed_already = true;
           }
       }
   }

这个方法叫 ``grow_to`` 而不是 ``lock_all`` ，因为它设计成 **随着加载进度逐段锁定** ：每加载一个张量就调一次
``grow_to(offs + n_size)`` （上一小节代码块里的 ``lmlock->grow_to`` ），只锁新覆盖到的那一小段。为什么要逐段
锁？因为 ``mlock`` 是按页操作的，锁一大段和锁一点点在系统调用开销上没有本质区别；但逐段锁有两个好处：
出错时能立刻知道失败在哪个进度，而且不必等到加载结束才发现 ``RLIMIT_MEMLOCK`` 不够。

失败处理里有一段很体贴的提示：

.. code-block:: cpp
   :caption: src/llama-mmap.cpp:693-721（节选）

   #ifdef __APPLE__
   #define MLOCK_SUGGESTION \
           "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
           "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
   #else
   #define MLOCK_SUGGESTION \
           "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
   #endif
   ...
   struct rlimit lock_limit;
   if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
       suggest = false;
   }
   if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
       suggest = false;
   }
   ...
   LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
           size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");

注意最后那个判断：如果当前软限制离硬限制还差得远，说明提高 ``ulimit -l`` 就能解决，才给出建议；如果软硬
限制都卡死了，就不做无用功的提示。失败后 ``failed_already = true`` ，之后的 ``grow_to`` 直接返回，不会
每次加载张量都刷一条警告—— **一次失败只报一次，这是日志设计上很克制的处理** 。

对不属于 mmap 的 host 缓冲区（比如权重被分配在普通内存里），mlock 走的是另一条路径：在
``src/llama-model.cpp:1752-1756`` 处，分配完 host buffer 之后新建一个 ``llama_mlock`` 并一次性
``grow_to`` 整个缓冲区。

KV Cache 与计算缓冲区：另外两笔账
====================================

权重只是内存账本的第一笔。第二笔是 KV Cache，第三笔是计算缓冲区。它们和 mmap 无关，但同样遵循"按后端
分组、按 buffer type 聚合"的思路。

**KV Cache 按 buffer type 分组。** 每一层的 K、V 是两个张量，它们放在哪个设备上，由 ``offload`` 决定；
而所有落到同一个 buffer type 的张量，共用一个 ``ggml_context`` ：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:214-224（节选）

   ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

   if (offload) {
       auto * dev = model.dev_layer(il);
       buft = ggml_backend_dev_buffer_type(dev);

       dev_name = ggml_backend_dev_name(dev);
   }
   ...
   ggml_context * ctx = ctx_for_buft(buft);

这个 ``ctx_map`` 的键是 buffer type，值是一个 ``ggml_context`` （``llama-kv-cache.cpp:111-125``）。于是
"把 KV cache 留在 CPU"（``--no-kv-offload`` ，即 ``cparams.offload_kqv = false`` ，见
``include/llama.h:400`` ）在实现上就只是让 ``offload`` 变假，所有层落到 CPU 的 buffer type 上，最后合并成
一块大缓冲区——而不是 32 个零散分配。

张量建完之后，统一按 buffer type 分配：

.. code-block:: cpp
   :caption: src/llama-kv-cache.cpp:276-298（节选）

   // allocate tensors and initialize the buffers to avoid NaNs in the padding
   for (auto & [buft, ctx] : ctx_map) {
       ggml_backend_buffer_t buf;
       if (hparams.no_alloc) {
           buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
           for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
               t->buffer = buf; // set dummy buffer for KV cache so that the backend scheduler won't try to allocate it
           }
       } else {
           buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft); // real buffer
       }
       if (!buf) {
           throw std::runtime_error("failed to allocate buffer for kv cache");
       }

       LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

       ggml_backend_buffer_clear(buf, 0);
       ctxs_bufs.emplace_back(std::move(ctx), buf);
   }

两个细节：``no_alloc`` 模式下给张量挂一个 **零长度的哑缓冲区** ，目的是让调度器看到"这个张量已经有 buffer
了"，从而不要在分配计算图时再给它分配空间——这时 KV cache 的地址由模型加载阶段统一规划。另一句
``ggml_backend_buffer_clear(buf, 0)`` 是为了清除 padding 里的 NaN：量化格式的块尾可能有填充字节，若残留
垃圾值参与浮点运算，NaN 会顺着计算图扩散。

**计算缓冲区按最坏情况预留。** 推理时的中间张量（激活、临时结果）大小取决于 batch 大小、序列数、上下文
长度，这些在加载时都不知道精确值。llama.cpp 的办法是"拿最坏情况的图跑一遍分配器"：

.. code-block:: cpp
   :caption: src/llama-context.cpp:594-600（节选）

   const uint32_t n_seqs = cparams.n_seq_max;
   const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

   const size_t max_nodes = this->graph_max_nodes(n_tokens);

   LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

   gf_res_prev.reset(new llm_graph_result(max_nodes));
   gf_res_reserve.reset(new llm_graph_result(max_nodes));

接着 ``sched_reserve`` 会用三种形状各建一次图：先是预填充图（一次几十上百个 token），再是逐 token 的
解码图，最后又回到预填充图：

.. code-block:: cpp
   :caption: src/llama-context.cpp:631-678（节选）

   // reserve pp (prompt processing) graph first so that buffers are only allocated once
   {
       auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
               model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
       ...
   }
   ...
   // reserve with tg (token generation) graph to get the number of splits and nodes
   {
       auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
       ...
   }

   // reserve again with pp graph to avoid ggml-alloc reallocations during inference
   {
       ...
       gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
       ...
   }

为什么要这么来回复跑？预填充图节点多、激活大，决定了缓冲区尺寸的上界；解码图虽然输入小，算子的 **结构**
不同（比如会多一些循环、少一些并行），切段结果和节点数可能不一样，得单独确认一次。最后再跑一次预填充图，
是因为前一次解码图的分配可能把缓冲区的切分方式改掉——第二次预填充图能保证之后真正推理时分配器不再需要
重新调整大小。这正是第 8 章第一节"先切图量尺寸，再一次性分配"那套机制在上下文层的调用方式。

分配出来的尺寸会打进日志，平时调参时很值得盯一眼：

.. code-block:: cpp
   :caption: src/llama-context.cpp:683-693（节选）

   for (size_t i = 0; i < backend_ptrs.size(); ++i) {
       ggml_backend_t             backend = backend_ptrs[i];
       ggml_backend_buffer_type_t buft    = backend_buft[i];
       if (!model.hparams.no_alloc) {
           backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
       }
       if (backend_buf_exp_size[i] > 1) {
           LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                   ggml_backend_buft_name(buft),
                   backend_buf_exp_size[i] / 1024.0 / 1024.0);
       }
   }

另一个复用机制在推理路径上：如果新一次 ubatch 的图参数和上一次完全一致（batch 大小、序列数、输出位置
都没变），就直接复用上一张图，连 ``ggml_backend_sched_alloc_graph`` 都省了（``llama-context.cpp:1347``
处的 ``res->can_reuse(gparams)`` ）。逐 token 生成时参数基本不变，这省掉的是每步都重跑一遍图构建与分配器
遍历的开销。

**``no_alloc`` 模拟模式。** 上面几段代码里反复出现 ``hparams.no_alloc`` 。这是
``llama_model_params.no_alloc`` （``include/llama.h:348`` ，注释写的是"only load metadata and simulate
memory allocations"）：不读任何权重数据、不分配真实显存，只把整个加载过程走一遍，把每块缓冲区应有多大
——登记下来。算内存需求、做容量规划、或者只想要模型元数据（词表、层数、超参数）时用它，几秒就能得到
"这个模型在你这台机器上要占多少内存"的精确答案，而不是靠公式估算。

顺带一提，``llama_kv_cache::memory_breakdown`` （``src/llama-kv-cache.cpp:686-700``）在 ``no_alloc`` 下
用 ``ggml_backend_alloc_ctx_tensors_from_buft_size`` 算尺寸，否则直接读真实 buffer 的大小——同一套"模拟
与真实同构"的思路，让内存报告在没有真正分配时也能算出来。

小结
============

- mmap 把文件页直接映射进地址空间，加载不读数据，RSS 按实际访问的页增长，多进程共享同一批页
- 映射时用 ``FADV_SEQUENTIAL`` 放大预读、``MAP_POPULATE`` 提前建立页表；一旦存在惰性区间就放弃
  ``POPULATE`` ，改用 ``MADV_WILLNEED`` + ``MADV_RANDOM``
- 零拷贝要求四个条件同时成立：mmap 模式、后端支持 ``buffer_from_host_ptr`` 、默认 buffer type、非模拟
  模式；repack 与权重 offload 都会让路径退回"先分配再拷贝"
- 非 mmap 加载用 4 块 pinned 缓冲区做异步上传，让读文件、拷贝、计算重叠
- 加载完成后按 ``mmaps_used`` 包络 ``munmap`` 掉未使用的头尾区间，只做页对齐的向内收缩
- 惰性模式由 ``TENSOR_READ_LAZY`` 标记、按张量大小阈值启用，首尾是逐层 embedding 这类"大而稀疏"的表
- mlock 逐段锁定、失败一次即停并给出 RLIMIT 提示；它防的是推理时权重页被换出导致的抖动
- KV Cache 按 buffer type 聚合分配，``no_alloc`` 下挂零长度哑缓冲区避免调度器重复分配，分配后清零防 NaN
- 计算缓冲区用"最坏情况图"预留：预填充图、解码图、再预填充图，各跑一次才定尺寸

这一节的三笔账（权重、KV Cache、计算缓冲区）算的都是"内存怎么放"。下一节换一个维度： **计算怎么少做** 。
从 Flash Attention 开始——它不改模型结构，也不改数据格式，只改注意力的计算顺序，却把长上下文的内存占用
从平方级压回了线性级。
