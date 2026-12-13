.. _chapter-04-file-structure:

================
文件结构详解
================

.. note::

   本节学习目标：逐字节理解 GGUF 的四段结构（文件头、元数据、张量信息、张量数据），掌握每段的编码
   规则与两条硬性约束（对齐、偏移连续），并能在十六进制视图里定位任意字段。

上一节说 GGUF "自带说明书"。这一节把说明书摊开，看它每一页的排版。先给出一张整体地图：

.. code-block:: text
   :caption: GGUF v3 的字节布局

   ┌──────────────────────────────────────────────┐ 偏移 0
   │ magic        "GGUF"                4 字节     │
   │ version      uint32                4 字节     │
   │ n_tensors    int64                 8 字节     │
   │ n_kv         int64                 8 字节     │
   ├──────────────────────────────────────────────┤ 偏移 24
   │ 元数据 KV 区：n_kv 个键值对                    │
   │   key:   uint64 长度 + UTF-8 字节              │
   │   type:  uint32                                │
   │   value: 按 type 决定（数组再带元素类型与个数） │
   ├──────────────────────────────────────────────┤
   │ 张量信息区：n_tensors 条                        │
   │   name:   uint64 长度 + UTF-8 字节              │
   │   n_dims: uint32                               │
   │   ne[]:   int64 × n_dims                       │
   │   type:   uint32（ggml_type）                  │
   │   offset: uint64（相对数据区起点）              │
   ├──────────────────────────────────────────────┤
   │ 填充：补到 alignment 的整数倍                   │
   ├──────────────────────────────────────────────┤ data 起点
   │ 张量数据区：按 offset 依次排列，每个张量也填充   │
   └──────────────────────────────────────────────┘

注意文件头的字段顺序：**``n_tensors`` 在 ``n_kv`` 之前**。这和"先元数据后张量"的直觉相反，是阅读二进制时
容易搞混的第一个点。

第一段：文件头
==================

读取逻辑集中在 ``gguf_init_from_reader`` 的开头：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:456（节选）

   // magic
   ok = ok && gr.read(magic, 4);
   for (uint32_t i = 0; i < magic.size(); i++) {
       if (magic[i] != GGUF_MAGIC[i]) { /* 报错退出 */ }
   }

   // version / n_tensors / n_kv
   ok = ok && gr.read(ctx->version);
   ...
   ok = ok && gr.read(n_tensors);
   ok = ok && gr.read(n_kv);

四个字段都是定长的小端整数，总共 24 字节。校验也都在这里完成：魔数必须等于 ``GGUF`` ，版本必须在
``[2, 3]`` 区间，``n_tensors`` 和 ``n_kv`` 不能为负、不能大到溢出。

为什么要先读 ``n_tensors`` ？因为加载器需要提前知道"要读多少条张量信息"，才能预分配数组。而 KV 区的
长度是变长的，只能顺序读。

第二段：元数据 KV
=====================

每个键值对的编码是"字符串 + 类型 + 值"：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:545（节选）

   for (int64_t i = 0; ok && i < n_kv; ++i) {
       std::string key;
       gguf_type   type     = gguf_type(-1);
       bool        is_array = false;
       uint64_t    n        = 1;

       ok = ok && gr.read(key);   // uint64 长度 + 字节
       ok = ok && gr.read(type);  // uint32
       if (type == GGUF_TYPE_ARRAY) {
           ok = ok && gr.read(type);  // 元素类型
           ok = ok && gr.read(n);     // 元素个数
       }
       ...
   }

字符串的编码是 **uint64 长度 + 原始字节**，没有结尾的 ``\0`` 。这一点在跨语言实现时经常被搞错：
Python 的 ``str`` 长度按字符算，而 GGUF 的头部长度按**字节**算，中文键名会差好几倍。

值的类型共有 13 种（``gguf_type`` 枚举），从 ``UINT8`` 到 ``FLOAT64`` ，外加 ``STRING`` 和 ``ARRAY`` 。
``ARRAY`` 是唯一需要递归的类型：它先给出元素类型，再给元素个数，然后把元素依次排列。词表就是三个大数组：

.. code-block:: text

   tokenizer.ggml.tokens      ARRAY[STRING]  词表文本
   tokenizer.ggml.scores      ARRAY[FLOAT32] 每个 token 的分数
   tokenizer.ggml.token_type  ARRAY[INT32]   每个 token 的类型（普通/控制/未知…）

这三个数组的长度必须一致，否则加载器会拒绝。

另一条容易忽略的规则：**键不能重复**。源码在读到重复键时直接报错（``gguf.cpp:564`` ），而不是
"后者覆盖前者"。

第三段：张量信息
====================

每条张量信息只有五个字段，但每个都参与严格校验：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:630（节选）

   // 1. 名字
   ggml_set_name(&info.t, name.c_str());     // 长度必须 < GGML_MAX_NAME
   // 2. 维度数与形状
   ok = ok && gr.read(n_dims);               // 必须 <= 4
   for (j < n_dims) ok = ok && gr.read(info.t.ne[j]);
   // 3. 类型
   ok = ok && gr.read(info.t.type);          // 必须 < GGML_TYPE_COUNT
   // 4. 数据偏移
   ok = ok && gr.read(info.offset);

读完之后立刻做三件事：验证 ``ne[0]`` 能被块大小整除、按第 3 章的规则算出 ``nb[]`` 、检查名字与形状的
溢出。也就是说，**GGUF 的 ``nb`` 是加载时算出来的，不存文件**——因为算法固定，存了反而浪费空间且可能
不一致。

第四段：对齐与数据区
========================

张量信息读完后，文件游标并不立刻等于数据区起点，中间可能有填充：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:764

   // we require the data section to be aligned, so take into account any padding
   if (n_tensors > 0 && !gr.seek(GGML_PAD(gr.tell(), ctx->alignment))) {
       // 失败
   }

   // store the current file offset - this is where the data section starts
   ctx->offset = gr.tell();

对齐值来自元数据 ``general.alignment`` ，缺省时用 32，并且必须是 2 的幂
（``gguf.cpp:621`` ）。这一步之后，``ctx->offset`` 记录了数据区的绝对起点，之后所有张量的
``info.offset`` 都相对于它。

数据区的大小由所有张量"填充后的大小"累加得到：

.. code-block:: cpp
   :caption: ggml/src/gguf.cpp:776（节选）

   ctx->size = 0;
   for (const auto & ti : ctx->info) {
       if (ti.offset != ctx->size) {
           // 报错：张量偏移不连续
       }
       size_t padded_size = GGML_PAD(ggml_nbytes(&ti.t), ctx->alignment);
       ctx->size += padded_size;
   }

这里有一条硬约束：**第 i 个张量的 offset 必须恰好等于前 i-1 个张量填充后大小之和**。也就是说，GGUF
不允许张量之间有空洞，也不允许乱序存放。这个约束看起来多余，其实是为了两件事：

1. **mmap 友好**：整个数据区可以一次性映射，任意张量都能用"基址 + offset"算出地址
2. **可分片合并**：分片文件的 offset 也遵循同一规则，加载时把多个数据区首尾相接即可

源码对违反者直接报错（``tensor '%s' has offset %llu, expected %zu`` ），而不是宽容地把空洞跳过去。

一个可以手算的例子
======================

假设有一个极小的模型：2 个 KV、1 个张量（F32，4×3）。

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - 字段
     - 字节数
     - 说明
   * - ``GGUF`` + version + n_tensors + n_kv
     - 24
     - 固定头
   * - KV 1（如 ``general.architecture`` = ``"llama"``）
     - 8 + 20 + 4 + 8 + 5
     - 键长+键 + 类型 + 字符串长+值
   * - KV 2（如 ``general.alignment`` = 32）
     - 8 + 17 + 4 + 4
     - 值类型 UINT32
   * - 张量信息
     - 8 + 名字长 + 4 + 8×n_dims + 4 + 8
     - 名字、维度、ne、类型、偏移
   * - 填充到 32 的倍数
     - 0~31
     - 由前面累计长度决定
   * - 张量数据
     - 48（4×3×4 字节，再补到 32 的倍数 → 64）
     - 实际数据

可以看到：**元数据往往比张量数据还大**。对只有几十个张量的小模型，KV 区的开销不可忽略；但对 7B 模型，
291 个张量的数据动辄几 GB，KV 区那点开销就微不足道了。

与旧格式的差异
==================

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - 格式
     - 头部
     - 问题
   * - ggml（2022）
     - 魔数 + 少量超参
     - 无版本、无词表，换模型就要改代码
   * - ggjt
     - 增加了版本与对齐要求
     - 超参仍按固定顺序读，扩展性差
   * - GGUF
     - 完整 KV 区 + 张量信息表
     - 格式稳定，新特性靠加键实现

常见陷阱
============

- **把 ``n_tensors`` 和 ``n_kv`` 的顺序记反**。文件里是"张量数在前、KV 数在后"。
- **按字符而不是字节计算字符串长度**。UTF-8 中文键名会让长度字段对不上。
- **以为张量数据紧跟在张量信息之后**。中间可能有多达 31 字节的填充。
- **手动拼接两个 GGUF 的数据区**。偏移必须连续且按对齐重算，否则加载器会拒绝。
- **修改 ``general.alignment`` 却不改偏移**。对齐值一变，数据区起点和每个 offset 都要重算。

小结
============

- GGUF 分四段：24 字节文件头 → KV 区 → 张量信息区 → 填充 → 数据区
- 文件头字段顺序是 magic、version、n_tensors、n_kv
- 字符串是"uint64 字节长度 + 原始字节"，数组带元素类型与个数
- 张量信息只存名字、形状、类型、偏移；``nb`` 在加载时按规则算出
- 两条硬约束：数据区按 ``general.alignment`` 对齐；张量偏移必须连续且等于累计大小
- 这些约束共同保证 mmap 与分片合并可行

现在我们知道文件里有什么了，但"30 个键值对"具体是哪些键、加载器怎么用它们组装出一个模型？下一节看
元数据体系。
