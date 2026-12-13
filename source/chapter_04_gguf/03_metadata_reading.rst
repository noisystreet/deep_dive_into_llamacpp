.. _chapter-04-metadata-reading:

================
元数据读取
================

.. note::

   本节学习目标：弄清 GGUF 里有哪些键、键名如何按架构拼接、加载器如何按键读取并校验，以及词表这组
   特殊数组是怎么被读成 tokenizer 的。

上一节我们知道 KV 区是"一串键值对"。这一节回答：都有哪些键？谁定义它们的含义？读错一个会怎样？

238 个键，三类命名
======================

元数据键的定义集中在 `src/llama-arch.cpp:160 <file:///home/gzz/source/llama.cpp/src/llama-arch.cpp#L160>`__
的一张表里，目前共有 **238 个** 条目。它们的命名遵循三套前缀：

.. list-table::
   :header-rows: 1
   :widths: 22 58 20

   * - 前缀
     - 示例
     - 作用
   * - ``general.*``
     - ``general.architecture`` / ``general.name`` / ``general.alignment``
     - 文件级信息：这是什么模型、叫什么、怎么对齐
   * - ``<arch>.*``
     - ``llama.block_count`` / ``llama.attention.head_count`` / ``llama.rope.freq_base``
     - 模型超参，**前缀随架构变化**
   * - ``tokenizer.ggml.*``
     - ``tokenizer.ggml.model`` / ``tokenizer.ggml.tokens`` / ``tokenizer.ggml.merges``
     - 词表与分词规则

第二类是理解的关键：**同一个超参，在不同模型里的键名不同**。LLaMA 是 ``llama.block_count`` ，Qwen 是
``qwen3.block_count`` ，Gemma 是 ``gemma3.block_count`` 。GGUF 没有为每种架构定义一套独立结构，而是用
"模板 + 架构名"生成键：

.. code-block:: cpp
   :caption: src/llama-arch.cpp:989

   std::string LLM_KV::operator()(llm_kv kv) const {
       std::string name = ::format(LLM_KV_NAMES.at(kv), LLM_ARCH_NAMES.at(arch));

       if (suffix != nullptr) {
           name += ".";
           name += suffix;
       }
       return name;
   }

表里的模板长这样：

.. code-block:: cpp
   :caption: src/llama-arch.cpp:187（节选）

   { LLM_KV_VOCAB_SIZE,                        "%s.vocab_size"                        },
   { LLM_KV_CONTEXT_LENGTH,                    "%s.context_length"                    },
   { LLM_KV_EMBEDDING_LENGTH,                  "%s.embedding_length"                  },
   { LLM_KV_BLOCK_COUNT,                       "%s.block_count"                       },

``%s`` 会被 ``LLM_ARCH_NAMES`` 里对应架构的字符串替换。架构本身来自 ``general.architecture`` 的值
（如 ``"llama"`` ），加载器先把它转成 ``llm_arch`` 枚举，再据此拼出全部后续键名：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:577

   llm_kv = LLM_KV(llm_arch_from_string(arch_name));

如果 ``general.architecture`` 是加载器不认识的字符串，后续 ``LLM_ARCH_NAMES.at(arch)`` 就会抛异常——
这正是第 1 章里 ``unknown model architecture`` 错误的来源。

读取：类型安全靠模板
========================

加载器不直接调 ``gguf_get_val_*`` ，而是走一组模板函数：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:436

   template<typename T>
   bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
       return get_key(llm_kv(kid), result, required);
   }

具体类型的检查在 ``GGUFMeta::GKV<T>::set`` 里完成：如果文件的键类型是 ``UINT32`` 而你要读 ``float`` ，
它不会静默转换，而是返回 false（或在 ``required=true`` 时抛出 ``key not found`` ）。这带来两个实际影响：

- **必填键缺失**：直接异常，模型加载失败，错误信息里带着键名
- **类型不匹配**：同样视为"没找到"，因为类型不对的值不能用

调用方的写法很直白：

.. code-block:: cpp
   :caption: 典型的超参读取

   ml.get_key(LLM_KV_BLOCK_COUNT,          hparams.n_layer, false);
   ml.get_key(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head,  true);
   ml.get_key(LLM_KV_ROPE_FREQ_BASE,       hparams.rope_freq_base_train, false);

第三个参数 ``required`` 表达了"这个键是否必须存在"。像 ``block_count`` 这种有合理默认值的可以选填；
``attention.head_count`` 缺了就没法算形状，必须存在。

覆盖机制：``kv_overrides``
==============================

``get_key`` 的第一行是查覆盖表：

.. code-block:: cpp
   :caption: src/llama-model-loader.cpp:421

   auto it = kv_overrides.find(key);
   const struct llama_model_kv_override * override =
       it != kv_overrides.end() ? &it->second : nullptr;

   const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

这允许调用方在不改文件的前提下覆盖某个键。常见用途是临时修正错误的 ``rope.freq_base`` 或调整
``context_length`` 。注意它是**运行时覆盖**，不动文件，所以重启就失效。

词表：三个必须对齐的数组
============================

词表不是单个值，而是三组数组，读的时候要互相比对长度：

.. code-block:: cpp
   :caption: src/llama-arch.cpp:372（节选）

   { LLM_KV_TOKENIZER_MODEL,        "tokenizer.ggml.model"       },  // spm / bpe / wpm ...
   { LLM_KV_TOKENIZER_LIST,         "tokenizer.ggml.tokens"      },  // ARRAY[STRING]
   { LLM_KV_TOKENIZER_TOKEN_TYPE,   "tokenizer.ggml.token_type"  },  // ARRAY[INT32]
   { LLM_KV_TOKENIZER_SCORES,       "tokenizer.ggml.scores"      },  // ARRAY[FLOAT32]

``tokenizer.ggml.model`` 决定分词算法（第 2 章讲过的分派），``tokens`` / ``scores`` /
``token_type`` 三者长度必须相等，否则无法把 token id 和文本对应起来。第 6 章会详细讲
``llama_vocab`` 如何用这三组数据构建出分词器。

日志里那行 "30 key-value pairs" 就是 KV 总数。数量因模型而异：结构简单的模型可能只有二十几个键，多模态
模型则要多出视觉塔、投影层的一大串配置。

张量名：另一套模板
======================

除了 KV，张量也有命名约定。它同样用模板 + 编号：

.. code-block:: cpp
   :caption: src/llama-arch.cpp:431 与 1008

   { LLM_TENSOR_ATTN_Q, "blk.%d.attn_q" },   // %d 会被层号替换

   std::string name = ::format(LLM_TENSOR_NAMES.at(tensor), bid, xid);

于是第 0 层、第 1 层的 Q 权重分别叫 ``blk.0.attn_q.weight`` 和 ``blk.1.attn_q.weight`` 。加载器在
``create_tensor`` 时按这个名字去 ``weights_map`` 里查，查不到就报错。**张量名不是随意起的，而是转换
工具和加载器之间的契约**——转换脚本一旦改了命名规则，旧加载器就读不到权重。

完整流程
============

把上面的碎片串起来，一个模型的元数据加载大致是：

.. code-block:: text

   gguf_init_from_file                 解析四段结构，得到 metadata
     ↓
   读 general.architecture             得到 "llama"
     ↓
   llm_arch_from_string                转成 LLM_ARCH_LLAMA
     ↓
   LLM_KV(arch)                        后续所有键名都能拼出来
     ↓
   load_arch_hparams                   逐键读取并校验超参
     ↓
   load_arch_tensors                   按名字登记每个张量的形状与类型
     ↓
   load_vocab                         读 tokens/scores/token_type，构建分词器

这六步分别对应 ``src/llama-model-loader.cpp`` 与 ``src/models/<arch>.cpp`` 里的函数，第 6 章会拿一个
具体模型完整走一遍。

常见陷阱
============

- **以为键名固定**。``block_count`` 前面永远跟着架构名前缀，跨模型直接复用键名会读不到。
- **在转换工具里改了张量名**。加载器按模板查名字，名字不对就是"张量缺失"。
- **把可选键当必填**。反之亦然：把必填键设成 ``required=false`` 会拿到未初始化的值，形状算错后在更远处崩溃。
- **用 ``kv_overrides`` 改形状相关键**。改了 ``block_count`` 却不同时提供对应张量，加载会在张量阶段失败。

小结
============

- 元数据键共 238 个，分 ``general.*`` 、``<arch>.*`` 、``tokenizer.ggml.*`` 三类
- ``<arch>.*`` 的前缀由 ``general.architecture`` 决定，键名靠 ``LLM_KV`` 模板生成
- 读取走模板 + 类型检查，必填键缺失直接抛异常，可用 ``kv_overrides`` 运行时覆盖
- 词表是三个等长数组：tokens、scores、token_type，外加决定算法的 ``tokenizer.ggml.model``
- 张量名同样是模板（如 ``blk.%d.attn_q`` ），是转换工具与加载器的契约

元数据和名字都读完了，但真正的权重还躺在数据区里。下一节看这些字节如何在不复制的前提下变成可计算的
张量——mmap、偏移计算与分片合并。
