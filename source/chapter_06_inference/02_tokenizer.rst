.. _chapter-06-tokenizer:

================
分词器
================

.. note::

   本节学习目标：理解 GGUF 里词表以什么形式存放、SPM 与 BPE 两种主流算法各自如何把文本切成
   token、特殊 token 为什么要在分词前单独切出来，以及 ``token_to_piece`` 与 ``detokenize``
   为什么"看起来简单、实现起来全是坑"。

第 2 章埋了一个伏笔：分词结果直接决定 token id，而 token id 是 embedding 查表的索引，错一个 id，
后面全错。这一节把它补上。先跑一个小工具，让分词结果"看得见"：

.. code-block:: bash

   llama-tokenize -m model.gguf -p "Hello, 世界!" --ids

输出大致如下（具体 id 取决于模型）：

.. code-block:: text

   [9707, 11, 29871, 30919, 30328, 30333, 30336]

注意最后那个感叹号变成了好几个 id。这不是 bug，而是"字节回退"在起作用——词表里没有这个字符对应
的 token，只能退化到字节级。要理解它，得先看词表是怎么存的。

词表就是 GGUF 里的几组数组
==============================

``llama_vocab::impl`` 的结构（`src/llama-vocab.cpp:1781 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L1781>`__ ）
把词表拆成"双向映射 + 属性 + 缓存"：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:1827-1847（节选）

   std::unordered_map<std::string, llama_token> token_to_id;
   std::vector<token_data>                      id_to_token;

   std::vector<llama_token> cache_special_tokens;
   std::vector<std::string> cache_token_to_piece;
   std::unordered_map<std::pair<std::string, std::string>, int, pair_hash> bpe_ranks;

   std::set<llama_token> special_eog_ids;
   std::unique_ptr<llm_tokenizer> tokenizer;

``token_to_id`` 用于"文本 → id"，``id_to_token`` 用于"id → 文本 + 分数 + 属性"。两份数据来自 GGUF 的
同一组数组，键名在 `src/llama-arch.cpp:372 <file:///home/gzz/source/llama.cpp/src/llama-arch.cpp#L372>`__ 附近：

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - GGUF 键
     - 类型
     - 作用
   * - ``tokenizer.ggml.model``
     - string
     - 分词算法：``llama`` / ``gpt2`` / ``bert`` / ``t5``
   * - ``tokenizer.ggml.pre``
     - string
     - 预切分规则（不同模型的 BPE 正则不同）
   * - ``tokenizer.ggml.tokens``
     - array[string]
     - 词表本身，下标就是 token id
   * - ``tokenizer.ggml.scores``
     - array[float]
     - SPM 的合并优先级；BPE 通常全 0
   * - ``tokenizer.ggml.token_type``
     - array[int]
     - 普通/未知/控制/用户自定义/字节
   * - ``tokenizer.ggml.merges``
     - array[string]
     - BPE 合并规则，数组下标即优先级
   * - ``tokenizer.ggml.\*_token_id``
     - uint32
     - BOS/EOS/UNK/PAD 等特殊 token 的 id

这里有一个容易忽略的设计：**词表顺序就是 id 顺序**。``tokens[i]`` 的 id 一定是 ``i`` ，不能重排。
所以任何"重新排序词表以加速查找"的想法都会破坏模型——embedding 矩阵的行序就是按这个顺序训练的。

读取逻辑在 ``llama_vocab::impl::load`` （`src/llama-vocab.cpp:1923 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L1923>`__ ），
它先确定算法家族：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:1928-1978（节选）

   ml.get_key(LLM_KV_TOKENIZER_MODEL, tokenizer_model);
   ml.get_key(LLM_KV_TOKENIZER_PRE,   tokenizer_pre, false);

   if (tokenizer_model == "no_vocab" || tokenizer_model == "none") {
       type = LLAMA_VOCAB_TYPE_NONE;
   } else if (tokenizer_model == "llama") {
       type = LLAMA_VOCAB_TYPE_SPM;
   } else if (tokenizer_model == "bert") {
       type = LLAMA_VOCAB_TYPE_WPM;
   } else if (tokenizer_model == "gpt2" || ...) {
       type = LLAMA_VOCAB_TYPE_BPE;
   } else if (tokenizer_model == "t5") {
       type = LLAMA_VOCAB_TYPE_UGM;
   }

初始化时再按类型创建具体实现：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:3175-3199（节选）

   switch (type) {
       case LLAMA_VOCAB_TYPE_SPM:
           tokenizer = std::make_unique<llm_tokenizer_spm>(vocab);
           break;
       case LLAMA_VOCAB_TYPE_BPE:
           tokenizer = std::make_unique<llm_tokenizer_bpe>(vocab);
           break;
       case LLAMA_VOCAB_TYPE_UGM:
           tokenizer = std::make_unique<llm_tokenizer_ugm>(vocab, precompiled_charsmap);
           break;
       // ...
   }

这种"家族 + 预切分"两级分派，是 llama.cpp 用一个二进制支持上百种模型的秘诀：算法只有几套，差异
主要在一张正则表。

SPM：按分数贪心合并
======================

SentencePiece（SPM）是 LLaMA、Mistral 系列用的算法。它的输入不是"单词"，而是**一串 UTF-8 字符**，
合并依据是词表里每个 token 的 ``score`` 。核心循环在
`src/llama-vocab.cpp:117 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L117>`__ ：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:133-167（节选）

   // seed the work queue with all possible 2-character tokens.
   for (int i = 1; i < (int) symbols.size(); ++i) {
       try_add_bigram(i - 1, i);
   }

   // keep substituting the highest frequency pairs for as long as we can.
   while (!work_queue.empty()) {
       auto bigram = work_queue.top();
       work_queue.pop();
       // ...
       left_sym.n += right_sym.n;
       right_sym.n = 0;
       // ...
       try_add_bigram(left_sym.prev, bigram.left);
       try_add_bigram(bigram.left, left_sym.next);
   }

``work_queue`` 是按 ``score`` 排序的优先队列，每次都取出"合起来分数最高"的相邻字符对进行合并。
这是一个贪心算法：先合并最"划算"的片段，再逐步扩展。``try_add_bigram`` 里有一句关键判断：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:206-215（节选）

   const std::string text = std::string(symbols[left].text, symbols[left].n + symbols[right].n);
   auto token = vocab.text_to_token(text);
   if (token == LLAMA_TOKEN_NULL) {
       return;
   }

**只有词表里存在的组合才会进入队列**。所以 SPM 的"合并"本质上是"在词表里找最长匹配"，分数只是决定
先试哪个。这也解释了为什么 SPM 不需要 merges 表：词表本身加上分数就够了。

合并结束后，每个 symbol 还要经过 ``resegment`` ：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:176-199（节选）

   auto token = vocab.text_to_token(text);
   if (token != LLAMA_TOKEN_NULL) {
       output.push_back(token);
       return;
   }
   const auto p = rev_merge.find(text);
   if (p == rev_merge.end()) {
       // output any symbols that did not form tokens as bytes.
       for (int j = 0; j < (int)symbol.n; ++j) {
           llama_token id = vocab.byte_to_token(symbol.text[j]);
           output.push_back(id);
       }
       return;
   }
   resegment(symbols[p->second.first], output);
   resegment(symbols[p->second.second], output);

这段递归处理了"合并出来的整体不在词表里"的情况：把合并拆回去，直到拆成已知 token，或者退化为
单字节。**字节回退是最后的安全网**，保证任意 UTF-8 文本都能被编码。

BPE：先切词，再按 rank 合并
==============================

GPT-2 系（Qwen、Llama 3 的部分变体、DeepSeek）用 BPE。它比 SPM 多了一步"预切分"：先用正则把文本
切成词块，再在词块内部做字节对合并。预切分规则按模型家族写在一张表里
（`src/llama-vocab.cpp:280 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L280>`__ ）：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:283-290（节选）

   case LLAMA_VOCAB_PRE_TYPE_LLAMA3:
       regex_exprs = {
           "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
           "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
           "|\\p{N}{1,3}"
           "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
           "|\\s*[\\r\\n]+"
           "|\\s+(?!\\S)|\\s+",
       };
       break;

这条正则的含义值得逐段读一遍：英文缩写（``'s`` / ``'re``）单独成块；字母串前可以带一个非字母数字
字符；数字最多 3 位一组；标点成块；换行单独处理；连续空格尽量保留。**预切分决定了 BPE 永远无法合并
跨块的字符**，所以它其实是分词质量的第一道闸门。

正式的分词循环在 `src/llama-vocab.cpp:603 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L603>`__ ：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:603-643（节选）

   const auto word_collection = unicode_regex_split(text, tokenizer.regex_exprs, tokenizer.byte_encode);

   for (const auto & word : word_collection) {
       work_queue = llm_bigram_bpe::queue();
       symbols.clear();

       int index = 0;
       size_t offset = 0;
       // ... 把 word 拆成 UTF-8 字符，建立相邻关系
       for (int i = 1; i < (int) symbols.size(); ++i) {
           add_new_bigram(i - 1, i);
       }
       // ... 按 rank 从小到大合并
   }

与 SPM 不同，BPE 的优先队列按 ``rank`` 排序，而 ``rank`` 就是 ``merges`` 数组的下标：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:726-749（节选）

   rank_found = vocab.find_bpe_rank(left_token, right_token);
   if (rank_found < 0) {
       return;
   }
   bigram.rank = rank_found;
   work_queue.push(bigram);

``rank`` 越小越先合并，这等价于"训练时越早学到的合并规则优先级越高"。训练 BPE 时，每一轮统计最
频繁的相邻字节对并合并；推理时按同样顺序重放，就能得到一致的结果。

最后一步同样是查表 + 字节回退：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:698-716（节选）

   const auto token = vocab.text_to_token(str);
   if (token == LLAMA_TOKEN_NULL) {
       for (auto j = str.begin(); j != str.end(); ++j) {
           llama_token token_multibyte = LLAMA_TOKEN_NULL;
           if (tokenizer.byte_encode) {
               std::string byte_str(1, *j);
               token_multibyte = vocab.text_to_token(byte_str);
           } else {
               // For non-byte-encoded BPE (e.g. gemma-4), byte tokens use <0xXX> format
               static const char * hex = "0123456789ABCDEF";
               const uint8_t ch = (uint8_t)*j;
               const char buf[7] = { '<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', 0 };
               token_multibyte = vocab.text_to_token(buf);
           }
           // ...
       }
   }

注意这里的 ``byte_encode`` 分支：GPT-2 系把每个字节映射成可见字符（``Ġ`` 表示空格等），而 Gemma 4
一类模型直接用 ``<0xXX>`` 形式的 token。同样是"字节回退"，表示方式不同，代码必须分开处理。

特殊 token：在分词之前先切
==============================

普通分词器会把 ``<|im_start|>`` 当成普通字符，切成 ``<`` 、``|`` 、``im`` …… 但对话模型需要它作为
**一个整体** 参与注意力。所以 llama.cpp 在分词之前先做一次特殊 token 切分：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:3377-3383（节选）

   std::vector<llama_token> output;
   std::forward_list<fragment_buffer_variant> fragment_buffer;

   if (!raw_text.empty()) {
       fragment_buffer.emplace_front(raw_text, 0, raw_text.length());
       tokenizer_st_partition(fragment_buffer, parse_special);
   }

``tokenizer_st_partition`` （`src/llama-vocab.cpp:3208 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3208>`__ ）
遍历所有特殊 token，在文本里做字符串查找，把命中片段替换成"已确定的 token 片段"，两侧的普通文本
继续留给分词器：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:3234-3275（节选）

   while (true) {
       auto match = std::string_view(raw_text.data(), raw_text_base_offset + raw_text_base_length)
                        .find(text, raw_text_base_offset);
       if (match == std::string::npos) break;

       if (match > raw_text_base_offset) {
           buffer.emplace_after(it, raw_text, left_reminder_offset, left_reminder_length);
           it++;
       }
       buffer.emplace_after(it, special_id);
       it++;
       // ... 继续处理右侧
   }

为什么要按"文本长度从长到短"排序？因为存在前缀包含关系。``<|im_start|>`` 和 ``<|im|>`` 同时存在时，
必须先匹配长的，否则短 token 会把长 token 拆碎。排序在构建缓存时就完成了：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:2994-3004（节选）

   for (llama_token id = 0; id < (llama_token) n_tokens; ++id) {
       if (id_to_token[id].attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) {
           cache_special_tokens.push_back(id);
       }
   }
   std::sort(cache_special_tokens.begin(), cache_special_tokens.end(),
       [&] (const llama_token a, const llama_token b) {
           return id_to_token[a].text.size() > id_to_token[b].text.size();
       }
   );

``parse_special = false`` 时，控制类 token 会被跳过（`src/llama-vocab.cpp:3214 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3214>`__ ），
这是安全默认值：用户输入的文本里如果碰巧出现 ``<|im_start|>`` ，不应该被当成控制符执行。

从 token 回到文本
====================

``token_to_piece`` （`src/llama-vocab.cpp:3577 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3577>`__ ）
比想象中复杂，因为"token 文本"和"最终输出文本"不是一回事。三个典型例子：

- SPM 用 ``▁`` 表示空格，输出时要还原成 ``' '``
- GPT-2 系用 ``Ġ`` 等可见字符表示字节，输出时要解码
- 字节 token 要还原成原始字节，而不是字符串 ``<0x0A>``

代码按词表类型分别处理：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:3615-3656（节选）

   switch (get_type()) {
       case LLAMA_VOCAB_TYPE_WPM:
       case LLAMA_VOCAB_TYPE_SPM:
       case LLAMA_VOCAB_TYPE_UGM: {
           if (attr & (attr_special | LLAMA_TOKEN_ATTR_USER_DEFINED)) {
               return _try_copy(token_text.data(), token_text.size());
           }
           if (attr & LLAMA_TOKEN_ATTR_NORMAL) {
               std::string result = token_text;
               llama_unescape_whitespace(result);   // ▁ -> ' '
               return _try_copy(result.data(), result.size());
           }
           if (attr & LLAMA_TOKEN_ATTR_BYTE) {
               char byte = (char) token_to_byte(token);
               return _try_copy((char*) &byte, 1);
           }
           break;
       }
       case LLAMA_VOCAB_TYPE_BPE: {
           // ...
           if (attr & LLAMA_TOKEN_ATTR_NORMAL) {
               if (escape_whitespaces) {
                   // SPM-style BPE: tokens contain ▁ for spaces
                   std::string result = token_text;
                   llama_unescape_whitespace(result);
                   return _try_copy(result.data(), result.size());
               }
               std::string result = llama_decode_text(token_text);   // Ġ -> ' '
               return _try_copy(result.data(), result.size());
           }
           // ... 字节 token 分支与上面相同
       }
       // ...
   }

注意 ``_try_copy`` 里的 ``lstrip`` 参数：它用于"去掉开头多余空格"。SPM 的 ``add_space_prefix`` 会在
编码时给文本前面补一个空格，解码时再按需去掉，否则每句话开头都会多一个空格。

``detokenize`` （`src/llama-vocab.cpp:3701 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3701>`__ ）
是逐 token 调用 ``token_to_piece`` 的循环，但它还要处理三件事：

.. code-block:: cpp
   :caption: src/llama-vocab.cpp:3717-3746（节选）

   // remove the leading space
   bool remove_space = add_space_prefix;

   if (remove_special && add_bos) {
       if (n_tokens > 0 && tokens[0] == special_bos_id) {
           remove_space = false;
           n_tokens--;
           tokens++;
       }
   }
   // ...
   for (int32_t i = 0; i < n_tokens; ++i) {
       int32_t n_chars = token_to_piece(tokens[i], text, avail, remove_space, unparse_special);
       remove_space = false;
       // ...
   }

第一，``remove_special`` 会跳过 BOS/EOS，否则回显 prompt 时会出现看不见的控制符；第二，
``remove_space`` 只对第一个 token 生效，避免把中间的空格也吃掉；第三，缓冲区不足时返回
``-total`` ，调用方据此扩容重试，而不是截断输出。

还有一段 ``clean_spaces`` 逻辑（`src/llama-vocab.cpp:3752 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3752>`__ 起），
专门修补 ``" ?"`` 、``" !"`` 这类"空格 + 标点"和英文缩写，让输出更接近自然文本。这些规则看起来
琐碎，却直接决定用户看到的文本是否"别扭"。

几个容易踩的坑
==================

- **以为同一个字符串在不同模型上 token 数相同**。词表和预切分都不同，中文尤其明显：有的模型一个
  汉字一个 token，有的模型三个字节一个 token。
- **在 prompt 里手写特殊 token 却不开 ``parse_special``** 。默认 ``false`` ，此时 ``<|im_start|>``
  会被当普通文本切开，对话模板就失效了。
- **用 ``llama_token_to_piece`` 拼接再比较字符串**。字节 token 的边界可能落在 UTF-8 字符中间，
  必须拼完整再解码，不能逐 token 判断字符。
- **忽略 ``add_bos`` 与 ``add_space_prefix``** 。自己拼 prompt 时重复加 BOS，会得到两个 BOS；漏掉
  前置空格，SPM 模型的第一个词会分词错误。
- **把 chat template 当成核心库的一部分**。``llama_chat_apply_template`` 只是把消息套进固定模板，
  真正的分词仍由本节这套逻辑完成；模板不匹配时，问题往往出在特殊 token 上。

小结
============

- 词表在 GGUF 里是若干并行数组，数组下标就是 token id，不能重排
- SPM 按 token 分数贪心合并，BPE 先按正则预切分、再按 merges 的 rank 合并
- 两条路径都有字节回退，保证任意 UTF-8 文本可编码
- 特殊 token 在分词前按"最长优先"单独切出，``parse_special`` 控制是否启用
- ``token_to_piece`` 要处理空格转义、字节 token 与 BOS/EOS 过滤，不是简单的查表
- 分词器随模型打包，换模型就必须换分词规则，不能复用

文本已经变成 token，接下来它们要被写进 KV Cache，模型才能"记住"前文。下一节我们打开这个缓存的
内部结构，看看它为什么既是推理加速的核心，也是显存占用的头号大户。
