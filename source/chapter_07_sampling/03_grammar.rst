.. _chapter-07-grammar:

==================
语法约束解码
==================

.. note::

   本节学习目标：理解 GBNF 语法如何被编译成一个"下推栈集合"，采样时如何用它对候选 token
   做布尔判定，以及为什么 llama.cpp 默认 **不** 在每一步都做全词表语法过滤，而是先采样、
   不合法再重来。

上一节的所有采样器都有一个共同假设：任何 token 都可能被选中，我们只是在调整它的概率。
但很多场景下这个假设不成立。比如让模型输出一段 JSON，你并不想要"80% 概率合法"的结果——
你要的是"绝对不可能输出 ``}`` 之前的那个逗号错误"。

后处理修 JSON 是一条路：生成完再解析、失败就重试。问题是重试的代价是整段重新生成，而且模型
可能在同一个位置反复犯错。另一条路是 **在采样阶段就把非法 token 的概率置零**，让模型根本没有
机会输出它。这就是语法约束解码。

GBNF：用文本描述"什么算合法"
================================

llama.cpp 用的语法格式叫 GBNF（GGML BNF），用法在
`include/llama.h:1420 <file:///home/gzz/source/llama.cpp/include/llama.h#L1420>`__ 里指向
``grammars/README.md``。一段只允许空对象的语法长这样：

.. code-block:: text

   root   ::= object
   object ::= "{" space ( string ":" space value ( "," space string ":" space value )* )? space "}"
   value  ::= object | array | string | number | ( "true" | "false" | "null" ) space
   space  ::= ( " " | "\n" | "\t" )*

写法接近正则与 BNF 的混合体：``::=`` 定义规则，``|`` 表示选择，``*`` 表示重复，
``[a-z]`` 这类字符类语法与正则一致。它的表达力比正则强（可以描述递归结构，比如任意嵌套的对象），
又比完整的 CFG 工具链轻量——不需要生成解析表，也没有词法层。

关键是它 **不描述"如何解析"，只描述"哪些串合法"**。这个特点决定了实现方式：不需要构造 LR 表，
只需要维护"当前可能处于语法的哪些位置"。

从文本到规则表
==================

``llama_grammar_parser`` 是一个手写的递归下降解析器
（`src/llama-grammar.h:86-117 <file:///home/gzz/source/llama.cpp/src/llama-grammar.h#L86>`__ ），
入口是 ``parse``
（`src/llama-grammar.cpp:690-722 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L690>`__ ），
内部按"规则 → 选择分支 → 序列"三层递归。最终产物是一张规则表，每条规则是一串定长的元素
（`src/llama-grammar.h:13-50 <file:///home/gzz/source/llama.cpp/src/llama-grammar.h#L13>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.h:13-50（节选）

   enum llama_gretype {
       LLAMA_GRETYPE_END            = 0,  // end of rule definition
       LLAMA_GRETYPE_ALT            = 1,  // start of alternate definition for rule
       LLAMA_GRETYPE_RULE_REF       = 2,  // non-terminal element: reference to rule
       LLAMA_GRETYPE_CHAR           = 3,  // terminal element: character (code point)
       LLAMA_GRETYPE_CHAR_NOT       = 4,  // inverse char(s) ([^a], [^a-b] [^abc])
       LLAMA_GRETYPE_CHAR_RNG_UPPER = 5,  // modifies a preceding CHAR to be a range ([a-z])
       LLAMA_GRETYPE_CHAR_ALT       = 6,  // adds an alternate char to match ([ab], [a-zA])
       LLAMA_GRETYPE_CHAR_ANY       = 7,  // any character (.)
       LLAMA_GRETYPE_TOKEN          = 8,  // terminal element: token (<[token-id]>)
       LLAMA_GRETYPE_TOKEN_NOT      = 9,  // inverse token (!<[token-id]>)
   };

   typedef struct llama_grammar_element {
       enum llama_gretype type;
       uint32_t           value; // Unicode code point, rule ID, or token ID
   } llama_grammar_element;

这个设计有两个取舍值得说。

**字符类被展平成并列元素，而不是存成区间列表**。``[a-zA-Z0-9_]`` 会被编译成
``CHAR 'a' RNG_UPPER 'z' CHAR 'A' RNG_UPPER 'Z' ...`` 这样一串，匹配时在 ``do-while`` 里扫过去
（`src/llama-grammar.cpp:769-783 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L769>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:769-785（节选）

   do {
       if (pos[1].type == LLAMA_GRETYPE_CHAR_RNG_UPPER) {
           // inclusive range, e.g. [a-z]
           found = found || (pos->value <= chr && chr <= pos[1].value);
           pos += 2;
       } else if (pos->type == LLAMA_GRETYPE_CHAR_ANY) {
           // Any character matches "."
           found = true;
           pos += 1;
       } else {
           // exact char match, e.g. [a] or "a"
           found = found || pos->value == chr;
           pos += 1;
       }
   } while (pos->type == LLAMA_GRETYPE_CHAR_ALT);

   return std::make_pair(found == is_positive_char, pos);

好处是规则表可以直接被"栈指针"引用，匹配逻辑极其简单；坏处是字符类很多时线性扫描慢。
考虑到语法约束通常用在 JSON、SQL 这类字符类很少的场景，这个取舍是划算的。

**规则表在内存里是连续存放的，栈里存的是指针**。这是一条隐含的硬约束，初始化代码里专门写了注释
（`src/llama-grammar.cpp:1299-1301 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1299>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:1299-1304（节选）

   // Important: vec_rules has to be moved here, not copied, because stacks contains
   // pointers to elements of vec_rules. If vec_rules were copied into llama_grammar
   // then the pointers would be invalidated when the local vec_rules goes out of scope.
   return new llama_grammar {
       vocab,
       std::move(vec_rules),
       std::move(stacks),
       // ...

也就是说 ``llama_grammar`` 一旦构造完成，它的 ``rules`` 就不能被复制或移动——否则所有栈里的指针
全部悬空。这类"自引用结构"是 C++ 里典型的坑，源码用注释把它钉死。

运行时状态：不是一个栈，而是一堆栈
======================================

最直觉的实现是"维护当前解析到语法的哪个位置"。但 GBNF 允许选择与递归，任何一个时刻都可能
同时处于多个合法位置。所以运行时状态是一组下推栈
（`src/llama-grammar.h:126-151 <file:///home/gzz/source/llama.cpp/src/llama-grammar.h#L126>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.h:126-137（节选）

   struct llama_grammar {
       const llama_vocab * vocab;

       const llama_grammar_rules  rules;  // TODO: shared ptr
             llama_grammar_stacks stacks;

       // buffer for partially generated UTF-8 sequence from accepted tokens
       llama_partial_utf8 partial_utf8;

每个栈顶元素指向"下一个待匹配的元素"。遇到非终结符时要把它展开——把规则引用替换成规则体，
并且为每个选择分支生成一个新栈。这个展开过程在 ``llama_grammar_advance_stack`` 里
（`src/llama-grammar.cpp:856-937 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L856>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:891-918（节选）

   case LLAMA_GRETYPE_RULE_REF: {
       const size_t                  rule_id = static_cast<size_t>(pos->value);
       const llama_grammar_element * subpos  = rules[rule_id].data();
       do {
           // init new stack without the top (pos)
           llama_grammar_stack next_stack(curr_stack.begin(), curr_stack.end() - 1);
           if (!llama_grammar_is_end_of_sequence(pos + 1)) {
               next_stack.push_back(pos + 1);
           }
           if (!llama_grammar_is_end_of_sequence(subpos)) {
               next_stack.push_back(subpos);
           }
           todo.push_back(std::move(next_stack));
           while (!llama_grammar_is_end_of_sequence(subpos)) {
               subpos++;
           }
           if (subpos->type == LLAMA_GRETYPE_ALT) {
               subpos++;
           } else {
               break;
           }
       } while (true);
       break;
   }

注意这里用的是显式的 ``todo`` 工作栈而不是递归——因为展开可能很深，递归会打爆调用栈。
另外那个 ``seen`` 集合（`src/llama-grammar.cpp:871-880 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L871>`__ ）
用 **指针地址** 做字典序比较来去重：同一个位置的栈在展开后可能重复产生，去重能把状态数压住，
否则一个深嵌套语法会在几步内指数膨胀。

采样时的判定：逐字符走一遍
==============================

真正的约束发生在 ``llama_grammar_apply_impl``
（`src/llama-grammar.cpp:1354-1395 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1354>`__ ）。
它做的事很朴素：对每个候选 token，取它的文本片段，判断"从这里往后读，语法还能不能接受"。

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:1375-1394（节选）

   for (size_t i = 0; i < cur_p->size; ++i) {
       const llama_token id      = cur_p->data[i].id;
       const std::string & piece = grammar.vocab->token_to_piece(id);

       if (grammar.vocab->is_eog(id)) {
           if (!allow_eog) {
               cur_p->data[i].logit = -INFINITY;
           }
       } else if (piece.empty() || piece[0] == 0) {
           cur_p->data[i].logit = -INFINITY;
       } else {
           candidates_decoded.push_back(decode_utf8(piece, grammar.partial_utf8));
           candidates_grammar.push_back({ i, candidates_decoded.back().first.data(), candidates_decoded.back().second, id });
       }
   }

   const auto rejects = llama_grammar_reject_candidates(grammar.rules, grammar.stacks, candidates_grammar);
   for (const auto & reject : rejects) {
       cur_p->data[reject.index].logit = -INFINITY;
   }

这段代码里有三个不能省的环节。

**第一，token 是字节串，不是字符**。一个汉字或 emoji 在 UTF-8 下是 3～4 个字节，分词器完全可能把
一个字符切到两个 token 里。直接按字节比对字符类会出错，所以候选先被 ``decode_utf8`` 解成码点序列，
再逐码点喂给语法。

**第二，token 末尾可能留下半个字符**。这时用 ``partial_utf8`` 记录下来，交给
``llama_grammar_match_partial_char``
（`src/llama-grammar.cpp:791-837 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L791>`__ ）判断
"这个不完整的序列有没有可能补全成合法字符"：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:800-815（节选）

   // invalid sequence or 7-bit char split across 2 bytes (overlong)
   if (n_remain < 0 || (n_remain == 1 && partial_value < 2)) {
       return false;
   }

   // range of possible code points this partial UTF-8 sequence could complete to
   uint32_t low  = partial_value << (n_remain * 6);
   uint32_t high = low | ((1 << (n_remain * 6)) - 1);

   if (low == 0) {
       if (n_remain == 2) {
           low = 1 << 11;
       } else if (n_remain == 3) {
           low = 1 << 16;
       }
   }

做法是算出这个前缀 **可能补全出的码点区间** ``[low, high]``，再和字符类区间求交。如果交了非空，
就认为"还有机会"，先放行。第一行那个 ``overlong`` 检查是安全防护：2 字节编码表示 7 位 ASCII
是非法 UTF-8，必须拒绝，否则同一个字符会有多种编码方式，可能绕过语法。

**第三，判定是"任意一个栈接受即可"**。``llama_grammar_reject_candidates``
（`src/llama-grammar.cpp:939-956 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L939>`__ ）
从第一个栈开始过滤，把通过的结果交给下一个栈继续过滤：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:949-953（节选）

   auto rejects = llama_grammar_reject_candidates_for_stack(rules, stacks.front(), candidates);

   for (size_t i = 1, size = stacks.size(); i < size; ++i) {
       rejects = llama_grammar_reject_candidates_for_stack(rules, stacks[i], rejects);
   }

这里变量名叫 ``rejects`` 但传进去的是"上一轮活下来的候选"——名字有点误导。语义上它是一层层
求并集：只要某个栈能走通，token 就合法。

而单个栈的判定本身是递归的
（`src/llama-grammar.cpp:1091-1124 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1091>`__ ）：
一个 token 有多个码点，每消耗一个码点就要推进栈并重新展开非终结符，然后递归处理剩余码点。
所以一个 8 字符的 token 在最坏情况下要触发 8 次栈展开。这也是语法约束"贵"的根源。

接受一个 token 之后
======================

``accept`` 走的是同一条逻辑，只是不再做"保留或丢弃"的选择——它必须真的推进状态
（`src/llama-grammar.cpp:1471-1490 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1471>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:1476-1490（节选）

   llama_grammar_stacks stacks_new;
   stacks_new.reserve(grammar.stacks.size());

   for (const auto & stack : grammar.stacks) {
       if (stack.empty()) {
           continue;
       }

       const llama_grammar_element * pos = stack.back();

这里有个隐含的约定：**空栈表示"这条分支已经完整匹配了根规则"**。所以 ``allow_eog`` 的判断就是
"是否存在一个空栈"
（`src/llama-grammar.cpp:1361-1367 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1361>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:1361-1367（节选）

   bool allow_eog = false;
   for (const auto & stack : grammar.stacks) {
       if (stack.empty()) {
           allow_eog = true;
           break;
       }
   }

反过来，如果模型在语法没走完时输出了 EOG，那就是严重错误——``accept_impl`` 里直接
``GGML_ABORT`` （`src/llama-grammar.cpp:1444-1451 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1444>`__ ）。
这个断言的存在说明：只要 ``apply`` 正常工作，非法 EOG 的概率已经被压到零，能走到这里就是内部状态不一致。

lazy grammar：先自由写，看到触发词再开始管
==============================================

上面这套机制有个现实的麻烦。工具调用的输出通常是这种形状：

.. code-block:: text

   好的，我来帮你查询天气。

   {"name": "get_weather", "arguments": {"city": "北京"}}

如果从第一个 token 就套 JSON 语法，那句中文会被立刻判非法——模型被迫直接吐 JSON，输出变得
很不自然。

``lazy`` 模式解决的就是这个。语法约束先挂着不动，直到出现触发条件才开始生效
（`src/llama-grammar.cpp:1402-1441 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1402>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:1402-1418（节选）

   if (grammar.awaiting_trigger) {
       if (std::find(grammar.trigger_tokens.begin(), grammar.trigger_tokens.end(), token) != grammar.trigger_tokens.end()) {
           grammar.awaiting_trigger = false;
           grammar.trigger_buffer.clear();
           llama_grammar_accept_token(grammar, token, piece);
           return;
       } else {
           auto position = std::make_pair(grammar.trigger_buffer.size(), grammar.trigger_buffer.size() + piece.size());
           grammar.trigger_buffer_positions.push_back(std::make_pair(token, position));
           grammar.trigger_buffer += piece;

           for (const auto & trigger_pattern : grammar.trigger_patterns) {
               auto start = trigger_pattern.find(grammar.trigger_buffer);
               if (start != std::string::npos) {
                   grammar.awaiting_trigger = false;

这里有个容易被忽略的细节：触发之后 **要把缓冲区里重叠的 token 回放给语法**
（`src/llama-grammar.cpp:1419-1431 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1419>`__ ）：

.. code-block:: cpp
   :caption: src/llama-grammar.cpp:1419-1431（节选）

   // replay tokens that overlap with [start, end)
   for (const auto & [tok, tok_pos] : grammar.trigger_buffer_positions) {
       auto [tok_start, tok_end] = tok_pos;
       if (tok_end <= start) {
           continue;
       }

       size_t piece_start = (tok_start < start) ? start : tok_start; // allow for partial token pieces
       size_t piece_len = tok_end - piece_start;
       auto tok_piece = grammar.trigger_buffer.substr(piece_start, piece_len);
       llama_grammar_accept_token(grammar, tok, tok_piece);

因为触发模式可能匹配到一个 token 的 **中间** （比如 ``{"`` 里的 ``{`` 是句子的最后一个字符），
注释里那句 "allow for partial token pieces" 就是在处理这件事：只把重叠部分喂给语法。

默认路径：先采样，不合法再重来
==================================

这是本节最反直觉的一点。既然 ``apply`` 能把候选过滤干净，为什么 ``common_sampler_sample``
默认不先做语法过滤？

看默认路径的代码
（`common/sampling.cpp:634-669 <file:///home/gzz/source/llama.cpp/common/sampling.cpp#L634>`__ ）：

.. code-block:: cpp
   :caption: common/sampling.cpp:638-669（节选）

   llama_sampler_apply(chain, &cur_p);

   id = cur_p.data[cur_p.selected].id;

   if (grammar_first || !grammar_should_apply(gsmpl)) {
       return id;
   }

   // check if it the sampled token fits the grammar (grammar-based rejection sampling)
   {
       llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
       llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

       llama_sampler_apply(grmr, &single_token_data_array);

       const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
       if (is_valid) {
           return id;
       }
   }

   // resampling:
   // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
   gsmpl->set_logits(ctx, idx);

   llama_sampler_apply(rbudget,  &cur_p);

   if (grammar_should_apply(gsmpl)) {
       llama_sampler_apply(grmr,  &cur_p);
   }

   llama_sampler_apply(chain, &cur_p);

也就是说默认路径是 **拒绝采样**：

1. 先按普通链采样，得到一个 token；
2. 用语法检查这一个 token（单元素数组，代价极低）；
3. 合法就直接返回；不合法才回到起点，把语法过滤加进全词表，重新采一次。

为什么这样更快？因为 **模型通常已经在按格式输出**。经过提示词引导，JSON 场景下绝大多数 step
的采样结果本来就是合法的，于是第 2 步的单 token 检查就能通过，全词表语法过滤几乎不执行。
只有当模型"跑偏"时才付出那次昂贵代价，而跑偏本身是少数情况。

这就是 ``grammar_first`` 这个参数存在的意义。注释写得很清楚
（`common/sampling.h:65-66 <file:///home/gzz/source/llama.cpp/common/sampling.h#L65>`__ ）：
"if grammar_first is true, the grammar is applied before the samplers (slower), useful in cases
where all the resulting candidates (not just the sampled one) must fit the grammar"。

投机解码（第 9 章）就必须开这个开关：它要一次性验证多个草稿 token，需要的是 **完整合法的候选集**，
而不是"抽查一个"。

性能与限制
==============

几个实现层面的数字与约束，值得在使用前知道：

- 每个候选都要查一次 ``token_to_piece``。看起来很贵，实际上词表加载时已经把所有 token 的文本
  片段预计算好了
  （`src/llama-vocab.cpp:3016-3021 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3016>`__ ，
  读取在 `src/llama-vocab.cpp:3697-3699 <file:///home/gzz/source/llama.cpp/src/llama-vocab.cpp#L3697>`__ ），
  这一步只是取引用，没有分词开销。
- **状态数可能膨胀**。每接受一个 token，栈集合都要重新展开并去重。语法写得不好（大量嵌套选择）
  时，栈数量会增长到几百个，``apply`` 的代价随之上升。这是语法约束最常见的性能问题来源。
- **左递归在初始化阶段就被拒绝**
  （`src/llama-grammar.cpp:1250-1262 <file:///home/gzz/source/llama.cpp/src/llama-grammar.cpp#L1250>`__ ）：

  .. code-block:: cpp
     :caption: src/llama-grammar.cpp:1258-1261（节选）

     if (llama_grammar_detect_left_recursion(vec_rules, i, &rules_visited, &rules_in_progress, &rules_may_be_empty)) {
         LLAMA_LOG_ERROR("unsupported grammar, left recursion detected for nonterminal at index %zu\n", i);
         return nullptr;
     }

  原因是下推自动机处理左递归会无限展开栈。所以 ``expr ::= expr "+" term`` 这种最自然的算术语法
  写法 **不能直接用**，必须改写成右递归形式。这一点和手写递归下降解析器的限制完全一致。
- **不支持前瞻**。语法里没法写"后面不能跟某字符"这类断言，只能靠字符类的并集表达。

小结
========

- GBNF 描述"哪些串合法"，解析产物是一张按指针引用的规则表；规则结构不能复制，否则栈指针悬空
- 运行时状态是 **一组** 下推栈，每个栈代表一条可能的分支；展开非终结符时用工作栈而非递归，并用指针去重
- 采样时对每个候选 token 逐个码点推进语法，token 边界切断的半个 UTF-8 字符用"可能补全的码点区间"判定
- 空栈意味着完整匹配，只有这时才允许 EOG；语法未完成时收到 EOG 会触发 ``GGML_ABORT``
- lazy 模式先自由生成，遇到触发 token 或正则后回放重叠片段再开始约束
- 默认走拒绝采样：先按普通链采一个，单 token 校验合法就放行，不合法才做全词表过滤
- 语法限制包括不支持左递归、不支持前瞻，且状态数会随语法写法膨胀

到这里，"从分布里挑 token"和"把分布限制在合法集合里"都讲完了。但还有一种情况这两种手段都
不擅长：当模型陷入循环、或者反过来过于保守时，固定的 ``top-p`` 和温度都调不好。下一节看
Mirostat、DRY、XTC 这些"自适应"的采样器如何用反馈控制取代固定阈值。
