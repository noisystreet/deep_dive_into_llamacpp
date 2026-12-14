.. _chapter-07-advanced-samplers:

=====================
Mirostat 与 DRY 采样
=====================

.. note::

   本节学习目标：理解"固定阈值"为什么在长文本上会失效，看 Mirostat 如何用反馈控制稳定输出的
   意外度、DRY 如何用 n-gram 后缀匹配压制整段复读、XTC 如何反过来主动排除最可能的候选，
   以及动态温度与 top-n-sigma 各自想解决什么问题。

前两节的采样器都是"开环"的：参数定好之后，每一步都用同样的规则处理分布。这在短输出上没问题，
但生成长文本时会暴露两个毛病。

一是 **困惑度漂移**。模型在某些位置非常确定（比如刚输出完 ``def``，后面必然是函数名），在另一些位置
则很犹豫。固定的 ``top-p = 0.9`` 在确定的位置会保留 40 个几乎不可能的候选，让输出变得飘；
在犹豫的位置又会把合理的候选砍掉一半。你没法用一组参数同时适配两种情形。

二是 **长程复读**。``penalties`` 只看单个 token 的出现次数，一旦模型开始复读一整句话，
每个 token 单独看"只出现了一次或两次"，惩罚很轻微；而这句话作为一个整体已经重复到第三次了。

Mirostat：把"意外度"当成被控量
==================================

Mirostat 的出发点是一个信息论量：**surprise** （意外度），定义为
``-log2(p)``，也就是编码这个 token 需要的比特数。模型越确定，选中 token 的 surprise 越小。

Mirostat 的目标是让 **平均 surprise 稳定在目标值 tau 附近**。tau 很大时输出更随机（平均每步
需要很多比特才能编码），tau 很小时输出更确定。这个目标比 ``top-p`` 的"保留多少概率质量"
更贴近我们真正想要的"文本有多出乎意料"。

控制手段是动态调整截断阈值 ``mu``。它的状态就是一个浮点数
（`src/llama-sampler.cpp:2440-2454 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2440>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2440-2454（节选）

   struct llama_sampler_mirostat {
       const int32_t n_vocab;

       const uint32_t seed;
             uint32_t seed_cur;

       const float tau;
       const float eta;

       const int32_t m;

       float mu;

       std::mt19937 rng;
   };

每步采样的完整流程在 ``apply`` 里
（`src/llama-sampler.cpp:2460-2494 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2460>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2463-2493（节选）

   llama_sampler_softmax_impl(cur_p, true);

   // Estimate s_hat using the most probable m tokens
   float s_hat = 0.0;
   float sum_ti_bi = 0.0;
   float sum_ti_sq = 0.0;
   for (size_t i = 0; i < size_t(ctx->m - 1) && i < cur_p->size - 1; ++i) {
       float t_i = logf(float(i + 2) / float(i + 1));
       float b_i = logf(cur_p->data[i].p / cur_p->data[i + 1].p);
       sum_ti_bi += t_i * b_i;
       sum_ti_sq += t_i * t_i;
   }
   s_hat = sum_ti_bi / sum_ti_sq;

   // Compute k from the estimated s_hat and target surprise value
   float epsilon_hat = s_hat - 1;
   float k = powf((epsilon_hat * powf(2, ctx->mu)) / (1 - powf(ctx->n_vocab, -epsilon_hat)), 1 / s_hat);

   llama_sampler_top_k_impl(cur_p, std::max(int(k), 1));

   llama_sampler_softmax_impl(cur_p, true);

   const int idx = llama_sample_dist(cur_p, ctx->rng);

   cur_p->selected = idx;

   float observed_surprise = -log2f(cur_p->data[idx].p);
   float e = observed_surprise - ctx->tau;

   // Update mu using the learning rate and error
   ctx->mu = ctx->mu - ctx->eta * e;

这里有三段逻辑。

**第一段是估计分布的"锋利程度"**。中间那个循环假设排序后的概率服从 Zipf 律
``p_i ∝ i^(-s)``，用前 ``m`` 个 token 的对数差分做最小二乘，解出指数 ``s_hat``。
这不是严格推导，而是"用前 m 个点拟合一条直线"的工程近似。

**第二段是反解 k**。给定 ``s_hat``、目标 ``mu`` 和词表大小，解出"在这个 Zipf 分布下，
截断到 k 个候选恰好能让最大 surprise 等于 mu"的那个 k，然后直接做 top-k。注意这个 k 可能很大
（几十到几千），所以它并不是我们熟悉的那种"top-40"截断。

**第三段是反馈**。采样完成后算出实际 surprise，与目标 ``tau`` 相减得到误差 ``e``，再按学习率
``eta`` 更新 ``mu``。如果刚才采到的 token 太"意外"（``e > 0``），下次就把 ``mu`` 调小，让截断更狠；
反之放宽。

这就是一个标准的比例控制器。``eta`` 是增益，太大时 ``mu`` 会震荡，太小时适应慢。
``mu`` 的初值是 ``2 * tau``
（`src/llama-sampler.cpp:2511-2516 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2511>`__ ），
这个 2 倍的关系来自论文里的经验值。

v2：把估计那一段去掉
========================

v1 的问题是要估计 ``s_hat``——那个 Zipf 拟合既不精确，又要遍历前 ``m`` 个候选。v2 换了个
更直接的做法：既然 ``mu`` 就是"允许的最大 surprise"，那就直接按 surprise 截断
（`src/llama-sampler.cpp:2573-2599 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2573>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2576-2598（节选）

   llama_sampler_softmax_impl(cur_p, true);

   // Truncate the words with surprise values greater than mu
   cur_p->size = std::distance(cur_p->data, std::find_if(cur_p->data, cur_p->data + cur_p->size, [&](const llama_token_data & candidate) {
       return -log2f(candidate.p) > ctx->mu;
   }));

   if (cur_p->size == 0) {
       cur_p->size = 1;
   }

   // Normalize the probabilities of the remaining words
   llama_sampler_softmax_impl(cur_p, true);

   const int idx = llama_sample_dist(cur_p, ctx->rng);

   cur_p->selected = idx;

   float observed_surprise = -log2f(cur_p->data[idx].p);
   float e = observed_surprise - ctx->tau;

   // Update mu using the learning rate and error
   ctx->mu = ctx->mu - ctx->eta * e;

因为数组已经按概率降序排好，surprise 是单调递增的，所以"找到第一个超过 ``mu`` 的位置"可以直接
用 ``find_if`` 截断——不需要估 s、不需要词表大小、也不需要额外的 top-k。

``size == 0`` 那个保护不能省：如果 ``mu`` 被调得极小（比如初值阶段或参数不当），所有候选的
surprise 都超阈值，数组会被截成空。强制留一个至少保证不会崩。

这也是为什么多数人用 v2：少一个 ``n_vocab`` 参数、少一次 Zipf 拟合、效果还更稳。
``common`` 层的接线很直白
（`common/sampling.cpp:401-409 <file:///home/gzz/source/llama.cpp/common/sampling.cpp#L401>`__ ）：
v1 是 ``temp`` + ``mirostat``，v2 是 ``temp`` + ``mirostat_v2``，两者都 **替代** 掉默认链，
而不是插在里面。

但在同一套机制下，Mirostat 有两个使用上的坑：

- ``mu`` **是跨步共享的状态**。同一份采样器被两条序列同时使用（多路并行、或投机解码的草稿与
  目标），``mu`` 会互相干扰。正确做法是用 ``clone`` 给每条序列一份独立状态。
- **它对温度不敏感**。链上前面那个 ``temp`` 仍然生效，但它改变的是"进入 Mirostat 之前的分布"，
  与 ``tau`` 的作用重叠。同时调这两个参数很容易互相抵消。

DRY：抓的是"整段重复"，不是"单个 token"
============================================

DRY（Don't Repeat Yourself）采样器补的正是 ``penalties`` 的盲区。它的观察很具体：复读通常
以 **后缀重复** 的形式出现——"这句话的后 12 个 token 和前面某处完全一样"。

状态只有四个参数和三个容器
（`src/llama-sampler.cpp:3317-3327 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3317>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:3317-3327（节选）

   struct llama_sampler_dry {
       const float   dry_multiplier;
       const float   dry_base;
       const int32_t dry_allowed_length;
       const int32_t dry_penalty_last_n;

       std::unordered_multimap<llama_token, std::vector<llama_token>> dry_processed_breakers;
       std::vector<int> dry_repeat_count;
       std::unordered_map<llama_token, int> dry_max_token_repeat;
       ring_buffer<llama_token> last_tokens;
   };

``apply`` 分四步，注释写得比大多数生产代码都详细，这里挑关键的两步看。

**第一步：用"重启序列"限制匹配范围**
（`src/llama-sampler.cpp:3424-3461 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3424>`__ ）。
换行、句号、代码里的 ``\n\n`` 这类分隔符被视为"重启点"——一旦遇到，之前的文本就不该参与
重复判定。没有这一步，几乎所有文本都会因为"共享了同样的段落开头"而被误判为复读。

**第二步：Z-algorithm 求后缀重复长度**
（`src/llama-sampler.cpp:3485-3525 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3485>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:3488-3502（节选）

   int rt = 0;
   int lt = 0;

   for (int k = 1; k < last_n_repeat; ++k) {
       if (k > rt) {
           // If k is outside the current Z-box, do naive computation.
           int n = 0;
           while (n + k < last_n_repeat && ctx->last_tokens.rat(n) == ctx->last_tokens.rat(n+k)) {
               ++n;
           }
           ctx->dry_repeat_count[last - k] = std::min(n, rep_limit);
           if (n > 0) {
               lt = k;
               rt = k + n - 1;
           }
       } else {
           // If k is inside the current Z-box, consider two cases.
           // ...

外层是一个 ``for``，里面还嵌着 ``while``，看起来像 O(n²)，但注释专门解释了为什么不是
（`src/llama-sampler.cpp:3479-3483 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3479>`__ ）：
每次内层 ``while`` 结束后 ``lt`` / ``rt`` 都会前移，保证每个 token 只被内层检查一次，
所以整体是线性的。这是 Z-algorithm 的标准性质——它和 KMP 的失配函数是同一类"避免重复比较"的技巧。

算出来的 ``dry_repeat_count[i]`` 表示"从位置 i 开始的后缀在别处重复了多长"。

**第四步：按重复长度指数惩罚**
（`src/llama-sampler.cpp:3564-3590 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3564>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:3579-3586（节选）

   // Apply penalty only if it's not a single-token sequence breaker
   if (!is_single_token_breaker) {
       int repeat_exp = af_kvp->second - ctx->dry_allowed_length;
       if (max_exponent > 0 && repeat_exp > max_exponent) {
           repeat_exp = max_exponent;
       }
       float penalty = ctx->dry_multiplier * std::pow(ctx->dry_base, repeat_exp);
       cur_p->data[i].logit -= penalty;
   }

惩罚是 ``multiplier * base^(重复长度 - 允许长度)``。三个参数各管一件事：

- ``dry_multiplier``：整体惩罚力度，0 表示关闭
- ``dry_allowed_length``：多长以内的重复算正常（比如 "the the" 不该被罚）
- ``dry_base``：指数底数，决定"重复越长惩罚增长多快"

指数形式是关键设计。线性惩罚下，"重复 3 个 token"和"重复 30 个 token"的差别只有 10 倍，
压不住后者；指数形式让长重复迅速被推到不可能的区间。源码还给底数设了上限防止 ``pow`` 溢出
（``max_exponent`` 那段，`src/llama-sampler.cpp:3556-3562 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3556>`__ ）。

顺带说，这份实现是从 KoboldCpp 移植的，源码里保留了两处出处注释
（`src/llama-sampler.cpp:3329 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3329>`__ 和
`src/llama-sampler.cpp:3385 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3385>`__ ）。
DRY 最初是 text-generation-webui 社区提出来的，llama.cpp 采纳时选择了 KoboldCpp 的实现，
因为它的 Z-algorithm 版本是线性的。

XTC：主动排除最可能的那个
=============================

前面所有采样器都在做减法——把不可能的砍掉。XTC 反过来，**主动去掉最可能的候选**，逼模型说点
别的话。它只在概率 ``probability`` 的情况下触发
（`src/llama-sampler.cpp:2344-2375 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2344>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2347-2374（节选）

   if (ctx->probability <= 0.0f
       || ctx->threshold > 0.5f
       || cur_p->size < 2) {
       return;
   }

   std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
   float chance = distribution(ctx->rng);
   if (chance > ctx->probability) {
       return;
   }

   llama_sampler_softmax_impl(cur_p, true);

   int pos_last = 0;

   for (size_t i = 0; i < cur_p->size; ++i) {
       if (cur_p->data[i].p >= ctx->threshold) {
           pos_last = i;
       } else {
           break;
       }
   }

   if (cur_p->size - pos_last >= ctx->min_keep && pos_last > 0) {
       cur_p->data += pos_last;
       cur_p->size -= pos_last;
   }

注意 ``cur_p->data += pos_last``——它直接把数组指针往前挪，而不是拷贝或置 ``-INFINITY``。
这是链上少见的"指针偏移式截断"，前提是后续节点只从当前 ``data`` 往后读，不再回头访问。
``min_keep`` 在这里的作用是防止把所有候选都剔掉。

``threshold > 0.5`` 直接禁用这个采样器，是个安全阀：阈值超过一半意味着"概率大于 0.5 的全不要"，
在多峰分布下很可能一个都不剩。

这个采样器的定位很明确——它不追求"更合理"，而是追求"更不像模型"。用在创意写作上能让措辞
出新，用在代码生成上只会让语法崩坏。它在默认链里排在裁剪之后、调温之前
（`common/common.h:269 <file:///home/gzz/source/llama.cpp/common/common.h#L269>`__ ），
默认 ``probability`` 为 0，也就是关着的。

动态温度与 top-n-sigma
==========================

还有两个不那么常用的节点，思路都值得一提。

**动态温度** 用熵反馈调温：每一步先算当前分布的归一化熵，再把它映射到
``[temp - delta, temp + delta]`` 区间
（`src/llama-sampler.cpp:2133-2176 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L2133>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:2146-2164（节选）

   // Calculate maximum possible entropy
   float max_entropy = -logf(1.0f / cur_p->size);

   llama_sampler_softmax_impl(cur_p, true);

   float entropy = 0.0f;
   for (size_t i = 0; i < cur_p->size; ++i) {
       float prob = cur_p->data[i].p;
       if (prob > 0.0f) { // Ensure no log(0)
           entropy -= prob * logf(prob);
       }
   }

   float normalized_entropy = entropy / max_entropy;
   float dyn_temp = min_temp + (max_temp - min_temp) * powf(normalized_entropy, exponent_val);

分布很尖（熵低）时用低温，分布很平（熵高）时用高温。``exponent`` 控制映射曲线的形状，
小于 1 时偏向低温端。这和 Mirostat 的目标相似——都想让"确定性"保持稳定——但 Mirostat 调的是
截断，动态温度调的是陡峭度，前者影响候选集，后者影响采样随机性。

**top-n-sigma** 用统计量代替累积概率：算出 logits 的均值和标准差，只保留
``logit >= max - n * std`` 的候选
（`src/llama-sampler.cpp:3237-3274 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3237>`__ ）：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:3256-3273（节选）

   float mean = valid_count > 0 ? logits_sum/valid_count : 0;

   // calculate standard deviation
   float acc = 0;
   for (size_t i = 0; i < cur_p->size; ++i) {
       // Skip -infinity in std calculation
       if (cur_p->data[i].logit != -INFINITY) {
           acc += pow(cur_p->data[i].logit - mean, 2);
       }
   }
   float std = valid_count > 0 ? sqrt(acc/valid_count) : 0;

   // apply mask
   for (size_t i = 0; i < cur_p->size; ++i) {
       if (cur_p->data[i].logit < max - (ctx->n * std)) {
           cur_p->data[i].logit = -INFINITY;
       }
   }

它对"尖峰 + 长尾"型分布比较友好：尾部有几百个不大不小的 token 时，``top-p`` 容易把它们全收进来，
而 ``top-n-sigma`` 用一个相对宽度的标准把它们整体排除。注意它跳过 ``-INFINITY`` 参与统计，
这样上游节点已经屏蔽的 token 不会拉偏均值。

``adaptive-p`` 是最近新增的一个采样器
（`src/llama-sampler.cpp:3750-3799 <file:///home/gzz/source/llama.cpp/src/llama-sampler.cpp#L3750>`__ ），
思路是"让选中 token 的概率长期稳定在目标值附近"：它维护实际概率的指数滑动平均，再用
``2 * target - EMA`` 算出本步的适配目标，最后用一个"目标附近二次、尾部线性"的变换重写 logits。
因为它自己会写 ``selected``，所以在链里必须放在最后，且与其他选择型采样器互斥。

怎么选：一张对照表
=====================

.. list-table::
   :header-rows: 1
   :widths: 18 26 30 26

   * - 采样器
     - 想解决的问题
     - 关键参数
     - 适合场景
   * - ``top-k``
     - 固定数量的粗裁剪
     - ``k``
     - 快速基线；不适合分布形状多变的任务
   * - ``top-p``
     - 按概率质量自适应裁剪
     - ``p``、``min_keep``
     - 通用默认；长文写作时容易在两极之间摆动
   * - ``min-p``
     - 相对阈值裁剪
     - ``p``
     - 与 ``top-p`` 类似但更稳，参数语义相反（越小越严格）
   * - ``top-n-sigma``
     - 用分布宽度裁剪
     - ``n``
     - 尖峰长尾分布；数学推理类输出
   * - ``dry``
     - 整段复读
     - ``multiplier``、``base``、``allowed_length``
     - 长文生成、代码补全
   * - ``xtc``
     - 输出过于"模型化"
     - ``probability``、``threshold``
     - 创意写作；不要用于代码或结构化输出
   * - ``mirostat``
     - 困惑度漂移
     - ``tau``、``eta``
     - 需要稳定语气的长输出；与 ``top-p`` 二选一
   * - ``temp_ext``
     - 确定性剧烈变化
     - ``delta``、``exponent``
     - 对话中既有确定事实又有自由发挥

几条实践经验：

- **不要叠加同类裁剪**。``top-k`` + ``top-p`` + ``min-p`` 同时开，最终效果是三者中最严格的那个，
  参数之间互相掩盖，调起来很难归因。
- ``temperature`` 与 ``mirostat`` **作用重叠**。用 Mirostat 时温度通常保持 1.0，只调 ``tau``。
- ``dry`` 与 ``penalties`` **会叠加**。两者都压重复，同时开容易把正常表达也压掉，建议只开一个。
- ``grammar`` **与任何采样器都正交**，但它会让某些采样器的效果变弱——候选已经被语法砍到很小，
  ``top-p`` 就没有多少可裁的了。

小结
========

- Mirostat 用"目标 surprise + 反馈更新 ``mu``"稳定输出的意外度；v1 要估 Zipf 指数并反解 k，v2 直接按 surprise 截断
- ``mu`` 是跨步状态，多序列并发时必须 ``clone``，否则互相干扰
- DRY 用 Z-algorithm 线性求出后缀重复长度，按 ``base^(重复长度-允许长度)`` 指数惩罚，并用重启序列避免跨段误判
- XTC 反向排除高概率候选以增加多样性，靠指针偏移截断，默认关闭
- 动态温度按归一化熵调温，top-n-sigma 按均值标准差的倍数裁剪，``adaptive-p`` 用 EMA 把选中概率稳定在目标附近
- 同类裁剪不要叠加，Mirostat 与温度作用重叠，DRY 与 penalties 也会互相放大

采样这条线到这里走完了：从 logits 到候选数组，从候选数组到一条可编排的链，从链到语法与自适应
控制。但这一切都建立在"logits 已经算出来"之上。下一章往回退一层，看这些 logits 究竟是怎样
在不同的硬件后端上算出来的——CPU 的 SIMD 内核、CUDA 的共享内存分块、以及让同一份计算图在
多种后端上跑起来的调度机制。
