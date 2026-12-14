.. _chapter-09-evaluation:

================
性能评测方法
================

.. note::

   本节学习目标：理解 llama.cpp 的性能数字是怎么算出来的，以及怎样做一次可信的评测。
   读完应该能解释：prompt eval 与 eval 两种耗时口径的差别；``llama_perf_context`` 与
   ``llama_perf_sampler`` 各自量了什么、在哪里累加；``llama-bench`` 如何固定变量、取多个样本并给出均值与标准差；
   ``llama-perplexity`` 怎样用负对数似然算困惑度，KL 散度又如何补充 PPL 看不到的分布差异；
   为什么同一份模型在不同机器、不同参数下的数字不能直接横比；以及怎样设计一组可复现的性能与质量实验。

前面几节讲了怎么做优化：mmap 减少加载与内存占用，Flash Attention 降低注意力的显存与访存开销，
批量解码提高计算密度，投机解码用一次前向验证多个 token。但优化是否真的有效、有没有副作用，
必须用评测回答。评测的难点往往不在"跑一个命令"，而在于口径是否一致、变量是否控制住、结果是否可复现。

一头一尾：先把指标口径对齐
==========================

不同场景关心的指标并不一样。离线批处理看吞吐，交互式聊天看首 token 延迟与逐 token 延迟。
llama.cpp 把一次请求拆成几个可度量的阶段：加载模型、处理提示词（prompt eval）、逐 token 生成（eval），
以及采样。每个阶段的瓶颈不同，对应的指标也不同。

.. list-table:: 常见性能指标与对应阶段
   :header-rows: 1
   :widths: 22 30 26 22

   * - 指标
     - 含义
     - 代码中的对应量
     - 主要瓶颈
   * - 加载时间
     - 从创建上下文到首次计算完成前后的准备开销
     - ``t_load_ms``、``t_start_ms``
     - 磁盘 I/O、mmap 缺页、权重上传显存
   * - 提示词处理速度
     - 一次或多次前向处理完 N 个提示 token 的速度，常记作 pp
     - ``t_p_eval_ms``、``n_p_eval``
     - 矩阵乘算力、batch 大小、ubatch 形状
   * - 生成速度
     - 单个 token 逐次前向的速度，常记作 tg
     - ``t_eval_ms``、``n_eval``
     - 内存/显存带宽、注意力读取的 KV Cache 长度
   * - 采样耗时
     - 采样器链对 logits 做过滤与抽样，以及接受 token 的时间
     - ``t_sample_ms``、``n_sample``
     - 词表大小、采样器链路长度、语法约束
   * - 图复用次数
     - 相同拓扑的计算图被重复使用的次数
     - ``n_reused``
     - 调优指标，反映输入形状是否稳定

为什么 pp 和 tg 要分开看？因为这正好对应第 9.3 节讨论的 GEMM 与 GEMV 两种形态。
提示词处理一次前向有很多 token，矩阵乘的算术强度高，通常能跑满算力；
生成阶段每步只有一个 token，算术强度低，速度被带宽卡死。用同一个"tokens per second"去描述两者，
很容易得出矛盾的结论：一个模型的 pp 可能是几千 t/s，tg 却只有几十 t/s。

对生成阶段还可以算一个理论参照。假设模型权重总字节数为 ``B``，每生成一个 token 至少要完整读一遍权重，
那么在不考虑其他访存的前提下，速度上限由内存或显存带宽 ``BW`` 决定：

.. math::

   \text{tg 速度上限} \approx \frac{BW}{B}, \qquad
   B \approx \frac{P \cdot b}{8}

其中 ``P`` 是参数数量，``b`` 是平均每参数的比特数。拿 ``llama-bench`` 文档里的例子代入：
7B 模型 Q4_0 约 3.56 GiB（约 3.82 GB），实测 tg 约 132 t/s，则等效带宽约为
``3.82 GB × 132 ≈ 505 GB/s``。如果显卡峰值带宽约 1000 GB/s，实测吞吐大约用掉了一半带宽——
剩下的差距来自内核启动与调度、激活值读写、注意力对 KV Cache 的读取、以及并非所有算子都能完美融合。
这也解释了为什么报告 tg 数字时必须同时给出模型文件大小与硬件：吞吐和"每 token 搬多少字节"直接相关。

反观提示词处理，计算量约为每 token ``2P`` 次浮点运算。仍用 7B 模型举例，如果 pp 跑到约 2500 t/s，
对应约 ``2 × 6.74e9 × 2500 ≈ 33.7 TFLOP/s`` 的有效算力，和带宽瓶颈完全不是一个量级。
所以优化 pp 要看算子效率、batch 与 ubatch 形状、线程数；优化 tg 要看权重量化、带宽利用率与 KV Cache 布局。

内置计时器：perf API 量了什么
==============================

llama.cpp 提供了一组轻量的计时接口，先把结构和函数签名看清楚：

.. code-block:: cpp
   :caption: include/llama.h:1574-1599（节选）

   struct llama_perf_context_data {
       double t_start_ms;  // absolute start time
       double t_load_ms;   // time needed for loading the model
       double t_p_eval_ms; // time needed for processing the prompt
       double t_eval_ms;   // time needed for generating tokens

       int32_t n_p_eval;   // number of prompt tokens
       int32_t n_eval;     // number of generated tokens
       int32_t n_reused;   // number of times a ggml compute graph had been reused
   };

   struct llama_perf_sampler_data {
       double t_sample_ms; // time needed for sampling in ms

       int32_t n_sample;   // number of sampled tokens
   };

   LLAMA_API struct llama_perf_context_data llama_perf_context      (const struct llama_context * ctx);
   LLAMA_API void                           llama_perf_context_print(const struct llama_context * ctx);
   LLAMA_API void                           llama_perf_context_reset(      struct llama_context * ctx);

   LLAMA_API struct llama_perf_sampler_data llama_perf_sampler      (const struct llama_sampler * chain);
   LLAMA_API void                           llama_perf_sampler_print(const struct llama_sampler * chain);
   LLAMA_API void                           llama_perf_sampler_reset(      struct llama_sampler * chain);

头文件里的注释也提醒了定位：这些工具主要给自带示例和工具使用，第三方应用最好自己计时
（``include/llama.h:1571``）。不过理解它们的统计逻辑，仍然有助于解读日志里的每一行数字。

关键问题来了：时间是在哪里开始、又在哪里结束的？答案藏在 ``llama_context::synchronize`` 里。
一次 ``llama_decode`` 可能只是把计算异步提交给后端，真正的完成点在同步时：

.. code-block:: cpp
   :caption: src/llama-context.cpp:713-745（节选）

   void llama_context::synchronize() {
       if (!sched) {
           return;
       }

       ggml_backend_sched_synchronize(sched.get());

       // FIXME: if multiple single tokens are evaluated without a synchronization,
       // the stats will be added to the prompt evaluation stats
       // this should only happen when using batch size 1 to evaluate a batch

       // add the evaluation to the stats
       if (n_queued_tokens == 1) {
           if (!cparams.no_perf) {
               t_eval_us += ggml_time_us() - t_compute_start_us;
           }
           n_eval++;
       } else if (n_queued_tokens > 1) {
           if (!cparams.no_perf) {
               t_p_eval_us += ggml_time_us() - t_compute_start_us;
           }
           n_p_eval += n_queued_tokens;
       }

       // get a more accurate load time, upon first eval
       if (n_queued_tokens > 0 && !has_evaluated_once) {
           t_load_us = ggml_time_us() - t_start_us;
           has_evaluated_once = true;
       }

       n_queued_tokens = 0;
       t_compute_start_us = 0;
   }

这段代码把"口径"写得很直白。它是按排队 token 数量分类的：

- 恰好 1 个 token：计入生成统计，``t_eval_us`` 累加本次耗时，``n_eval`` 加一。
- 多于 1 个 token：整体计入提示词处理统计，``t_p_eval_us`` 累加本次耗时，``n_p_eval`` 增加 token 数。

这里的"多于一"不只是预填充，也包括任何一次提交了多个 token 的批次。比如批量解码时一次塞进 4 条序列，
或者投机解码时一次验证 k 个草稿加 1 个 token，都会被算进 prompt eval，而不是生成。
所以看日志时不能只看字段名，还要知道自己的调用方式是否和统计假设一致。

``n_queued_tokens`` 在 ``decode`` 入口累加，同时记录第一次排队的时刻：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1730-1733（节选）

   if (t_compute_start_us == 0) {
       t_compute_start_us = ggml_time_us();
   }
   n_queued_tokens += n_tokens_all;

这带来一个使用上的注意点：如果后端异步执行，并且连续提交多次而没有同步，那么下一次同步会把这期间
所有排队 token 合并成一次统计。源码注释里那个 ``FIXME`` 正是在说这件事。
反过来，如果想知道真实的端到端吞吐，应该像 ``llama-bench`` 那样自己用高精度时钟包住整段调用。

还有一个容易被忽略的字段是 ``n_reused``。计算图复用发生在图构建阶段：

.. code-block:: cpp
   :caption: src/llama-context.cpp:1347-1358（节选）

   if (!graph_reuse_disable && res->can_reuse(gparams)) {
       ...
       n_reused++;
   } else {
       res->reset();
       ...
       gf = model.build_graph(gparams);
       ...
   }

输入形状稳定时，计算图拓扑不变，复用可以省掉建图和分配的开销；如果 batch、ubatch 形状频繁变化，
复用率会下降，这部分额外开销同样会进入计时。所以做参数扫描时，记得把每种配置单独复位再统计，
或者直接观察 ``graphs reused`` 与总耗时的关系。``llama_perf_context_reset`` 会清零各项累计时间和计数，
并把起始时刻重置为当前时间，但不会重新计算已加载模型的时间（``src/llama-context.cpp:3337-3342``）。

把上面这些量换算成毫秒后，打印函数给出的输出形如：

.. code-block:: text
   :caption: src/llama-context.cpp:4244-4250（输出格式）

   llama_perf_context_print:        load time =      85.20 ms
   llama_perf_context_print: prompt eval time =     180.40 ms /   512 tokens (    0.35 ms per token,  2838.14 tokens per second)
   llama_perf_context_print:        eval time =    2100.50 ms /   128 runs   (   16.41 ms per token,    60.94 tokens per second)
   llama_perf_context_print:       total time =    2400.00 ms /   640 tokens
   llama_perf_context_print:    graphs reused =        126

（数值为示意，重点看字段关系。）其中 ``load time`` 最初来自模型加载阶段的记录，在第一次评估后还会用
``ggml_time_us() - t_start_us`` 重新校准一次；``total time`` 则是当前时刻减去起始时刻，包含了中间可能的空闲和等待。

采样器链也有独立的统计。链式采样器在 ``apply`` 与 ``accept`` 里用 RAII 对象自动累加耗时：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:669-684（节选）

   static void llama_sampler_chain_accept(struct llama_sampler * smpl, llama_token token) {
       auto * chain = (llama_sampler_chain *) smpl->ctx;

       time_meas tm(chain->t_sample_us, chain->params.no_perf);

       for (auto & smpl : chain->samplers) {
           llama_sampler_accept(smpl.ptr, token);
       }

       chain->n_sample++;
   }

   static void llama_sampler_chain_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
       auto * chain = (llama_sampler_chain *) smpl->ctx;

       time_meas tm(chain->t_sample_us, chain->params.no_perf);
       ...
   }

打印函数只输出一行"总等待时间 / 采样次数"：

.. code-block:: cpp
   :caption: src/llama-sampler.cpp:4370-4374

   void llama_perf_sampler_print(const struct llama_sampler * chain) {
       const auto data = llama_perf_sampler(chain);

       LLAMA_LOG_INFO("%s:    samplers time = %10.2f ms / %5d runs\n", __func__, data.t_sample_ms, data.n_sample);
   }

注意 ``llama_perf_sampler`` 只接受通过 ``llama_sampler_chain_init`` 创建的链式采样器，
传入其他采样器会直接中止（``src/llama-sampler.cpp:4355-4360``）。
如果使用的是自定义采样逻辑，采样耗时不会被自动统计，需要自行埋点。

什么时候用 perf API？在调试和示例程序里很顺手：跑完一轮后打印一下，就能把加载、预填充、生成、采样分开看。
但如果要做严格对比，尤其是想拿结果发报告，建议再往下看 ``llama-bench`` 的做法。

llama-bench：把变量控制住
================================================

``llama-bench`` 是仓库里的专用基准工具。它把模型、量化、后端、线程、batch、GPU 层数、注意力类型等参数
都做成可扫描的维度，并对同一配置重复多次取平均。命令行选项不少，先看与实验设计最相关的部分：

.. code-block:: text
   :caption: tools/llama-bench/README.md:23-82（节选）

   usage: llama-bench [options]
     -r, --repetitions <n>                     number of times to repeat each test (default: 5)
     --delay <0...N> (seconds)                 delay between each test (default: 0)
     -o, --output <csv|json|jsonl|md|sql>      output format printed to stdout (default: md)
     --no-warmup                               skip warmup runs before benchmarking
   test parameters:
     -m, --model <filename>
     -p, --n-prompt <n>                        (default: 512)
     -n, --n-gen <n>                           (default: 128)
     -pg <pp,tg>                               (default: )
     -d, --n-depth <n>                         (default: 0)
     -b, --batch-size <n>                      (default: 2048)
     -ub, --ubatch-size <n>                    (default: 512)
     -ctk, --cache-type-k <t>                  (default: f16)
     -ctv, --cache-type-v <t>                  (default: f16)
     -t, --threads <n>
     -ngl, --n-gpu-layers <n>                  (default: -1)
     -fa, --flash-attn <on|off|auto>           (default: auto)

一次测试有三种类型：只测提示词处理 ``pp``、只测生成 ``tg``、或者先处理一段提示词再生成一段 ``pg``
（``tools/llama-bench/README.md:85-91``）。参数可以写成逗号分隔的列表，也可以写成范围，
工具会对所有组合逐一运行。同一配置重复 ``-r`` 次（默认 5 次）后取平均，并以"平均 t/s ± 标准差"呈现。

它的测量方式比只看日志更干净。先看生成测试的实现：

.. code-block:: cpp
   :caption: tools/llama-bench/llama-bench.cpp:2173-2221（节选）

   static bool test_prompt(llama_context * ctx, int n_prompt, int n_batch, int n_threads) {
       ...
       std::vector<llama_token> tokens(n_batch);
       int n_processed = 0;
       while (n_processed < n_prompt) {
           int n_tokens = std::min(n_prompt - n_processed, n_batch);
           tokens[0]    = n_processed == 0 && llama_vocab_get_add_bos(vocab) ? llama_vocab_bos(vocab) : std::rand() % n_vocab;
           for (int i = 1; i < n_tokens; i++) {
               tokens[i] = std::rand() % n_vocab;
           }
           int res = llama_decode(ctx, llama_batch_get_one(tokens.data(), n_tokens));
           ...
           n_processed += n_tokens;
       }
       llama_synchronize(ctx);
       return true;
   }

   static bool test_gen(llama_context * ctx, int n_gen, int n_threads) {
       ...
       llama_token token = llama_vocab_get_add_bos(vocab) ? llama_vocab_bos(vocab) : std::rand() % n_vocab;

       for (int i = 0; i < n_gen; i++) {
           int res = llama_decode(ctx, llama_batch_get_one(&token, 1));
           ...
           llama_synchronize(ctx);
           token = std::rand() % n_vocab;
       }
       return true;
   }

有两个细节值得琢磨。第一，token 是随机生成的，不是真实文本；这只影响 logits 数值，不影响矩阵形状与算子路径，
却能让不同模型、不同量化在完全相同的形状下对比。第二，生成测试每步只解码一个 token 并在 ``llama_synchronize`` 后结束，
既不调用采样器，也不做分词，所以测到的是纯解码计算的吞吐。文档里也明确说明了这一点：
测量不包含分词与采样时间（``tools/llama-bench/README.md:99-100``）。

主循环则负责热身、重复与计时：

.. code-block:: cpp
   :caption: tools/llama-bench/llama-bench.cpp:2411-2510（节选）

   // warmup run
   if (!params.no_warmup) {
       if (t.n_prompt > 0) {
           bool res = test_prompt(ctx, t.n_prompt, t.n_batch, t.n_threads);
           ...
       }
       if (t.n_gen > 0) {
           bool res = test_gen(ctx, 1, t.n_threads);
           ...
       }
   }

   for (int i = 0; i < params.reps; i++) {
       llama_memory_clear(llama_get_memory(ctx), false);
       ...
       uint64_t t_start = get_time_ns();

       if (t.n_prompt > 0) {
           bool res = test_prompt(ctx, t.n_prompt, t.n_batch, t.n_threads);
           ...
       }
       if (t.n_gen > 0) {
           bool res = test_gen(ctx, t.n_gen, t.n_threads);
           ...
       }

       uint64_t t_ns = get_time_ns() - t_start;
       t.samples_ns.push_back(t_ns);
   }

每次重复前先清空 KV Cache，再在计时的纳秒区间内依次执行所选测试；热身则避免第一次运行的
页表、显存分配与缓存预热干扰样本。计时器用的是高分辨率时钟：

.. code-block:: cpp
   :caption: tools/llama-bench/llama-bench.cpp:40-43

   static uint64_t get_time_ns() {
       using clock = std::chrono::high_resolution_clock;
       return std::chrono::nanoseconds(clock::now().time_since_epoch()).count();
   }

每个样本的吞吐由总 token 数除以耗时得到，再对所有样本求平均与样本标准差：

.. code-block:: cpp
   :caption: tools/llama-bench/llama-bench.cpp:1579-1589

   std::vector<double> get_ts() const {
       int                 n_tokens = n_prompt + n_gen;
       std::vector<double> ts;
       std::transform(samples_ns.begin(), samples_ns.end(), std::back_inserter(ts),
                      [n_tokens](uint64_t t) { return 1e9 * n_tokens / t; });
       return ts;
   }

   double avg_ts() const { return ::avg(get_ts()); }

   double stdev_ts() const { return ::stdev(get_ts()); }

注意这里有一个容易误读的地方：在 ``pg`` 模式下，``n_tokens`` 是 ``n_prompt + n_gen`` 之和，
输出的 t/s 是整段流程的平均吞吐，不是生成阶段单独的 t/s。想看单独的 pp 或 tg，就分别用 ``-n 0`` 或 ``-p 0``。

重复次数、样本与标准差的意义在于判断差异是否真实。如果两组配置的平均值只差 1%，而标准差已经超过 1%，
这个差异很可能只是噪声。想进一步分析，可以选 JSON 或 CSV 输出，它们把每次样本、构建提交号、
CPU 型号、GPU 型号、后端、模型参数、batch、ubatch、线程数、是否 Flash Attention 等元数据全部带上；
JSON 里还能看到逐次样本数组（``tools/llama-bench/README.md:224-270``）。这些信息是复现实验的凭据，
比只贴一张最终表格更有价值。

参数扫描能揭示一些直观的趋势。以官方 README 中的提示词处理为例：

.. list-table:: 不同 batch 大小下的提示词处理速度（README 示例，CUDA，7B Q4_0）
   :header-rows: 1
   :widths: 25 25 30

   * - n_batch
     - t/s
     - 现象
   * - 128
     - 1436.51 ± 3.66
     - batch 小，权重读取占比较重
   * - 256
     - 1932.43 ± 23.48
     - 计算密度提升
   * - 512
     - 2254.45 ± 15.59
     - 继续上升
   * - 1024
     - 2498.61 ± 13.58
     - 趋近算力瓶颈

这正是 9.3 节讨论的批量效应：batch 越大，一次权重读取服务的 token 越多，算术强度越高，吞吐提升；
但 batch 增大也会增加单次延迟和显存占用，所以实际服务里要在吞吐与延迟之间取舍。
再看线程数扫描：线程增加时吞吐先明显上涨，随后趋于饱和，继续加线程甚至可能因为同步开销而下降，
而且不同线程数下方的波动（标准差）也会变化。这提醒我们：扫描参数时要跑全区间，不能只测一个点。

``llama-bench`` 还提供 ``-d``（或 ``--n-depth``）来模拟预填充后的上下文深度。它会先把指定数量的 token
处理进 KV Cache，再在计时区间内测 pp 或 tg；重复测试之间还有状态缓存优化，避免每次都重放深度预填充：

.. code-block:: cpp
   :caption: tools/llama-bench/llama-bench.cpp:2443-2471（节选）

   if (t.n_depth > 0) {
       bool is_cached = t.n_depth == cstate.depth;

       if (is_cached) {
           // if previously we have computed at this depth, just restore the state
           const size_t ret = llama_state_seq_set_data(ctx, cstate.buf.data(), cstate.buf.size(), 0);
           if (ret == 0) {
               // if the old state is incompatible with the current context - reprocess from scratch
               is_cached = false;
           }
       }

       if (!is_cached) {
           bool res = test_prompt(ctx, t.n_depth, t.n_batch, t.n_threads);
           ...
           cstate.depth = t.n_depth;
           cstate.buf.resize(llama_state_seq_get_size(ctx, 0));
           llama_state_seq_get_data(ctx, cstate.buf.data(), cstate.buf.size(), 0);
       }
   }

深度测试的意义在于：上下文越长，每生成一个 token 都要对更长的 KV Cache 做注意力，tg 速度通常会下降。
不测深度，很容易把短上下文下的漂亮数字误当成真实长对话下的表现。

质量与速度的平衡：perplexity 与 KL 散度
==================================================

速度评测回答"快了多少"，质量评测回答"变了多少"。量化、近似 Flash Attention、投机解码等优化，
有的理论上无损，有的会引入数值误差，因此需要搭配质量指标。第 5 章已经介绍过量化的分块方式，
这里聚焦评测工具。

最常用的是困惑度（perplexity，PPL）。给定一段文本 ``x_1, x_2, ..., x_N``，模型在每一步给出的
下一 token 概率为 ``p(x_i | x_{<i})``，则负对数似然的均值和困惑度定义为：

.. math::

   \mathrm{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \log p(x_i \mid x_{<i}), \qquad
   \mathrm{PPL} = \exp(\mathrm{NLL})

直觉上，PPL 越低，模型对真实文本的预测越准确；它相当于"模型每一步平均在多少个候选词之间犹豫"。
``llama-perplexity`` 的默认上下文长度是 512（``tools/perplexity/perplexity.cpp:2016``），
把语料按窗口切块，每块送进模型前向，再从 logits 里取出目标 token 的概率。

具体计算时，它只统计每个窗口后半段的预测：

.. code-block:: cpp
   :caption: tools/perplexity/perplexity.cpp:530-542（节选）

   // We get the logits for all the tokens in the context window (params.n_ctx)
   // from llama_decode below.  Now, based on https://huggingface.co/docs/transformers/perplexity,
   // calculate the perplexity over the last half of the window (so the model always has
   // some context to predict the token).
   ...
   const int first = n_ctx/2;

原因是窗口开头的 token 没有足够的历史上下文，用它来评估"预测能力"会不公平。
于是每个窗口实际参与统计的是 ``n_ctx - first - 1`` 个位置（``tools/perplexity/perplexity.cpp:629``），
logits 与目标 token 的配对在 ``process_logits`` 中完成：

.. code-block:: cpp
   :caption: tools/perplexity/perplexity.cpp:79-107（节选）

   static double log_softmax(int n_vocab, const float * logits, uint16_t * log_prob, int tok) {
       float max_logit = logits[0];
       float min_logit = logits[0];
       for (int i = 1; i < n_vocab; ++i) {
           max_logit = std::max(max_logit, logits[i]);
           min_logit = std::min(min_logit, logits[i]);
       }
       min_logit = std::max(min_logit, max_logit - 16);
       double sum_exp = 0.0;
       for (int i = 0; i < n_vocab; ++i) {
           sum_exp += expf(logits[i] - max_logit);
       }
       const float log_sum_exp = log(sum_exp);
       ...
       return max_logit + log_sum_exp - logits[tok];
   }

这里的数值技巧是标准的 log-sum-exp 稳定化：先减去最大 logit，避免指数溢出，
最后返回 ``max_logit + log(sum(exp(x - max))) - logits[tok]``，即目标 token 的负对数概率。
``process_logits`` 用多个线程遍历位置，同时累加一阶量和二阶量：

.. code-block:: cpp
   :caption: tools/perplexity/perplexity.cpp:126-129（节选）

   const results_log_softmax results = log_softmax(n_vocab, logits + size_t(i)*n_vocab, tokens[i+1]);
   const double v = -results.log_softmax;
   local_nll += v;
   local_nll2 += v*v;

所有窗口处理完后，对均值和方差做汇总，并利用误差传播给出不确定度：

.. code-block:: cpp
   :caption: tools/perplexity/perplexity.cpp:648-654（节选）

   nll2 /= count;
   nll /= count;
   const double ppl = exp(nll);
   nll2 -= nll * nll;
   if (nll2 > 0) {
       nll2 = sqrt(nll2/(count-1));
       LOG_INF("Final estimate: PPL = %.4lf +/- %.5lf\n", ppl, nll2*ppl);
   }

最终结果形如 ``Final estimate: PPL = 6.2332 +/- 0.0378``。这个正负号不是简单的样本标准差，
而是基于每个 token 的负对数似然近似高斯分布、再经过指数变换传播得到的不确定度，
所以两个模型的 PPL 差异是否显著，可以对照这个范围判断。

使用 PPL 时有几条约定必须记住，``tools/perplexity/README.md:3-11`` 写得很清楚：

- 困惑度衡量的是"预测下一个 token"的能力，数值越低越好，但不同分词器的模型之间不能直接比较。
- 微调模型可能输出更符合人类偏好，但 PPL 反而更高；PPL 不是生成质量的唯一标准。
- llama.cpp 内部主要用 PPL 判断量化带来的质量损失，社区惯例使用 Wikitext-2 测试集，
  可用脚本 ``scripts/get-wikitext-2.sh`` 下载。
- 与其它项目的 PPL 数值也不能直接横比，因为具体实现细节影响很大，报告时应说明命令行参数与编译选项。

PPL 有一个局限：它是一个聚合的标量，对少数严重错误的 token 不够敏感，也看不出概率分布整体的偏移。
为此工具支持 KL 散度对比。先对高精度模型（例如 FP16）运行一次并保存 logits：

.. code-block:: text

   llama-perplexity -m model-f16.gguf -f wikitext-2/test.raw --kl-divergence-base base.kld

再用待测模型（例如某个量化版本）读取同一份基准 logits，计算 KL 散度及配套指标：

.. code-block:: text

   llama-perplexity -m model-q4_k_m.gguf -f wikitext-2/test.raw --kl-divergence-base base.kld --kl-divergence

对应选项定义在 ``common/arg.cpp:2502-2509``。基准文件会非常大——README 提醒 LLaMA 2 在 Wikitext-2 上
约 11 GiB，LLaMA 3 约 37 GiB——因此工具在保存时把 logits 转成带缩放的最小值/最大值编码和 16 位整数
（见 ``log_softmax`` 中的 ``scale`` 与 ``uint16_t`` 存储，``tools/perplexity/perplexity.cpp:93-104``），
在空间与精度之间折中。

除了 KL 散度本身，工具还会输出平均正确 token 概率变化、概率变化分位数、均方根变化以及
"两个模型都把正确 token 排在第一"的比例（``tools/perplexity/README.md:25-33``）。
以 README 中 LLaMA 3 8B 的部分量化结果为例：

.. list-table:: LLaMA 3 8B 量化与 FP16 的质量对比（README 示例节选）
   :header-rows: 1
   :widths: 18 16 14 16 18 18

   * - 量化
     - imatrix
     - 大小 GiB
     - PPL
     - KLD
     - RMS Δp
   * - f16
     - 无
     - 14.97
     - 6.2332
     - 0.000551
     - 0.787%
   * - q8_0
     - 无
     - 7.96
     - 6.2343
     - 0.001355
     - 1.198%
   * - q4_K_M
     - 无
     - 4.58
     - 6.4071
     - 0.031273
     - 5.519%

（表中 f16 的 KLD 与 RMS 反映的是 logits 量化存储本身带来的差异，不是与自身精确比较；
README 还给出 PPL ±0.038 左右的统计不确定度。）
从这组数字可以看出，PPL 从 6.2332 涨到 6.4071 看似变化不大，但 KL 散度与 RMS Δp
更细致地刻画了分布偏移：q4_K_M 让部分位置的预测概率明显偏离 FP16，
工具打印的 Same top p 等指标还能进一步反映最高概率 token 是否变化，对于贪心解码或结构化任务，
这比平均 PPL 更值得关注。当然，KLD 越小通常越好，但最终选择仍要结合显存占用、吞吐和任务效果。

另外，若只想抽样部分窗口做快速评估，可以用 ``--ppl-stride`` 控制步长，
工具会相应调整上下文长度（``tools/perplexity/perplexity.cpp:2040-2044``，选项定义见 ``common/arg.cpp:2516-2517``）；
``--chunks`` 也可以限制参与计算的窗口数。快速迭代时这些选项有用，但正式对比请固定并记录它们。

设计一次可信的评测实验
======================

把上面的工具串起来，一次可信的评测大致需要回答四个问题：测什么、跟谁比、怎样排除干扰、怎样报告结果。

.. list-table:: 评测实验检查表
   :header-rows: 1
   :widths: 22 40 38

   * - 维度
     - 要固定的东西
     - 常见坑
   * - 模型与量化
     - 同一模型文件或明确的量化版本、文件大小、校验值
     - 混用不同推理框架或不同版本转换脚本
   * - 硬件与后端
     - CPU/GPU 型号、驱动、后端类型、层数分配、线程数、NUMA
     - 忽略核显/独显、CPU 频率变化、后台进程抢占
   * - 上下文与批次
     - n_ctx、n_batch、n_ubatch、KV Cache 类型、Flash Attention 开关
     - 用默认 batch 对比不同模型，或忽略深度对 tg 的影响
   * - 测量方式
     - 热身、重复次数、是否包含采样与分词、是否同步
     - 把带采样的端到端时间当成纯解码时间
   * - 质量
     - 语料版本、窗口长度、chunk/stride、FP16 基准
     - 不同分词器之间直接比较 PPL
   * - 结果记录
     - 构建提交号、完整命令行、平均与标准差、原始样本
     - 只保留最好的一次结果，或只给平均值

其中"统计口径"是最容易出错的地方。回到 ``llama_perf_context`` 的分类逻辑：它按一次排队的 token 数
判断是 prompt eval 还是 eval。这会带来两个现实影响：

其一，投机解码的验证批次包含多个 token，会被计入 ``n_p_eval`` 和 ``t_p_eval_us``，而不是 ``n_eval``。
也就是说，开启投机解码后，日志里"生成阶段 t/s"并不代表实际每步生成速度，甚至可能看起来变慢；
要看真实的端到端收益，必须像 ``examples/speculative-simple`` 那样自己记录墙钟时间、草稿数与接受数，
或者直接测端到端输出 token 数除以总时间。第 9.4 节给出的期望收益公式只是理论上限，实际收益要这样测。

其二，如果连续异步提交多个单 token 的 decode 而没有中途同步，它们会在下一次同步时被合并统计，
落入"多 token"分支，从而被误记为 prompt eval。这是源码注释里明确提醒的统计粘滞问题
（``src/llama-context.cpp:720-722``）。做严格的逐 token 计时，应该每次 ``llama_decode`` 后都同步，
或者放弃内置计数器，自己在调用前后打点。

至于延迟与吞吐，最好同时报告。对单请求交互，关注首 token 延迟（加载与预填充）和每 token 延迟；
对多并发服务，关注总吞吐与尾延迟。可以用同一组参数扫描不同并发度，观察吞吐随并发上升但单请求延迟也上升的曲线，
这比单点的"最大 t/s"更能反映实际部署表现。批量解码与投机解码在并发高时收益缩小，也是因为此时计算单元已被多序列填满，
额外的并行机会变少。

最后，任何对比都应保留原始数据与命令。``llama-bench -o json`` 会把配置元数据与每次样本一起输出，
非常适合存档和脚本汇总；``llama-perplexity`` 的日志则记录了 PPL、标准误以及可选的 KLD 等指标。
把硬件、提交号、命令行和原始样本一起保存，下一次回归测试时才能判断"这次变慢 3%"究竟是代码退化还是噪声。

小结
====

这一章从几个角度拆解了 llama.cpp 的性能优化，而本节把这些优化放回了统一的评测框架：

- 先分清阶段口径：加载、提示词处理、生成、采样各有瓶颈，pp 偏算力，tg 偏带宽；
  用模型字节数与带宽可以估算 tg 的理论上限，用 ``2P`` 每 token 可以理解 pp 的算力需求。
- 再用内置计时器看细节：``llama_perf_context`` 在同步点按排队 token 数归类统计，
  ``llama_perf_sampler`` 统计采样链耗时，``graphs reused`` 反映输入形状稳定性；
  但要注意多 token 批次与异步提交对分类的影响。
- 用 ``llama-bench`` 做可复现的吞吐扫描：随机 token 固定计算形状，热身与重复降低噪声，
  逐样本统计给出均值与标准差，输出格式携带完整配置元数据；用 ``-d`` 观察上下文深度影响。
- 用 ``llama-perplexity`` 做质量评估：PPL 是负对数似然的指数，窗口只统计后半段；
  KL 散度与配套指标揭示分布偏移，适合判断量化是否真的"接近无损"。

到这里，性能优化这一章就结束了。我们从内存与加载一路走到批量、投机和评测，看到的其实是一条主线：
先测量、再定位瓶颈、再做针对性优化、最后用统一口径验证收益与代价。下一章会转向 llama.cpp 的服务与生态，
看看这些推理能力如何通过 ``llama-server``、命令行工具和编程接口变成真正可用的应用。
