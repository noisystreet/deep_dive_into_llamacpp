.. _chapter-10-cli-tools:

==================
命令行工具集
==================

.. note::

   本节学习目标：理解 ``llama.cpp`` 自带的一整组命令行程序各自的职责和共同底座。读完应该能说清：
   新的 ``llama-cli`` 为什么把自己变成了“内嵌 server 的终端客户端”；``llama-completion`` 与它在架构上
   有什么区别；嵌入、量化、多模态、分词等工具如何共用 ``common/`` 里的参数解析与采样辅助函数；以及
   为什么维护者允许这些工具代码“看起来很像”，却仍然坚持把它们拆成独立的可执行文件。

上一节我们把 ``llama-server`` 从 HTTP 路由一路拆到了槽位调度。但 llama.cpp 仓库里的可执行文件远不止
一个服务端。打开构建目录会看到一长串以 ``llama-`` 开头的程序：

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - 可执行文件
     - 源码目录
     - 定位
   * - ``llama-cli``
     - ``tools/cli/``
     - 新的交互式终端客户端，内部起一个本地 server 或连接远端 ``--server-base``
   * - ``llama-completion``
     - ``tools/completion/``
     - 传统的单进程补全/对话程序，直接在进程内完成推理
   * - ``llama-server``
     - ``tools/server/``
     - OpenAI/Anthropic 兼容的 HTTP 服务端
   * - ``llama-embedding``
     - ``examples/embedding/``
     - 文本向量与重排打分
   * - ``llama-quantize``
     - ``tools/quantize/``
     - 把 FP16/BF16 或高比特模型量化成指定 GGUF 类型
   * - ``llama-imatrix``
     - ``tools/imatrix/``
     - 统计权重重要性矩阵（被 K-quants/IQ 量化使用）
   * - ``llama-mtmd-cli``
     - ``tools/mtmd/``
     - 多模态（图像/音频/视频）命令行实验工具
   * - ``llama-tokenize``
     - ``tools/tokenize/``
     - 只加载词表做分词/反分词
   * - ``llama-gguf``
     - ``examples/gguf/``
     - GGUF 读写 C API 的最小演示程序

乍看之下它们像是九个独立的小项目，其实前五个里有大半代码都在干同一件事：解析命令行参数、加载模型、
调用采样器、打印文本。如果每个工具都复制一遍，任何一次 API 变动都要改九处。于是出现了 ``common/``
这一层共享基础设施。理解这些工具，关键在于看清“各自的独立职责”和“共享底座”之间的分界线。

llama-cli 的变形记：从单体到终端客户端
======================================

如果你读过旧版本的 llama.cpp，一定记得 ``llama-cli`` 曾是一个庞大的单进程程序：自己加载模型、自己维护
对话历史、自己在循环里调用 ``llama_decode`` 。但在当前主线里， ``tools/cli/`` 已经换了一副架构。入口
文件薄得像一张包装纸：

.. code-block:: cpp
   :caption: tools/cli/main.cpp:1-5

   int llama_cli(int argc, char ** argv);

   int main(int argc, char ** argv) {
       return llama_cli(argc, argv);
   }

真正的初始化在 ``cli_context::init`` 里。它会先判断用户是给了本地模型，还是用 ``--server-base`` 指向一个
已经在运行的 ``llama-server`` ：

.. code-block:: cpp
   :caption: tools/cli/cli-context.cpp:99-132（节选）

   bool use_external_server = !params.server_base.empty();
   if (use_external_server) {
       std::string base = params.server_base;
       while (!base.empty() && base.back() == '/') {
           base.pop_back();
       }
       client.server_base = base;

       spinner.emplace("Connecting to server at " + base);
   } else {
       if (params.model.path.empty() && params.model.url.empty() &&
               params.model.hf_repo.empty() && params.model.docker_repo.empty()) {
           ui::show_error(
               "no model specified",
               "use -m <file.gguf> or -hf <user/repo> to run a local model,\n"
               "or --server-base <url> to connect to a running llama-server"
           );
           return false;
       }

       spinner.emplace("\n\nLoading model...");

       server.emplace();
       if (!server->start(params)) {
           ui::show_error("server start failed");
           return false;
       }
       if (!server->wait_ready(should_stop)) {
           if (!should_stop()) {
               ui::show_error("the server exited before becoming ready");
           }
           return false;
       }
       client.server_base = server->address();
   }

注意那条分支：没有外部 server 时， ``llama-cli`` 并不是自己直接解码，而是 ``server.emplace()`` 再
``server->start(params)`` ，在进程内拉起一个完整的 ``llama-server`` 实例，然后让客户端连到它的监听地址。
对话请求本身走的是标准的 HTTP + SSE：

.. code-block:: cpp
   :caption: tools/cli/cli-context.cpp:350-365（节选）

   bool cli_context::generate_completion(generated_content & content_out, cli_timings & timings) {
       json body = {
           {"messages",          impl->messages},
           {"stream",            true},
           // in order to get timings even when we cancel mid-way
           {"timings_per_token", true},
       };
       if (!client.model.empty()) {
           body["model"] = client.model;
       }

       bool stream_error = false;

       ui::assistant_turn a;

       std::string err = client.post_sse("/v1/chat/completions", body.dump(), should_stop, [&](const std::string & payload) {

而 ``cli_client::post_sse`` 就是一个标准 SSE 解析器：按行切出 ``data: `` 前缀，遇到 ``[DONE]`` 结束，
把每个 JSON chunk 交给回调：

.. code-block:: cpp
   :caption: tools/cli/cli-client.cpp:55-93（节选）

   std::string cli_client::post_sse(const std::string & path,
                                     const std::string & body,
                                     const std::function<bool()> & should_stop,
                                     const std::function<void(const std::string &)> & on_data) {
       auto [cli, parts] = common_http_client(server_base);
       cli.set_read_timeout(CLI_HTTP_READ_TIMEOUT_SEC, 0);

       std::string pending;  // buffer for incomplete SSE lines
       std::string raw_body; // accumulated body, used only for error reporting

       auto receiver = [&](const char * data, size_t len) -> bool {
           if (should_stop()) {
               return false; // aborts the request
           }
           ...
           pending.append(data, len);
           size_t pos;
           while ((pos = pending.find('\n')) != std::string::npos) {
               std::string line = pending.substr(0, pos);
               pending.erase(0, pos + 1);
               if (!line.empty() && line.back() == '\r') {
                   line.pop_back();
               }
               if (line.rfind("data: ", 0) != 0) {
                   continue;
               }
               std::string payload = line.substr(6);
               if (payload == "[DONE]") {
                   continue;
               }
               on_data(payload);
           }
           return true;
       };

       httplib::Headers headers = {{"Accept", "text/event-stream"}};
       auto res = cli.Post(join_path(parts, path), headers, body, "application/json", receiver);
       ...

这个架构决定带来几个直接好处。第一，交互界面不用再重复实现 chat template、工具调用解析、JSON
Schema 语法、多模态投影和采样参数校验——这些全部由服务端承担；客户端的增量渲染、Ctrl+C 中断
（ ``should_stop`` 直接中止 HTTP 流）也变得更干净。第二，同一个终端客户端可以远程连到另一台机器上的
``llama-server`` ，只需 ``--server-base http://host:8080`` ，本地不再加载权重。第三，当 router 模式
托管多个模型时，CLI 还能通过 ``GET /models`` 列出模型让用户选择（ ``cli-context.cpp:153-160`` ）。

代价是调试链路更长、进程内多了一层 HTTP 序列化，但维护者显然认为“一套推理实现、多种前端”的收益更大。
这也是 llama.cpp 从“一个演示程序加一堆例子”走向“核心库 + 服务端 + 多前端”生态的缩影。

llama-completion：留在进程内的直通路径
======================================

如果不想起 HTTP 服务，或者要研究最朴素的推理循环， ``llama-completion`` 才是对应的工具。它保留了
传统命令行程序的样子：参数解析、模型加载、对话格式化、采样解码全部在一个进程里完成。入口函数是
``llama_completion`` ，开头几行就交代了它的边界：

.. code-block:: cpp
   :caption: tools/completion/completion.cpp:86-112（节选）

   int llama_completion(int argc, char ** argv) {
       std::setlocale(LC_NUMERIC, "C");

       common_params params;
       g_params = &params;

       common_init();

       if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION, print_usage)) {
           return 1;
       }

       auto & sparams = params.sampling;

       // save choice to use color for later
       // (note for later: this is a slightly awkward choice)
       console::init(params.simple_io, params.use_color);
       atexit([]() { console::cleanup(); });

       if (params.embedding) {
           LOG_ERR("************\n");
           LOG_ERR("%s: please use the 'embedding' tool for embedding calculations\n", __func__);
           LOG_ERR("************\n\n");

           return 0;
       }

这里有两个细节值得留意。参数解析同样走的是与 server 共用的 ``common_params_parse`` ，只是传入
``LLAMA_EXAMPLE_COMPLETION`` 来裁剪可选参数集；如果用户误加了 embedding 相关开关，程序不会硬算，而是
打印提示让用户改用专门的 ``embedding`` 工具后直接返回。真正的模型与上下文在后面的第 143 行才由
``common_init_from_params`` 加载：

.. code-block:: cpp
   :caption: tools/completion/completion.cpp:143-147（节选）

   auto llama_init = common_init_from_params(params);

   ctx   = llama_init->context();
   model = llama_init->model();
   smpl  = llama_init->sampler(0);

``common_init_from_params`` 是所有工具共用的“从参数到模型和上下文”的一步到位函数：它按 ``common_params``
注册日志回调、加载 GGUF、创建上下文、加载 LoRA 适配器、初始化多模态投影，返回一个
``common_init_result`` 聚合对象（ ``common/common.h:928, 947`` ）。这让各工具的主函数都能控制在百来行。

对话模式下的主循环围绕两个缓冲区展开：待处理的输入 token 放在 ``embd_inp`` ，本轮要送进上下文的
token 放在 ``embd`` 。当输入已经全部消费且不在等待用户输入时，循环从最后一组 logits 采样下一个 token；
否则就把剩余输入 token 搬进 ``embd`` 并同步给采样器：

.. code-block:: cpp
   :caption: tools/completion/completion.cpp:666-702（节选）

           if ((int) embd_inp.size() <= n_consumed && !is_interacting) {

               const llama_token id = common_sampler_sample(smpl, ctx, -1);

               common_sampler_accept(smpl, id, /* accept_grammar= */ true);

               // LOG_DBG("last: %s\n", string_from(ctx, smpl->prev.to_vector()).c_str());

               embd.push_back(id);

               if (params.conversation_mode && !waiting_for_first_input && !llama_vocab_is_eog(vocab, id)) {
                   assistant_ss << common_token_to_piece(ctx, id, false);
               }

               // echo this to console
               input_echo = true;

               // decrement remaining sampling budget
               --n_remain;

               LOG_DBG("n_remain: %d\n", n_remain);
           } else {
               // some user input remains from prompt or interaction, forward it to processing
               LOG_DBG("embd_inp.size(): %d, n_consumed: %d\n", (int) embd_inp.size(), n_consumed);
               while ((int) embd_inp.size() > n_consumed) {
                   embd.push_back(embd_inp[n_consumed]);

                   // push the prompt in the sampling context in order to apply repetition penalties later
                   // for the prompt, we don't apply grammar rules
                   common_sampler_accept(smpl, embd_inp[n_consumed], /* accept_grammar= */ false);

                   ++n_consumed;
                   if ((int) embd.size() == params.n_batch) {
                       break;
                   }
               }
           }

这里每一步都对应前几章讲过的机制： ``common_sampler_sample(smpl, ctx, -1)`` 从最近一次解码产生的 logits
里取采样结果，调用第 7 章的采样器链并做语法掩码； ``common_sampler_accept`` 更新重复惩罚等状态，其中
生成出的 token 传 ``accept_grammar=true`` ，而回灌的 prompt token 传 ``false`` 避免污染语法状态；随后
循环把 ``embd`` 里的 token 统一送入 ``llama_decode`` 推进 KV Cache。对话格式化则由
``common_chat_templates_apply`` 与 ``common_chat_format_single`` 完成（ ``common/chat.h:316-340`` ），
和 ``llama-server`` 用的是同一份实现。

那么两个工具应该怎么选？可以按这张对照表判断：

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - 维度
     - ``llama-cli``
     - ``llama-completion``
   * - 推理位置
     - 内嵌 ``llama-server`` 或在远端
     - 当前进程直接调用 ``llama_decode``
   * - 协议层
     - OpenAI JSON + SSE
     - 进程内结构体与采样器
   * - 多轮/工具/模板
     - 全部复用服务端兼容层
     - 复用 ``common/chat`` 模板与解析器
   * - 典型用途
     - 日常交互、连接远程服务、多模型选择
     - 调试推理循环、脚本化单次补全、最小依赖运行

llama-embedding：把整段文本编成向量
===================================

对话是逐 token 生成，嵌入是一次性编码整段文本。 ``examples/embedding/embedding.cpp`` 把这条路径写得
非常克制，正好适合对照第 6 章的 KV Cache 与第 3 章的 batch 概念。启动时它先对 batch 参数做了强制修正：

.. code-block:: cpp
   :caption: examples/embedding/embedding.cpp:122-131（节选）

   // utilize the full context
   if (params.n_batch < params.n_ctx) {
       LOG_WRN("%s: setting batch size to %d\n", __func__, params.n_ctx);
       params.n_batch = params.n_ctx;
   }

   // for non-causal models, batch size must be equal to ubatch size
   if (params.attention_type != LLAMA_ATTENTION_TYPE_CAUSAL) {
       params.n_ubatch = params.n_batch;
   }

为什么非因果模型（如 BERT 类 embedding 模型）必须让 ``n_ubatch == n_batch`` ？因为双向注意力里每个
token 都能看到整段输入，把输入拆成多个 micro-batch 逐段解码会破坏注意力可见性；只有整段一起进同一个
ubatch，注意力矩阵才是完整的。这和上一节 ``llama-server`` 在 ``--embedding`` 下 ``n_batch`` 不得大于
``n_ubatch`` 的约束是同一件事的两种表述。

输入处理同样简单：把每条输入分词，检查长度不超过 batch，然后检查结尾是否带了 EOS/SEP，最后积累到
batch 里。超过容量就解码一次并再次清空 batch：

.. code-block:: cpp
   :caption: examples/embedding/embedding.cpp:214-218, 265-287（节选）

           if (inp.size() > n_batch) {
               LOG_ERR("%s: number of tokens in input line (%lld) exceeds batch size (%lld), increase batch size and re-run\n",
                       __func__, (long long int) inp.size(), (long long int) n_batch);
               return 1;
           }
           inputs.push_back(inp);
   ...
       for (int k = 0; k < n_prompts; k++) {
           // clamp to n_batch tokens
           auto & inp = inputs[k];

           const uint64_t n_toks = inp.size();

           // encode if at capacity
           if (batch.n_tokens + n_toks > n_batch || s >= n_seq_max) {
               float * out = emb + e * n_embd_out;
               batch_decode(ctx, batch, out, s, n_embd_out, params.embd_normalize);
               e += pooling_type == LLAMA_POOLING_TYPE_NONE ? batch.n_tokens : s;
               s = 0;
               common_batch_clear(batch);
           }

           // add to batch
           batch_add_seq(batch, inp, s);
           s += 1;
       }

       // final batch
       float * out = emb + e * n_embd_out;
       batch_decode(ctx, batch, out, s, n_embd_out, params.embd_normalize);

注意 ``batch_add_seq`` 给每条输入分配了独立的 ``seq_id`` ，这正是 ``llama-server`` 里一个槽位对应一条
序列的原始形态。 ``batch_decode`` 内部根据 pooling 类型取向量：有池化的模型用
``llama_get_embeddings_seq`` ， ``POOLING_TYPE_NONE`` 的模型逐个 token 用
``llama_get_embeddings_ith`` ，随后调用 ``common_embd_normalize`` （ ``common/common.h:1089`` ）做 L2
归一化或行内归一化。

重排模式复用同一份代码但换了一种输入组装方式。当 pooling 类型是 ``LLAMA_POOLING_TYPE_RANK`` 且输入里
含有分类分隔符（ ``--cls-separator`` ，默认制表符）时，它把一行 prompt 拆成 query 和 document 两段；
如果模型自带名为 ``rerank`` 的 chat template，就用 ``{query}`` / ``{document}`` 占位符替换，否则退化为
把两段文本用 EOS/SEP 拼接。输出端则多了一段 rank pooling 专属的打印逻辑，把模型输出的分量当作相关性
分数：

.. code-block:: cpp
   :caption: examples/embedding/embedding.cpp:312-331（节选）

       } else if (pooling_type == LLAMA_POOLING_TYPE_RANK) {
           const uint32_t n_cls_out = llama_model_n_cls_out(model);
           std::vector<std::string> cls_out_labels;

           for (uint32_t i = 0; i < n_cls_out; i++) {
               const char * label = llama_model_cls_label(model, i);
               const std::string label_i(label == nullptr ? "" : label);
               cls_out_labels.emplace_back(label_i.empty() ? std::to_string(i) : label_i);
           }

           for (int j = 0; j < n_embd_count; j++) {
               for (uint32_t i = 0; i < n_cls_out; i++) {
                   // NOTE: if you change this log - update the tests in ci/run.sh
                   if (n_cls_out == 1) {
                       LOG("rerank score %d: %8.3f\n", j, emb[j * n_embd_out]);
                   } else {
                       LOG("rerank score %d: %8.3f [%s]\n", j, emb[j * n_embd_out + i], cls_out_labels[i].c_str());
                   }
               }
           }
       } else {

注意 ``--rerank`` 这个开关只属于 server 示例（见 ``common/arg.cpp:3496-3503`` ）， ``llama-embedding``
自己会根据模型声明的 pooling 类型自动进入 rank 分支。命令行用法非常直接：

.. code-block:: bash

   # 文本嵌入，输出前若干个维度便于观察
   llama-embedding -m nomic-embed-text-v1.5.Q8_0.gguf -p "hello world" --embd-normalize 2

   # 重排：默认以换行分隔多条输入、以制表符分隔 query 与 document
   llama-embedding -m bge-reranker.gguf -f pairs.tsv --embd-output-format json

llama-mtmd-cli：多模态输入是怎么塞进上下文的
============================================

多模态工具 ``llama-mtmd-cli`` 的源码在 ``tools/mtmd/`` ，文件开头的注释先给自己定了性：这不是生产级
程序，而是测试多模态支持的实验场。它的启动流程要求同时给出语言模型和视觉/音频投影模型：

.. code-block:: cpp
   :caption: tools/mtmd/mtmd-cli.cpp:386-410（节选）

   int main(int argc, char ** argv) {
       std::setlocale(LC_NUMERIC, "C");

       ggml_time_init();

       common_params params;

       common_init();

       if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD, show_additional_info)) {
           return 1;
       }

       mtmd_helper_log_set(common_log_default_callback, nullptr);

       if (params.mmproj.path.empty()) {
           show_additional_info(argc, argv);
           LOG_ERR("ERR: Missing --mmproj argument\n");
           return 1;
       }

       ggml_backend_load_all();

       mtmd_cli_context ctx(params);
       ...

用户输入的 prompt 里用特殊标记（默认 ``<__media__>`` ）占位，图片/音频文件通过 ``--image`` 、
``--audio`` 传入。核心的 ``eval_message`` 把一条消息拆成两部分：文本 token 与媒体 embedding：

.. code-block:: cpp
   :caption: tools/mtmd/mtmd-cli.cpp:261-307（节选）

   static int eval_message(mtmd_cli_context & ctx, common_chat_msg & msg) {
       inject_test_response_marker();

       bool add_bos = ctx.chat_history.empty();
       auto formatted_chat = chat_add_and_format(ctx, msg);
       LOG_DBG("formatted_chat.prompt: %s\n", formatted_chat.c_str());

       mtmd_input_text text;
       text.text          = formatted_chat.data();
       text.text_len      = formatted_chat.size();
       text.add_special   = add_bos;
       text.parse_special = true;

       if (g_is_interrupted) return 0;

       mtmd::input_chunks chunks(mtmd_input_chunks_init());
       auto bitmaps_c_ptr = ctx.bitmaps.c_ptr();
       int32_t res = mtmd_tokenize(ctx.ctx_vision.get(),
                           chunks.ptr.get(), // output
                           &text, // text
                           bitmaps_c_ptr.data(),
                           bitmaps_c_ptr.size());
       if (res != 0) {
           LOG_ERR("Unable to tokenize prompt, res = %d\n", res);
           return 1;
       }

       ctx.bitmaps.entries.clear();
       ctx.videos.clear();

       // batch encode all media chunks, then decode each
       size_t n_chunks = mtmd_input_chunks_size(chunks.ptr.get());
       for (size_t i = 0; i < n_chunks; i++) {
           auto chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
           auto chunk_type = mtmd_input_chunk_get_type(chunk);

           if (chunk_type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
               // decode text chunk
               llama_pos new_n_past = ctx.n_past;
               res = mtmd_helper_eval_chunk_single(ctx.ctx_vision.get(),
                           ctx.lctx,
                           chunk,
                           ctx.n_past,
                           0, // seq_id
                           ctx.n_batch,
                           i == n_chunks - 1, // logits_last
                           &new_n_past);
               ...

``mtmd_tokenize`` 是理解多模态的关键。普通的 LLM tokenizer 只会把文本切成 token；而多模态分词器
遇到媒体占位符时，会把它替换成一串媒体 chunk——图像 chunk 的数量取决于图片被切成多少个 patch，音视频
chunk 则按帧或音频段切分。随后循环里对不同 chunk 走不同路径：文本 chunk 直接通过
``mtmd_helper_eval_chunk_single`` 喂给语言模型；图像 chunk 先经视觉编码器（CLIP/ViT）编码，再通过
投影层对齐到语言模型的 embedding 维度，然后用 ``mtmd_helper_decode_image_chunk`` 写入 KV Cache。整个
过程完全复用了第 6 章讲过的 ``llama_decode`` ，只是序列里插入了额外的 embedding 向量——这就是
``llama_batch`` 里 ``embd`` 字段存在的意义。

旧的可执行文件名 ``llama-llava-cli`` 已经退役， ``tools/mtmd/CMakeLists.txt:144`` 只编译了一个
极小的 ``deprecation-warning.cpp`` ，运行后打印弃用提示并指向 ``llama-mtmd-cli`` 。这种“保留兼容
symlink 式入口、代码集中到新实现”的做法在 llama.cpp 中反复出现，目的是避免用户的旧脚本静默失效。

llama-quantize：薄壳与厚内核
============================

``llama-quantize`` 是典型的“工具只做参数拼装，算法全在库里”的例子。 ``tools/quantize/main.cpp``
只有一行转发，真正的流程在 ``quantize.cpp`` 的 ``llama_quantize`` 中：

.. code-block:: cpp
   :caption: tools/quantize/quantize.cpp:488-498（节选）

   if (argc - arg_idx < 2) {
       printf("%s: bad arguments\n", argv[0]);
       usage(argv[0]);
   }
   if (!included_weights.empty() && !excluded_weights.empty()) {
       usage(argv[0]);
   }

   std::vector<std::string> imatrix_datasets;
   std::unordered_map<std::string, std::vector<float>> imatrix_data;
   int m_last_call = prepare_imatrix(imatrix_file, imatrix_datasets, included_weights, excluded_weights, imatrix_data);

   std::vector<llama_model_imatrix_data> i_data;

前面如果传了 ``--imatrix`` ，这里会把重要性矩阵文件读进来；``--include-weights`` 与
``--exclude-weights`` 只能二选一，防止语义冲突。接下来解析输入路径和量化类型，最后把整件事交给
``llama_model_quantize`` ：

.. code-block:: cpp
   :caption: tools/quantize/quantize.cpp:640-653（节选）

   const int64_t t_main_start_us = llama_time_us();

   int64_t t_quantize_us = 0;

   // load the model
   {
       const int64_t t_start_us = llama_time_us();

       if (llama_model_quantize(fname_inp.c_str(), fname_out.c_str(), &params)) {
           fprintf(stderr, "%s: failed to quantize model from '%s'\n", __func__, fname_inp.c_str());
           return 1;
       }

       t_quantize_us = llama_time_us() - t_start_us;
   }

``llama_model_quantize`` 的声明在 ``include/llama.h`` ，实现位于 ``src/llama-quant.cpp`` 。它会遍历原模型
每个张量，按名称和维度选择目标量化类型，调用第 5 章讨论的量化函数生成块数据，并把 imatrix、量化类型
等元数据写进输出 GGUF。工具本身只负责把这些规则翻译成 ``llama_model_quantize_params`` ： ``ftype`` 、
``imatrix`` 、 ``output_tensor_type`` 、 ``token_embedding_type`` 、 ``prune_layers`` 、 ``dry_run`` 等。
所以常用命令的形态和第一章差不多：

.. code-block:: bash

   # 直接用 Q4_K_M 量化
   llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M

   # 带重要性矩阵量化 IQ 类型
   llama-quantize --imatrix imatrix.gguf \
     model-f16.gguf model-iq4_xs.gguf IQ4_XS

   # 只做规划、不写出文件
   llama-quantize --dry-run model-f16.gguf out.gguf Q4_K_M

值得注意的是 ``--dry-run`` ：它把量化规划打印出来但不真正计算，方便在长时间量化前确认哪些张量会被降级。

llama-tokenize 与 llama-gguf：轻量检查工具
==========================================

``llama-tokenize`` 的亮点是“只加载词表，不碰权重”。对于 70B 模型，完整加载权重要几十 GB，而检查
一段 prompt 被切成什么 token 只需要词表：

.. code-block:: cpp
   :caption: tools/tokenize/tokenize.cpp:142-156（节选）

   llama_backend_init();

   // load only the vocabulary (no weights), since tokenizing does not need them
   llama_model_params model_params = llama_model_default_params();
   model_params.vocab_only = true;
   llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
   if (!model) {
       LOG_ERR("error: could not load model from file '%s'.\n", params.model.path.c_str());
       return 1;
   }

   const llama_vocab * vocab = llama_model_get_vocab(model);

   llama_context_params ctx_params = llama_context_default_params();
   llama_context * ctx = llama_init_from_model(model, ctx_params);

``vocab_only = true`` 让模型加载器只解析 GGUF 元数据与词表张量，跳过大体积权重。它也支持从标准输入
读取文本，适合放进管道做排查：

.. code-block:: bash

   echo "你好，llama.cpp" | llama-tokenize -m model.gguf
   llama-tokenize -m model.gguf -p "hello" --ids

至于 ``llama-gguf`` ，需要纠正一个常见误解：它不是生产级的模型信息查看器，而是 ``examples/gguf/`` 下
的 C API 演示程序，展示如何用 ``gguf_init_from_file`` 读取文件头、遍历 KV 与张量，以及如何写出一个
合成 GGUF：

.. code-block:: cpp
   :caption: examples/gguf/gguf.cpp:100-114（节选）

   printf("%s: version:      %d\n", __func__, gguf_get_version(ctx));
   printf("%s: alignment:   %zu\n", __func__, gguf_get_alignment(ctx));
   printf("%s: data offset: %zu\n", __func__, gguf_get_data_offset(ctx));

   // kv
   {
       const int n_kv = gguf_get_n_kv(ctx);

       printf("%s: n_kv: %d\n", __func__, n_kv);

       for (int i = 0; i < n_kv; ++i) {
           const char * key = gguf_get_key(ctx, i);

           printf("%s: kv[%d]: key = %s\n", __func__, i, key);
       }
   }

它的命令行只有两个参数：文件名和 ``r`` 或 ``w`` 模式（ ``examples/gguf/gguf.cpp:260-270`` ）。如果想
像 ``gguf_dump.py`` 那样完整打印一个模型的所有元数据和张量信息，应该使用 ``gguf-py`` 里的 Python 工具：

.. code-block:: bash

   # 演示 GGUF 读写 API
   llama-gguf /tmp/test.gguf w
   llama-gguf /tmp/test.gguf r

   # 完整查看真实模型的信息（Python 工具）
   python3 gguf-py/gguf/scripts/gguf_dump.py model.gguf

common/：所有工具共享的底座
===========================

看完各个工具，会发现它们的 ``main`` 都很薄，真正重复出现的逻辑都被抽到了 ``common/`` 。这个目录不是
一个“杂项工具箱”，而是围绕模型生命周期组织起来的分层库。按职责可以分成几组：

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 文件
     - 职责
   * - ``arg.cpp`` / ``arg.h``
     - 统一的 CLI 参数解析 DSL、帮助生成、环境变量映射、 ``common_params`` 定义
   * - ``common.cpp`` / ``common.h``
     - 模型与上下文初始化、batch 辅助、分词/反分词、嵌入归一化、控制台工具
   * - ``sampling.cpp`` / ``sampling.h``
     - 采样器链封装 ``common_sampler`` ，供所有生成类工具使用
   * - ``chat.cpp`` / ``chat.h``
     - Jinja chat template 渲染、消息与工具调用解析、单条消息格式化
   * - ``json-schema-to-grammar.cpp``
     - JSON Schema 到 GBNF 语法的转换
   * - ``speculative.cpp`` / ``speculative.h``
     - 投机解码的草稿模型管理，服务端与 CLI 共用
   * - ``preset.cpp`` / ``hf-cache.cpp`` / ``download.cpp``
     - 模型预设、Hugging Face 缓存扫描与下载
   * - ``subproc.cpp`` / ``http.h``
     - 子进程管理与 HTTP 客户端，支撑 router 与新的 CLI 客户端
   * - ``log.cpp`` / ``console.cpp`` / ``json.cpp``
     - 日志、终端交互与 JSON 工具
   * - ``imatrix-loader.cpp`` / ``ngram-*.cpp`` / ``trie.cpp``
     - 量化重要性矩阵加载、n-gram 辅助与数据结构
   * - ``fit.cpp`` / ``reasoning-budget.cpp``
     - 按显存自动裁剪参数、推理 token 预算控制
   * - ``jinja/``
     - 内置的轻量 Jinja 模板引擎

参数解析是最能体现“底座”价值的部分。 ``common_params_parse`` 并不直接写 ``getopt`` 风格的 ``switch`` ，
而是用一套声明式 DSL 把参数名、类型、默认值、帮助文本与作用域绑在一起：

.. code-block:: cpp
   :caption: common/arg.cpp:1277-1293（节选）

   bool common_params_parse(int argc, char ** argv, common_params & params, llama_example ex, void(*print_usage)(int, char **)) {
   #ifdef _WIN32
       auto utf8 = make_utf8_argv();
       // repair argv only when it matches the process command line
       if (static_cast<int>(utf8.buf.size()) == argc) {
           argv = utf8.ptrs.data();
       }
   #endif

       auto ctx_arg = common_params_parser_init(params, ex, print_usage);
       const common_params params_org = ctx_arg.params; // the example can modify the default params

       try {
           if (!common_params_parse_ex(argc, argv, ctx_arg)) {
               ctx_arg.params = params_org;
               return false;
           }

每个参数通过 ``common_arg`` 构造：成员指针或 lambda 决定解析后写到哪里， ``set_env`` 绑定同名环境变量，
``set_examples`` 限定哪些工具可见， ``set_preset_only`` 标记只在预设文件里生效。例如线程数参数：

.. code-block:: cpp
   :caption: common/arg.cpp:1513-1522

   add_opt(common_arg(
       {"-t", "--threads"}, "N",
       string_format("number of CPU threads to use during generation (default: %d)", params.cpuparams.n_threads),
       [](common_params & params, int value) {
           params.cpuparams.n_threads = value;
           if (params.cpuparams.n_threads <= 0) {
               params.cpuparams.n_threads = std::thread::hardware_concurrency();
           }
       }
   ).set_env("LLAMA_ARG_THREADS"));

这段代码一下子解释了 llama.cpp 的三个使用习惯：参数可以用 ``LLAMA_ARG_THREADS`` 环境变量替代，
``--help`` 的文本自动生成，而且同一份参数表按 ``llama_example`` 枚举裁剪—— ``llama-server`` 看不到
``llama-completion`` 的某些专用选项，反之亦然（ ``arg.cpp:1394-1400`` 按示例类型追加不同选项）。

模型生命周期相关的辅助函数则把“加载 + 配置”的重复样板收敛成两步。 ``common_init_from_params`` 负责
创建 ``llama_model`` 与 ``llama_context`` ， ``common_batch_add`` / ``common_batch_clear`` 封装了
``llama_batch`` 的手工扩容与索引维护（ ``common/common.h:1014-1016`` ）， ``common_sampler_*`` 把第 7 章
的采样器族、GBNF 语法和重复惩罚包装成一个对象（ ``common/sampling.h:40-68`` ）。换言之，工具代码里看到
的几乎都是“调度顺序”和“输出格式”，所有数值计算和数据结构都回到了 ``src/`` 与 ``ggml/`` 。

一个值得注意的新趋势是： ``common/`` 也在吸收原本属于工具的能力。比如 ``chat.cpp`` 现在不仅渲染模板，
还内置了 PEG 解析器与自动解析器生成（ ``chat-peg-parser.cpp`` 、 ``chat-auto-parser*.cpp`` ），用于
从模型输出里稳健地提取工具调用； ``chat-diff-analyzer.cpp`` 则帮助分析模板差异。工具越薄，意味着不同
前端（server、CLI、库使用者）越容易得到一致的对话语义。

小结
====

这一节把命令行工具按“谁负责推理”分成了两类： ``llama-cli`` 把推理托付给进程内（或远端）的
``llama-server`` ，自己只做 TUI 与 SSE 渲染； ``llama-completion`` 保留最直接的进程内解码循环；而
``llama-embedding`` 、 ``llama-mtmd-cli`` 、 ``llama-quantize`` 、 ``llama-tokenize`` 各专一事，分别
演示批量编码、多模态分块、量化规划与纯词表操作。它们共同依赖 ``common/`` 提供的参数 DSL、初始化、
采样器、对话模板与各种工具函数，形成了“薄工具 + 厚公共层 + 纯核心库”的三层结构。

然而命令行终究只能覆盖有限场景。当你要把 llama.cpp 集成进自己的桌面应用、服务器后端或移动 App 时，
需要的是一套可以编程调用的接口。下一节就从公开头文件 ``llama.h`` 出发，看看这层 C API 如何设计，
以及 Python、Go、Rust 等语言的绑定是怎样包在它外面的。
