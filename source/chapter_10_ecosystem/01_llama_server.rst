.. _chapter-10-llama-server:

================
llama-server
================

.. note::

   本节学习目标：沿着一个 ``curl`` 请求的完整路径，看清 ``llama-server`` 如何把 HTTP 请求变成
   GGML 计算图的一次 ``llama_decode`` 。读完应该能解释：路由表为什么把计算全部交给空间有限的 slot；
   为什么并发请求不是"多线程各自解码"而是"一个批次里塞进多个槽位"；OpenAI 兼容层如何把 ``messages``
   翻译成 chat template 与 GBNF 语法；Embedding 与 rerank 为什么要对 batch 大小做硬性约束；以及
   "一个不加载模型的 ``llama-server``"如何靠子进程演进成多模型路由器。

前九章我们从张量、量化、KV Cache 一路讲到投机解码，所有讨论都停留在库和可执行程序内部。但绝大多数
人第一次接触 llama.cpp 并不是写 C++，而是敲下这样一条命令：

.. code-block:: bash

   llama-server -m model.gguf --port 8080

然后向 ``http://127.0.0.1:8080/v1/chat/completions`` 发一个和 OpenAI 一模一样的 JSON 请求。这看起来
只是"给推理循环套了一层 HTTP 壳子"，但真读进去会发现，这层壳子里藏着调度器、任务队列、连续批处理、
模型路由器，甚至还有一整套语法约束与工具调用协议。这一章就从这层壳子讲起，先看请求头尾两端长什么样，
再一路往 ``llama_decode`` 挖。

一个 curl 请求的旅程
====================

先看用户侧能看到的部分。启动服务后，最小的一次对话请求是这样的：

.. code-block:: bash

   curl http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "local",
       "messages": [{"role": "user", "content": "你好"}],
       "stream": false
     }'

返回体里有 ``choices[0].message.content`` ，还有 ``usage`` 与 ``timings`` 两块统计。如果服务端开了
``--jinja`` ，请求里还可以带 ``tools`` 、 ``response_format`` 之类的字段，与 OpenAI SDK 基本可以直接
互换。第一次用的人常常会以为服务端把 LLM 包成了"每个请求跑一个线程"的常规 Web 服务；但只要把
``--parallel 4`` 打开并同时发四个请求，就会发现四个请求共享同一份权重、同一套 KV 缓存，而且总吞吐
并不是单请求的四分之一。

要理解这个现象，得先看清楚启动时的骨架。

从 main 到路由表
================

``llama-server`` 的 ``main`` 并不长，参数解析交给 ``common_params_parse`` ，启动流程集中在
``llama_server`` 函数里。在这个函数开头，几段参数校验决定了服务的内存形状：

.. code-block:: cpp
   :caption: tools/server/server.cpp:135-157（节选）

   // router server never loads a model and must not touch the GPU
   const bool is_router_server = params.model.path.empty()
                              && params.model.hf_repo.empty()
                              && params.model.docker_repo.empty();

   // skip device enumeration so the CUDA primary context stays uncreated
   common_params_print_info(params, !is_router_server);

   if (!is_router_server) {
       // validate batch size for embeddings
       // embeddings require all tokens to be processed in a single ubatch
       // see https://github.com/ggml-org/llama.cpp/issues/12836
       if (params.embedding && params.n_batch > params.n_ubatch) {
           SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
           SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
           params.n_batch = params.n_ubatch;
       }

       if (params.n_parallel < 0) {
           SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

           params.n_parallel = 4;
           params.kv_unified = true;
       }
   }

这里有三件事值得先记下。第一，只要没给模型路径（也没给 HF 仓库或 Docker 仓库），进程就直接判定为
router 模式，甚至连 GPU 设备都不枚举，避免提前创建 CUDA 主上下文。第二，embedding 模式下如果
``n_batch > n_ubatch`` ，代码会把 ``n_batch`` 压到 ``n_ubatch`` ，因为 embedding 需要整段输入在
同一个 ubatch 里算完，拆批次会直接触发断言。第三， ``--parallel`` 为负数（即 auto）时默认取 4 并
打开统一 KV 池。

接着服务创建 HTTP 上下文与路由对象。注意 router 模式在这里做的事情：它并没有注册另一套路由，
而是把同一个 ``server_routes`` 里的处理函数 **逐个替换成代理** ：

.. code-block:: cpp
   :caption: tools/server/server.cpp:199-243（节选）

   std::optional<server_models_routes> models_routes{};
   if (is_router_server) {
       // setup server instances manager
       try {
           models_routes.emplace(params, argc, argv);
       } catch (const std::exception & e) {
           SRV_ERR("failed to initialize router models: %s\n", e.what());
           return 1;
       }

       // proxy handlers
       // note: routes.get_health stays the same
       routes.get_metrics                 = models_routes->proxy_get;
       routes.post_props                  = models_routes->proxy_post;
       routes.post_completions            = models_routes->proxy_post;
       routes.post_completions_oai        = models_routes->proxy_post;
       routes.post_chat_completions       = models_routes->proxy_post;
       routes.post_control                = models_routes->proxy_post;
       routes.post_responses_oai          = models_routes->proxy_post;
       routes.post_transcriptions_oai     = models_routes->proxy_post;
       routes.post_anthropic_messages     = models_routes->proxy_post;
       routes.post_anthropic_count_tokens = models_routes->proxy_post;
       routes.post_infill                 = models_routes->proxy_post;
       routes.post_embeddings             = models_routes->proxy_post;
       routes.post_embeddings_oai         = models_routes->proxy_post;
       routes.post_rerank                 = models_routes->proxy_post;
       routes.post_tokenize               = models_routes->proxy_post;
       routes.post_detokenize             = models_routes->proxy_post;
       routes.post_apply_template         = models_routes->proxy_post;
       routes.post_chat_completions_tok   = models_routes->proxy_post;
       routes.post_responses_tok_oai      = models_routes->proxy_post;
       routes.get_lora_adapters           = models_routes->proxy_get;
       routes.post_lora_adapters          = models_routes->proxy_post;
       routes.get_slots                   = models_routes->proxy_get;
       routes.post_slots                  = models_routes->proxy_post;

       // custom routes for router
       routes.get_props                   = models_routes->get_router_props;
       routes.get_models                  = models_routes->get_router_models;

       ctx_http.post("/models",               ex_wrapper(models_routes->post_router_models));
       ctx_http.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
       ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
       ctx_http.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
       ctx_http.del ("/models",               ex_wrapper(models_routes->del_router_models));
   }

之后才是真正的路由表注册。数据面路由几乎一眼就能对上 OpenAI/Anthropic 的协议路径：

.. code-block:: cpp
   :caption: tools/server/server.cpp:246-271（节选）

   ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
   ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
   ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
   ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
   ctx_http.post("/props",                    ex_wrapper(routes.post_props));
   ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
   ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
   ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
   ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
   ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
   ctx_http.post("/chat/completions",         ex_wrapper(routes.post_chat_completions));
   ctx_http.post("/v1/chat/completions",      ex_wrapper(routes.post_chat_completions));
   ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
   ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
   ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
   ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
   ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
   ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
   ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
   ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
   ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
   ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
   ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
   ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
   ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
   ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));

路由表里还挂着 ``/tokenize`` 、 ``/detokenize`` 、 ``/apply-template`` 、 ``/slots`` 、LoRA 热插拔以及
可恢复流等接口。它们有一个共同点：所有处理函数的签名都是"接收 ``server_http_req`` ，返回一个响应或
响应流"，没有任何一个直接在 HTTP 线程里调用 ``llama_decode`` 。所有真正落到模型上的计算，都被转换成
另一种对象—— ``server_task`` 。

启动顺序也呼应了"先接客、后上菜"的思路：

.. code-block:: cpp
   :caption: tools/server/server.cpp:463-487, 544-545（节选）

   // start the HTTP server before loading the model to be able to serve /health requests
   if (!ctx_http.start()) {
       clean_up();
       SRV_ERR("%s", "exiting due to HTTP server error\n");
       return 1;
   }
   ...
   if (!ctx_server.load_model(params)) {
       clean_up();
       if (ctx_http.thread.joinable()) {
           ctx_http.thread.join();
       }
       SRV_ERR("%s", "exiting due to model loading error\n");
       return 1;
   }

   routes.update_meta(ctx_server);
   ctx_http.is_ready.store(true);
   ...
   // this call blocks the main thread until queue_tasks.terminate() is called
   ctx_server.start_loop();

HTTP 服务先起来，这样模型加载期间 ``/health`` 还能返回"加载中"；模型就绪后再把 ``is_ready`` 置真，
主线程进入阻塞的调度循环。针对这些开关， ``common/arg.cpp`` 按代码组织顺序定义了完整的参数：

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - 参数
     - 源码位置
     - 作用
   * - ``--host`` / ``--port``
     - ``common/arg.cpp:3336-3348``
     - 绑定地址与端口，默认 127.0.0.1 / 8080
   * - ``--parallel`` / ``--cont-batching``
     - ``common/arg.cpp:2541-2573``
     - 并发槽位数与是否开启连续批处理
   * - ``--embedding`` / ``--rerank``
     - ``common/arg.cpp:3490-3503``
     - 切换为向量接口与重排接口
   * - ``--api-key``
     - ``common/arg.cpp:3505-3512``
     - 简单鉴权，逗号分隔可配多个 key
   * - ``--models-dir`` / ``--models-preset`` / ``--models-max``
     - ``common/arg.cpp:3651-3678``
     - router 模式的模型来源、预设文件与常驻上限

顺带一提，默认端口在可预见的版本里会变化： ``server.cpp`` 发现监听地址以 ``:8080`` 结尾时会打印一条
迁移到 ``:9931`` 的警告（ ``tools/server/server.cpp:519-522`` ），所以自动化脚本最好显式指定端口。

HTTP 层为什么不直接解码
=======================

来看 HTTP 层的线程模型。 ``server_http`` 用 ``cpp-httplib`` 起服务，中间件按"先校验状态、再校验 API key"
的顺序挂在 pre-routing 阶段：

.. code-block:: cpp
   :caption: tools/server/server-http.cpp:276-320（节选）

   // register server middlewares
   srv->set_pre_routing_handler([&params, middleware_validate_api_key, middleware_server_state](const httplib::Request & req, httplib::Response & res) {
       if (params.cors_credentials && params.cors_origins == "*") {
           // special case: echo back the Origin header to allow any origin to access the server with credentials
           res.set_header("Access-Control-Allow-Origin", req.get_header_value("Origin"));
       } else if (params.cors_origins == "localhost") {
           ...
       } else {
           res.set_header("Access-Control-Allow-Origin", params.cors_origins);
       }
       // If this is OPTIONS request, skip validation because browsers don't include Authorization header
       if (req.method == "OPTIONS") {
           ...
           return httplib::Server::HandlerResponse::Handled; // skip further processing
       }
       if (!middleware_server_state(req, res)) {
           return httplib::Server::HandlerResponse::Handled;
       }
       if (!middleware_validate_api_key(req, res)) {
           return httplib::Server::HandlerResponse::Handled;
       }
       return httplib::Server::HandlerResponse::Unhandled;
   });

   auto n_threads_http = params.n_threads_http;
   if (n_threads_http < 1) {
       // +4 threads for monitoring, health and some threads reserved for MCP and other tasks in the future
       n_threads_http = std::max(params.n_parallel + 4, static_cast<int32_t>(std::thread::hardware_concurrency() - 1));
   }
   SRV_TRC("using %d threads for HTTP server\n", n_threads_http);
   srv->new_task_queue = [n_threads_http] {
       const auto max_threads = static_cast<size_t>(n_threads_http + 1024);
       return new httplib::ThreadPool(n_threads_http, max_threads);
   };

``middleware_validate_api_key`` 对 ``/health`` 与 ``/v1/health`` 放行（见 ``server-http.cpp:195-215`` 的公开
端点集合），其余路径从 ``Authorization: Bearer ...`` 或 Anthropic 风格的 ``X-Api-Key`` 里取 key 比对。
线程池默认按 ``max(n_parallel + 4, 核数 - 1)`` 开固定线程，接几十个并发连接毫无压力。

那为什么不让这些线程各自去调用 ``llama_decode`` ？

原因在之前章节已经反复出现： ``llama_decode`` 不是无状态的纯函数，它读写同一份 KV Cache、同一套
计算缓冲区、同一批后端队列，而且一次批处理里的多个序列必须一起走完同一个计算图。如果让 N 个
HTTP 线程直接并发调用，要么得给每次调用加一把覆盖整个解码的全局大锁——并发退化成串行；要么就得
处理复杂的锁粒度与 KV 槽位竞争。llama.cpp 选择的是更简单也更有扩展性的方案： **单线程调度 +
槽位复用**。HTTP 线程只负责把请求"翻译"成任务、塞进队列，再挂在那里等结果；唯一的推理线程按
槽位拼 batch、解码、把 token 分发给对应的等待者。

这条路径上的三个角色分别是 ``server_task`` 、 ``server_queue`` 和 ``server_slot`` 。

任务、队列与响应
================

任务对象用枚举区分了十四种类型，涵盖了对话、向量、重排、取消、控制、指标、槽位存取和 LoRA 热更新：

.. code-block:: cpp
   :caption: tools/server/server-task.h:15-30（节选）

   enum server_task_type {
       SERVER_TASK_TYPE_COMPLETION,
       SERVER_TASK_TYPE_EMBEDDING,
       SERVER_TASK_TYPE_RERANK,
       SERVER_TASK_TYPE_INFILL,
       SERVER_TASK_TYPE_CANCEL,
       SERVER_TASK_TYPE_CONTROL,
       SERVER_TASK_TYPE_NEXT_RESPONSE,
       SERVER_TASK_TYPE_METRICS,
       SERVER_TASK_TYPE_SLOT_GET,
       SERVER_TASK_TYPE_SLOT_SAVE,
       SERVER_TASK_TYPE_SLOT_RESTORE,
       SERVER_TASK_TYPE_SLOT_ERASE,
       SERVER_TASK_TYPE_GET_LORA,
       SERVER_TASK_TYPE_SET_LORA,
   };

``server_task`` 本身只保存身份、所属槽位、任务参数和分词后的 token，采样参数与输出格式则统一放在
``task_params`` 里：

.. code-block:: cpp
   :caption: tools/server/server-task.h:136-176（节选）

   struct server_task {
       int id = -1; // to be filled by server_queue

       // TODO @ngxson : remove this field and implement a mapping task_id -> idx in the response_reader
       size_t index = 0; // used when there are multiple prompts (batch request)

       // used by SERVER_TASK_TYPE_CANCEL
       int id_target = -1;
       int id_slot   = -1;

       // used by parallel sampling (multiple completions from same prompt)
       int id_parent  = -1;
       // temporary store of child tasks for scheduling
       // note: accessing to elements is invalid after the task is moved to server_slot
       std::vector<server_task> child_tasks;

       // used by SERVER_TASK_TYPE_INFERENCE
       task_params   params;
       server_tokens tokens;

       // only used by CLI, this allow tokenizing CLI inputs on server side
       // we need this because mtmd_context and vocab are not accessible outside of server_context
       bool                    cli = false;
       std::string             cli_prompt;
       std::vector<raw_buffer> cli_files;

       server_task_type type;

       // used by SERVER_TASK_TYPE_SLOT_SAVE, SERVER_TASK_TYPE_SLOT_RESTORE, SERVER_TASK_TYPE_SLOT_ERASE
       struct slot_action {
           int id_slot;
           std::string filename;
           std::string filepath;
       };
       slot_action slot_action;

       // used by SERVER_TASK_TYPE_METRICS
       bool metrics_reset_bucket = false;

       // used by SERVER_TASK_TYPE_SET_LORA
       std::map<int, float> set_lora; // mapping adapter ID -> scale
   };

队列的设计围绕三个容器展开：主队列 ``queue_tasks`` 、等待槽位释放的延迟队列 ``queue_tasks_deferred`` ，
以及协作让出期间暂存被拒绝任务的 ``queue_tasks_unhandled`` 。它还挂了一组回调，把"新任务到达""槽位数据
就绪""睡眠状态变化"通知给调度器：

.. code-block:: cpp
   :caption: tools/server/server-queue.h:15-47, 52-66（节选）

   struct server_queue {
   private:
       int id = 0;
       bool running  = false;
       bool sleeping = false;
       bool req_stop_sleeping = false;
       int64_t time_last_task = 0;

       // queues
       std::deque<server_task> queue_tasks;
       std::deque<server_task> queue_tasks_deferred;
       // tasks declined while yielding, put back in queue_tasks once the yield is done
       // note: kept as a member so that cleanup_pending_task() can also reach them
       std::deque<server_task> queue_tasks_unhandled;

       std::mutex mutex_tasks;
       std::condition_variable condition_tasks;
       ...
       // callback functions
       std::function<bool(server_task &&, bool)> callback_new_task;
       std::function<void(void)>                 callback_update_slots;
       std::vector<std::function<void(bool)>>    callback_sleeping_state;

   public:
       ~server_queue() { worker_stop(); }

       // Add a new task to the end of the queue
       int post(server_task && task, bool front = false);

       // multi-task version of post()
       int post(std::vector<server_task> && tasks, bool front = false);

       // Add a new task, but defer until one slot is available
       void defer(server_task && task);

       // Get the next id for creating a new task
       int get_new_id();

       // Call when the state of one slot is changed, it will move one task from deferred to main queue
       // prioritize tasks that use the specified slot (otherwise, pop the first deferred task)
       void pop_deferred_task(int id_slot);
       ...
   };

调度线程的主循环在 ``server-queue.cpp`` 里，逻辑非常直白：取出新任务、更新槽位、等待下一轮。它还会在
长时间没有任务时进入 sleeping 状态，通过 ``callback_sleeping_state`` 通知上层，并阻塞在条件变量上
直到有新任务唤醒：

.. code-block:: cpp
   :caption: tools/server/server-queue.cpp:278-317（节选）

   void server_queue::start_loop(int64_t idle_sleep_ms) {
       running = true;
       time_last_task = ggml_time_ms();

       // spawn the worker thread used by yield_to_queue()
       GGML_ASSERT(!worker.thread.joinable() && "start_loop() is already running");
       worker.stop     = false;
       worker.busy     = false;
       worker.yielding = false;
       worker.thread = std::thread([this]() { worker_loop(); });

       constexpr auto max_wait_time = std::chrono::seconds(1);
       auto should_sleep = [&]() -> bool {
           // caller must hold mutex_tasks
           if (idle_sleep_ms < 0) {
               return false;
           }
           int64_t now = ggml_time_ms();
           return (now - time_last_task) >= idle_sleep_ms;
       };

       while (true) {
           QUE_DBG("%s", "processing new tasks\n");
           if (process_new_tasks(false)) {
               break; // terminate
           }

           // all tasks in the current loop is processed, slots data is now ready
           QUE_DBG("%s", "update slots\n");

           // this will run the main inference process for all slots
           const int64_t t_update_slots = ggml_time_ms();
           callback_update_slots();
           {
               // update_slots() may take a while to finish, we need to make sure it's not counted as idle
               // shift instead of reset, so that non-task_resets_idle_timer tasks do not delay the sleep
               std::unique_lock<std::mutex> lock(mutex_tasks);
               const int64_t now = ggml_time_ms();
               time_last_task = std::min(now, time_last_task + (now - t_update_slots));
           }
   ...

后面的代码在内层循环里检查 ``should_sleep()`` ，满足条件就置 ``sleeping = true`` 并逐个回调
``callback_sleeping_state`` ，退出睡眠时按相反顺序回调（ ``server-queue.cpp:320-352`` ）。这套机制配合
router 子进程，让空闲模型可以安静地挂着甚至被卸载，把显存让给新的请求。

槽位：把并发塞进一个 batch
==========================

单线程调度决定了并发模型：既然只有一个线程推进推理，那"同时服务 4 个用户"的实现方式就只能是
一次解码里同时推进 4 条序列。每条序列被抽象成一个 ``server_slot`` ，它持有属于这条序列的上下文指针、
任务副本、生成状态、采样与投机解码状态，以及一个槽位级的状态枚举：

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:239-297（节选）

   struct server_slot {
       int id;

       llama_context * ctx_tgt = nullptr;
       llama_context * ctx_dft = nullptr;

       common_memory mem;

       // multimodal
       mtmd_context * mctx = nullptr;
       mtmd::batch_ptr mbatch = nullptr;

       // speculative decoding
       common_speculative * spec;

       llama_tokens spec_draft;
       llama_tokens spec_prompt;
       ...
       std::unique_ptr<const server_task> task;
       std::unique_ptr<const server_task> task_prev; // used for debugging

       // used to determine the slot that has been used the longest
       int64_t t_last_used = -1;

       // generation props
       int32_t n_ctx   = 0;  // context size per slot
       int32_t n_keep  = 0;
       int32_t i_batch = -1;

       // effective generation limit for the current task, -1 means unlimited
       int32_t n_predict_max = -1;

       size_t last_nl_pos = 0;

       std::string  generated_text;
       std::string  debug_generated_text;
       llama_tokens generated_tokens;
       size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

       std::vector<completion_token_output> generated_token_probs;

       bool has_next_token = true;
       bool has_new_line   = false;
       bool truncated      = false;

       stop_type stop;

       std::string stopping_word;

       // state
       slot_state state = SLOT_STATE_IDLE;

       server_prompt prompt;
   ...

上下文初始化时，``n_parallel`` 个槽位被创建出来，每个槽位的 ``id`` 直接充当 ``llama_seq_id`` 。开启
``--kv-unified`` 时所有槽位共享一个 KV 池，由调度器按实际长度动态分配；否则每个槽位预留固定容量的
KV 区域。调度线程每轮先扫描等待中的任务，用 ``get_available_slot`` 挑一个合适的槽位放进去：

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:1536-1583（节选）

   server_slot * get_available_slot(const server_task & task) {
       server_slot * ret = nullptr;

       bool update_cache = false;

       // if a specific slot is requested, use it (still goes through cache update logic below)
       if (task.id_slot != -1) {
           ret = get_slot_by_id(task.id_slot);
           if (ret) {
               SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
           }
       }

       // find the slot that has at least n% prompt similarity
       if (slot_prompt_similarity != 0.0f) {
           float f_sim_best = 0;

           for (server_slot & slot : slots) {
               if (task.id_slot != -1 && slot.id != task.id_slot) {
                   continue;
               }

               // skip the slot if it is not available
               if (slot.is_processing()) {
                   SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                   continue;
               }

               const auto & tokens = slot.prompt.tokens;

               // skip the slot if it does not contains cached tokens
               if (tokens.empty()) {
                   SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                   continue;
               }

               // fraction of the Longest Common Prefix length with respect to the input prompt length
               const size_t lcp_len = tokens.get_common_prefix(task.tokens);
               const float f_sim_cur = float(lcp_len) / task.tokens.size();

               SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

               // select the current slot if the criteria match
               if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                   f_sim_best = f_sim_cur;

                   ret = &slot;
               }
           }

这一段是"多轮对话为什么快"的秘密所在。新请求的 prompt 和某个空闲槽位里残留的上下文如果有足够长的
公共前缀（LCP），就直接复用那个槽位的 KV，只对新增的 token 做 prefill，而不是从头再算一遍。
如果相似度不够但槽位其他条件合适，还会把旧上下文存进 prompt cache 以便之后恢复。这是第 6 章
KV Cache 机制在服务层的自然延伸。

槽位就绪后，调度器把多个槽位的待处理 token 拼成一个批次，交给统一的解码函数。解码函数在调用
``llama_decode`` 前还要做一个特殊动作：通过 ``queue_tasks.yield_to_queue`` 把控制权临时让给队列，
这样解码期间到达的指标/控制类任务仍能被处理：

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:3618-3659（节选）

   // returns true = success ; false = retry with smaller batch size
   // throw std::runtime_error on fatal error
   bool decode(int32_t & n_batch, int32_t off, llama_batch & batch_view) {
       SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

       metrics_pre_decode();

       if (batch.size() == 0) {
           SRV_WRN("%s", "no tokens to decode\n");

           if (++n_empty_consecutive > 3) {
               GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
           }

           return true; // nothing to decode
       } else {
           n_empty_consecutive = 0;
       }
       ...
       bool has_output = false;
       for (int i = off; i < off + batch_view.n_tokens; ++i) {
           has_output |= batch.tokens[i].output;
       }

       // yield to the queue, so we can still handle metrics tasks while decoding
       // note: the sync is done here too, so that the wait is also covered by the yield
       int ret = 0;
       queue_tasks.yield_to_queue([&]() {
           ret = llama_decode(ctx_tgt, batch_view);
           if (ret == 0 && has_output) {
               llama_synchronize(ctx_tgt);
           }
       });

真正把不同槽位的 token 拼到同一个 batch 里的逻辑在 ``update_slots`` 与 ``pre_decode`` 中。调度器
每轮遍历所有正在处理的槽位：处于 prefill 阶段的槽位贡献一段 prompt token，处于 decode 阶段的槽位
贡献刚采样出的 1 个 token，合起来就是一个连续批处理（continuous batching）的 batch。这个 batch
一次解码后：

- 每个槽位拿到属于自己的 logits，独立执行第 7 章讲过的那套采样器链；
- 采样出的 token 通过 ``send_partial_response`` 立刻推给等待中的 HTTP 响应流；
- 生成结束的槽位调用 ``send_final_response`` ，把 ``usage`` 、 ``timings`` 与汇总文本一起返回。

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:2035-2046, 2078-2098（节选）

   void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
       auto res = std::make_unique<server_task_result_cmpl_partial>();

       res->id    = slot.task->id;
       res->index = slot.task->index;

       if (is_progress) {
           res->is_progress        = true;
           res->progress.total     = slot.task->n_tokens();
           res->progress.cache     = slot.stats.n_prompt_cached;
           res->progress.processed = slot.prompt.tokens.size();
           res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
       }
       if (is_begin) {
           res->is_begin = true;
       } else {
   ...
       void send_final_response(server_slot & slot) {
           auto res = std::make_unique<server_task_result_cmpl_final>();

           res->id      = slot.task->id;
           res->id_slot = slot.id;

           res->index = slot.task->index;

           // keep copy of last generated text for debugging purposes
           if (slots_debug) {
               slot.debug_generated_text = slot.generated_text;
           }

           // in stream mode, content and tokens are already in last partial chunk
           if (slot.task->params.stream) {
               res->content     = "";
               res->tokens      = llama_tokens{};
           } else {
               res->content     = std::move(slot.generated_text);
               res->tokens      = std::move(slot.generated_tokens);
           }

到这里可以回答开头那个困惑了： ``--parallel 4`` 不是开了 4 个推理线程，而是创建了 4 个槽位，
让一个批处理动态容纳最多 4 条序列。吞吐之所以提高，是因为 decode 阶段计算的是"每个序列一个
token"，矩阵乘里的权重读取可以喂给 4 条序列共享，GPU/CPU 的算力利用率更高；而延迟不会线性下降，
因为每轮仍然要算完 batch 中最长的 prefill。这与第 9 章"批量解码"里的分析完全一致。

OpenAI 兼容层：从 messages 到 prompt 与语法
===========================================

理解了槽位之后，再看请求是怎么被翻译成 ``llama_tokens`` 的。OpenAI 协议的入口在
``server-common.cpp`` 的 ``oaicompat_chat_params_parse`` ：

.. code-block:: cpp
   :caption: tools/server/server-common.cpp:1133-1152（节选）

   json oaicompat_chat_params_parse(
       json & body, /* openai api json semantics */
       const server_chat_params & opt,
       std::vector<raw_buffer> & out_files)
   {
       json llama_params;

       auto tools = json_value(body, "tools", json());
       auto has_tools = tools.is_array() && !tools.empty();
       auto stream = json_value(body, "stream", false);
       auto tool_choice = json_value(body, "tool_choice", std::string("auto"));

       if (!opt.use_jinja) {
           if (has_tools) {
               throw std::runtime_error("tools param requires --jinja flag");
           }
           if (tool_choice != "auto") {
               throw std::runtime_error("tool_choice param requires --jinja flag");
           }
       }

这里立刻能看出 ``--jinja`` 为什么重要：只有启用 Jinja 模板引擎，服务端才能把 ``messages`` 里的
角色、工具定义、推理强度等字段按模型自带的 chat template 渲染成正确的 prompt，并同时生成约束
工具调用格式的语法。渲染动作本身来自公共层：

.. code-block:: cpp
   :caption: tools/server/server-common.cpp:1334-1345（节选）

   inputs.force_pure_content = opt.force_pure_content;

   // Apply chat template to the list of messages
   auto chat_params = common_chat_templates_apply(opt.tmpls.get(), inputs);

   llama_params["chat_format"] = static_cast<int>(chat_params.format);
   llama_params["prompt"]      = chat_params.prompt;
   if (!chat_params.grammar.empty()) {
       llama_params["grammar"]      = chat_params.grammar;
       llama_params["grammar_type"] = std::string("tool_calls");
   }
   llama_params["grammar_lazy"] = chat_params.grammar_lazy;

结构化输出则走 JSON Schema 到 GBNF 的转换。服务端在解析请求参数时统一处理 ``json_schema`` 与
``grammar`` 两个字段：

.. code-block:: cpp
   :caption: tools/server/server-schema.cpp:251-281（节选）

   // handle both "json_schema" and "grammar"
   add((new field_json("json_schema"))
       ->add_alias("grammar")
       ->set_desc("Set a JSON schema (json_schema) or GBNF grammar string (grammar) for constrained generation. json_schema takes precedence if both are provided")
       ->set_handler([&](field_eval_context & ctx, const json & data) {
           auto & params = ctx.params;
           if (data.contains("json_schema") && !data.contains("grammar")) {
               try {
                   auto schema                  = json_value(data, "json_schema", json::object());
                   SRV_DBG("JSON schema: %s\n", schema.dump(2).c_str());
                   std::string grammar_str      = json_schema_to_grammar(schema);
                   SRV_DBG("Converted grammar: %s\n", grammar_str.c_str());
                   params.sampling.grammar      = {COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, std::move(grammar_str)};
               } catch (const std::exception & e) {
                   throw std::runtime_error(std::string("\"json_schema\": ") + e.what());
               }
           } else {
               std::string grammar_str = json_value(data, "grammar", std::string());
               if (!grammar_str.empty()) {
                   // grammar_type key is set by the server when converting chat template grammars
                   std::string grammar_type = json_value(data, "grammar_type", std::string());
                   if (grammar_type == "tool_calls") {
                       params.sampling.grammar = {COMMON_GRAMMAR_TYPE_TOOL_CALLS, std::move(grammar_str)};
                   } else {
                       // explicit grammar from the user (API field "grammar")
                       params.sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, std::move(grammar_str)};
                   }
                   SRV_DBG("Grammar (%s): %s\n", grammar_type.c_str(), common_grammar_value(params.sampling.grammar).c_str());
               }
           }
       }));

也就是说，用户写的 ``response_format: {"type": "json_schema", ...}`` 最后会变成第 7 章讲过的
GBNF 语法约束，在采样时把非法 token 的概率置零。整条链路没有一个环节是"客户端库的魔法"，全是
可追踪的 C++ 结构变换。

对于流式请求，路由处理函数返回的并不是完整响应，而是一个按块读取的响应流，服务端每采样出一个
token 就往外写一次 SSE 数据； ``/v1/chat/completions/control`` 则针对可恢复流（resumable stream），
允许客户端断线后从上次的 chunk 继续拉取。除了这两条主路由，服务端目前还实现了这些接口：

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - 路由
     - 说明
   * - ``/v1/chat/completions``
     - OpenAI 风格对话接口，支持流式、工具调用、JSON Schema
   * - ``/v1/completions`` / ``/completion``
     - 原始补全接口，直接接受 prompt token 或文本
   * - ``/v1/responses``
     - OpenAI Responses API 兼容实现
   * - ``/v1/messages``
     - Anthropic Messages API 兼容实现，便于接入 Claude 风格客户端
   * - ``/v1/embeddings`` / ``/v1/rerank``
     - 向量与重排接口，需要 ``--embedding`` / ``--rerank``
   * - ``/v1/audio/transcriptions``
     - 多模态音频转写接口，需要多模态投影模型
   * - ``/tokenize`` / ``/detokenize`` / ``/apply-template``
     - 分词、反分词与模板调试接口
   * - ``/health`` / ``/props`` / ``/models`` / ``/slots`` / ``/metrics``
     - 健康检查、模型属性、模型列表、槽位状态与 Prometheus 指标

Embedding 与 rerank：当模型不生成 token
=======================================

对话接口之外，llama.cpp 也常被当作本地向量模型来用。这时候服务端的计算路径完全不同：没有逐 token
采样，也没有 streaming，而是把整段文本编码成一组浮点向量。路由处理函数先做能力检查，再交给统一的
``handle_embeddings_impl`` ：

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:5112-5125, 5363-5373（节选）

   this->post_embeddings = [this](const server_http_req & req) {
       return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
   };

   this->post_embeddings_oai = [this](const server_http_req & req) {
       return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
   };

   this->post_rerank = [this](const server_http_req & req) {
       auto res = create_response();
       if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
           res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
           return res;
       }
   ...
   std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
       auto res = create_response();
       if (!params.embedding) {
           res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
           return res;
       }

       if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
           res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
           return res;
       }

槽位计算完成后，结果由 ``send_embedding`` 与 ``send_rerank`` 写回响应队列。前者根据 pooling 类型
选择按序列取向量还是逐 token 取向量，并在有池化时做归一化：

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:2141-2184（节选）

   void send_embedding(const server_slot & slot, const llama_batch & batch) {
       auto res = std::make_unique<server_task_result_embd>();
       res->id        = slot.task->id;
       res->index     = slot.task->index;
       res->n_tokens  = slot.task->n_tokens();
       res->res_type  = slot.task->params.res_type;

       const int n_embd_out = llama_model_n_embd_out(model_tgt);

       std::vector<float> embd_res(n_embd_out, 0.0f);

       for (int i = 0; i < batch.n_tokens; ++i) {
           if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
               continue;
           }

           const float * embd = nullptr;
           if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
               embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
           } else {
               embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.seq_id[i][0]);
           }

           if (embd == nullptr) {
               SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

               res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
               continue;
           }

           // normalize only when there is pooling
           if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
               common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
               res->embedding.push_back(embd_res);
               break;
           }

           res->embedding.emplace_back(embd, embd + n_embd_out);
       }

       SLT_DBG(slot, "%s", "sending embeddings\n");

       queue_results.send(std::move(res));
   }

重排则是把模型输出的第一个分量当作相关性分数：

.. code-block:: cpp
   :caption: tools/server/server-context.cpp:2186-2215（节选）

   void send_rerank(const server_slot & slot, const llama_batch & batch) {
       auto res = std::make_unique<server_task_result_rerank>();
       res->id       = slot.task->id;
       res->index    = slot.task->index;
       res->n_tokens = slot.task->n_tokens();

       for (int i = 0; i < batch.n_tokens; ++i) {
           if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
               continue;
           }

           const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.seq_id[i][0]);
           if (embd == NULL) {
               embd = llama_get_embeddings_ith(ctx_tgt, i);
           }

           if (embd == NULL) {
               SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

               res->score = -1e6;
               continue;
           }

           res->score = embd[0];
       }

       SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

       queue_results.send(std::move(res));
   }

这里需要记住两个容易踩的坑。第一，embedding 模型要一次性处理整段输入，不能像生成模型那样把 batch
拆成多个 micro-batch 逐次推进，所以 ``server.cpp`` 在启动时强制要求 ``n_batch >= n_ubatch`` 并把
``n_batch`` 调整到 ``n_ubatch``；第二，rerank 依赖模型 GGUF 元数据里声明的 rank pooling，启动时
必须给 ``--rerank`` （它同时打开 ``embedding`` 并把 ``pooling_type`` 设为 ``LLAMA_POOLING_TYPE_RANK`` ），
否则接口会直接返回 501 风格的“不支持”错误。这是第 5 章 pool 元数据在服务层的直接体现。

多模型：router 模式
===================

到目前为止讨论的都是"一个进程加载一个模型"。但当机器上有十几个 GGUF 模型、显存又只够放一两个时，
每次换模型都重启服务显然不可行。llama.cpp 的解法是让 ``llama-server`` 本身可以不做模型加载——也就是
前面看到的 ``is_router_server`` 分支，进入 router 模式。

router 的模型状态机定义在 ``server-models.h`` ：

.. code-block:: cpp
   :caption: tools/server/server-models.h:30-38（节选）

   enum server_model_status {
       // TODO: also add downloading state when the logic is added
       SERVER_MODEL_STATUS_DOWNLOADING,
       SERVER_MODEL_STATUS_DOWNLOADED,
       SERVER_MODEL_STATUS_UNLOADED,
       SERVER_MODEL_STATUS_LOADING,
       SERVER_MODEL_STATUS_LOADED,
       SERVER_MODEL_STATUS_SLEEPING
   };

每个模型对应一条元数据记录，记录它来自哪个来源、运行在哪个子进程端口、状态与最近使用时间：

.. code-block:: cpp
   :caption: tools/server/server-models.h:72-96（节选）

   struct server_model_meta {
       server_model_source source = SERVER_MODEL_SOURCE_CACHE;
       common_preset preset;
       std::string name;
       std::set<std::string> aliases; // additional names that resolve to this model
       std::set<std::string> tags;    // informational tags, not used for routing
       int port = 0;
       server_model_status status = SERVER_MODEL_STATUS_UNLOADED;
       int64_t last_used = 0; // for LRU unloading
       std::vector<std::string> args; // args passed to the model instance, will be populated by render_args()
       json loaded_info; // info to be reflected via /v1/models endpoint ; if in DOWNLOADING state, it should contain download progress info
       json progress; // reflect load or download progress info, if any
       int exit_code = 0; // exit code of the model instance process (only valid if status == FAILED)
       int stop_timeout = 0; // seconds to wait before force-killing the model instance during shutdown
       mtmd_caps multimodal; // multimodal capabilities
       bool hidden = false; // hidden from GET /models, but still accept if requested

       bool is_ready() const {
           return status == SERVER_MODEL_STATUS_LOADED;
       }

       bool is_running() const {
           return status == SERVER_MODEL_STATUS_LOADED || status == SERVER_MODEL_STATUS_LOADING || status == SERVER_MODEL_STATUS_SLEEPING;
       }

路由器本身并不加载权重，它只负责按需拉起子进程、转发 HTTP 请求、在容量不够时挑一个最久未用的模型
卸载。构造函数把可执行文件路径找出来，初始化预设上下文与 LRU 调度器，然后扫描模型：

.. code-block:: cpp
   :caption: tools/server/server-models.cpp:407-428, 504-521（节选）

   server_models::server_models(
           const common_params & params,
           int argc,
           char ** argv)
               : ctx_preset(LLAMA_EXAMPLE_SERVER),
                 base_params(params),
                 base_env(get_environment()),
                 base_preset(ctx_preset.load_from_args(argc, argv)),
                 sched(std::make_unique<server_lru_sched>(*this)) {
       // clean up base preset
       unset_reserved_args(base_preset, true);
       // set binary path
       try {
           bin_path = get_server_exec_path().string();
       } catch (const std::exception & e) {
           bin_path = argv[0];
           LOG_WRN("failed to get server executable path: %s\n", e.what());
           LOG_WRN("using original argv[0] as fallback: %s\n", argv[0]);
       }
       load_models();
       debug_fake_timing = !common_get_env("LLAMA_SERVER_DEBUG_FAKE_TIMING").empty();
   }
   ...
   void server_models::load_models() {
       // Phase 1: load presets from all sources - pure I/O, no lock needed
       // 1. cached models
       common_presets cached_models = ctx_preset.load_from_cache();
       SRV_INF("Loaded %zu cached model presets\n", cached_models.size());
       // 2. local models from --models-dir
       common_presets local_models;
       if (!base_params.models_dir.empty()) {
           local_models = ctx_preset.load_from_models_dir(base_params.models_dir);
           SRV_INF("Loaded %zu local model presets from %s\n", local_models.size(), base_params.models_dir.c_str());
       }
       // 3. custom-path models from presets
       common_preset global = {};
       common_presets custom_presets = {};
       if (!base_params.models_preset.empty()) {
           custom_presets = ctx_preset.load_from_ini(base_params.models_preset, global);
           SRV_INF("Loaded %zu custom model presets from %s\n", custom_presets.size(), base_params.models_preset.c_str());
       }

模型来源因此有三种：内置 Hugging Face 缓存扫描、``--models-dir`` 目录扫描、``--models-preset`` 指定的
INI 预设文件。同名的模型会按优先级覆盖（代码注释说明本地目录优先于缓存）。

当客户端请求的 JSON 里 ``model`` 字段指向一个尚未加载的名字时，路由会先调用 ``ensure_model_ready`` ：

.. code-block:: cpp
   :caption: tools/server/server-models.cpp:1369-1400（节选）

   bool server_models::ensure_model_ready(const std::string & name, const std::function<bool()> & should_stop) {
       auto meta = get_meta(name);
       if (!meta.has_value()) {
           throw std::runtime_error("model name=" + name + " is not found");
       }
       if (meta->is_ready()) {
           return false; // ready for taking requests
       }
       if (meta->status == SERVER_MODEL_STATUS_SLEEPING) {
           return false; // child is sleeping but still running; new request will wake it up
       }

       bool queued   = false;
       bool did_load = false;
       std::string victim;
       {
           std::unique_lock<std::mutex> lk(mutex);
           auto it = mapping.find(name);
           if (it != mapping.end() && it->second.meta.status == SERVER_MODEL_STATUS_UNLOADED) {
               bool has_capacity = sched->has_capacity(lk);
               if (has_capacity && sched->queue_empty(lk)) {
                   lk.unlock();
                   SRV_INF("model name=%s is not loaded, loading...\n", name.c_str());
                   load(name);
                   did_load = true;
               } else {
                   // also queue when a slot looks free but others wait already, else they starve
                   sched->join(lk, name);
                   queued = true;
                   if (!has_capacity) {
                       // an idle model may sit here right now, do not wait for a request to end
                       victim = sched->pick_victim(lk, name);
                   }
               }
           }
       }
   ...

这段代码已经把 router 的核心竞争关系写清楚了：并发请求不同模型时，需要排队等容量；容量不足时
按调度器策略挑一个"受害者"卸载。 ``load`` 内部还会用 ``unload_lru`` 先腾出位置，并在互斥锁内二次
检查 ``models_max`` 限制，避免多个线程同时看到空位而一起加载超限（ ``server-models.cpp:968-1005`` ）。

两个关联请求要的是同一个模型时，它们会通过 ``join`` 共享同一个等待条目，一次加载就能把所有等待者
一起唤醒（ ``server-models.cpp:100-125`` ）。模型真正就绪后，请求通过 ``proxy_request`` 被原样转发到
子进程的端口：

.. code-block:: cpp
   :caption: tools/server/server-models.cpp:1490-1520（节选）

   server_http_res_ptr server_models::proxy_request(const server_http_req & req, const std::string & method, const std::string & name, bool update_last_used, bool detached) {
       auto meta = get_meta(name);
       if (!meta.has_value()) {
           throw std::runtime_error("model name=" + name + " is not found");
       }
       if (!meta->is_running()) {
           throw std::invalid_argument("model name=" + name + " is not running");
       }
       {
           std::unique_lock<std::mutex> lk(mutex);
           if (update_last_used) {
               mapping[name].meta.last_used = ggml_time_ms();
           }
           mapping[name].req_count++;
       }
       if (debug_fake_timing) {
           // sleep after req_count++, so the model counts as busy while we wait here
           std::this_thread::sleep_for(std::chrono::seconds(2));
       }
       SRV_INF("proxying request to model %s on port %d\n", name.c_str(), meta->port);
       std::string proxy_path = req.path;
       if (!req.query_string.empty()) {
           proxy_path += '?' + req.query_string;
       }
       auto proxy = std::make_unique<server_http_proxy>(
               method,
               "http",
               CHILD_ADDR,
               meta->port,
               proxy_path,
               req.headers,
   ...

子进程这边仍然是前面讲的那个 ``llama-server`` ，只是由 router 用参数重新拉起一个
``llama-server -m ...`` ，监听在内部端口上。父进程通过子进程的 HTTP 接口转发请求并读取响应流，
同时跟踪子进程的启动、就绪与退出状态。注意代理请求的清理回调：当某个模型的在途请求计数归零时，
会调用 ``sched->on_model_idle(name)`` ，通知调度器这个模型已经空闲，可以参与后续的 LRU 淘汰或睡眠
决策。

启动 router 不需要任何模型参数，给一个模型目录并限制常驻数量即可：

.. code-block:: bash

   # 启动一个多模型路由器
   llama-server --models-dir ~/models --models-max 2

   # 客户端照常指定 model 名称，router 自动加载并转发
   curl http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model": "qwen2.5-7b-instruct", "messages": [...]}'

除了数据面转发，router 还暴露了模型管理接口（ ``/models`` 的 GET/POST/DELETE、 ``/models/load`` 、
``/models/unload`` 、 ``/models/sse`` ），让上层调度系统能主动控制常驻集合。 ``--models-max`` 限制同时
居留的模型数量，0 表示不限制； ``--models-autoload`` 默认为真，表示请求某个未加载模型时自动拉起，
关掉它就变成只能由管理接口显式加载。

可观测性与运维接口
==================

一个长期运行的服务离不开状态观测。 ``llama-server`` 把最常用的几类信息直接做成了路由：

- ``/health`` 检查模型是否已就绪、是否在睡眠，且不要求 API key，适合做容器探针；
- ``/props`` 返回上下文长度、模型路径、BOS/EOS token、chat template 等运行期属性；
- ``/slots`` 列出每个槽位的当前状态、已处理 token 数、缓存命中情况，调试并发问题时最直观；
- ``/metrics`` 输出 Prometheus 格式的计数与直方图，包括请求数、token 数、处理耗时；
- ``/tokenize`` 与 ``/detokenize`` 在不触达模型权重的条件下单独调用分词器，排查模板问题很方便。

槽位之间的状态还可以通过 ``--slot-save-path`` 落盘保存与恢复：任务类型里的
``SERVER_TASK_TYPE_SLOT_SAVE`` 、 ``SERVER_TASK_TYPE_SLOT_RESTORE`` 与 ``SERVER_TASK_TYPE_SLOT_ERASE``
对应 ``/slots/:id_slot`` 的不同操作，把某个槽位的 KV Cache 序列化到磁盘，下次同一个 ``id_slot``
的请求可以直接恢复上下文，跳过整段 prefill。这本质上就是把第 6 章的 KV Cache 做成了服务端的
持久化能力。

安全方面，内置鉴权故意做得很轻： ``--api-key`` 只是把一组 Bearer token 交给中间件，对每个请求
做一次字符串校验，解析时兼容 ``X-Api-Key`` 头；同时，当 CORS 配成允许所有来源且没有设置 API key 时，
服务端会在启动时打印一条显眼的安全警告（ ``tools/server/server.cpp:322-327`` ）。更复杂的鉴权、限流与租户隔离
通常交给反向代理或上层网关。这也符合 llama.cpp 的定位——它提供的是推理引擎和足够好用的参考服务端，
而不是完整的生产级 API 网关。

小结
====

这一节从一个 ``curl`` 请求出发，串起了 ``llama-server`` 的完整内部结构：HTTP 层只用线程池负责
收发与协议翻译，真正的计算被集中到单线程调度器；请求被封装成 ``server_task`` 进入队列，由调度器
分配 ``server_slot`` ，多个槽位的 token 拼成一个批次统一 ``llama_decode`` ，结果再按槽位分流回
各自的响应流；OpenAI 兼容层借助 Jinja 模板与 JSON Schema→GBNF 把对话协议变成 prompt 和语法约束；
Embedding/rerank 复用同一套槽位框架但走整段编码路径；而 router 模式用"子进程 + HTTP 代理 + LRU
淘汰"把单模型服务扩展成了多模型托管平台。

但这些能力并不是只能通过 HTTP 使用。很多时候我们只想在终端里跑一次推理、查看一个 GGUF 的元数据、
或者把模型量化一下——这些场景对应的是另一组轻量的命令行工具。下一节就走进 ``tools/`` 目录，看看
``llama-cli`` 与它的伙伴们是如何共享 ``common/`` 这一层基础设施的。
