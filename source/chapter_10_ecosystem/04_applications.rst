.. _chapter-10-applications:

==================
典型应用
==================

.. note::

   本节学习目标：

   - 把前面几节的 server、CLI 与 C API 知识组装成四类可落地的应用：本地聊天、RAG 检索、多模态问答与边缘部署；
   - 读懂仓库自带的 ``examples/retrieval`` 与 ``examples/server_embd.py`` ，掌握嵌入检索的最小实现与常见工程参数；
   - 理解 ``libmtmd`` 多模态扩展的工作原理，会用命令行或 llama-server 跑通图文/语音问答；
   - 说清 Ollama 与 llama.cpp 的关系与差异，理解上层产品如何基于同一推理内核形成自己的产品形态。

工具链本身并不会凭空产生价值，真正让 llama.cpp 被广泛采用的是它支撑起来的应用形态：一台笔记本上的私人
聊天助手、企业内网里的文档问答、手机上的离线翻译与视觉问答、以及 Ollama 这样的模型运行平台。本节不再引入新
的底层机制，而是看这些应用如何把前文讲过的能力拼装起来。

本地聊天：三种打开方式
======================

最直接的本地聊天就是让 ``llama-server`` 常驻，再用任意 OpenAI 兼容客户端接入。这种方式的好处是模型只加载
一次，多个客户端（浏览器、编辑器插件、脚本）共享同一份权重与 KV Cache。启动命令与第 10.1 节一致：

.. code-block:: bash
   :caption: 本地聊天服务（示例）

   llama-server -m Qwen3-8B-Q4_K_M.gguf \
       --host 127.0.0.1 --port 8080 \
       -c 8192 --jinja --reasoning-budget 0

   # 流式聊天
   curl http://127.0.0.1:8080/v1/chat/completions \
       -H "Content-Type: application/json" \
       -d '{
         "model": "local",
         "messages": [{"role": "user", "content": "用三句话解释 KV Cache"}],
         "stream": true
       }'

返回的 SSE 流由每个 ``data:`` 行携带一个增量 delta，最后以 ``data: [DONE]`` 收尾；前文提到的 ``--jinja`` 决定
是否启用完整 Jinja 聊天模板，它是工具调用与结构化输出的前提（ ``tools/server/server-common.cpp:1133-1152`` ）。
如果同时要服务多个模型，可以用 router 模式只给一个入口，再通过 ``/models/load`` 与 ``/models/unload`` 动态
切换（第 10.1 节）。

第二种方式是 ``llama-cli`` 。它本身是一个内嵌 server 的终端客户端：默认启动一个本地 server 再通过 HTTP 与
它对话（ ``tools/cli/cli-context.cpp:99-132`` ）。第三种方式则出现在仓库较新的统一入口 ``llama`` 上：
``app/llama.cpp`` 把常用功能收拢成子命令，``serve`` 对应 ``llama-server`` 、``cli`` 对应交互客户端、
``download`` 负责拉取模型、``quantize`` / ``bench`` 等工具作为隐藏子命令保留：

.. code-block:: cpp
   :caption: app/llama.cpp:64-78（节选）

   static const command cmds[] = {
       {"serve",         "HTTP API server",                                    {"server"},   false,         llama_server       },
       {"cli",           "Command-line interactive interface",                 {"client"},   false,         llama_cli          },
       {"update",        "Update llama to the latest release",                 {},           UPDATE_HIDDEN, llama_update       },
       {"download",      "Download a model",                                   {"get"},      false,         llama_download     },
       {"completion",    "Text completion",                                    {"complete"}, true,          llama_completion   },
       {"bench",         "Benchmark prompt processing and text generation",    {},           true,          llama_bench        },
       {"batched-bench", "Benchmark batched decoding performance",             {},           true,          llama_batched_bench},
       {"fit-params",    "Compute parameters to fit a model in device memory", {},           true,          llama_fit_params   },
       {"quantize",      "Quantize a model",                                   {},           true,          llama_quantize     },
       {"perplexity",    "Compute model perplexity and KL divergence",         {},           true,          llama_perplexity   },
       {"version",       "Show version",                                       {},           false,         version,           true },
       {"licenses",      "Show third-party licenses",                          {"credits"},  false,         licenses,          true },
       {"help",          "Show available commands",                            {},           false,         help,              true },
   };

对普通用户，这个入口降低了“记不住二进制名字”的负担；对工具链开发者，它也提示了项目的一个演进方向：
把 ``llama-server`` 、``llama-cli`` 等从并列的可执行文件收敛为统一命令的实现细节。

再看功能层面。为了让聊天更像“助手”，服务端近几年补齐了工具调用、结构化输出与 MCP 桥接。工具调用依赖
chat template 的 Jinja 渲染与 JSON Schema 到 GBNF 文法的转换（见 10.1 节的 ``server-schema.cpp`` ）；
``tools/server/README.md:357-370`` 还说明了内置工具与外部 MCP 服务的接入方式，仅支持 stdio 传输，
通过 ``--mcp-servers-config mcp.json`` 启动。这些能力把 llama-server 从“文本生成接口”推向了“本地智能体运行时”，
但背后的推理仍然是同一套采样与解码流程。

RAG：先检索，再生成
===================

检索增强生成（RAG，Retrieval-Augmented Generation）是本地大模型最实用的落地形态：把私有文档切块、向量化，
查询时只把最相关的若干片段塞进上下文，让模型基于证据回答。它的价值不仅是减少幻觉，更在于让一个 7B/8B 模型
就能回答它训练时从未见过的资料。

一条完整的 RAG 链路包含五个阶段：

.. list-table::
   :header-rows: 1
   :widths: 18 26 56

   * - 阶段
     - 对应能力
     - llama.cpp 中的落点
   * - 分块
     - 按长度与分隔符切分文档
     - ``examples/retrieval/retrieval.cpp:32-65`` 的 ``chunk_file``
   * - 嵌入
     - 把文本映射为向量
     - ``llama-embedding`` 、server 的 ``/embedding`` 或 ``/v1/embeddings``
   * - 索引
     - 保存向量与原文片段
     - 通常交给外部向量库；示例中直接用内存 ``std::vector``
   * - 召回
     - 按相似度排序取 Top-K
     - 余弦相似度 ``common_embd_similarity_cos`` （ ``retrieval.cpp:281`` ）
   * - 重排（可选）
     - 用交叉编码器精排
     - ``/reranking`` 或 ``/v1/rerank`` （ ``--embedding --pooling rank`` ）
   * - 生成
     - 把片段拼进提示词后聊天
     - ``/v1/chat/completions``

仓库里有两个非常适合对照阅读的最小实现。第一个是 C++ 的 ``examples/retrieval`` ：它把每个文档切成至少
``chunk_size`` 字符的块，把所有块批量送入嵌入模型，然后在一个交互循环里对查询做余弦相似度排序并打印 Top-K：

.. code-block:: cpp
   :caption: examples/retrieval/retrieval.cpp:277-290（节选）

           // compute cosine similarities
           {
               std::vector<std::pair<int, float>> similarities;
               for (int i = 0; i < n_chunks; i++) {
                   float sim = common_embd_similarity_cos(chunks[i].embedding.data(), query_emb.data(), n_embd_out);
                   similarities.push_back(std::make_pair(i, sim));
               }

               // sort similarities
               std::sort(similarities.begin(), similarities.end(), [](const std::pair<int, float> & a, const std::pair<int, float> & b) {
                   return a.second > b.second;
               });

               LOG("Top %d similar chunks:\n", params.sampling.top_k);

这里的相似度就是标准的余弦相似度：

.. math::

   \mathrm{sim}(u, v) = \frac{u \cdot v}{\lVert u \rVert_2 \,\lVert v \rVert_2}

前文提到嵌入接口默认会做 L2 归一化（ ``--embd-normalize`` 默认值为 2，见 ``tools/server/README.md:193`` ），
归一化之后余弦相似度退化为点积。正式系统一般会把向量、原文与元数据写入 FAISS、SQLite 扩展或向量数据库，
而在百来页文档的原型阶段，内存数组加一次 ``std::sort`` 已经足够。

第二个实现是 Python 的 ``examples/server_embd.py`` ：它演示了如何在 HTTP 层并发请求非 OpenAI 兼容的
``/embedding`` 接口，并顺带计算两两余弦相似度：

.. code-block:: python
   :caption: examples/server_embd.py:14-26（节选）

   async def main():
       model_url = "http://127.0.0.1:6900"
       responses: list[requests.Response] = await asyncio.gather(*[requests_post_async(
           url= f"{model_url}/embedding",
           json= {"content": "a "*1022}
       ) for i in range(n)])

       for response in responses:
           embedding = response.json()["embedding"]
           print(embedding[-8:])
           result.append(embedding)

注意 ``/embedding`` 是非 OpenAI 格式，OpenAI 生态客户端应改用 ``/v1/embeddings`` ；服务端也提供
``/embeddings`` 别名兼容旧客户端（ ``tools/server/README.md:936-944`` ）。若开启 ``--embedding`` 启动嵌入或
重排专用模型，服务端会限制该实例只服务嵌入类请求（第 10.1 节已核对 ``handle_embeddings_impl`` 的检查逻辑）。

把两个例子合并成一个最小的 RAG 脚本，流程会非常清晰。下面这段示例只依赖 Python 标准库，假设你已经分别启动
了一个嵌入模型服务（支持 ``/v1/embeddings`` ）和一个聊天模型服务：

.. code-block:: python
   :caption: 最小 RAG 客户端示例（自拟，非仓库源码）

   import json, math, urllib.request

   def post(url, payload, key):
       req = urllib.request.Request(
           url, data=json.dumps(payload).encode(),
           headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
       )
       with urllib.request.urlopen(req) as r:
           return json.loads(r.read())

   def embed(base, key, texts):
       data = post(f"{base}/v1/embeddings", {"model": "embed", "input": texts}, key)
       return [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]

   def cosine(a, b):
       dot = sum(x * y for x, y in zip(a, b))
       na = math.sqrt(sum(x * x for x in a))
       nb = math.sqrt(sum(y * y for y in b))
       return dot / (na * nb)

   embed_url = "http://127.0.0.1:8081"
   chat_url  = "http://127.0.0.1:8080"
   key = "sk-local"

   docs = ["llama.cpp 用 C/C++ 实现……", "GGUF 是……", "KV Cache 的本质是……"]
   doc_vecs = embed(embed_url, key, docs)

   question = "什么是 KV Cache？"
   q_vec = embed(embed_url, key, [question])[0]
   best = sorted(zip(docs, doc_vecs), key=lambda x: cosine(x[1], q_vec), reverse=True)[:2]

   context = "\n\n".join(d for d, _ in best)
   prompt = f"仅根据以下资料回答问题：\n{context}\n\n问题：{question}"
   resp = post(f"{chat_url}/v1/chat/completions", {
       "model": "chat",
       "messages": [{"role": "user", "content": prompt}],
       "temperature": 0.2,
   }, key)
   print(resp["choices"][0]["message"]["content"])

实际工程中还有四个容易踩的参数。第一是嵌入模型的 pooling 方式：BGE、Nomic、E5 等模型各有默认值，用
``--pooling`` 覆盖前应先看模型卡；第二是分块长度必须小于嵌入模型的上下文与 ``n_batch`` ，否则会被截断或报错；
第三是重排通常能显著提升准确率，但会多一次模型推理，适合候选数在几十以内时做精排；第四是生成阶段的上下文预算，
Top-K 片段拼接后的 token 数要留出足够空间给回答。

多模态问答
==========

多模态在 llama.cpp 中由 ``libmtmd`` 实现，它替代了早期的 ``llava.cpp`` （ ``tools/mtmd/README.md:14`` ）。
其核心思想并不复杂：语言模型本身只处理 token，图像、音频需要由各自编码器转成向量，再通过一个“多模态投影”
（mmproj）映射到语言模型的嵌入空间。因此运行一个视觉语言模型通常需要两个文件：语言模型本体与对应架构的
mmproj 投影文件（ ``tools/mtmd/README.md:23-32`` ）。

``docs/multimodal.md`` 给出的三条命令覆盖了三种常用入口：

.. code-block:: bash
   :caption: docs/multimodal.md:25-32（节选，命令示例）

   # simple usage with CLI
   llama-mtmd-cli -hf ggml-org/gemma-3-4b-it-GGUF

   # simple usage with server
   llama-server -hf ggml-org/gemma-3-4b-it-GGUF

   # using local file
   llama-server -m gemma-3-4b-it-Q4_K_M.gguf --mmproj mmproj-gemma-3-4b-it-Q4_K_M.gguf

用 ``-hf`` 时，下载器会自动配对模型与 mmproj；用本地文件时则显式传 ``--mmproj`` 。不想把视觉编码器放进 GPU 时
可加 ``--no-mmproj-offload`` ，而 ``--image-min-tokens`` / ``--image-max-tokens`` 用于动态分辨率模型控制单张
图片占用的 token 数（ ``tools/server/README.md:180-186`` ）。``llama-mtmd-cli`` 的启动帮助也印证了最小用法：

.. code-block:: cpp
   :caption: tools/mtmd/mtmd-cli.cpp:43-50（节选）

   static void show_additional_info(int /*argc*/, char ** argv) {
       LOG(
           "Experimental CLI for multimodal\n\n"
           "Usage: %s [options] -m <model> --mmproj <mmproj> --image <image> --audio <audio> -p <prompt>\n\n"
           "  -m and --mmproj are required\n"
           "  -hf user/repo can replace both -m and --mmproj in most cases\n"
           "  --image, --audio and -p are optional, if NOT provided, the CLI will run in chat mode\n"
           "  to disable using GPU for mmproj model, add --no-mmproj-offload\n",
           argv[0]
       );
   }

在协议层，服务端把多模态内容当成普通聊天消息的一部分：OpenAI 兼容的 ``/v1/chat/completions`` 支持常见的图文
消息结构；非 OpenAI 的 ``/completions`` 接口则允许在 prompt 里用 ``<__media__>`` 这样的占位符标记位置，并通过
``multimodal_data`` 数组按顺序传入 base64 编码的图片或音频（ ``tools/server/README.md:503-511`` ）。客户端在发送
前应检查 ``/v1/models`` 返回的能力字段，确认服务端确实开启了多模态。第 10.2 节看过的 ``mtmd_helper_eval_chunk_single``
与 ``mtmd_helper_decode_image_chunk`` 就是内部把文本块与媒体块分别处理的入口（ ``tools/mtmd/mtmd-helper.h:111, 125`` ）。

值得一提的是，多模态同样遵循“占位符展开”思路：分词阶段遇到媒体标记就切出媒体块，编码器算出的 embedding
被写入对应的嵌入位置，语言模型在注意力中“看到”它们。这与第 4 章讲输入 batch 时“一个 token 一个位置”的模型
完全一致，只是个别位置上的向量不再来自词表嵌入，而是来自图像或音频编码器。

Ollama 与 llama.cpp：内核与产品
===============================

很多初学者会把 Ollama 和 llama.cpp 混为一谈。准确的关系是：Ollama 是一个独立的 Go 语言项目，它在推理内核层面
复用 llama.cpp 与 ggml，并在此基础上构建了模型分发、进程管理、参数模板和一套自己的 REST API。从用户视角看，
它提供的是“一条命令跑起一个模型”的产品体验；从工程视角看，它是一条以 llama.cpp 为底座的垂直整合栈。

这种复用可以直接从本地检出的 Ollama 源码得到印证。它的 ``llama`` 目录里既是 llama.cpp 源码的 vendored 副本，
又是 cgo 绑定层；``ollama/llama/README.md`` 描述了如何从上游同步并叠加 ``patches/`` 中的补丁：
``ollama/llama/llama.go:1-25`` 通过 cgo 指令把 llama.cpp 的 ``include`` 、``common`` 、``src`` 等目录加入编译，
然后 ``import "C"`` 。也就是说，Ollama 不是通过动态库调用 llama.cpp，而是把 C/C++ 源码直接编进自己的 GPU 推理
进程，从而可以携带少量本地补丁、共享同一套构建开关。

产品层的差异则体现在使用方式上。Ollama 用 ``Modelfile`` 描述模型来源与默认参数，支持从本地 GGUF 导入：

.. code-block:: bash
   :caption: Ollama 使用方式（来自 ollama README.md:89-100）

   # Modelfile
   FROM ./vicuna-33b.Q4_0.gguf

   ollama create example -f Modelfile
   ollama run example

它默认监听 ``11434`` 端口，提供 ``/api/generate`` 与 ``/api/chat`` 等原生接口（ ``ollama/README.md:256-274`` ），
同时也能代理 OpenAI 兼容请求。相比之下，llama.cpp 的 ``llama-server`` 更强调“贴近上游的参考实现”：
参数与 C API 一一对应，新模型架构、新量化格式、新采样特性往往先在这里落地，再由下游项目跟进。二者可以对照成
如下定位：

.. list-table::
   :header-rows: 1
   :widths: 18 34 48

   * - 维度
     - llama.cpp / llama-server
     - Ollama
   * - 项目形态
     - C/C++ 工具集与推理库
     - Go 编写的本地模型运行平台
   * - 内核关系
     - 上游实现，定义 GGUF 与 llama.h
     - 源码级复用并打补丁
   * - 模型获取
     - ``-hf`` 或本地 GGUF
     - 内置模型库与 ``ollama pull`` ；支持 Modelfile 导入 GGUF
   * - 接口风格
     - OpenAI 兼容为主，附带大量底层参数
     - 自有 REST API（11434），附带 OpenAI 兼容层
   * - 适合场景
     - 嵌入自有程序、验证新特性、精细调参
     - 快速体验、统一管理多个本地模型

理解这层关系后，再看到 LM Studio、llamafile、各种桌面客户端时就会有统一的判断框架：它们大多处在“推理内核 → 服务
封装 → 模型分发与界面”这条链的不同位置，有的只封装 llama-server，有的像 Ollama 一样深度绑定并改造内核。

边缘量化部署
============

所谓边缘部署，不只是把模型放到手机上，而是指在显存、内存、功耗都受限的环境里找到精度与速度的平衡点。llama.cpp
在这件事上的完整流程在前面的章节已经拆解过：先准备重要度矩阵（imatrix），再用 ``llama-quantize`` 把 F16/BF16
或高精度 GGUF 量化成目标类型。量化参数结构体暴露了几乎所有控制项：

.. code-block:: cpp
   :caption: include/llama.h:433-449（节选）

   typedef struct llama_model_quantize_params {
       int32_t nthread;                                            // number of threads to use for quantizing, if <=0 will use std::thread::hardware_concurrency()
       enum llama_ftype ftype;                                     // quantize to this llama_ftype
       enum ggml_type output_tensor_type;                          // output tensor type
       enum ggml_type token_embedding_type;                        // token embeddings tensor type
       bool allow_requantize;                                      // allow quantizing non-f32/f16 tensors
       bool quantize_output_tensor;                                // quantize output.weight
       bool only_copy;                                             // only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored
       bool pure;                                                  // quantize all tensors to the default type
       bool keep_split;                                            // quantize to the same number of shards
       bool dry_run;                                               // calculate and show the final quantization size without performing quantization
       const struct llama_model_imatrix_data * imatrix;            // pointer to importance matrix data
       const struct llama_model_kv_override * kv_overrides;        // pointer to kv overrides
       const struct llama_model_tensor_override * tt_overrides;    // pointer to tensor overrides
       const int32_t * prune_layers;                               // pointer to layer indices to prune
       size_t max_buf_size;                                        // max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)
   } llama_model_quantize_params;

对应的量化类型枚举定义在 ``include/llama.h:116-145`` ，常用的几个值可以按“体积—精度”排成一张表：

.. list-table::
   :header-rows: 1
   :widths: 20 14 66

   * - 类型
     - 典型位宽
     - 适用场景
   * - ``Q8_0``
     - 约 8.5 bit
     - 体积接近 F16 的一半、质量损失极小；适合小参数模型与对精度敏感的嵌入/重排模型
   * - ``Q6_K``
     - 约 6.6 bit
     - 质量与体积的稳妥折中，常作为低精度方案的上限对照
   * - ``Q5_K_M``
     - 约 5.7 bit
     - 对质量要求较高、内存尚有余量的桌面端
   * - ``Q4_K_M``
     - 约 4.8 bit
     - 社区默认档位；多数 7B–14B 模型在速度与质量间的最佳平衡
   * - ``Q3_K_M``
     - 约 3.9 bit
     - 内存吃紧但能接受一定质量下降的移动端
   * - ``IQ2_*`` / ``IQ1_S``
     - 1–2 bit 级
     - 极限压缩；必须配合 imatrix，且对任务类型敏感，数学、代码任务退化明显

决定质量的往往不是“位宽数字”，而是哪些张量被优先保护。重要度矩阵让量化器按校准语料估计的激活敏感度分配
更高精度给关键权重，因此低比特模型加 imatrix 通常明显优于朴素量化；第 10.2 节已经核对过 ``--imatrix`` 、
``--include-weights`` 等参数。另一个容易被忽略的杠杆是 KV Cache：``--cache-type-k`` 与 ``--cache-type-v``
（ ``common/arg.cpp:2434, 2447`` ）可以把 KV 缓存压到 8 位甚至 4 位，在长上下文场景比压缩权重更能省显存，代价是
需要更大的 ``--n_batch`` 或接受速度变化，并要实测任务精度。

推理运行时本身也面向边缘做了大量适配。模型加载支持 mmap、mlock、direct I/O 与按需读取大张量的 ``lazy`` 模式
（ ``include/llama.h:205-221`` ），让权重不必整份常驻内存；后端覆盖 CPU 的 NEON、x86 向量指令，以及 Metal、
Vulkan、CUDA、SYCL 等，仓库也提供了 ``examples/llama.android`` 与 ``examples/llama.swiftui`` 作为移动端集成
样板。一个典型的边缘部署流程可以概括为：

1. 在开发机上用少量领域文本跑 imatrix；
2. 用 ``llama-quantize --imatrix ... Q4_K_M`` 生成目标权重，并先用 ``--dry-run`` 估算体积；
3. 在目标设备上用 ``llama-bench`` 测 prefill 与 decode 速度，确认是否满足交互阈值；
4. 必要时调 KV 量化、上下文长度与并发数，最后把模型交给 llama-server、嵌入程序或移动端 SDK 运行。

小结
====

本节把工具链映射到了四类实际应用：本地聊天依赖常驻服务与 OpenAI 兼容接口；RAG 的核心是嵌入检索加生成两段式
管道，仓库里的 ``retrieval`` 与 ``server_embd.py`` 已经给出最小骨架；多模态通过 ``libmtmd`` 把图像/音频编码器
投影进语言模型；Ollama 则展示了如何把 llama.cpp 作为内核封装成完整产品。边缘量化则把前面章节的量化、KV 缓存
与后端适配串成了一条可操作的流水线。

讲到这里，llama.cpp 的“现在”已经基本呈现完毕。最后一节我们把视角拉远：它接下来要面对哪些架构变化、社区
协作如何运转、与其它推理引擎的竞争会走向何方。
