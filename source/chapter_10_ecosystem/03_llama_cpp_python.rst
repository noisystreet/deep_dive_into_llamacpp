.. _chapter-10-llama-cpp-python:

==================
编程接口
==================

.. note::

   本节学习目标：

   - 理解 ``include/llama.h`` 暴露的 C ABI 分层设计，以及模型、上下文、词表、记忆、采样器五大对象的关系；
   - 能读懂一个不依赖 ``common/`` 的最小嵌入程序，知道从加载模型到采样循环的完整调用链；
   - 理解 ``llama-cpp-python`` 这类绑定的实现原理：低层 ctypes 映射与高层封装如何协作；
   - 了解 Go、Rust、Node.js 等语言绑定的常见形态与取舍，掌握把 llama.cpp 嵌入自有程序的工程要点。

前面两节讨论的是 llama.cpp 自带的“外在形态”：HTTP 服务与命令行工具。它们都站在同一层地基上——``common/``
与 ``llama-core`` 提供的 C++ 接口。但如果要让 Python、Go、Rust 乃至你自己的 C++ 业务代码使用推理能力，真正需要
依赖的是一个更薄、更稳定的边界：``include/llama.h`` 定义的 C ABI。本节从这层接口出发，向上看各类语言绑定如何
把它包装成惯用 API。

C ABI 的分层设计
================

``include/llama.h`` 开头就表明了它的定位：这是一个 ``extern "C"`` 的 C 接口，所有公开符号都带 ``LLAMA_API``
宏；当以共享库方式构建时，这个宏在 Windows 上展开为 ``__declspec(dllexport/dllimport)`` ，在 GCC/Clang 下展开为
``__attribute__((visibility("default")))`` （ ``include/llama.h:15-27, 51-53`` ）。这带来两个直接后果：任何支持
C FFI 的语言都能调用它；而 C++ 那套模板、RAII 与 STL 都被挡在边界之内。

.. code-block:: cpp
   :caption: include/llama.h:15-27（节选）

   #ifdef LLAMA_SHARED
   #    if defined(_WIN32) && !defined(__MINGW32__)
   #        ifdef LLAMA_BUILD
   #            define LLAMA_API __declspec(dllexport)
   #        else
   #            define LLAMA_API __declspec(dllimport)
   #        endif
   #    else
   #        define LLAMA_API __attribute__ ((visibility ("default")))
   #    endif
   #else
   #    define LLAMA_API
   #endif

接口里的核心类型几乎全是不透明指针（opaque pointer）或纯数据结构，调用方不需要知道内部字段布局。可以把整个
API 面分成五类对象与一组工具函数：

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - 对象
     - 获得方式
     - 职责与关键接口
   * - ``llama_model``
     - ``llama_model_load_from_file`` （ ``llama.h:516-518`` ）
     - 权重与元数据；只读、可被多个上下文共享；``llama_model_n_layer`` 、``llama_model_desc`` 等查询接口在 588-647 行
   * - ``llama_context``
     - ``llama_init_from_model`` （ ``llama.h:541-543`` ）
     - 一次推理的运行时状态，持有计算图与 KV/循环记忆；``llama_decode`` 在此执行
   * - ``llama_vocab``
     - ``llama_model_get_vocab`` （ ``llama.h:585`` ）
     - 词表操作与 chat template 查询，已从模型对象中分离，便于独立使用
   * - ``llama_memory_t``
     - ``llama_get_memory`` （ ``llama.h:582`` ）
     - KV Cache / 循环状态管理，序列增删、位置查询、状态序列化（ ``llama.h:739-932`` ）
   * - ``llama_sampler``
     - ``llama_sampler_chain_init`` （ ``llama.h:1347`` ）
     - 采样器链：greedy、top-k、top-p、temp、grammar、penalties 等（ ``llama.h:1367-1524`` ）

这套划分的关键在于“模型与上下文分离”。模型对象只加载一次，体积大、加载慢；上下文对象轻量，可按会话创建多个，
共享同一份权重。上一章讲 llama-server 时就见过这个模式：router 模式下多个模型各自有 handler，而每个 handler 内部
再用 slots 复用同一个上下文。C API 把这种复用能力原样开放给了上层。

与 ``llama_model_params`` / ``llama_context_params`` 两个参数结构体对应，库提供了带默认值的构造函数
``llama_model_default_params`` 与 ``llama_context_default_params`` （ ``llama.h:473-474`` ）。这是一个值得称道的
兼容性设计：结构体字段可以不断增加（例如 ``llama_context_params`` 中的 ``kv_unified`` 、``samplers`` 、``ctx_other`` ，
``llama.h:359-419`` ），老调用方只要先取默认值再改自己关心的字段，就不会因为结构体扩容而立即失效。

一个最小程序的完整路径
======================

仓库自带的 ``examples/simple/simple.cpp`` 是理解这层接口的最佳教材：不到 230 行，不依赖 ``common/`` ，完整走完
加载、分词、建上下文、组装采样器、解码循环与释放。我们按执行顺序看几个关键节点。

首先是加载模型与词表。注意必须先调用 ``ggml_backend_load_all()`` 把动态后端加载进来，否则在共享库构建下找不到
CPU/GPU 后端实现：

.. code-block:: cpp
   :caption: examples/simple/simple.cpp:82-100（节选）

       ggml_backend_load_all();

       // initialize the model

       llama_model_params model_params = llama_model_default_params();
       model_params.n_gpu_layers = ngl;

       llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);

       if (model == NULL) {
           fprintf(stderr , "%s: error: unable to load model\n" , __func__);
           return 1;
       }

       const llama_vocab * vocab = llama_model_get_vocab(model);
       // tokenize the prompt

       // find the number of tokens in the prompt
       const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);

这里用了一个经典的两段式分词技巧：先传空缓冲区与长度 0 调用 ``llama_tokenize`` ，函数会返回所需 token 数的
负值；据此分配 ``std::vector<llama_token>`` 后再调一次（ ``simple.cpp:100-107`` ）。 ``llama_tokenize`` 的
``add_special`` 与 ``parse_special`` 两个布尔参数分别控制是否插入 BOS/EOS 以及是否解析控制 token
（ ``llama.h:1169-1179`` ）。

接着是上下文与采样器。 ``n_ctx`` 决定 KV Cache 容量， ``n_batch`` 限制单次 ``llama_decode`` 可提交的 token 数：

.. code-block:: cpp
   :caption: examples/simple/simple.cpp:111-132（节选）

       llama_context_params ctx_params = llama_context_default_params();
       // n_ctx is the context size
       ctx_params.n_ctx = n_prompt + n_predict - 1;
       // n_batch is the maximum number of tokens that can be processed in a single call to llama_decode
       ctx_params.n_batch = n_prompt;
       // enable performance counters
       ctx_params.no_perf = false;

       llama_context * ctx = llama_init_from_model(model, ctx_params);

       if (ctx == NULL) {
           fprintf(stderr , "%s: error: failed to create the llama_context\n" , __func__);
           return 1;
       }

       // initialize the sampler

       auto sparams = llama_sampler_chain_default_params();
       sparams.no_perf = false;
       llama_sampler * smpl = llama_sampler_chain_init(sparams);

       llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

主循环把“预填充 + 逐 token 解码”压缩成了同一个结构：第一次提交 prompt 的全部 token，之后每次只提交刚采样出的
单个 token； ``llama_batch_get_one`` 负责构造单序列 batch，并自动维护位置编号（ ``llama.h:943-951`` ）：

.. code-block:: cpp
   :caption: examples/simple/simple.cpp:171-204（节选）

       for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
           // evaluate the current batch with the transformer model
           if (llama_decode(ctx, batch)) {
               fprintf(stderr, "%s : failed to eval, return code %d\n", __func__, 1);
               return 1;
           }

           n_pos += batch.n_tokens;

           // sample the next token
           {
               new_token_id = llama_sampler_sample(smpl, ctx, -1);

               // is it an end of generation?
               if (llama_vocab_is_eog(vocab, new_token_id)) {
                   break;
               }

               char buf[128];
               int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
               ...
               // prepare the next batch with the sampled token
               batch = llama_batch_get_one(&new_token_id, 1);

               n_decode += 1;
           }
       }

两点细节值得说明。其一， ``llama_sampler_sample(smpl, ctx, -1)`` 中的 ``-1`` 表示取最近一次解码输出的 logits
（ ``llama.h:1540`` ），这与 ``llama_get_logits_ith(ctx, idx)`` 的索引语义一致；其二， ``llama_decode`` 的返回值并非
只有成功/失败两态：正数 1 表示 KV 空间不足的警告，2 表示被 abort 回调中断，负数才是错误（ ``llama.h:978-992`` ）。
绑定层如果粗暴地只判断 ``!= 0`` 就会把“KV 满”误报成崩溃，这是实践中很常见的坑。

如果要处理多轮对话，C API 同样提供了不依赖 Jinja 渲染器的轻量路径。 ``examples/simple-chat/simple-chat.cpp``
用 ``llama_model_chat_template`` 取出模型内置模板，再调用 ``llama_chat_apply_template`` 把消息列表渲染成提示词：

.. code-block:: cpp
   :caption: examples/simple-chat/simple-chat.cpp:170-185（节选）

       const char * tmpl = llama_model_chat_template(model, /* name */ nullptr);

       // add the user input to the message list and format it
       messages.push_back({"user", strdup(user.c_str())});
       int new_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
       if (new_len > (int)formatted.size()) {
           formatted.resize(new_len);
           new_len = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
       }
       if (new_len < 0) {
           fprintf(stderr, "failed to apply the chat template\n");
           return 1;
       }

       // remove previous messages to obtain the prompt to generate the response
       std::string prompt(formatted.begin() + prev_len, formatted.begin() + new_len);

这里的 ``prev_len`` 记录上一轮格式化后的总长度，用它截出新增的这段文本作为增量 prompt（ ``simple-chat.cpp:184`` ）；
生成结束后再以 ``add_ass=false`` 调一次模板接口计算下一轮的 ``prev_len`` （ ``simple-chat.cpp:194`` ）。这套“前缀
复用”思路在前几章讨论 KV Cache 复用时反复出现。需要注意 ``llama_chat_apply_template`` 只内置有限数量的常见模板，
并不解析任意 Jinja（ ``llama.h:1213-1229`` ）；需要完整 Jinja 支持时应使用源码树里的 ``common/chat.cpp`` 或
llama-server 的 ``--jinja`` 。

.. list-table:: llama.h 的功能分区速查
   :header-rows: 1
   :widths: 22 78

   * - 分区
     - 代表性接口
   * - 模型与元数据
     - ``llama_model_load_from_file`` 、``llama_model_desc`` 、``llama_model_size`` 、``llama_model_quantize`` （ ``llama.h:639-669`` ）
   * - 上下文与解码
     - ``llama_init_from_model`` 、``llama_encode`` 、``llama_decode`` 、``llama_set_n_threads`` 、``llama_synchronize`` （ ``llama.h:974-1027`` ）
   * - 输出读取
     - ``llama_get_logits_ith`` 、``llama_get_embeddings_ith`` 、``llama_get_sampled_probs_ith`` （ ``llama.h:1035-1092`` ）
   * - 词表与分词
     - ``llama_tokenize`` 、``llama_token_to_piece`` 、``llama_detokenize`` 、``llama_vocab_is_eog`` （ ``llama.h:1105-1207`` ）
   * - 记忆与状态
     - ``llama_memory_clear`` 、``llama_memory_seq_rm`` 、``llama_state_get_data`` 、``llama_state_save_file`` （ ``llama.h:739-932`` ）
   * - 采样与控制
     - ``llama_sampler_chain_init`` 、各 ``llama_sampler_init_*`` 、``llama_sampler_accept`` 、``llama_sampler_sample`` （ ``llama.h:1331-1540`` ）
   * - 诊断与性能
     - ``llama_log_set`` 、``llama_perf_context`` 、``llama_print_system_info`` （ ``llama.h:1560-1599`` ）

绑定层的翻译问题
================

了解了 C ABI 之后，再看各种语言绑定就会发现它们做的是同一类“翻译”工作，难点集中在五处：

1. 不透明指针与结构体布局： ``llama_model *`` 在 Python 里应变成整数地址或 ``c_void_p`` ； ``llama_model_params``
   这类结构体必须逐字段与 C 布局对齐，否则默认参数会读成垃圾值。
2. 字符串与缓冲区：多数接口接受 ``const char *`` 但不接管所有权；返回字符串的接口（如 ``llama_model_desc`` ）
   要求调用方预先分配缓冲区并按返回值扩容。
3. 两段式 API：分词、状态序列化等都遵循“先问大小、再传缓冲”的约定，绑定层通常会提供一次到位的高层封装。
4. 回调与生命周期：进度回调、日志回调、abort 回调跨边界传递时，必须保证函数指针与用户数据在调用期间存活。
5. 所有权与释放：模型、上下文、采样器、batch 都有配对的释放函数，且顺序有讲究——上下文先于模型释放，采样器先于
   上下文释放（ ``simple.cpp:218-220`` ）。

llama-cpp-python：ctypes 路线
=============================

``llama-cpp-python`` 是社区（abetlen 维护）最流行的 Python 绑定，它并不修改 llama.cpp 源码，而是在构建期用
CMake 编译出一份共享库，再通过 Python 标准库 ``ctypes`` 调用。理解它的关键，是把它想成“两层结构”：

- 低层绑定层：与 ``llama.h`` 几乎一一对应。它加载编译好的 ``libllama.so`` （macOS 为 ``.dylib`` ，
  Windows 为 ``llama.dll`` ），为每个 C 函数声明 ``argtypes`` 与 ``restype`` ，为每个结构体定义 ``ctypes.Structure``
  子类。你在这一层找到的函数名与 ``llama.h`` 完全相同：``llama_model_load_from_file`` 、``llama_init_from_model`` 、
  ``llama_decode`` 、``llama_sampler_chain_init`` 等。
- 高层封装层：提供面向 Python 的 ``Llama`` 类与 ``from_pretrained`` 工厂方法，把模型加载、分词、上下文创建、
  采样循环、chat template 应用、embedding 提取串成符合 Python 习惯的接口。例如 ``create_chat_completion`` 会先调用
  模型模板接口（或内置 jinja 支持）把消息渲染成 token，再驱动解码循环并逐步产出文本。

用起来大致是这样（以下为外部项目 API 的用法示意，不是本仓库源码）：

.. code-block:: python

   from llama_cpp import Llama

   llm = Llama(
       model_path="model.Q4_K_M.gguf",
       n_ctx=4096,
       n_gpu_layers=99,       # 对应 llama_model_params.n_gpu_layers
       n_threads=8,           # 对应 llama_context_params.n_threads
       embedding=True,        # 对应 llama_context_params.embeddings
   )

   # 文本补全
   out = llm("Hello my name is", max_tokens=32, temperature=0.8)

   # 对话补全
   reply = llm.create_chat_completion(
       messages=[{"role": "user", "content": "用三句话介绍 llama.cpp"}]
   )

   # 嵌入向量（返回 float 列表；可用 numpy 转换）
   vec = llm.embed("hello world")

这段代码里的每个参数，都能在 ``llama_model_params`` / ``llama_context_params`` 中找到对应字段
（ ``llama.h:313-419`` ）。这正是 C ABI 作为“单一事实来源”的好处：无论绑定叫什么名字，参数语义都回溯到这里。

从工程角度看，ctypes 路线有三个取舍。好处是无需编译 Python 扩展（共享库本身仍需编译），跨 Python 版本兼容
性好，调试时甚至能用 ``ctypes`` 直接调 C 函数排查问题；代价是每次调用都要做类型转换，对单次 ``llama_decode``
这种毫秒级操作可以忽略，但对逐 token 逐个调用的小函数会累积开销；此外 Python 端的结构体必须手工与 C 头文件
同步，llama.cpp 一旦修改结构体字段顺序，低层绑定就需要跟着发版。因此这类绑定通常建议用户锁定 llama.cpp
版本，或由维护者把子模块 pin 在一个经过测试的提交上。

多语言绑定版图
==============

围绕同一份 C ABI，社区几乎为每种主流语言都提供了绑定。它们的实现路线大体分三类：FFI 调用共享库、用语言
自带的外部函数机制直接编入 C/C++ 源码、生成原生扩展模块。下表是常见代表及其路线：

.. list-table::
   :header-rows: 1
   :widths: 16 26 58

   * - 语言
     - 代表项目
     - 绑定路线与要点
   * - Python
     - llama-cpp-python
     - ``ctypes`` 封装共享库；低层一一映射 ``llama.h`` ，高层提供 ``Llama`` 类
   * - Go
     - ollama/llama、go-llama.cpp
     - ``cgo`` 直接把 C/C++ 源码编入 Go 二进制；可 vendored 源码并打补丁（见下文）
   * - Rust
     - llama-cpp-rs、llama-cpp-sys
     - ``bindgen`` 由头文件生成 FFI 声明，``cc`` crate 编译 C++；safe 层再做 RAII 封装
   * - Node.js/TS
     - node-llama-cpp
     - N-API 原生扩展，构建期编译 llama.cpp；以异步迭代器返回 token 流
   * - Swift
     - examples/llama.swiftui（仓库内）
     - 通过 XCFramework 或直接链接静态库，配合 Darwin 平台 Metal 后端
   * - Android/Java
     - examples/llama.android（仓库内）
     - JNI 包装 C API，用 NDK 交叉编译；通过 CMake 集成到 Gradle 工程
   * - .NET/C#
     - LLamaSharp
     - P/Invoke 调用共享库，封装成 ``LLamaContext`` 等托管对象

这份表里最值得展开的是 Go 与 Rust 两条路线，因为它们代表了两种截然不同的哲学。

Ollama 的 Go 绑定直接放在本地源码树里，是观察 cgo 路线的绝佳样本。 ``ollama/llama/llama.go`` 开头用 cgo 指令
把 llama.cpp 的头文件路径、C/C++ 标准与源目录全部声明出来，然后 ``import "C"`` ，之后就能在 Go 代码中像调用普通
函数一样调用 ``C.llama_...`` ：

.. code-block:: go
   :caption: ollama/llama/llama.go:1-25（节选）

   package llama

   /*
   #cgo CFLAGS: -std=c11
   #cgo CXXFLAGS: -std=c++17
   #cgo CPPFLAGS: -I${SRCDIR}/llama.cpp/include
   #cgo CPPFLAGS: -I${SRCDIR}/llama.cpp/common
   #cgo CPPFLAGS: -I${SRCDIR}/llama.cpp/examples/llava
   #cgo CPPFLAGS: -I${SRCDIR}/llama.cpp/src
   #cgo CPPFLAGS: -I${SRCDIR}/../ml/backend/ggml/ggml/include

   #include <stdlib.h>
   #include "ggml.h"
   #include "llama.h"
   #include "clip.h"
   #include "llava.h"
   #include "gguf.h"

   #include "mllama.h"
   #include "sampling_ext.h"

   extern bool llamaProgressCallback(float progress, void *user_data);
   extern void llamaLog(int level, char* text, void* user_data);
   */
   import "C"

配套的 Go 封装非常直白：把调用方传进来的 Go 字符串转成 ``C.CString`` 并在用完后 ``C.free`` ，把 C 返回的
``struct_llama_context_params`` 藏在 Go 结构体字段里，对外只暴露语义化的构造函数。下面这段初始化代码正是
``llama.h`` 中默认参数模式在 Go 里的投影：

.. code-block:: go
   :caption: ollama/llama/llama.go:85-102（节选）

   type ContextParams struct {
       c C.struct_llama_context_params
   }

   func NewContextParams(numCtx int, batchSize int, numSeqMax int, threads int, flashAttention bool, kvCacheType string) ContextParams {
       params := C.llama_context_default_params()
       params.n_ctx = C.uint(numCtx)
       params.n_batch = C.uint(batchSize)
       params.n_seq_max = C.uint(numSeqMax)
       params.n_threads = C.int(threads)
       params.n_threads_batch = params.n_threads
       params.embeddings = C.bool(true)
       params.flash_attn = C.bool(flashAttention)
       params.type_k = kvCacheTypeFromStr(strings.ToLower(kvCacheType))
       params.type_v = kvCacheTypeFromStr(strings.ToLower(kvCacheType))

       return ContextParams{c: params}
   }

cgo 还允许通过 ``//export`` 把 Go 函数暴露成 C 回调，Ollama 用它接管 ``llama_log_set`` 的日志输出：
``llama.go:46-56`` 里注册了回调并在 C 与 Go 之间转发 ``slog`` 级别。另一处值得关注的是 ``ollama/llama/README.md``
描述的 vendoring 流程：Ollama 把 llama.cpp 与 ggml 复制进仓库，并在一个跟踪提交上叠加 ``patches/`` 目录中的补丁，
上游修复会尽量回流，但为了产品节奏必须保留少量本地差异。这是“源码级绑定”相对“共享库绑定”的最大区别——
你可以直接改推理内核，但也要承担持续 rebase 的成本。

Rust 社区（如 llama-cpp-rs）则通常走 bindgen + safe wrapper 的组合：由 ``llama.h`` 自动生成原始 FFI，再由
手写安全层把不透明的 ``llama_model *`` 包成拥有所有权的结构体，把释放逻辑放进 ``Drop`` ，把回调转为闭包，
尽可能让调用方在 safe Rust 里完成推理而不碰裸指针。这种“生成 + 手工安全层”的模式也出现在许多其他语言绑定中，
本质上是把 C ABI 的生命周期契约重新编码进宿主语言的类型系统。

嵌入自有程序的三种姿势
======================

如果要在自己的 C++ 项目里集成 llama.cpp，除了“装一个绑定”之外，还有三种常见工程方式。

第一种方式是安装 CMake 包后用 ``find_package`` 。仓库的 ``examples/simple-cmake-pkg`` 就是模板：先把 llama.cpp
构建并安装到某个前缀，安装过程会导出 ``llama-config.cmake`` 与 ``llama.pc`` （ ``CMakeLists.txt:280-307`` ），
外部工程只需找到包并链接 ``llama`` 与 ``ggml::all`` ：

.. code-block:: cmake
   :caption: examples/simple-cmake-pkg/CMakeLists.txt（节选）

   find_package(Llama REQUIRED)

   add_executable(${TARGET} ${CMAKE_CURRENT_LIST_DIR}/../simple/simple.cpp)
   install(TARGETS ${TARGET} RUNTIME)
   target_link_libraries(${TARGET} PRIVATE llama ggml::all ${CMAKE_THREAD_LIBS_INIT})
   target_compile_features(${TARGET} PRIVATE cxx_std_17)

它的 README 给出了完整流程：先 ``cmake --install build --prefix inst`` ，再把 ``CMAKE_PREFIX_PATH`` 指向
``inst/lib/cmake`` 即可。这种方式的优点是依赖关系清晰、可做版本化发布；缺点是必须自己把目标平台的后端
（CUDA、Metal、Vulkan 等）选项在安装 llama.cpp 时配置好。

第二种方式是把 llama.cpp 作为子目录或子模块编进项目。类似于 Ollama 的做法，直接在顶层 ``CMakeLists.txt`` 里
``add_subdirectory(vendor/llama.cpp)`` ，天然共享同一套编译选项与工具链，适合需要改内核或深度定制的场景。

第三种方式是只链接共享库，用 FFI 从任意语言调用。这就是 llama-cpp-python 和 LLamaSharp 的路线。它把语言与
构建系统彻底解耦，但也要求你明确处理前一节列出的五类翻译问题。

无论哪种方式，嵌入时都要记住几条底层约定：

- 程序启动时调用 ``ggml_backend_load_all()`` （或 ``llama_backend_init`` ）加载后端，退出时视需要清理；
- 一个进程内模型可共享，但同一个 ``llama_context`` 的 ``llama_decode`` 不是线程安全的，并发请求应使用多上下文
  或在应用层加队列，这正是 llama-server 用 ``server_queue`` 串行化任务的原因；
- 想复用两个上下文之间的计算资源，可以关注 ``llama_context_params.ctx_other`` 这个实验性字段
  （ ``llama.h:416-418`` ）；
- C API 不承诺跨版本 ABI 稳定，废弃接口会先在头文件中标 ``DEPRECATED`` 并保留一段时间，例如
  ``llama_load_model_from_file`` → ``llama_model_load_from_file`` （ ``llama.h:508-518`` ）。绑定与业务代码都应对
  照头文件及时迁移，并锁定依赖提交。

小结
====

本节从 ``llama.h`` 的 C ABI 一路看到多语言绑定：C 接口用不透明指针和默认参数结构体划出稳定边界，最小程序
只需“加载模型—建上下文—组 batch—解码—采样—释放”六步；Python、Go、Rust、Node.js 等绑定分别用 ctypes、
cgo、bindgen、N-API 把这套约定翻译进宿主语言，核心难点始终是布局对齐、缓冲区、回调与所有权。理解了这一层，
再看各种“应用”就能一眼看出它们是在 HTTP 层、CLI 层还是 C ABI 层做的集成。

下一节我们把这些能力组装成具体应用：本地聊天、RAG 检索、多模态问答，以及 Ollama 这类上层产品与 llama.cpp 的
关系。
