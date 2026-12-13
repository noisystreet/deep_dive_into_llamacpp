.. _chapter-03-backend-abstraction:

================
后端抽象
================

.. note::

   本节学习目标：理解后端的三层接口（设备、执行流、缓冲区），弄清调度器如何把一张图切成多段分给不同
   硬件，以及写一个新后端到底需要实现什么。

前面五节讲的所有东西——张量、类型、图、算子——都还没有"跑在哪个硬件上"的概念。同一张图，在笔记本上用
CPU 跑，在服务器上用 CUDA 跑，代码一行不改。这一节讲这个能力是怎么实现的。

从一行 ``-ngl`` 说起
========================

第 1 章里我们用过 ``-ngl 99`` 把模型全部放到 GPU。这个参数背后发生的事情，比"把权重拷到显存"复杂：

.. code-block:: text

   -ngl 99
     ↓
   llama_model_loader 决定每个张量分配到哪个 buffer type
     ↓
   GPU buffer type：权重在显存
   CPU buffer type：剩余张量在内存
     ↓
   ggml_backend_sched 收到一张"跨设备"的图
     ↓
   按算子所在设备切分成多段，段边界自动插入拷贝

关键点在于：**图本身不知道自己在哪些设备上跑**。设备分配信息记录在每个张量的 ``buffer`` 字段里，由调度器
在构图之后统一分析。这是"关注点分离"的又一次体现。

三个层次，三组接口
======================

GGML 的后端抽象分成三层，每层都有自己的虚函数表：

.. mermaid::

   graph TB
       DEV["设备 device<br/>枚举、能力查询、内存信息"]
       BE["执行流 backend<br/>提交计算、异步拷贝、同步"]
       BUF["缓冲区 buffer / buffer_type<br/>分配显存、读写张量"]
       DEV -->|init_backend| BE
       DEV -->|get_buffer_type| BUF
       BE -->|使用| BUF

**设备（device）** 回答"有什么硬件、能不能算这个算子"：

.. code-block:: c
   :caption: ggml/src/ggml-backend-impl.h:171（节选）

   struct ggml_backend_device_i {
       const char * (*get_name)       (ggml_backend_dev_t dev);
       void         (*get_memory)     (ggml_backend_dev_t dev, size_t * free, size_t * total);
       enum ggml_backend_dev_type (*get_type)(ggml_backend_dev_t dev);
       ggml_backend_t (*init_backend) (ggml_backend_dev_t dev, const char * params);
       ggml_backend_buffer_type_t (*get_buffer_type)(ggml_backend_dev_t dev);
       bool (*supports_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);
       bool (*supports_buft)(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);
       ...
   };

其中 ``supports_op`` 是整个调度算法的输入：调度器会逐个算子询问每个设备，得到一个"算子 → 可用设备"的
矩阵。

**执行流（backend）** 是真正提交计算的对象：

.. code-block:: c
   :caption: ggml/src/ggml-backend-impl.h:116（节选）

   struct ggml_backend_i {
       const char * (*get_name)(ggml_backend_t backend);
       void (*set_tensor_async)(...);
       void (*get_tensor_async)(...);
       bool (*cpy_tensor_async)(...);
       void (*synchronize)(ggml_backend_t backend);
       enum ggml_status (*graph_compute)(ggml_backend_t backend, struct ggml_cgraph * cgraph);
       ...
   };

注意 ``graph_compute`` 的注释写着"always async if supported by the backend"。这是理解后端行为的关键：
提交不等于完成，需要显式 ``synchronize`` （或者读张量时隐式同步）。

**缓冲区（buffer / buffer_type）** 管内存：

.. code-block:: c
   :caption: ggml/src/ggml-backend-impl.h:17 与 41（节选）

   struct ggml_backend_buffer_type_i {
       ggml_backend_buffer_t (*alloc_buffer)(ggml_backend_buffer_type_t buft, size_t size);
       size_t (*get_alignment)(ggml_backend_buffer_type_t buft);
       bool   (*is_host)(ggml_backend_buffer_type_t buft);
       ...
   };

   struct ggml_backend_buffer_i {
       void * (*get_base)(ggml_backend_buffer_t buffer);
       void   (*set_tensor)(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, ...);
       void   (*get_tensor)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, ...);
       bool   (*cpy_tensor)(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst);
       ...
   };

``buffer_type`` 是"种类"（如 CUDA 显存、pinned host 内存），``buffer`` 是"实例"。张量的 ``data`` 指针
最终指向某个 buffer 内的偏移。

注册：后端是怎么被发现的
============================

每个后端编译成一个库，导出一个注册函数（例如 CUDA 的 ``ggml_backend_cuda_reg`` ，并用
``GGML_BACKEND_DL_IMPL`` 宏导出动态库入口）。运行时由注册表统一收集。``ggml_backend_load_all`` 的实现
很有意思——它不是"扫描目录"，而是**按固定优先级逐个尝试**：

.. code-block:: c
   :caption: ggml/src/ggml-backend-reg.cpp:566（节选）

   ggml_backend_load_best("blas",    silent, dir_path);
   ggml_backend_load_best("cann",    silent, dir_path);
   ggml_backend_load_best("cuda",    silent, dir_path);
   ggml_backend_load_best("hip",     silent, dir_path);
   ggml_backend_load_best("metal",   silent, dir_path);
   ggml_backend_load_best("rpc",     silent, dir_path);
   ggml_backend_load_best("sycl",    silent, dir_path);
   ggml_backend_load_best("vulkan",  silent, dir_path);
   ggml_backend_load_best("opencl",  silent, dir_path);
   ggml_backend_load_best("musa",    silent, dir_path);
   ggml_backend_load_best("cpu",     silent, dir_path);

    // 额外支持通过环境变量加载第三方后端
    const char * backend_path = std::getenv("GGML_BACKEND_PATH");

每个名字对应一个逻辑后端；若同一后端有多个版本的动态库，``load_best`` 会调用库里的
``ggml_backend_score`` 选得分最高的那个（``ggml-backend-reg.cpp:522`` ）。最后一行说明 GGML 允许加载
**树外后端**——这为厂商自研加速器留了口子。注册完成后，应用可以这样查询：

.. code-block:: c
   :caption: ggml/src/ggml-backend-reg.cpp:316-355

   size_t ggml_backend_reg_count();       // 后端数量
   size_t ggml_backend_dev_count();       // 设备数量
   ggml_backend_dev_t ggml_backend_dev_get(size_t index);
   ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type);

``llama-cli --list-devices`` 打印的就是这几行函数的结果。

调度器：把一张图切开
========================

单个后端只能执行它支持的算子。``ggml_backend_sched`` 的职责是：给定一组后端和一张图，决定每个算子在哪
执行，并在设备边界插入数据拷贝。

.. code-block:: c
   :caption: ggml/src/ggml-backend.cpp:1851

   ggml_backend_sched_t ggml_backend_sched_new(
           ggml_backend_t * backends,
           ggml_backend_buffer_type_t * bufts,
           int n_backends,
           size_t graph_size,
           bool parallel,
           bool op_offload);

初始化时有一个隐含约定：**最后一个后端必须是 CPU**。源码里用断言保证了这一点
（``ggml-backend.cpp:1860`` ）——因为调度器需要一个"什么都能算"的兜底设备。

调度过程可以概括为四步：

1. **标记**：遍历节点，对每个算子找出所有 ``supports_op`` 为真的设备，优先选权重所在的设备
2. **切分**：把连续属于同一设备的节点合成一段（split）
3. **插拷贝**：相邻 split 之间，若张量不在同一设备，插入 ``cpy_tensor``
4. **分配与提交**：每段各自做内存规划，然后按顺序提交给对应后端

用 ``ggml_backend_sched_get_n_splits`` 可以看到最终切成了几段。全量卸载时通常只有一两段（输入 embedding
可能在 CPU 也可能在 GPU）；而部分卸载时，**每跨一次设备边界就多一段**，段数随 offload 层数增长，每层
都要把 hidden state 搬来搬去——这就是部分卸载速度明显下降的原因。

.. mermaid::

   graph LR
       subgraph CPU段
           E["GET_ROWS<br/>embedding"]
       end
       subgraph GPU段
           L1["layer 0..19<br/>attention + ffn"]
       end
       subgraph CPU段2
           L2["layer 20..31<br/>attention + ffn"]
       end
       E -->|拷贝 hidden state| L1
       L1 -->|拷回| L2

CPU 后端：最小实现长什么样
==============================

CPU 后端是把这套接口"填满"的最佳样本，可以拿它当写新后端的模板：

.. code-block:: c
   :caption: ggml/src/ggml-cpu/ggml-cpu.cpp:170

   static enum ggml_status ggml_backend_cpu_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
       struct ggml_backend_cpu_context * cpu_ctx = backend->context;

       struct ggml_cplan cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
       if (cpu_ctx->work_size < cplan.work_size) {
           cpu_ctx->work_data = new uint8_t[cplan.work_size];
           ...
       }
       cplan.work_data = (uint8_t *)cpu_ctx->work_data;

       return ggml_graph_compute(cgraph, &cplan);
   }

它做了三件事：生成执行计划、复用工作区、调用通用执行循环。CUDA / Metal 后端在这三个位置分别换成
"kernel 参数打包"、"显存池管理"、"逐个 launch"。

写一个新后端，最小清单是：

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - 要实现
     - 说明
   * - ``ggml_backend_buffer_type_i``
     - 分配、对齐、是否为 host 内存
   * - ``ggml_backend_buffer_i``
     - 读写张量（至少 ``set_tensor`` / ``get_tensor`` ）
   * - ``ggml_backend_i``
     - ``graph_compute`` 是核心，其余可置空
   * - ``ggml_backend_device_i``
     - 名字、内存信息、``supports_op``
   * - 注册入口
     - 导出 ``ggml_backend_<name>_reg``
   * - 算子 kernel
     - 从 ``MUL_MAT`` 和基础逐元素算子开始

``tests/test-backend-ops.cpp`` 就是为这最后一项准备的：它把每个算子在各后端上的输出与 CPU 参考实现
逐元素比对，任何精度或边界错误都会暴露。

异步与同步
==============

GPU 后端的一个常见困惑是"为什么第一次推理特别慢，之后变快"。除了预热，还有一个原因：``graph_compute``
是异步的，第一次调用要等 kernel 编译、显存池初始化；后续调用只是提交，真正的等待发生在读 logits 时。

这也解释了 ``ggml_backend_sched_graph_compute_async`` 存在的意义——它允许调用方在提交之后、同步之前
做别的事情（比如准备下一批输入）。但什么时候会"撞车"？第 2 章讲 pipeline parallel 时提到过：如果上一
次计算还在读输入张量，就必须先 ``ggml_backend_sched_synchronize`` 再 ``set_inputs`` ，否则会覆盖正在被
读的数据。

常见陷阱
============

- **以为 ``-ngl`` 是把整个模型放 GPU**。它是"多少层"，剩余的层留在 CPU，每层边界都有拷贝开销。
- **在 GPU 后端上同步读 ``tensor->data``**。显存指针在主机侧不可解引用，必须用 ``ggml_backend_tensor_get`` 。
- **``supports_op`` 写得过于乐观**。声称支持的算子如果实际算错，测试会失败，但错误可能出现在很远的地方。
- **忽略最后一个后端必须是 CPU 的约定**。它会直接触发断言。
- **用 ``ggml_backend_graph_compute`` 之后立刻读结果**。要先同步，或者用带同步语义的读取接口。

小结
============

- 后端抽象分三层：设备（能力）、执行流（提交）、缓冲区（内存）
- ``supports_op`` 是调度算法的输入；调度器据此把图切成 splits，并在边界插入拷贝
- ``ggml_backend_sched_new`` 要求最后一个后端是 CPU，作为兜底
- 纯 GPU 推理通常只有 2 段；部分卸载会产生大量段与来回拷贝
- 写新后端的最小清单：buffer_type、buffer、backend、device、注册入口、算子 kernel
- ``graph_compute`` 默认异步，同步发生在读数据时

第 3 章到这里结束。我们已经走完了 GGML 的全部核心概念：张量怎么描述、数据怎么编码、图怎么建与怎么复用、
算子怎么分派、后端怎么隔离硬件。下一章换一个方向：这些张量最终来自哪里？答案是一个文件格式——GGUF。
