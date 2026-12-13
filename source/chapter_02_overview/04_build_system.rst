.. _chapter-02-build-system:

============
构建系统
============

.. note::

   本节学习目标：搞清 ``cmake -B build`` 背后的三件事——编译哪些目标、启用哪些后端、产物放在哪；
   看懂那些 ``-DGGML_*`` 开关分别在控制什么；以及把 llama.cpp 嵌入自己的项目或第三方包时该怎么做。

前两节我们读代码，这一节把代码变成可执行文件。表面上看，构建 llama.cpp 只需要两条命令：

.. code-block:: bash

   cmake -B build
   cmake --build build --config Release -j$(nproc)

但这两条命令背后，CMake 做了三件相互独立的事：**决定编译哪些目标、探测并启用硬件后端、把产物摆到固定
位置** 。理解这三件事，就能解释绝大多数"为什么我的构建和别人不一样"。

第一件事：编译哪些目标
==========================

打开 `CMakeLists.txt <file:///home/gzz/source/llama.cpp/CMakeLists.txt#L1>`__ ，第一行是：

.. code-block:: cmake
   :caption: CMakeLists.txt:1

   cmake_minimum_required(VERSION 3.14...3.28)

3.14 是一个相当低的门槛，目的是让老发行版也能构建。接着往下看 ``LLAMA_STANDALONE`` 的判定：

.. code-block:: cmake
   :caption: CMakeLists.txt:35 附近

   if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
       set(LLAMA_STANDALONE ON)
   else()
       set(LLAMA_STANDALONE OFF)
   endif()

这个变量决定了所有"附加目标"的默认值：

.. code-block:: cmake
   :caption: CMakeLists.txt:129-137

   option(LLAMA_BUILD_COMMON   "llama: build common utils library" ${LLAMA_STANDALONE})
   option(LLAMA_BUILD_TESTS    "llama: build tests"                ${LLAMA_STANDALONE})
   option(LLAMA_BUILD_TOOLS    "llama: build tools"                ${LLAMA_STANDALONE})
   option(LLAMA_BUILD_EXAMPLES "llama: build examples"             ${LLAMA_STANDALONE})
   option(LLAMA_BUILD_SERVER   "llama: build server example"       ${LLAMA_STANDALONE})
   option(LLAMA_BUILD_APP      "llama: build the unified binary"   ${LLAMA_STANDALONE})

也就是说：**单独克隆仓库构建时，工具、测试、示例全都会编；被当作子目录嵌入别人项目时，默认只编库** 。
这是一个非常常见的设计——项目既想给用户完整的可执行文件，又不想污染下游的构建。

日常开发中，按需裁剪能显著缩短编译时间：

.. code-block:: bash

   # 只要库和统一入口，不要测试与示例
   cmake -B build -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF

   # 不要服务端，省掉 HTTP 相关的编译时间（注意：cli 也会一起被关掉）
   cmake -B build -DLLAMA_BUILD_SERVER=OFF

.. list-table::
   :header-rows: 1
   :widths: 32 16 52

   * - 选项
     - 默认
     - 说明
   * - ``LLAMA_BUILD_COMMON``
     - ON
     - 共享工具库；关闭后 ``tools/`` 基本编不出来
   * - ``LLAMA_BUILD_TOOLS``
     - ON
     - ``tools/`` 下全部程序
   * - ``LLAMA_BUILD_SERVER``
     - ON
     - HTTP 服务；**同时控制 ``cli``** （见 ``tools/CMakeLists.txt:24`` ）
   * - ``LLAMA_BUILD_TESTS``
     - ON
     - 单元测试与后端一致性测试
   * - ``LLAMA_BUILD_EXAMPLES``
     - ON
     - 教学示例，很多已废弃
   * - ``LLAMA_BUILD_APP``
     - ON
     - 统一入口 ``llama``
   * - ``LLAMA_BUILD_UI``
     - OFF
     - 把 Web UI 打进 server（默认用预编译产物）

``LLAMA_BUILD_UI`` 和 ``LLAMA_USE_PREBUILT_UI`` 这一对值得注意：Web UI 是前端工程，从源码构建需要
Node.js，所以默认关闭，改用发布好的静态资源。这是"构建系统不只管 C++"的典型例子。

第二件事：构建类型与产物位置
================================

如果没有显式指定构建类型，CMake 会走这段逻辑：

.. code-block:: cmake
   :caption: CMakeLists.txt:30-32

   if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
       set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
   endif()

**默认就是 Release** 。这个默认值不是随手写的：Debug 构建的 llama.cpp 推理速度可能慢一个数量级（没有
内联、没有向量化、每步都有断言），用它测性能毫无意义。所以想调试时，必须显式指定：

.. code-block:: bash

   cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug
   cmake -B build-rel -DCMAKE_BUILD_TYPE=RelWithDebInfo   # 优化 + 符号，定位崩溃首选

产物位置在紧随其后的一行被钉死：

.. code-block:: cmake
   :caption: CMakeLists.txt:40-41

   set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
   set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

所有可执行文件和动态库都堆在 ``build/bin/`` 下，不管它来自 ``tools/cli`` 还是 ``ggml/src/ggml-cuda`` 。
这解释了第 1 章里 ``./build/bin/llama-cli`` 这个路径——它不是约定俗成，而是写死的。

.. code-block:: text
   :caption: build/bin/ 的典型内容

   llama              统一入口（子命令分发）
   llama-cli          命令行对话
   llama-server       HTTP 服务
   llama-bench        基准测试
   llama-quantize     量化
   libllama.so        核心库（BUILD_SHARED_LIBS=ON 时）
   libggml.so, libggml-base.so, libggml-cpu.so

第三件事：启用了哪些后端
============================

这是选项表里最长、也最容易踩坑的一部分。llama.cpp 把后端开关统一收在 ``GGML_*`` 命名空间下：

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - 选项
     - 默认
     - 作用
   * - ``GGML_CUDA``
     - OFF
     - NVIDIA GPU，含量化 GEMM 与 Flash Attention
   * - ``GGML_METAL``
     - macOS 上 ON
     - Apple Silicon，默认开启
   * - ``GGML_VULKAN``
     - OFF
     - 跨厂商 GPU
   * - ``GGML_SYCL``
     - OFF
     - Intel GPU（oneAPI）
   * - ``GGML_HIP``
     - OFF
     - AMD ROCm
   * - ``GGML_MUSA``
     - OFF
     - 摩尔线程
   * - ``GGML_CANN``
     - OFF
     - 华为昇腾
   * - ``GGML_OPENCL``
     - OFF
     - 移动端 / Adreno
   * - ``GGML_OPENVINO``
     - OFF
     - Intel 推理引擎
   * - ``GGML_BLAS``
     - OFF
     - 任意 BLAS 库加速大矩阵乘
   * - ``GGML_RPC``
     - OFF
     - 远程后端
   * - ``GGML_WEBGPU``
     - OFF
     - 浏览器
   * - ``GGML_NATIVE``
     - ON
     - 针对本机 CPU 指令集优化（``-march=native``）

一个高频误区：**``GGML_CUDA=ON`` 不等于"只用 GPU"** 。CPU 后端永远会被编进去，运行时由
``-ngl`` 决定多少层放到 GPU。多后端同时存在时，靠调度器在算子级别分配（第 8 章）。所以在
``GGML_CUDA=ON`` 的机器上依然可以跑纯 CPU 推理，只是二进制更大、启动时多枚举一个后端。

还有一批性能/形态相关的开关：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 选项
     - 说明
   * - ``GGML_LTO``
     - 链接时优化，全量构建更慢，运行更快
   * - ``GGML_CCACHE``
     - 有 ccache 就自动用，默认 ON
   * - ``GGML_CUDA_FA``
     - 编译 CUDA Flash Attention kernel，默认 ON
   * - ``GGML_CUDA_GRAPHS``
     - 用 CUDA Graph 降低 kernel launch 开销
   * - ``BUILD_SHARED_LIBS``
     - 编成动态库；嵌入式部署常用静态库
   * - ``GGML_BACKEND_DL``
     - 后端编成独立动态库、运行时加载（需要先开 ``BUILD_SHARED_LIBS``）
   * - ``GGML_CPU_REPACK``
     - 运行时把 Q4_0 重打包成更快的布局，默认 ON

``GGML_BACKEND_DL`` 是发布版常用的一种方案：一个二进制，后端按需加载，避免为每种 GPU 出一个包。
代价是启动时要动态链接，且路径必须找得到。

被弃用的那些 ``LLAMA_*`` 选项
=================================

如果你照着两年前的博客构建，会看到 ``-DLLAMA_CUBLAS=ON`` 、``-DLLAMA_METAL=ON`` 、
``-DLLAMA_CURL=ON`` 这类写法。现在它们的状态是：

.. code-block:: cmake
   :caption: CMakeLists.txt:186-195

   llama_option_depr(FATAL_ERROR LLAMA_CUBLAS              GGML_CUDA)
   llama_option_depr(WARNING     LLAMA_CUDA                GGML_CUDA)
   llama_option_depr(WARNING     LLAMA_METAL               GGML_METAL)
   llama_option_depr(WARNING     LLAMA_NATIVE              GGML_NATIVE)
   llama_option_depr(WARNING     LLAMA_RPC                 GGML_RPC)
   llama_option_depr(WARNING     LLAMA_SYCL                GGML_SYCL)
   llama_option_depr(WARNING     LLAMA_CANN                GGML_CANN)
   llama_option_depr(WARNING     LLAMA_CURL)

注意第一个用的是 ``FATAL_ERROR`` ——``LLAMA_CUBLAS`` 会让 CMake 直接失败，强制你改用 ``GGML_CUDA`` 。
其余是警告后自动转发到新名字。

``LLAMA_CURL`` 更特殊：它没有对应的新名字，属于**功能整体移除**。早期下载 ``-hf`` 模型依赖 libcurl，
需要显式开启；现在下载走仓库内 vendored 的 ``cpp-httplib``
（``common/download.cpp`` 直接包含 ``httplib::Client`` ），HTTPS 由 ``LLAMA_OPENSSL`` 控制，默认 ON。
所以现代构建不需要、也不应该再传 ``-DLLAMA_CURL`` 。

CMakePresets：官方推荐的构建方式
====================================

仓库根目录有一份 `CMakePresets.json <file:///home/gzz/source/llama.cpp/CMakePresets.json>`__ ，把常见组合
预设好了（Ninja 生成器、各平台工具链、Debug/Release/Static 变体）：

.. code-block:: bash

   # 查看所有预设
   cmake --list-presets

   # Linux x86_64 + GCC + Release
   cmake --preset x64-linux-gcc-release
   cmake --build build-x64-linux-gcc-release -j$(nproc)

用预设的好处是：构建目录名（``build-<preset>`` ）、生成器、编译选项都固定，切换配置时不会互相污染
CMake 缓存——手工 ``cmake -B build -D...`` 时最常见的坑，就是改了选项忘了清缓存，结果新旧配置混在一起。

第三方如何集成
==================

llama.cpp 被大量项目嵌入使用，主要有三种方式。

**方式一：作为子目录（源码级集成）** 。适合需要跟着上游更新、或要定制编译选项的项目：

.. code-block:: cmake
   :caption: 在自己的 CMakeLists.txt 中

   set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
   set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
   set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
   set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
   set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
   set(GGML_CUDA            ON  CACHE BOOL "" FORCE)

   add_subdirectory(third_party/llama.cpp)
   target_link_libraries(my_app PRIVATE llama)

关键是**在 ``add_subdirectory`` 之前**把 ``LLAMA_BUILD_*`` 全部关掉，否则会连带编出一堆用不到的程序。

**方式二：安装后 find_package** 。项目会导出 CMake 包配置和 pkg-config 文件：

.. code-block:: bash

   cmake --install build --prefix /usr/local
   # 生成 llama-config.cmake、llama.pc

之后下游可以 ``find_package(llama REQUIRED)`` 并链接 ``llama`` 目标，GGML 侧也可以直接链接
``ggml::ggml`` 这个别名目标（``ggml/src/CMakeLists.txt:359`` 定义）。

**方式三：语言绑定自行构建** 。以 llama-cpp-python 为例：它不重新实现推理，而是在安装时调用 CMake
编译 llama.cpp，再通过 ctypes 绑定 C API。所以它的后端开关通过 CMake 变量传递，常见写法是：

.. code-block:: bash

   CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

理解了本节的选项表，这类命令就不再神秘——它们只是把同一批 ``-D`` 参数转交给了 CMake。

常见构建失败
================

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - 现象
     - 原因与处理
   * - ``Could NOT find CUDAToolkit``
     - 没装 CUDA Toolkit 或 ``nvcc`` 不在 PATH；确认 ``nvcc --version``
   * - 编译通过但运行时没有 GPU
     - 只装了驱动没装 toolkit（或反之）；用 ``llama-cli --list-devices`` 确认后端被枚举
   * - ``error: unsupported gpu architecture``
     - 显卡算力高于编译时指定的架构；调整 ``CMAKE_CUDA_ARCHITECTURES``
   * - 链接时 OOM 或被 OOM killer 杀掉
     - ``-j`` 开太大，每个编译单元都在吃内存；降到物理核心数或更低
   * - 改了选项但行为没变
     - CMake 缓存没刷新；删掉构建目录重来，或改用 presets
   * - Metal 编译报 shader 错误
     - Xcode/Command Line Tools 版本与 Metal 工具链不匹配；更新工具链
   * - ``undefined reference to ggml_*``
     - 只链了 ``llama`` 没链 ggml，或静态库顺序不对；用导出的目标而不是手写 ``-l``

构建完成后，建议跑两个自检：

.. code-block:: bash

   ./build/bin/llama-cli --version
   ./build/bin/test-backend-ops        # 逐算子比对后端与 CPU 参考结果

``test-backend-ops`` 是写后端时最重要的测试：它会把每个算子在各后端上的输出与 CPU 实现对比，任何
精度偏差都会被抓出来。第 8 章会详细讲它的用法。

小结
============

- CMake 做三件事：决定目标（``LLAMA_BUILD_*`` ）、决定后端（``GGML_*`` ）、决定产物位置（``build/bin``）
- ``LLAMA_STANDALONE`` 决定默认值：单独构建编全套，作为子目录只编库
- 默认 ``CMAKE_BUILD_TYPE=Release`` ，测性能必须用 Release 或 RelWithDebInfo
- 后端开关统一为 ``GGML_*`` ；旧的 ``LLAMA_CUBLAS`` 会直接报错，``LLAMA_CURL`` 已被移除
- ``GGML_CUDA=ON`` 不排斥 CPU 后端，两者共存、运行时按 ``-ngl`` 分配
- 集成方式有三种：子目录、``find_package(llama)`` 、语言绑定代构建
- 构建后先跑 ``--version`` 与 ``test-backend-ops`` 自检

到这里，第 2 章结束了：我们知道了数据怎么流动、代码放在哪里、二进制怎么产生。但从下一章开始，我们要
真正潜到最底层——那个只有张量、计算图和算子，没有"模型"概念的世界。第 3 章从 GGML 的一张二维张量
开始。
