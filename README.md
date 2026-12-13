# 深入浅出 llama.cpp

从源码出发理解 llama.cpp 的设计与实现：GGML 张量库、GGUF 模型格式、量化、KV Cache、推理主循环、采样、后端与性能优化。

## 版本基线

- llama.cpp 主线 `b10696`（commit `0b5be7e4a`，2026-08-30）
- 文中引用的源码路径与行号均基于该版本核对，上游更新后可能偏移

## 文档

- 仓库：<https://github.com/noisystreet/deep_dive_into_llamacpp>
- 在线阅读：<https://noisystreet.github.io/deep_dive_into_llamacpp/>

## 目录结构

```
source/
├── preface/                   # 前言
├── chapter_01_intro/          # llama.cpp 简介
├── chapter_02_overview/       # 整体架构
├── chapter_03_ggml/           # GGML 张量库
├── chapter_04_gguf/           # GGUF 模型格式
├── chapter_05_quantization/   # 量化
├── chapter_06_inference/      # 模型加载与推理
├── chapter_07_sampling/       # 采样与解码
├── chapter_08_backends/       # 后端实现
├── chapter_09_optimization/   # 性能优化
├── chapter_10_ecosystem/      # 服务与生态
└── appendix/                  # 附录（术语表等）
```

## 本地构建

```bash
pip install -r requirements.txt

make html                                  # 构建 HTML 到 _build/html
make serve                                 # 构建并启动本地预览（默认 8000 端口）
make serve PORT=8080                       # 指定端口
make html SPHINXOPTS="-W --keep-going"     # 严格模式：警告即失败
make clean                                 # 清理构建产物
```

`make html` 会先运行 `scripts/precommit-check.sh` 做 RST 语法检查（警告不阻塞构建）。

## 检查脚本

```bash
bash scripts/precommit-check.sh     # RST 语法、粗体/行内代码格式
python3 scripts/validate-glossary.py # 术语表引用校验
bash scripts/check-links.sh --warn  # 外链可达性检查
```

CI（GitHub Actions）在提交与 PR 时依次执行上述检查与 `make html SPHINXOPTS="-W"`（警告即失败），外链检查按周定时运行。

## 许可证

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
