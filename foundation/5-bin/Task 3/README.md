# Foundation 3：简单 AI 认识

题目：[foundation3.md](https://github.com/5-bin/learn-AI/blob/main/docs/work-2026/foundation/foundation3.md)。作业 3 已被题目标记为废弃，未完成。

| 作业 | 内容 | 交付物 |
| --- | --- | --- |
| [作业 1：AI 压力测试](作业1_AI压力测试/) | 在 DeepSeek 网页版开启深度思考、关闭联网，提 5 个问题，检验幻觉与回答的可信度 | [README](作业1_AI压力测试/README.md)、截图 |
| [作业 2：AI 原理实验](作业2_AI原理实验/) | 本地运行零样本分类、BERT 填空、Qwen 系统提示词三个实验 | [README](作业2_AI原理实验/README.md)、[experiments.ipynb](作业2_AI原理实验/experiments.ipynb)、[requirements.txt](作业2_AI原理实验/requirements.txt) |
| [作业 4：Vibe Coding](作业4_VibeCoding/) | 用 DeepSeek Harness 完成 FastAPI + Vue 3 的 TODO List，独立复验，并回答思考问题 | [README](作业4_VibeCoding/README.md)、[todo-app/](作业4_VibeCoding/todo-app/)、[AI对话记录](作业4_VibeCoding/AI对话记录.md)、[思考文档](作业4_VibeCoding/思考文档.md) |
| [作业 4（Claude 版）](作业4_Claude/) | 用 Claude Code 以一条提示词重做作业 4，并与 DeepSeek 版、Memo Codex 5.5 对比 | [README](作业4_Claude/README.md)、[todo-app/](作业4_Claude/todo-app/)、[AI对话记录](作业4_Claude/AI对话记录.md) |

## 运行环境

- 作业 2：Python 3.13，在 `Task 3/` 下创建 `.venv`，然后执行 `pip install -r 作业2_AI原理实验/requirements.txt`。首次运行会从 Hugging Face 下载模型，缓存到 `~/.cache/huggingface`。
- 作业 4：需要 Python 3.11 及以上、Node.js 22.12 及以上，所有依赖都安装在各自的 `todo-app/` 目录内。具体步骤见 [DeepSeek 版](作业4_VibeCoding/todo-app/README.md)、[Claude 版](作业4_Claude/todo-app/README.md) 的 README。
