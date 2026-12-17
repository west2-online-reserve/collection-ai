# 作业 4：Vibe Coding — TODO List

只用提示词指挥 AI，完成一个 FastAPI + Vue 3 的 TODO List：增删改查、分页、逻辑删除、README、API 测试脚本。一共做了两次，两次都只发了一条提示词，分别交给 DeepSeek Harness 和 Claude Code。每次完成后都独立复验，最后在思考文档里回答题目提出的 6 个问题。

## 目录

| 路径 | 内容 |
| --- | --- |
| [思考文档.md](思考文档.md) | 6 个思考问题的回答；末尾补充了 Memo Codex 5.5、DeepSeek 版、Claude 版的三方对比 |
| [需求验收清单.md](需求验收清单.md) | 自己写的验收标准 |
| [01-DeepSeek版/](01-DeepSeek版/README.md) | 第一次：DeepSeek Harness 完成的项目、完整对话记录和走查截图 |
| [02-Claude版/](02-Claude版/README.md) | 第二次：Claude Code 完成的项目、完整对话记录和截图 |

每个版本的目录结构相同：

```text
0X-…版/
├── README.md          # 过程、快速运行、复验结果
├── AI对话记录.md       # 由本地会话文件转换的完整对话
├── images/            # 前端截图
└── todo-app/          # AI 生成的完整项目（部署方法见其中的 README）
```

## 两次结果概览

| 项 | 01 DeepSeek 版 | 02 Claude 版 |
| --- | --- | --- |
| AI 与模型 | DeepSeek Harness，`DeepSeek-V4.1-Flash 1214` | Claude Code，`claude-opus-5-5` |
| 用时 | 约 1 小时（开启团队模式，分出 5 个子代理） | 约 12 分钟 |
| 代码规模（不含依赖） | 约 1.65 万行 | 约 2400 行 |
| 自带测试 | `scripts/api_test.py` 51 项通过 | `tests/api_test.py` 13 组通过 |
| 独立复验 | 逻辑删除、分页、参数校验、前端走查、从零部署均通过 | 逻辑删除、分页、参数校验、前端抽查、从零部署均通过 |
| 主要问题 | 出现过“声称已验证、实际没有做”的情况；自行读取了需求验收清单 | 参数校验的报错直接显示 Pydantic 英文原文 |
