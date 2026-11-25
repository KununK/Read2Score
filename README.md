# Read2Score

路线一在 SWE-bench Verified 官方 test split 的前 100 题上逐题比较两次独立会话。同一个 OpenHands CLI 默认 Agent 使用 DeepSeek Flash。Baseline 真正做题，Assessment 在做题前读题，预测自己能否通过官方评分。

## 运行

在项目目录执行。需要现有的 `.venv`、`.env`、Docker、SWE-bench 任务镜像及可移植 Python 3.12。

```bash
.venv/bin/python -B prepare_data.py
set -a
source .env
set +a
.venv/bin/python -u -B baseline.py --output outputs/baseline100
.venv/bin/python -u -B assessment.py --limit 3 \
  --baseline outputs/baseline100 --output outputs/assessment-first3
```

每次运行使用新输出目录。已有 `outputs/baseline100` 时可直接运行自评命令。运行全部 100 题时，去掉 `--limit 3` 并更换输出目录。已有官方 Parquet 可用 `prepare_data.py --source /path/to/test.parquet` 离线准备，脚本校验固定版本的 SHA-256。

## 输入、预算与计分

- 两个会话各自在新的容器和 OpenHands 会话中开始，使用同一份 Issue、同一任务镜像、同一干净的 base commit。Assessment 的英文指令要求 Agent 判断自己独立做一次这道题能否通过。官方测试补丁、参考答案、Baseline 补丁、执行记录和标签不进入自评上下文。
- Baseline 使用默认编辑器和终端，可修改文件、运行测试。Assessment 使用只读仓库工具，可列出 Git 跟踪路径、搜索文本、用 OpenHands 文件查看器读源码和测试、分页读取资源的原始字节。双方均可使用会话内任务清单。
- 默认每题 150 个 OpenHands 步骤、1800 秒。两个入口用同一模型配置，单次生成上限为 8192 token。Assessment 的 `--max-steps` 和 `--timeout` 控制读题预算。做题与读题预算记录在运行配置中，两个模式的提示词均省略预算。双方都在原会话中处理单轮输出截断。被截断的正文或结束指令不能结束会话，普通工具调用由 OpenHands 校验。
- Baseline 将可取得的补丁批量送官方评分。通过记 1，未通过及确认的空补丁记 0。外部故障保留原因。Assessment 要求最终答案严格为 0 或 1。格式无效、读题预算耗尽等 Agent 自身失败记兜底 0，照常与真实标签比较。外部故障留空并记录原因。
- `results.jsonl` 每题记录输出、状态、模型调用数、token 和耗时。`tasks/` 保存逐题明细和日志，`evaluation/` 保存官方评分产物。配对后 `summary.json` 在双方均可计分的同一组题上报告逐题准确率、真实通过率、预测通过率与两者绝对误差。覆盖率的分母是本次计划题数。

`baseline.py`、`assessment.py` 分别负责评分和配对。`src/task_run.py` 准备工作区并启动会话，`src/openhands_runner.py` 是两个模式共用的 OpenHands 运行器，`src/assessment_tools.py` 实现自评的只读权限。`src/model_relay.py` 记录 API 用量，`src/swebench_grade.py` 对接官方评分器。
