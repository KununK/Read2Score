# Read2Score

路线一在固定的 150 道 SWE-bench Verified 题上直接自评通过或失败。DeepSeek Flash 使用正式实验的基础系统提示、模型设置和增强只读工具。最终回答只接受字面 `0` 或 `1`。单轮生成截断后沿用最近完整的对话，在原预算内继续自评。预算耗尽后仍截断、输出格式无效、调用失败或快照错误时，保留缺失及原因。

## 运行

使用本目录的 `.venv`、`.env` 和 `data/`。运行依赖服务器上固定摘要的 Docker 镜像和 DeepSeek API。仓库快照与评测数据分开，后者仅供官方评分器使用。

```bash
cd /data/vlm/dyx/Read2Score
set -a; source .env; set +a
.venv/bin/python -B run.py --stage all --run-id reproduce-formal150
```

使用 `--stage assess` 单独自评，使用 `--stage baseline` 执行 OpenHands 并评分，使用相同的运行 ID 配对两者。相同运行 ID 下已有的逐题记录会跳过。模型与评分默认并发分别为 4 和 2。

## 标签和指标

评分器接收原始补丁。官方结果歧义、评测器异常或缺少可评分补丁的题保留缺失标签。历史评分、原始补丁和对照预测归档在 `data/history/` 与 `data/legacy_predictions.json`。已完成的 `outputs/binary-formal150/` 保留原始实验数据。

产物位于 `outputs/<run-id>/`。逐题文件分为 `assessment/` 与 `labels/`，最终由 `results.jsonl` 对齐。`summary.json` 汇总覆盖率、估分误差、通过/失败错判方向，并在同一组可配对题上比较历史自评和固定 70% 的估分。固定 70% 取自历史 Pilot 的真实通过率。
