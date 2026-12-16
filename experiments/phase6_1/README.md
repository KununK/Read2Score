# 阶段 6.1 复算

本目录为独立实验。保留工作区的历史数据路径和原始题序。无需 GPU。所有脚本使用 Python 3.12，推荐从 Read2Score 根目录运行。原始公开数据的版本与提取协议见阶段 5.2 和阶段六。

## 仅用本地回执复核

离线复算不询问 OpenAI，且不需要读取、准备或导出任何密钥。以下脚本会更新阶段 6.1 统计产物。从归档复算请在副本操作。复现固定的 CPU 时长应保留已存的 p61-cat 路由计时。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/r2s-phase61-mpl
runner=experiments/math500_control/.venv/bin/python
phase=experiments/phase6_1
for job in family_profiles family_analysis family_overlap; do
    "$runner" -B "$phase/$job.py" || exit 1
done
"$runner" -B "$phase/cat_tests.py" --final || exit 1
"$runner" -B "$phase/contrast61.py" final || exit 1
for job in macro61 observed61 swap61 timing_replay timing_validate family_figure family_notes waves61 tables61 report61; do
    "$runner" -B "$phase/$job.py" || exit 1
done
```

若重新选样与拟合，在生成画像和检验之间插入 [CAT 复算](cat_protocol.md) 的命令，再运行 cat_bound.py 和 cat_mask.py。时间源中的 Harbor 逐试次费用已缓存为 data/phase6_1/timing_harbor，timing_harbor.py 是用于首次获取公开计量字段的独立脚本。

## 数据与检验

- openai61.py 只负责付费采集。有计费风险，常规离线复算无需运行。程序固定官方端点、代理、high、无工具、8 个 worker、逐调用缓存。初始模型列表和短算术题兼容性检查独立完成。audit 为本地输入核验，smoke 与 read 分别是按批次冒烟和正式采集。断点继续时仅接续缺失步骤。拒绝记录保留原响应类别，未读出合规概率的题目保持缺失。
- family_profiles.py 在无标签阶段冻结难度。family_analysis.py 联结真实标签，对所有系统、旗舰和按分匹配系统做分层分析。
- cat_io.panel 返回题号、系统、逐题结果和折号。cat_io.records(extra=True) 与 cat_io.factorial() 给出所有选题波次和预测，waves 每个元素是题号列表的零基下标。
- contrast61.py 的 readout=mean 表示概率全卷均值，gp-IRT 沿用原版读出。observed 指回填已测结果。macro61.py 固定预测重抽系统与参考卷，SWE 共享切片的抽样权重联动。effect 表中收益为改动前减改动后，paired 表为左侧减右侧。
- protect.py before 仅在全新运行开始前创建清单。审计以当时清单为准。audit61.py --quick 做离线表、图片与链接核验，完整 audit61.py 还读取本机未跟踪配置以核验明文泄漏、检查保护清单并生成 checks.json。全量检查不输出密钥文本。
