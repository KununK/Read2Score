# Read2Score 阶段二

在 Read2Score 根目录运行。SWE 只使用 `data/verified-first100.json`。模型密钥从本机环境或项目的 `.env` 加载。各组默认 6 个任务并发，采用 OpenHands CLI 默认工具。每个新配置先实做、评分和自评各 3 题，再依次跑正式实做、官方评分与各自评组。H150 复用原有 4 组。跨模式只使用 H150 的官方标签。

## SWE 与本地服务

```bash
.venv/bin/python -B -u experiments/phase2/matrix.py dsflash-h25
.venv/bin/python -B -u experiments/phase2/matrix.py dsflash-h15
.venv/bin/python -B -u experiments/phase2/matrix.py dsflash-nothink
.venv/bin/python -B -u experiments/phase2/matrix.py dsflash-cross
.venv/bin/python -B -u experiments/phase2/local_sequence.py
```

最后一条用于全新的服务日志目录。顺序为 7B Coder、14B Coder、30B Coder、普通 7B 数学。启动前脚本读取 nvidia-smi，选择空闲 GPU，通过本地缓存离线加载模型，结束后发送 SIGTERM 并检查显存释放。已存在的服务目录会阻止重复启动。如需查看或接管已运行的首个 SWE 组，可在确认对应服务与 matrix.py 仍在运行后用 `--start q25c7 --follow`。单独运行 serve.py 时，在本次新建的日志目录内创建 STOP 文件可正常关闭该服务。

probe.py 的独立样例不执行命令。若 Hermes 模型不自发输出原生工具调用，最后一条协议测试用已知 XML 检查自动解析，选项保存在 probe.json。评测任务不注入这条示例、不强制选工具，也不转换模型返回的 Markdown。冒烟检查实际请求、工作区、预算和严格解析。空补丁、格式错误、触顶、主动提前作答均保留为实测行为。

实验目录只新建。已完成的目录须通过配置与题号比对才能复用。基础设施失败只补缺失题，使用新的 -retryN 目录。若自评进程中断，先检查原进程是否已退出，再从逐题 JSON 恢复。合并结果保存在新的 -paired 目录，逐题记录 source_run。若官方评分器在可选容器清点阶段退出，优先从已有测试报告恢复官方汇总。

## 数学对照与汇总

独立环境在 `experiments/math500_control/.venv`，包版本见同目录 requirements.txt。脚本会核验固定数据快照的 SHA-256，默认每个配置先 3 题再 500 题。本地数学由上面的服务序列启动，以下第一条仅运行 DeepSeek。后两条只读取已有实验，重新生成汇总、图表并交叉核实。中文正文在报告目录单独撰写。

```bash
experiments/math500_control/.venv/bin/python -B -u experiments/math500_control/run_math500.py
experiments/math500_control/.venv/bin/python -B experiments/phase2/export.py
experiments/math500_control/.venv/bin/python -B experiments/phase2/audit.py
```

CSV 中的 *_pp 为百分点，其他比例均为 0 到 1 的小数或相对倍数，level=0 代表全集。输出缺失表示对应指标无定义或日志未记录。math_audit.csv 中的手工等价候选仅用于敏感性分析，主表始终沿用原始 Math-Verify 标签。
