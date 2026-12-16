# Phase 6 · Read2Score

所有命令从 Read2Score 仓库根目录执行。正式评分缓存为 `outputs/p6-final/<pool>`，每个设计文件锁定题号、系统顺序、五折划分、真值及距离矩阵 SHA-256。`outputs/p6-evaluation` 为续传完成前的联调记录，不用于交付。原始归档、GAIA 附件与标注只用于本地授权研究，勿将原始文件加入版本控制。

## 现有数据的离线复算

准备 CORE45 或运行含 `audit6.py` 的复算前，请从 CORE-Bench 官方发布说明取得数据集口令，在当前 Bash 会话执行 `read -rs -p "CORE-Bench passphrase " COREBENCH_PASSPHRASE` 和 `export COREBENCH_PASSPHRASE`。脚本通过标准输入交给 GPG。用完后执行 `unset COREBENCH_PASSPHRASE`。

```bash
bash experiments/phase6/finish6.sh
```

该命令需要完整的 HAL 校验、已有读题回执及所有池的折外预测。它不会发起付费调用。若要从缓存的题图和真值重新生成评测，使用以下参数，已有且设计一致的折文件会继续复用。

```bash
bash experiments/phase6/finish6.sh Public500 Rest400 Controlled100 Terminal89 BFCL800 \
    GAIA165 TAU-Airline50 CORE45 TAU-Airline50-listed TAU-Airline50-strict PTA-Verified70
```

分析使用 `experiments/math500_control/.venv/bin/python`，并禁用 Python 字节码写入。并行调度直接导入阶段 5.2 的 FIFO 实现。历史起始快照只在本阶段开始前创建一次。结束校验与之比对，后续如果其他工作更新了这些历史目录，校验会如实报出差异。输出目录为 `../report/Read2Score/12_15_phase6/`。耗时字段来自日志和已保存的路由计时，新机器从零执行会产生不同的 CPU 耗时。

## 数据与代码

- `hal_pipeline.py` 以官方 HF 提交哈希和 Git LFS SHA-256 校验每个公开包。使用系统 Python 与官方解密实现，参数 `--available` 从本地包重建，`--resume` 按固定 revision 续传。先取任务汇总，再核查叶子调用，计量排除独立于评分排除。
- `tasks.py`、`gaia.py` 生成白名单材料。`reader.py` 是单独的网络推理入口，有计费行为，不在离线流程中调用。每组须先通过 3 题冒烟。人类标注只在 `panels.py` 冻结题图后以 `gaia_official.py verify` 读取，后者需要授权的官方文件。`gaia_official.py fetch` 从无回显终端接收令牌。
- `evaluate6.py` 复用历史 2PL、KRR、固定双视图方法，并接入三套小样本适配和官方 Fluid。`swe6.py` 统一无效 b=0，旧口径留作敏感性对照。训练与测试索引、随机抽题设计和各系统精确题号均存于 NPZ。索引从 0 开始，对应相邻 design.json 的 ids。
- `pta_inputs.py` 对齐发布包。`pta_run.py 0` 到 `pta_run.py 4` 分别在包含 CPU PyTorch 和 pandas 的环境中执行各折。`pta_compare.py` 对同一系统池做四方法直接比较。PTA 的系统量与 Public500 不同。
- `stats6.py` 进行双向配对重抽、估分、排序和 Holm 校正。`recheck6.py` 独立检查统计结果与未选标签翻转。各折合并后先对全体系统计算精度，再按逐题计量完整性取子集。
- `runtime6.py`、`runtime_extra.py`、`runtime_ci.py` 生成核心计量、其余基线的逐系统回放，以及固定队列的系统级配对区间。金额单位为 USD，画像另列人民币报价。空白代表缺证据。
- `difficulty6.py` 和 `figures6.py` 生成三张主图。`report6.py` 生成中文主报告与附表。`audit6.py` 核验数据、凭证格式、图版和相对链接。`protect.py after` 只读重算历史 SHA-256。
