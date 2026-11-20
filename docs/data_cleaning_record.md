# 数据清洗记录（阶段 1 归档）

> 归档日期：2026-11-18。这份文档记录清洗**做了什么、按什么顺序、每一步影响多少行、依据哪一讲**，以及产出文件的校验值，供报告和以后核对使用。
>
> 以后如果改了清洗规则，在第 8 节追加一条变更记录，并更新第 6 节的校验值；前面的内容只改数字，不删除历史。
>
> 相关文档：各列的定义见 [`data_dictionary.md`](data_dictionary.md)；为什么这样处理（排查过程、更正记录）见 [`data_investigation_log.md`](data_investigation_log.md)；每种方法的课程出处见 [`lecture_methods_for_data_processing.md`](lecture_methods_for_data_processing.md)（下文 “方案 问题 N” 指那份文档的小节）。

## 1. 输入

| 项目 | 内容 |
|---|---|
| 数据集 | City of Seattle Building Permits，`76t5-zqzr` |
| 快照文件 | `data/raw/snapshot_2026-11-18/building_permits_full.csv.gz`，194,330 行 × 41 列 |
| 下载时间 | 2026-11-18 11:39 UTC（`src/download_snapshot.py`）；数据集最后更新 2026-11-17 17:38 UTC |
| 快照 SHA-256 | `20de247da4127f922096015d1a08ed96ab728671a161e8f21fe8172c058fe479`（记录在 `snapshot_info.json`，`clean.py` 每次运行先核对） |
| 读取的列 | 11 个受理时已知的列（`features.ALLOWED_RAW`：permittypedesc、permittypemapped、permitclass、housingcategory、dependentbuilding、estprojectcost、originalzip、latitude、longitude、applieddate、description），加 4 个标签 / ID 列（permitnum、originaladdress1、statuscurrent、issueddate）。其余 26 列不读 |

## 2. 清洗步骤（按 `src/clean.py` 的执行顺序）

| # | 步骤 | 规则 | 影响 | 代码 | 课程依据 |
|---|---|---|---|---|---|
| 1 | 核对快照 | SHA-256 必须和 `snapshot_info.json` 一致，否则停止 | — | `clean.load` | 全程规则：快照冻结 |
| 2 | 只读白名单列 | 只读上面 15 列；签发后才填的字段一律不读 | 26 列不读 | `clean.load`、`features.ALLOWED_RAW` | L2 p64、p86；L3 p42、p51（方案 问题 7） |
| 3 | 删除没有有效受理日期的行 | `AppliedDate` 无法解析，或年份 ≤ 1950（1900 占位值） | −46,204 行（其中 21 行是 1900 占位） | `clean.clean_rows` | L3 p38 |
| 4 | 删除日期矛盾的行 | 签发早于受理，或签发日期是 1900 占位值 | −15 行 | `clean.clean_rows` | L3 p38 |
| 5 | 区分结果 | 有签发日期 → `issued`；状态为 Canceled / Withdrawn / Expired / Denied / Closed / Completed → `terminated`；其余 → `open` | 139,178 / 4,310 / 4,623 | `clean.add_outcome` | L2 p86–90（方案 问题 2） |
| 6 | 目标和随访 | `wait_days` = 签发 − 受理（只给已签发的）；`followup_days` = 2026-11-17 − 受理；≥ 540 天标 1 | test 的 5,585 条中 5,041 条随访 ≥ 540 天 | `clean.add_outcome` | L2 p90 + 课外 G1（方案 问题 1） |
| 7 | 切分 | `split_time` 按受理日期：old < 2015-01 ≤ train < 2023-07 ≤ val < 2024-07 ≤ test < 2025-07 ≤ recent；`split_random` 只给已签发行，80/20、seed 42、文件顺序 | 已签发：train 60,922 / val 5,162 / test 5,585；random 111,342 / 27,836 | `clean.add_splits` | L9 p7–9、L6 p5（方案 问题 9） |
| 8 | 许可证类型 | “Tenant Improvment” → “Tenant Improvement”；空值或 “NONE” → “Unknown-” + `PermitTypeMapped` | 修正拼写 4,889 行；补类型 4,883 行（Unknown-Demolition 3,829、Grading 590、Building 387、Roof 77） | `features.permit_type` | L3 p38、L2 p95（方案 问题 5） |
| 9 | 用途、住房类别、依附建筑 | `PermitClass` 空 → “Unknown”；`HousingCategory` 空 → “Not housing”；`DependentBuilding` 转成 0/1 | Unknown 3,395 行（都在 2019 年前）；Not housing 42,194 行；DependentBuilding = 1 有 3,511 行 | `features.build_rule_features` | L3 p22、L2 p86 |
| 10 | ZIP | 取前 5 位，必须是 98xxx，否则记为缺失 | 缺失或格式错误 5,964 行（4.0%）；合法 ZIP 35 个 | `features.zip5` | L3 p38 |
| 11 | 坐标 | 经纬度换算成以 (47.6, −122.33) 为原点的公里 | 缺失 216 行 | `features.to_km` | L3 p12（方案 问题 6） |
| 12 | 成本 | `CostStatus`：正数 / 0 / 未录入（空值）；`LogCost` = log10(成本)，只在成本 > 0 时有值；`CostBand` 用于显示 | 133,755 / 2,086 / 12,270；`LogCost` 缺失 14,356 行 | `features.cost_status`、`log_cost`、`cost_band` | L2 p86、p89；L3 p12、p31（方案 问题 3） |
| 13 | 时间特征 | `AppliedYear`、`AppliedMonth`（字符串）、`Era`（≤2019 / 2020 / 2021+） | ≤2019 104,227 / 2020 6,549 / 2021+ 37,335 | `features.era` | L3 p12（方案 问题 1） |
| 14 | 描述 | 先删除签发结果后追加的文字（`LEAKY_TEXT`），再生成 30 个关键词标记和 `desc_clean` | 10,678 行有追加文字（其中已签发 8,871 行）；6 行清空后为空 | `features.clean_description`、`keyword_flags` | L2 p93、L3 p37–38、L8 p51（方案 问题 4） |
| 15 | 项目组 | `ProjectGroup` = 规范化地址（大写、合并空格）+ 受理日 | 5,710 组有 ≥ 2 张许可证 | `features.project_group` | L2 p96、L3 p39（方案 问题 8） |
| 16 | 交叉核对 | 6 个计数必须和 `dataset_investigation.json` 一致，否则停止 | 全部一致（第 5 节） | `clean.cross_check` | — |
| 17 | 写出 | 处理后的数据、审计表、计数汇总 | 148,111 行 × 54 列；审计表 536 行 | `clean.main` | — |

各结果在切分中的分布（行数）：

| split_time | issued | terminated | open |
|---|---|---|---|
| old（< 2015） | 60,969 | 1,890 | 173 |
| train | 60,922 | 2,187 | 1,402 |
| val | 5,162 | 66 | 409 |
| test | 5,585 | 78 | 479 |
| recent（≥ 2025-07，排除） | 6,540 | 89 | 2,160 |

## 3. 清洗里不做、留到训练时做的步骤

这些步骤要从数据里学东西，所以只能在训练集上 fit，放在清洗里会把验证集和测试集的信息带进来（方案 全局原则 2）：

| 步骤 | 实现 | 课程依据 |
|---|---|---|
| ZIP 补全和修正：缺失的 ZIP，或离所在 ZIP 中心点超过 5 km 的 ZIP，用坐标最近的训练集许可证的 ZIP 代替 | `features.ZipFixer` | L3 p25（hot-deck）、L3 p38 |
| 训练集中少于 30 条的类别并入 “Other” | `features.RarePooler` | L3 p13 |
| 线性 / kNN 模型的成本插补（同组中位数）和 z-score | 阶段 3 的训练代码 | L3 p24、p18 |
| TF-IDF 和 TruncatedSVD | 阶段 2 / 3 的训练代码 | L8 p55、L3 p90–92 |

## 4. 有意保留、没有删除的数据

| 保留的内容 | 理由 |
|---|---|
| 极长的等待（最长 6,226 天） | outlier 可以是真实值，长等待正是用户最关心的（L2 p94） |
| 同一项目的多张许可证，以及 155 条除许可证号外完全相同的行 | 它们是不同的许可证，“相似但不重复”（L2 p96、L3 p39）；用 `ProjectGroup` 防止切分泄漏 |
| 成本为 $1 的 1,017 行 | 占位值（成本记在主许可证上），中位等待 1 天，是有含义的真实值；New 且 0 < 成本 < $1,000 的 92 行里有 61 行是 $1，所以不设错误阈值 |
| 终止和在途的申请 | 留在文件里，用 `Outcome` 区分；训练时过滤，审计表和 app 的 “未签发比例” 要用 |
| 2015 年以前的申请（`old`）和 2025-07 以后的申请（`recent`） | 不参与训练和评估，但用于 EDA、年度趋势图和审计 |

## 5. 验证

| 检查 | 结果 |
|---|---|
| 计数和只读排查一致（脚本内断言） | 已签发 139,178；当天签发 31.42%；有追加文字的已签发行 8,871；合法 ZIP 35 个；train 60,922；val 5,162 —— 全部一致 |
| 特征白名单 | 清洗只读白名单列；`check_features()` 拒绝 `StatusCurrent`、审查时长字段等（已测试） |
| 和实验里的预处理一致 | 窗口实验改为读清洗后的数据重跑，所有数字和之前完全相同 |
| 仓库清理前后一致 | 改用普通文件名后重新生成，`permits.csv.gz` 解压后的内容、审计表都和清理前完全相同 |
| 单行输入（app 用法） | `build_rule_features()` 能正常生成特征 |
| 读取类型 | `features.load_permits()` 读出的 `zip_raw`、`AppliedMonth` 是字符串，日期是 datetime，`wait_days` 在 `issued_only=True` 时是整数 |
| 组员 review | **未完成** |

## 6. 产出文件和校验值

| 文件（`data/processed/`） | 大小 | 内容 | SHA-256 |
|---|---|---|---|
| `permits.csv.gz` | 16.5 MB | 148,111 行 × 54 列 | 解压后的内容：`6fe8af4539744004689477b0c6c333228947b3462c4cfab7d70345b64a7e398c` |
| `issuance_audit.csv` | 17 KB | 536 行（受理年 × 类型 × 结果） | `7b760a56a6496ec9aa346bfc4a8a53fc53e238fafdec5c8c29511016cdd062d2` |
| `clean_summary.json` | 7.5 KB | 每一步的计数和交叉核对结果 | `f442bfa58dc8ffceabcfb1c5dc3307b90e09d9caa53da32583ad34537190f6a5` |

`permits.csv.gz` 记录的是**解压后内容**的校验值：gzip 文件头里有写入时间，每次运行 `.gz` 文件本身的校验值都会变，内容不变。核对方法：

```powershell
.venv\Scripts\python -c "import gzip,hashlib; print(hashlib.sha256(gzip.open('data/processed/permits.csv.gz').read()).hexdigest())"
```

## 7. 怎么重新生成

```powershell
.venv\Scripts\python src\check_dataset.py   # 约 20 秒；只读排查，生成交叉核对要用的 dataset_investigation.json
.venv\Scripts\python src\clean.py           # 约 20 秒；写 data/processed/，计数对不上会报错
```

环境：`Final Project/.venv`（Python 3.12，`requirements.txt` 固定版本）。读取处理后的数据一律用 `features.load_permits()`。

## 8. 变更记录

| 日期 | 变更 | 对数据的影响 |
|---|---|---|
| 2026-11-18 | 首次清洗（规则见第 2 节），替代已撤回的第一版 | — |
| 2026-11-18 | 仓库清理：去掉 v2 命名，脚本和输出改用普通文件名（`clean.py`、`features.py`、`data/processed/permits.csv.gz`） | 无：内容和改名前完全相同 |

## 9. 已知局限和待办

- 组员 review `src/clean.py`、`src/features.py`（阶段 1 最后一项）。
- “终止” 沿用第一版的状态集合，包括没有签发日期的 “Completed”（20 行），数量很少。
- test 中有 544 条的随访不足 540 天（2025-05-26 之后受理），test MAE 对最长的等待略偏乐观；报告里要分 test 前后半段说明。
- app 的单行输入没有坐标：阶段 5 用所选 ZIP 在训练集中的中心点代替。
- $1 占位成本在线性模型里是一个极小值，要不要单独加标记，阶段 3 再看。
- 描述和成本在签发前可能被改（官方说明）；它们是否作为特征，由阶段 2 的消融和有 / 无成本对比决定。
