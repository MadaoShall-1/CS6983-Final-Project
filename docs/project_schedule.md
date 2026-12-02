# 项目阶段

> 训练起点已定为 2015 年（依据见 [`data_investigation_log.md`](data_investigation_log.md) 第 4 节）。顺序是**先清洗、再定特征、最后训练**。

## 1. 全程规则

1. **数据快照冻结**在 `snapshot_2026-11-18`（SHA-256 在 `snapshot_info.json`），项目结束前不再重新下载。
2. **顺序**：清洗 → 特征决策 → 训练。调参和选模型只看验证集；**test 只在模型冻结后用一次**，记下版本（文件夹不在 git 里，用脚本和输出文件的 SHA-256 记录，见 `reports/final/test_manifest.json`）。看过 test 之后不再改模型。
3. **每个决定都记下来**：写进 `data_investigation_log.md` 第 6 节，写明依据。
4. **代码和数字都要能解释**：syllabus 的 AI 规定要求能讲清每一行代码和每个数字，并且完整披露 AI 的用法。
5. **只保留最新版本**：第一版的代码、数据、app 和撤回的结果已经删除。训练脚本（阶段 3）和 app（阶段 5）重新写，都用 `features.load_permits()` 读清洗后的数据。

## 2. 阶段总览

| 阶段 | 主要内容 | 完成标准 |
|---|---|---|
| 0 数据核对与方案 ✅ | 官方字段说明、完整快照、两个快照对比、方法方案、只读排查、训练起点实验 | 已完成：3 份文档 + 2 个脚本 |
| 1 清洗与特征代码（只差组员 review） | 把规则写成代码，重新生成处理后的数据，更新数据字典 | 计数与 `dataset_investigation.json` 一致；特征白名单断言通过；有组员 review 过 |
| 2 特征决策（只用验证集）✅ | 文本四组消融；有 / 无成本对比；位置和其他特征组的逐步剔除 | 已完成：10 个输入冻结在 `features.SELECTED_CATS` / `SELECTED_NUMS` |
| 3 模型比较与调参（只用验证集）✅ | 新写训练脚本；在冻结的输入上比较 baselines 和五类模型；在验证集上调参；复核起点和特征清单 | 已完成：选定 HGB，配置冻结在 `reports/model_selection/selection.json` |
| 4 区间、误差分析、test 一次 ✅ | 分位数模型 + CQR 区间；分段误差；同日签发分类器；train + val 重训后跑一次 test | 已完成：指标表在 `reports/final/`，test 只跑了一次；部署模型在 `models/` |
| 5 重写 app ✅ | 表单、文案、估计、相似许可证、历史视图；接入部署模型；全新环境运行 | 全新环境能跑通核心案例 |
| 6 冻结与展示准备 | 代码冻结、核对 app 里的数字、slides、彩排 | 彩排完整走一遍；每个数字都有出处 |
| 7 期末报告 | 初稿 → 互审 → 定稿；吸收展示反馈；AI 使用披露 | 按时提交 |

**依赖关系**：阶段 1 → 2 → 3 → 4 → 5 接入模型 → 6 → 7。app 的表单和历史视图只依赖清洗后的数据，可以在模型完成前先写；报告的数据部分随时可以从 `data_investigation_log.md` 开始写。

## 3. 各阶段任务清单

### 阶段 1　清洗与特征代码

记录见 `data_cleaning_record.md`（清洗步骤、每步影响行数、产出文件校验值）和 `data_investigation_log.md` 第 7 节。

- [x] `config.py`：快照、输出路径、切分日期、540 天随访规则。
- [x] `features.py`：把 `src/window_experiment.py` 里的规则搬过来——类型修正、`CostStatus` + log10 成本、`Era`、坐标换算成公里、ZIP 补全和修正、少于 30 条的类别合并、`ProjectGroup`，加上特征白名单和断言（方案 问题 7）。需要拟合的步骤（ZIP 补全、类别合并）只提供类，到训练时只在训练集上 fit。
- [x] `clean.py`：删除不合理日期；区分已签发 / 终止 / 在途；计算等待天数和随访天数；文本先用 `LEAKY_TEXT` 清洗；生成时间切分和随机切分。
- [x] 输出写到 `data/processed/`；`features.load_permits()` 按正确类型读取。
- [x] 用新快照重算未签发审计表。
- [x] `data_dictionary.md` 更新：统一 ZIP 个数的口径（35 个；46 是含格式错误代码的原始取值数）、新特征、白名单。
- [x] 统计成本明显错误的条数：New 且 0 < 成本 < $1,000 有 92 行，多为 $1 占位值，不设阈值。
- [x] `window_experiment.py` 改为读清洗后的数据、调用 `features.py`，重跑结果和之前完全一致。
- [x] 清理仓库：删除第一版的代码、数据、app、撤回的结果和旧快照，新版本改用普通文件名；重新生成的数据内容与清理前完全相同。
- [ ] 至少一位组员 review 清洗代码（`clean.py`、`features.py`）。

### 阶段 2　特征决策（只用验证集）

记录见 `data_investigation_log.md` 第 8 节；脚本 `src/feature_experiment.py`。

- [x] 文本四组消融：不用文本 / 只用审查路径（STFI、per plan）/ 全部关键词 / TF-IDF。用固定参数的 HGB，报告验证集 MAE 和分段误差。→ 只用审查路径。
- [x] 有成本 / 无成本两版对比。→ 保留成本。
- [x] 位置（精确坐标 / ZIP 中心点 / 只用 ZIP / 只用坐标）和其他特征组的逐步后向剔除（两轮）。→ 只用 ZIP；去掉依附建筑、申请月份、住房类别。
- [x] 按事先定的规则决定，记进日志第 6、8 节；冻结 10 个输入。组内如有异议再改。

### 阶段 3　模型比较与调参（只用验证集）

记录见 `data_investigation_log.md` 第 9 节；脚本 `src/train.py`，结果在 `reports/model_selection/`。

- [x] 新写 `src/train.py`（第一版已删除），用 `load_permits(splits=["train", "val"], issued_only=True)` 读数据，ZIP 补全和类别合并只在训练集上 fit。
- [x] baselines：B0 训练均值、B1 训练中位数、B2 类型 × 用途中位数、B3 再加审查路径（起点在验证集上选）。
- [x] Ridge（`log1p` 目标、one-hot、z-score、交互项）、kNN、决策树、随机森林、HGB（绝对误差损失），都在验证集上调参；最优值落在网格边缘的加宽范围重跑。
- [x] 训练集内按项目分组的 5 折交叉验证，只用来看结果的波动：67.0 ± 1.0。
- [x] 所有模型都用冻结的输入（`features.SELECTED_CATS` / `SELECTED_NUMS`）。
- [x] 用选定的模型复核：2015 起点仍然最好；冻结的输入仍比全部特征好（在 `train.py` 里完成）。
- [x] 分数表、调参记录、分段误差写进 `reports/model_selection/`；选定 HGB，验证集 MAE 65.2。
- [x] 结果分析（`src/analyze_selection.py`，日志第 9.1 节）：偏差、分段误差、相对 B3 的增益来源、permutation importance、调参曲面、和随机森林的一致性。
- [ ] 可选：两阶段（hurdle）模型、stacking（没做；和随机森林高度一致，组合收益预计很小）。

### 阶段 4　区间、误差分析、test 一次

记录见 `data_investigation_log.md` 第 10 节；脚本 `src/validate_uncertainty.py`（只用验证集）、`src/evaluate_test.py`（test 一次 + 保存模型）、`src/analyze_test.py`，共用部分在 `src/final_models.py`；结果在 `reports/final/`。

- [x] 分位数 HGB（0.1 / 0.9）+ CQR，用验证集校准 80% 区间。→ 直接对天数拟合时 q0.1 模型学不动，改为 jitter 后的目标 + 整天 CQR；按事先的规则选按审查路径校准。
- [x] 分段误差：同日 vs 长等待、按类型、核心场景（住宅改建）、test 前半 vs 后半（看删失的影响）。
- [x] 同日签发分类器：ROC-AUC、PR（average precision）、Brier、可靠性表。
- [x] 看 test 之前把所有设置和评估方案写进日志 10.1–10.3；`--dry-run` 只用 train / val 演练。
- [x] train + val 重训点预测和分类器（分位数模型只用 train，保留 val 做校准）→ **test 跑一次**，用 SHA-256 记下版本；按项目 bootstrap 给 95% 区间；报告 MAE / RMSE / log1p MAE / 中位绝对误差和区间覆盖率。
- [x] 在验证集上算 permutation importance（阶段 3 结果分析里已做，日志第 9.1 节）。
- [x] 按实际等待长度分段报告误差。
- [x] 保存部署模型（joblib）：`models/permit_planner.joblib` + `model_info.json`。

### 阶段 5　重写 app

记录见 `data_investigation_log.md` 第 11 节；代码 `app/streamlit_app.py`（页面）+ `app/planner.py`（数据和模型的辅助函数）。

- [x] 新写 `app/streamlit_app.py`（第一版已删除），按 `.claude/launch.json` 和 `.streamlit/config.toml` 的路径。
- [x] 文案用 “从 SDCI 受理完整申请到签发”；说明估计不是保证的签发日期。
- [x] 用户不填成本时：用同组中位数代替，并提示估计更粗。
- [x] 表单字段对应冻结的输入：项目类型、用途、成本（或 “不知道”）、ZIP、受理日期、审查路径（Plan review / STFI / 不确定）。不需要坐标、住房类别、依附建筑。→ 不列 Curb Cut 和 “其他 ZIP”（日志 11.1）。
- [x] 相似许可证和历史视图用清洗后的数据、近期窗口，同一项目只算一次。→ 等待分布用标明范围的区间，没用 log1p 轴直方图（日志 11.3）。
- [x] 显示 “同类申请中最终没有签发的比例”。
- [x] 接入阶段 4 保存的部署模型（`final_models.load_bundle()`、`make_input()`、`predict()`）；核心案例 6 种组合和 `model_info.json` 一致。
- [x] 区间和当天签发概率的说明：区间是整天、按审查路径校准；STFI 区间很窄但约 1/6 比上限慢；超过一年的等待区间也常常不够。数字从 `reports/final/` 读取。
- [x] 小样本时不给估计：训练数据里同一 类型 × 用途 × 审查路径 少于 30 条时只显示相似许可证。
- [x] 按 `requirements.txt` 在全新环境安装并跑通核心案例：$30,000 地下室卫生间、Residential、ZIP 98122、7 月申请。→ 全新克隆 + 新虚拟环境，`app/check_app.py` 全部通过（日志 11.5）。
- [x] 审图的区间按审查轮次拆开：相似项目里 1 / 2 / 3 / 4 轮以上各自的占比、典型等待和中间一半；轮次只作描述，不是模型输入（日志 11.7）。轮次预测头试过，不降 MAE，模型不变（日志第 12 节）。`app/check_app.py` 加了对应检查。
- [ ] 组员试用 app，收集文案和布局的反馈。
- [x] Dockerfile（项目提交要求使用 Docker，不再是可选项）：`Dockerfile` + `compose.yaml` + `.dockerignore`；容器里 `app/check_app.py` 全部通过（日志 11.8）。

### 阶段 6　冻结与展示准备

- [ ] 代码冻结，打一个 commit 或 tag，之后只修展示中发现的 bug。
- [ ] 逐项核对 app 里的计数、中位数、区间和数据是否一致。
- [ ] slides：问题和用户、数据与处理（包括成本 “0” 更正的教训）、模型与评估、app 演示、局限。模型评估的表格（MAE 对比、分段误差、区间覆盖率、特征重要性）从 app 移到这里（日志 11.4）。
- [ ] 一页 AI 使用说明。
- [ ] 彩排并计时。

### 阶段 7　期末报告

- [ ] 定大纲：数据（底稿是 `data_investigation_log.md`）、建模、评估、app。
- [ ] 吸收展示时收到的反馈。
- [ ] 初稿 → 互审 → 定稿提交。
- [ ] AI 使用披露写进报告。

## 4. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 阶段 1 搬代码超时 | 后面全部顺延 | 规则已经在 `window_experiment.py` 实现，可以直接搬；来不及时，阶段 2 先用实验脚本里的预处理跑 |
| 文本特征有分歧 | 特征冻结推迟 | 默认 “只用审查路径”，报告里写明风险 |
| app review 反馈改动大 | 阶段 5 / 6 | 先做必须项，大改动写进报告的 future work |
| test 结果不理想 | 想回头改模型 | 不允许看过 test 再改；如实报告，并分析原因 |
| 删失让 test 偏乐观 | 结论偏好 | 报告 test 前半 / 后半的 MAE 差异 |

## 5. 时间不够时的保底版本

**必须保留**：清洗、B0–B2 baselines、随机森林 + HGB、分位数 + CQR 区间、app 的估计 + 相似许可证、test 只跑一次。

**按这个顺序砍**：stacking / hurdle → kNN → TF-IDF（保留审查路径标记）→ 分组校准的区间 → 关联规则和聚类的 EDA。
