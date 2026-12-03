# Seattle Permit Planner — 项目进度与核心思想（agent.md）

> 给之后接手的人（包括 AI agent）看的工作笔记。每次推进后更新「进度日志」和「下一步」。
> 方法选择优先参考 `lecture/` 中的课程 PPT（CS6983 Practical AI），其次才是课外方法；每一步对应的讲次和页码见 `docs/lecture_methods_for_data_processing.md`。

---

## 1. 项目一句话

给准备装修的西雅图房主一个 **Streamlit 应用**：输入项目信息 → 预测**从 SDCI 受理完整申请到签发**的**日历天数**（含 80% 预测区间），并展示**相似历史许可证**的等待分布，帮助他们和承包商定一个有弹性的开工日期。

- 用户：西雅图房主（典型案例：$30,000 地下室卫生间改造，Residential，ZIP 98122，7 月申请）
- 决策：什么时候约承包商、预留多少缓冲
- 现有工具的空白：SDCI Performance 页面只有整体统计，Timeline 工具只看已有许可证；没有人在**申请前**给单个项目做估计
- 注意措辞：等待从 “受理完整申请” 开始算，不包括受理之前的筛查和补件时间；房主实际经历的等待会更长

## 2. 团队

Shuhuan Ye、Junzhe Xu、Qi Zhou、Songze Zhu。

## 3. 数据

- 来源：City of Seattle Building Permits，dataset `76t5-zqzr`（SDCI 发布，每日更新）
- **冻结快照**：`data/raw/snapshot_2026-11-18/building_permits_full.csv.gz`，41 列，194,330 行（数据集最后更新 2026-11-17），由 `src/download_snapshot.py` 下载；SHA-256 和官方字段定义在同目录的 `snapshot_info.json`。`src/clean.py` 每次运行先核对 SHA-256，项目结束前不再重新下载
- proposal 用的是 10-31 的 11 列旧快照（baseline：随机 80/20，预测训练均值，test MAE 106.80）。这个文件留在 `../output/seattle-permit-proposal/`，仓库里已经删除
- 字段定义和处理后的每一列：`docs/data_dictionary.md`；排查过程和数字出处：`docs/data_investigation_log.md`；清洗步骤、每步影响行数和产出文件校验值（阶段 1 归档）：`docs/data_cleaning_record.md`

### 3.1 官方字段说明核对（2026-11-18）

来源：数据集元数据 `https://data.seattle.gov/api/views/76t5-zqzr.json`，以及 SDCI Tip 316（STFI）。

1. **`AppliedDate` = SDCI 认定申请材料齐全的受理日期**，不是最初递交日期。所以目标是 “受理 → 签发” 的天数
2. **`Description` 官方注明 “签发前可能变更”**。已签发许可证看到的是最终版本，所以 STFI、per plan 等关键词有泄漏风险；保留哪组文本特征在阶段 2 决定
3. **`EstProjectCost` 是 “截至目前最好的信息，项目修改时会变更”**，而且不是所有许可证类型都收集
4. 类型、用途、ZIP、经纬度、`DependentBuilding`、`HousingCategory` 是受理时就有的信息，可以用
5. Zoning、StandardPlan、DwellingUnitType、ParentPermitNum、RelatedMup、承包商、HousingUnits*、审查时长、补件天数、ReadyToIssueDate、StatusCurrent 等是签发后或审查中才填的，**绝不能作特征**；审查时长字段可以用来向用户解释等待里 “城市时间” 和 “申请人补件时间” 各占多少
6. STFI 是申请人申请的独立审查路径，有资格条件，SDCI 几天内筛查（Tip 316）。2026 年 11 月扩大了适用范围 → 历史上的 STFI 比例未必适用于以后

### 3.2 实测核对

- **两个快照对比**（10-31 vs 11-18，结果在 `reports/data_checks/snapshot_comparison.json`）：10-31 时还在审查的 8,998 条中，18 天内 33 条描述被改，只有 13 条（0.14%）关键词标记变化，STFI / per plan 只翻转 2 次；刚受理的许可证 18 天内 1.9% 改了成本，个别改动很大（$80k → $489k）
- **按审查阶段的填写率**：经纬度、DependentBuilding、HousingCategory 受理时就 100% 填写 → 使用；Zoning、StandardPlan、DwellingUnitType、ParentPermitNum 受理和审查中都是 0% → 排除

### 3.3 已确认的事实（新快照，`src/check_dataset.py` 可复现）

- 清洗后保留 148,111 条有受理日期的申请：已签发 139,178、终止 4,310（Canceled / Withdrawn 等）、在途 4,623
- 目标：中位 33 天、均值 96.8、p95 384、最大 6,226；**31.4% 当天签发**；极度右偏（偏度 6.95，`log1p` 后 −0.13）
- **2020 年体制变化**：当天签发率 2015–2019 年 34–39%，2020 年 19.7%，2021–2025 年 8.7–10.8%；中位等待从约 39 天升到 55–61 天
- **右删失**：2018–2022 年申请、最终签发的许可证中 95.4% 在 540 天内签发 → 标签只用随访够长的申请，2025-07 以后的申请排除
- 没有签发日期的在途申请属于 MNAR（等得越久越可能还没签发），模型只针对最终签发的申请
- **成本**：2019 年前的空值表示 “当时没录入”，不是 $0（0 的比例前后差不多，空值后来变成了正数）→ `CostStatus` 三态：正数 133,755 / 0 2,086 / 未录入 12,270；与等待的 Spearman 0.56；$1 是占位值（1,017 行，中位等待 1 天），保留
- **ZIP**：35 个合法 ZIP（之前说的 46 个包括 11 个格式错误的代码）；ZIP 缺失在变多（2015–18 年 2.2%，2019–20 年 12.5%，2021–26 年 8.9%）→ 用坐标从最近的许可证补
- `PermitClassMapped` 完全由 `PermitClass` 决定（冗余）；类型为空时可以用 `PermitTypeMapped` 补
- 同一地址同一天受理的多张许可证（5,710 组）会让随机切分泄漏 → 主评估按时间切分，交叉验证按项目分组
- 签发结果出来后 SDCI 追加的文字（“closed as incomplete” 等）在 8,871 条已签发许可证里出现，清洗时删除

## 4. 核心建模思想

0. **建模之前先读官方数据集说明**，逐个确认字段含义、什么时候填写、之后会不会被改。没核实的字段不进模型。（2026-11-18 的教训：第一版跳过了这一步，结果已撤回。）
1. **只用受理时已知的信息**（防泄漏）：`features.ALLOWED_RAW` 是清洗时唯一会读的原始列；`features.check_features()` 拒绝白名单以外的模型输入。`PermitNum` 等 ID 列不作特征、不做标准化（作业 2 的扣分教训）
2. **MAE 是主指标 → 预测的是条件中位数**：树模型用 `loss='absolute_error'`；RMSE 作辅助
3. **时间是第一等问题**：按受理时间切分（train 2015-01 至 2023-06 / val 2023-07 至 2024-06 / test 2024-07 至 2025-06）；**训练从 2015 年开始**（窗口实验已定）；加 `Era` 特征（≤2019 / 2020 / 2021+）；不区分年代的统计（查表 baseline、app 的相似许可证）用近期数据
4. **零膨胀 + 右偏**：线性 / kNN 模型对 `log1p(wait)` 建模；可选两阶段（hurdle）模型——分类器预测 P(当天签发) + 回归器预测非零部分，app 可以直接显示 “当天签发概率”
5. **区间要校准**：分位数模型（q = 0.1 / 0.9，对 jitter 后的等待拟合）+ 在验证集上做整天 CQR（`src/final_models.py`；`intervals.py` 的连续版本会把当天签发的许可证排除在外，只留作诊断），在测试集上报告 80% 覆盖率；校准数据不能参加分位数模型的拟合；样本太少时加宽区间或不给估计
6. **所有拟合只在训练集上做**（ZIP 补全、稀有类别合并、插补、缩放、TF-IDF 词表），用 sklearn `Pipeline` + `ColumnTransformer` 保证；`clean.py` 里只做不看目标的确定性规则
7. **test 只用一次**：调参和选模型只看验证集，模型冻结后才跑 test，看过之后不再改模型
8. **分层看数据再下结论**：只看总体比例随时间的变化会误读（成本 “0” 的误判就是这样来的），先按类型等关键变量分层
9. 每个数字组员都要能解释（导师要求小组亲自看数据；syllabus 要求披露 AI 用法）。代码保持可读、可复现，`random_state=42`

## 5. 课程方法 → 本项目（摘要）

完整的方法目录、逐个问题的映射和被否决的备选，见 `docs/lecture_methods_for_data_processing.md`。

| 讲次 | 在本项目中的用法 |
|---|---|
| L2 | 数据理解四步；缺失机制（在途申请 = MNAR，成本缺失 = MAR）；直方图（log 轴）、分组箱线图；中位数和分位数；图表诚信 |
| L3 | 删除不合理日期；“未录入” 作为有含义的类别；分组中位数插补（cold-deck）+ 指示列；ZIP 用坐标 hot-deck；z-score；等频分箱（成本档）；稀有类别合并；特征白名单；TruncatedSVD |
| L4 | 可选 EDA：描述关键词与 “长等待 / 当天签发” 的关联规则（support / confidence / lift） |
| L5 | 可选：坐标 k-means 片区 |
| L6 | 绝对误差（MAE）；线性回归；kNN（也用于相似许可证检索） |
| L7 | 决策树（剪枝）；m-estimate 平滑小样本组的比例 |
| L8 | 随机森林、梯度提升；关键词规则 vs TF-IDF |
| L9 | train / val / test；按项目分组的交叉验证；按项目的 bootstrap 区间；ROC / PR 评估当天签发分类器 |
| L10 | 不平衡（当天签发约 10%）：不重采样，用 ROC / PR 评估；部署（joblib + Streamlit） |

## 6. 模型（阶段 2–4）

**特征选择（阶段 2，已完成；`src/feature_experiment.py`，只用验证集；详见 `docs/data_investigation_log.md` 第 8 节）**
- 方法：wrapper（L3 p55、p58–59），固定参数的 HGB，按项目配对 bootstrap 和参照组比较，两轮逐步后向剔除
- 结果：审查路径去掉后 MAE 差约 7 天（最重要）；成本去掉差 1.5 天；精确坐标在 ZIP 之外没有额外信息；依附建筑、申请月份去掉后反而更好；用途和住房类别信息重叠，留用途；年代 + 年份要留
- 30 个关键词、TF-IDF 比只用审查路径好 0.5–0.7 天，但房主写不出 SDCI 格式的描述，描述签发前还会改 → 不进模型，只作分析
- **冻结的 10 个输入**（`features.SELECTED_CATS` / `SELECTED_NUMS`）：`PermitType`、`PermitClass`、`Zip`、`Era`、`CostStatus`、`LogCost`、`AppliedYear`、`ZipImputed`、`kw_stfi`、`kw_per_plan`。验证集 MAE 65.25，核心场景 44.8 天

**模型比较与调参（阶段 3，已完成；`src/train.py`，只用验证集；详见 `docs/data_investigation_log.md` 第 9 节）**

| 模型 | 验证集 MAE |
|---|---|
| **M5 HGB，绝对误差损失 ← 选中**（`max_leaf_nodes=127`、`min_samples_leaf=400`、`l2_regularization=1.0`） | **65.2** |
| M4 随机森林（`log1p` 目标） | 65.6 |
| M5 HGB，`log1p` 目标 + 平方误差 | 66.1 |
| M1 Ridge（`log1p`，交互项，alpha = 10,000） | 66.7 |
| M2 kNN（k = 400） | 66.7 |
| M3 决策树（min_samples_leaf = 100） | 66.9 |
| B3 类型 × 用途 × 审查路径中位数（app “相似许可证” 的做法） | 68.5 |
| B2 类型 × 用途中位数 | 81.1 |
| B1 训练中位数 / B0 训练均值 | 94.0 / 109.7 |

- 其他模型和 HGB 的差都显著（按项目配对 bootstrap）；核心场景（住宅改建）HGB 44.9 天，B3 45.7 天
- 训练年份内的分组 5 折 CV：67.0 ± 1.0；用选中的模型复核：2015 起点仍最好，冻结的 10 个输入仍比全部特征好
- 配置冻结在 `reports/model_selection/selection.json`，阶段 4 从这里读；两阶段 hurdle 和 stacking 没做

**结果分析（`src/analyze_selection.py`，日志第 9.1 节，种子 42 单次训练）**
- 模型输出一个天数（条件中位数），还没有区间
- 没有过拟合：训练集 MAE 65.05，验证集 64.91；调参影响很小（48 组参数 64.9–66.3）
- 整体偏差小（实际高于预测的占 45%），但预测被拉向中间：31–90 天的高估，半年以上的低估；超过一年的 7% 许可证贡献了 41.5% 的误差，几乎全部被低估
- 比 B3 少的 3.6 天误差：97% 来自审图类许可证，59% 来自新建项目；STFI 和普通住宅改建上，模型和查表差不多；半年以上的等待模型也不比查表强
- 最重要的输入：审图标记（打乱后 MAE 增加 13.3 天）、类型（10.3）、成本（5.4）、STFI（4.0）、ZIP（2.0）、用途（0.9）。年份 / 年代显示为 0 是因为验证集只有 2023–24 年，不代表没用（阶段 2 里去掉它们差 2 天）
- 和随机森林高度一致（相关 0.97），组合收益预计很小

**区间、当天签发分类器、test 一次（阶段 4，已完成；`src/validate_uncertainty.py` → `src/evaluate_test.py`，共用部分 `src/final_models.py`；详见 `docs/data_investigation_log.md` 第 10 节）**
- 80% 区间：分位数 HGB（q = 0.1 / 0.9）。直接对天数拟合时 q0.1 模型对所有许可证都预测 0（起点就是最小值，梯度全一样），所以改为对 “等待 + U[0,1)”（jitter）拟合、读回整天；CQR 在整天的上下限上做（log1p 尺度），覆盖率保证对显示的整天区间成立。按事先的规则选**按审查路径校准**（全局校准下 STFI 88.5%、审图 76.1%）。验证集上原始覆盖率 80.3%，最终 80.7%、平均宽 223 天
- 当天签发：HGB 分类器（31 片叶子、每片 ≥ 100 条，按验证集 Brier 选），不重采样、不事后校准
- 评估方案在看 test 前写进日志 10.3：点预测和分类器用 train + val 重训；**分位数模型只用 train**，偏移来自 val（演练里重训分位数模型、沿用偏移会覆盖不足：78.1% vs 80.2%）。test 只跑一次，用 SHA-256 记版本（`reports/final/test_manifest.json`，再跑会被拒绝）
- **test 结果**（5,585 条）：

| 模型 | test MAE（95% 区间） |
|---|---|
| **HGB（部署）** | **52.7**（50.5–55.1） |
| B3 类型 × 用途 × 审查路径 | 55.4（相差 −2.7，区间 −3.6 至 −1.9） |
| B2 类型 × 用途 | 69.1（相差 −16.4） |
| B0 训练均值 | 94.0 |

- 核心场景 37.3 天（B3 38.0，差 −0.7，勉强显著）；New 85.4 vs B3 96.0；STFI 两者一样
- 80% 区间：覆盖率 **83.9%**、平均宽 **232 天**；每个成本档和 ≥ 100 条的类型都 ≥ 80%；STFI 80.9%，未覆盖几乎都在上方（17.8%）；实际超过一年的只覆盖 53%
- 当天签发：AUC 0.870、AP 0.311、Brier 0.0698（常数 0.0858），和同组比例查表差不多（0.0692）
- test MAE 比验证集低（52.7 vs 65.2），因为 test 里长等待少：一部分是真的变快（365 天内签发 86–88% vs 85%），一部分是删失（后半随访 505–685 天，后半 MAE 低 8.8 天）。覆盖率同样偏乐观：479 条还在审的申请如果都签发且超过上限，覆盖率最低 77.3%
- 部署模型：`models/permit_planner.joblib`（+ `model_info.json`）。用法：`sys.path` 加 `src/` → `final_models.load_bundle()` → `make_input(...)` → `predict(...)`，输出 `pred_days`、`lower_80`、`upper_80`、`p_same_day`

**已有的实验**：训练起点 2015 / 2019 / 2021（`src/window_experiment.py`）→ 定为 2015 起；阶段 3 用调好参数的模型复核，结论不变（64.9 / 65.5 / 65.6）。

## 7. App 计划（阶段 5 重写）

> 2026-11-29 已按这个计划写好：`app/streamlit_app.py`（页面）+ `app/planner.py`（辅助函数）。实际规则和与计划不同的地方（不列 Curb Cut 和 “其他 ZIP”；等待分布用标明范围的区间代替 log1p 轴直方图）见 `docs/data_investigation_log.md` 第 11 节。2026-11-29 组内决定删掉第 3 个 tab（Model & data notes），评估结果放进 slides 和报告，页面底部只留数据日期、样本量、来源和局限；Explore 默认跟随 Estimate 里的项目；加了主题、许可证时间线和相似许可证的分布图（日志 11.4、11.6）。2026-11-30 审图卡片加了 “按审查轮次拆开” 的一块（日志 11.7）。2026-12-01 加了 Docker 镜像（项目提交要求，日志 11.8）。2026-12-02 界面重新设计：衬线标题、估计做成结果顶部的标题、审查轮次改成带横条的表（日志 11.9）。

页面 / tab：
1. **Estimate**：表单（项目类型、用途、费用或 “不知道”、ZIP、申请日期、审查路径：Plan review / STFI / 不确定，正好对应冻结的输入）→ 预测天数、80% 预测区间、当天签发概率（若用两阶段）、相似已签发项目（数量、中位数、IQR）
2. **Explore historical permits**：按类型 / 用途 / 成本档 / ZIP / 申请时段筛选；等待分布直方图（log1p 轴）；年度中位数 + 数量（显示 2020 年后的变化）；按类型箱线图；当天签发比例；未签发比例；相似许可证表格（含 Description）
3. **Model & data notes**：MAE vs baselines、分段误差、区间覆盖率、特征重要性；数据日期、样本量、来源、局限（只适用于最终签发的许可证；不保证签发日期）

设计要求：
- 文案用 “从 SDCI 受理完整申请到签发”；历史范围和模型区间**分开标注**
- 审查路径选 “不确定” 时，同时显示两种情景，并给出相似许可证中 STFI 的比例
- 用户不填成本：用同组中位数代替，提示估计更粗；模型不用坐标、住房类别和依附建筑，表单不用问
- 相似许可证：用近期窗口、同一项目只算一次；从严到宽逐级放宽匹配，直到 ≥ 30 条，仍不足时显示少量样本并提示
- 训练集中同类少于 30 条 → 不给模型估计，只显示历史范围
- 显示 “同类申请中最终没有签发的比例”
- 审图的区间按审查轮次拆开：相似项目里 1 / 2 / 3 / 4 轮以上各占多少、各自的典型等待和中间一半（核心案例 2 轮 57 天、3 轮 104 天、4 轮以上 213 天）。轮次是审查后才有的字段，只用来描述历史，不是模型输入；轮次预测头不降 MAE，所以模型不变（日志 11.7、第 12 节）
- 图表不扭曲坐标轴，对数轴要标注；每张图有 tooltip，并在旁边附数据表
- `.claude/launch.json` 和 `.streamlit/config.toml` 按 `app/streamlit_app.py` 配置
- **提交要求使用 Docker**：`Dockerfile` + `compose.yaml` + `.dockerignore`（白名单）；`docker compose up --build` 启动 app，容器里能跑 `app/check_app.py` 和 `src/` 的脚本（日志 11.8）

## 8. 工程约定

- 目录结构：
  ```
  Final Project/
    agent.md  README.md  requirements.txt
    Dockerfile  compose.yaml  .dockerignore   # Docker 镜像（提交要求；日志 11.8）
    data/raw/snapshot_2026-11-18/   # 冻结快照 + snapshot_info.json
    data/processed/                 # permits.csv.gz、issuance_audit.csv、clean_summary.json；review_rounds.csv.gz（审查轮次，只给 app 描述用）
    src/   config.py  features.py  clean.py  check_dataset.py  evaluation.py
           window_experiment.py  feature_experiment.py  train.py  analyze_selection.py
           intervals.py  download_snapshot.py
           final_models.py  validate_uncertainty.py  evaluate_test.py  analyze_test.py   # 阶段 4
           analyze_review_cycles.py  build_review_rounds.py                             # 审查轮次（日志第 12 节、11.7）
    reports/data_checks/            # 数据排查、两个快照的对比结果
    reports/experiments/            # 窗口实验、特征选择结果
    reports/model_selection/        # 阶段 3
    reports/final/                  # 阶段 4：验证集调参、冻结的设置、test 结果和 manifest、演练结果
    reports/review_cycles/          # 审查轮次：时间构成、轮次预测头实验（只用 train / val）
    models/                         # 部署模型 permit_planner.joblib + model_info.json
    app/   streamlit_app.py（页面）  planner.py（估计、相似许可证、历史表格、test 数字；不依赖 Streamlit）  check_app.py（核心案例检查）
    docs/  data_dictionary.md  lecture_methods_for_data_processing.md
           data_investigation_log.md  data_cleaning_record.md  project_schedule.md
  ```
- 阶段 4 新增了 `src/final_models.py`、`validate_uncertainty.py`、`evaluate_test.py`、`analyze_test.py`，结果在 `reports/final/`，部署模型在 `models/`；阶段 5 新增了 `app/streamlit_app.py` 和 `app/planner.py`（app 的逻辑都在 `planner.py`，可以不开浏览器直接测试）
- Python 环境：**项目独立的 `Final Project/.venv`**（Python 3.12，`pip install -r requirements.txt`，版本已固定）。仓库根目录的 `.venv` 没有 pip/uv，所以不用它
- 复现：
  ```
  .venv/Scripts/python src/check_dataset.py       # 约 20 秒，只读排查
  .venv/Scripts/python src/clean.py               # 约 20 秒，写 data/processed/，计数对不上会报错
  .venv/Scripts/python src/window_experiment.py   # 约 1.5 分钟，只用验证集
  .venv/Scripts/python src/feature_experiment.py  # 约 6 分钟，只用验证集
  .venv/Scripts/python src/train.py               # 约 3.5 分钟，阶段 3 模型比较，只用验证集（--quick 冒烟测试）
  .venv/Scripts/python src/analyze_selection.py   # 约 1 分钟，阶段 3 结果分析，只用验证集
  .venv/Scripts/python src/validate_uncertainty.py  # 约 2.5 分钟，阶段 4 区间和分类器，只用验证集（--smoke 冒烟测试）
  .venv/Scripts/python src/evaluate_test.py --dry-run   # 约 1 分钟，演练，不加载 test
  .venv/Scripts/python src/evaluate_test.py         # test 只跑一次（已跑过；manifest 存在时拒绝再跑）
  .venv/Scripts/python src/analyze_test.py          # 约 10 秒，test vs 验证集的分布和删失
  .venv/Scripts/python src/analyze_review_cycles.py # 约 20 秒，审查轮次：时间构成 + 预测头实验，只用 train / val
  .venv/Scripts/python src/build_review_rounds.py   # 约 5 秒，写 data/processed/review_rounds.csv.gz（app 的轮次拆分）
  .venv/Scripts/streamlit run app/streamlit_app.py  # app，http://localhost:8501
  .venv/Scripts/python app/check_app.py             # 约 20 秒，不开浏览器跑 app，核心案例和 model_info.json 逐项比较，并检查轮次拆分
  docker compose up --build                         # Docker：构建镜像并启动 app，http://localhost:8501（需要先开 Docker Desktop）
  docker compose run --rm app python app/check_app.py   # Docker：在容器里跑核心案例检查（约 15 秒）；src/ 的脚本同样用法
  ```
- 在 Linux（容器）里重跑 `src/clean.py` 得到的表一样，但 `permits.csv.gz` 的 SHA-256 不同（Windows 写的是 CRLF 换行；5 个 `LogCost` 最后一位舍入不同）。镜像用提交的文件（日志 11.8）
- 读清洗后的数据一律用 `features.load_permits()`（CSV 不保存类型；直接 `read_csv` 会把 ZIP 读成浮点数）
- 特征只在 `src/features.py` 里定义，训练和 app 共用，保证一致
- 固定 `random_state=42`；切分以列（`split_time`、`split_random`）保存在处理后的数据里，组内共用
- 只保留最新版本，不用 v1 / v2 之类的文件名

## 9. 待确认 / 未决问题

- [x] 范围 → 全部许可证类型 + 类型特征，按类型分段报告
- [x] 目标措辞 → “从 SDCI 受理完整申请到签发”
- [x] 重新拉取数据 → 已用 41 列完整快照，加入经纬度、DependentBuilding、HousingCategory
- [x] 训练起点 → 2015（窗口实验）
- [x] ZIP 个数口径、成本明显错误的阈值 → 已查清（35 个 ZIP；$1 是占位值，不设阈值）
- [x] Description → 只用审查路径标记（STFI、per plan）；关键词全集和 TF-IDF 只作分析（阶段 2）
- [x] EstProjectCost → 保留（去掉后 MAE 差 1.5 天）；修订风险写进报告（阶段 2）
- [x] 模型输入 → 冻结 10 个（阶段 2）；组内如有异议再改
- [x] $1 占位成本 → 不需要单独标记（选中的是树模型 HGB）
- [x] 最终模型 → HGB（绝对误差损失），阶段 3 选定
- [x] 区间和当天签发概率 → 分位数 HGB（jitter）+ 按审查路径的整天 CQR；HGB 分类器（阶段 4）
- [ ] 是否加 `GroupSize`（同地址同日受理的许可证数）：需要 app 表单先加问题，暂不加
- [ ] 组员 review `src/clean.py` 和 `src/features.py`（阶段 1 最后一项）

## 10. 反馈记录

- 2026-11-17：没有针对模型的反馈（当时还没训练模型）。下周 review app 时会收到第一次正式反馈。

## 11. 进度日志

- **2026-11-02** 提交 proposal（数据快照、描述统计、均值 baseline；未训练模型）
- **2026-11-18** 建立 agent.md；通读 10 讲 PPT 和 proposal；快速探查旧快照
- **2026-11-18** 确认范围为全部许可证类型 + 类型特征
- **2026-11-18** 完成第一版（清洗、模型对比、app）。**已撤回**：训练前没有查看官方数据集说明，结果不能引用；相关文件已在仓库清理时删除
- **2026-11-18** 读完官方字段说明；重新下载 41 列完整快照；对比两个快照，实测描述和成本的变更频率，以及各列在审查哪个阶段填写
- **2026-11-18** 写课程方法清单与处理方案（`docs/lecture_methods_for_data_processing.md`）
- **2026-11-18** 对新快照做只读排查（`src/check_dataset.py`）；发现并更正 “2019 年后成本空值改记成 0” 的误判（`docs/data_investigation_log.md` 第 3 节）
- **2026-11-18** 训练起点实验，组内定为从 2015 年开始；整理项目阶段（`docs/project_schedule.md`）
- **2026-11-18** **阶段 1 清洗完成**：`src/features.py`、`src/clean.py` → `data/processed/`；计数与排查一致，数据字典更新
- **2026-11-18** 仓库清理：删除第一版的代码、数据、app、撤回的结果和 10-31 旧快照，新版本改用普通文件名；重新生成的数据内容与清理前完全相同；清洗步骤归档在 `docs/data_cleaning_record.md`
- **2026-11-18** **阶段 2 特征选择完成**（`src/feature_experiment.py`，共用的评估函数在 `src/evaluation.py`）：两轮对照实验，冻结 10 个模型输入
- **2026-11-18** **阶段 3 模型比较与调参完成**（`src/train.py`）：选定 HGB（绝对误差损失），验证集 MAE 65.2；配置冻结在 `reports/model_selection/selection.json`
- **2026-11-19** 阶段 3 结果分析（`src/analyze_selection.py`，日志第 9.1 节）：模型的增益集中在审图类和新建项目，长等待几乎预测不到；结论用于阶段 4 的区间和 app 说明
- **2026-11-19** **阶段 4 完成**（日志第 10 节）：80% 区间（jitter 分位数 HGB + 按审查路径的整天 CQR）、当天签发分类器；看 test 前写定方案并演练；test 只跑一次：HGB MAE 52.7（B3 55.4、B2 69.1），区间覆盖率 83.9%、平均宽 232 天，分类器 AUC 0.87；部署模型保存在 `models/`
- **2026-11-29** **阶段 5 app 写好**（日志第 11 节）：`app/streamlit_app.py` + `app/planner.py`，三个 tab（估计 / 历史 / 模型说明）；核心案例和 `model_info.json` 一致；样本少于 30 条不给模型估计；相似许可证 = 近期窗口的 B3 查表、同一项目只算一次；说明里的数字从 `reports/final/` 读取。全新环境检查通过：全新克隆 + 新虚拟环境（`pip install -r requirements.txt`），`app/check_app.py` 全部通过
- **2026-11-30** 审查轮次（日志第 12 节，`src/analyze_review_cycles.py`）：核心场景审图的时间 52% 在申请人改图、39% 在 City 审查；轮次预测头（HGB classifier + stacking）比类别比例有信息，但不降 MAE（val 审图 89.8 vs 88.4），真实轮次（泄漏）能降到 76.3。模型不变；app 的审图卡片按轮次拆开区间（日志 11.7，`src/build_review_rounds.py` → `data/processed/review_rounds.csv.gz`），`app/check_app.py` 加了对应检查并通过
- **2026-12-01** 拉取组员的 PR #3（横幅不被 Streamlit 工具栏挡住；README 加 macOS 安装说明）
- **2026-12-01** **Docker 镜像**（提交要求；日志 11.8）：`Dockerfile`（`python:3.12.7-slim-bookworm`、普通用户、健康检查、西雅图时区）+ `compose.yaml` + `.dockerignore`（白名单：app、src、data、models、reports、`.streamlit`）。镜像 1.15 GB；容器里 `app/check_app.py` 8 项全部通过，快照、处理后数据和模型的 SHA-256 与记录一致，浏览器里核心案例数字一致
- **2026-12-02** **界面重新设计**（日志 11.9）：只改外观，数字和规则不变。标题用 Source Serif（Streamlit 自带，离线可用），暖白底 + 白卡片；结果顶部直接写 “Typically issued around …”；审查轮次改成带行内横条的表（`planner.round_cells`、`fmt_range`）；相似许可证改成 “标签 — 数字” 行；说明文字去掉 Streamlit 默认的 60% 透明度；手机上数字块改成紧凑行。`app/check_app.py` 8 项通过；slides 里的 app 截图需要重截

## 12. 下一步

阶段和任务清单见 `docs/project_schedule.md`。

1. **阶段 1 收尾**：组员 review `src/clean.py` 和 `src/features.py`
2. **阶段 5 收尾**：组员试用 app（Docker 镜像已完成）；最好有一位组员在 macOS（Apple silicon）上跑一次 `docker compose up --build`
3. 阶段 6 冻结与展示准备（核对 app 里的数字、slides、彩排）→ 阶段 7 期末报告
