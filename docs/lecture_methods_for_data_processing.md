# 课程方法清单与数据处理方案（Seattle Permit Planner）

> 状态：**计划文档**，2026-11-18，写于重新清洗 / 重新训练之前。没有改任何代码或数据，也没有训练模型。
>
> 目的：动手之前，把每个数据处理问题对应到 **课程 PPT 里的具体方法（讲次 + 页码）**，写清参数、理由和被否决的备选；课程没讲到的步骤单独放在第 3 部分，明确标为课外。
>
> 更正（2026-11-18 同日）：初稿说 “2019 年以后没收集的成本被记成了 0”，按类型 × 年代复查后发现不对——0 的比例两个年代差不多，2019 年前的空值在 2019 年后变成了填写的正数。已改正问题 3、问题 1 / 9 的训练窗口建议、2.10 / 2.12 两张表和附录 A。
>
> 排查过程、更正记录、训练起点实验和阶段 2 特征选择的结果见 [`data_investigation_log.md`](data_investigation_log.md)（第 4、8 节）；所有数字可以用 `src/check_dataset.py`、`src/window_experiment.py` 和 `src/feature_experiment.py` 复现。

**依据**

- `lecture/CS6983_Lecture_01.pdf` … `_10.pdf` 全部 776 页：逐页提取文字；含公式、表格、图示、例题的页面逐页渲染成图片核对（PDF 有权限保护，用 poppler 渲染）。
- 课程 notebook：`../CS6983_Fall2026/CS6983_Fall2026/` 下的 Week 03 / 04 / 05 / 06 / 08。
- 字段官方定义：`data/raw/snapshot_2026-11-18/snapshot_info.json`、`docs/data_dictionary.md`。
- 数据事实：任务说明里的数字，加上本次对 `building_permits_full.csv.gz` 的只读核对（口径见附录 A）。

**页码约定**：`L3 p24` = 第 3 讲 PDF 的第 24 页（PDF 文件里的页序号）。幻灯片左下角印的编号和它不同（例如 L2 p86 印的是 “93”），本文一律用 PDF 页序号。

---

## 第 1 部分　课程方法目录（Catalog）

“优点 / 缺点”只写 **slide 上明确写出的**；slide 没写的标 “—”。为了不和表格分隔符冲突，条件概率写成 `P(A∣B)`（用的是 “∣” 字符）。

### 1.1 数据与任务的基本概念（L1、L2 前半、L6 p5）

| 方法 / 概念 | 出处 | slide 给出的定义或公式 | slide 写的优点 | slide 写的缺点 / 注意 |
|---|---|---|---|---|
| 知识发现流程（Knowledge Discovery Process） | L1 p51；L2 p17；L10 p26 | Raw Data → Data Understanding → Data Preprocessing → Data Modeling → Validation & Interpretation → Knowledge | — | — |
| 描述性 vs 预测性任务 | L1 p20 | Descriptive：找模式（correlations、trends、clusters、trajectories、anomalies）；Predictive：用其他属性预测某个属性 | — | — |
| Instance / feature / class | L1 p53–58 | 每个 instance 由预定的一组 features 描述；输入通常表示为一张关系表 | — | — |
| 特征类型 | L1 p54–56 | categorical（nominal / ordinal）、numeric（interval / ratio）；discrete（可数，常用整数表示，binary 是特例）vs continuous | — | — |
| Regression、classification、**time series prediction** | L6 p5–6 | Regression：输出是实数；Time series prediction：“data is in the form of a moving time series”，目标是基于 “data known so far” 对未来做分类 / 回归 | — | — |
| Raw / concrete / abstract features | L2 p44–46 | raw = 简单物理意义；concrete = 复杂物理意义（如 symmetry、density）；abstract = 几乎没有物理意义 | — | — |
| Batch / online / active learning | L2 p40–43 | batch 一次用全部已知数据；online 顺序学习；active 主动查询标签 | — | — |

### 1.2 数据理解（L2）

| 方法 | 出处 | 定义 / 公式 | 优点 | 缺点 / 注意 |
|---|---|---|---|---|
| Data understanding 四步 | L2 p61–62 | ① collection of initial data ② description ③ exploration ④ identifying data quality problems；“should be applied to all data” | — | — |
| Data collection 检查 | L2 p64 | 需要什么数据、是否可得；找 domain expert；数据是否相关；是否足够（instances 够不够、relevant features 全不全） | — | — |
| Describing data | L2 p66 | Dimensionality（有多少特征）、Sparsity（空值多不多）、Resolution（粒度粗细） | — | — |
| Curse of dimensionality | L2 p67–74；L3 p54 | 100 个点均匀分布在单位超立方体：1 维平均走 0.01 到最近邻，2 维 0.01^(1/2) = 0.1，3 维 0.01^(1/3) ≈ 0.215；“the volume of the feature space increases so quickly that the available data become sparse” | 更多特征是 “a blessing” | “and a curse”：数据变稀疏，“This can often be a problem!”；高维函数更复杂、更难辨识（L3 p54） |
| Sparsity | L2 p75 | 多数特征取值为 0 | 省存储 | 对很多方法是问题：小样本带来统计偏差；**降低距离计算的意义** |
| Resolution | L2 p76 | 不同粒度显示不同模式 | — | 太细：模式被噪声淹没；太粗：模式消失 |
| Summary statistics | L2 p78–83 | frequency（取值出现的百分比）和 mode（最常见取值，用于 categorical）；percentile；mean；median；spread：range、variance / SD、covariance；多数可一遍算完 | median “less sensitive” | **mean “very sensitive to outliers”** |
| Data quality 五类问题 | L2 p85、p126 | missing data、noise and artifacts、outliers、inconsistent data、duplicate data | — | GIGO（L2 p97） |
| Missing data 原则 | L2 p86 | 原因：实验变更、无法测量、人为错误、合并数据集、人为偏差；**“Key is to know how and why data is missing”**；**“Missing values can have a meaning”**，要 “incorporate this in the model development”（例：没做某项检查本身预示某种预后） | — | — |
| MCAR | L2 p88 | 缺失与任何观测或未观测变量都无关，“It's simply random!” | — | — |
| MAR | L2 p89；例 L2 p92 | 缺失不依赖缺失值本身，但可能依赖观测到的变量；“the pattern of missing values is identifiable”。例：只有 Age = 60 的人有余额 → 缺失可以用 age 建模 | — | — |
| MNAR | L2 p90；例 L2 p92；测验 L2 p99–100 | 缺失依赖缺失值本身或未观测变量；“non-random, non-ignorable”。例：`P(Balance missing ∣ Balance < 100,000) = 0`，`P(Balance missing ∣ Balance > 100,000) = 1` | — | 测验答案：**MNAR 是最麻烦的缺失类型** |
| Noise and artifacts | L2 p93 | noise = 测量误差的随机部分；算法的 “robustness to noise” 很重要 | — | 噪声通常很难消除 |
| Outliers | L2 p94 | 与大部分数据特征不同的数据，或某特征上不寻常的值 | — | **“Unlike noise, outliers can be legitimate data or values.”** |
| Inconsistent data | L2 p95 | 例：地址的 ZIP 和 city 对不上；有的容易发现，有的要查外部来源；纠正需要额外或冗余信息 | — | — |
| Duplicate data | L2 p96 | 完全或部分重复；两个对象在所有测量特征上相同，但仍可能是不同对象 | — | — |
| Histogram | L2 p105–107 | 单变量分布，柱高 = 计数；回答：分布形状、位置、离散程度、对称还是偏斜、有没有 outliers | — | “Shape of histogram depends on the number of bins” |
| Box plot | L2 p108–110 | 10/25/50/75/90 百分位 + outlier 点；回答：因子是否显著、子组位置和波动是否不同、有无 outliers | — | — |
| Odds plot | L2 p111–112 | `OddsRatio(x_i, y) = Σ_{j∈K} p(x_ij ∣ y=1) / p(x_ij ∣ y=0)`，画出 odds 随 x 的变化 | — | — |
| Scatter plot / scatter matrix | L2 p113–114 | 二维（或三维）散点，可用大小、形状、颜色编码更多属性；scatter matrix 汇总多对属性 | — | — |
| Chart suggestions | L2 p115 | 按 comparison / distribution / composition / relationship 选图 | — | — |
| Graphical integrity | L2 p116–124 | 不扭曲坐标轴（截断 y 轴的反例）、不欺骗观众、避免 3D、减少 chartjunk | — | — |

### 1.3 数据预处理（L3）

L3 p11：预处理分三类——Data Transformation、Data Cleaning、Data Reduction。L3 p103：“Preprocessing is informed by data understanding.”

**(a) Data transformation**（L3 p12）

| 方法 | 出处 | 定义 / 公式 | 优点 | 缺点 / 注意 |
|---|---|---|---|---|
| Aggregation | L3 p12–13 | 把两个或多个对象合成一个（例：按日期汇总出生记录）；summarization、data cube | “Sometimes less is more” | — |
| Generalization | L3 p103（总结页） | 作为 transformation 的一部分被提到，slide 没展开 | — | — |
| Feature construction | L3 p12 | 用已有特征构造新特征 | — | — |
| Normalization / standardization | L3 p14–15 | “make an entire set of values have a particular property”；两种：min-max、z-score | — | — |
| Min-max normalization | L3 p16–17 | `v' = (v − min_F) / (max_F − min_F) × (new_max_F − new_min_F) + new_min_F`；例：income 的 min 10,000、max 120,000，映射到 [0,1] 后 50,000 → 0.36 | — | —（注意：min / max 由极端值决定） |
| z-score normalization | L3 p18–19 | `v' = (v − F̄) / σ_F`，均值 0、SD 1；例：(73,600 − 54,000) / 16,000 = 1.225 | — | — |

**(b) Data cleaning**（L3 p21：filling in missing data、smoothing noisy data、removing outliers and artifacts、correcting inconsistent data、removing duplicate data）

| 方法 | 出处 | 定义 / 公式 | 优点 | 缺点 / 注意 |
|---|---|---|---|---|
| Ignore the instance | L3 p22 | 删掉有缺失的行 | — | “often not very effective, especially when few features are missing” |
| Fill manually | L3 p22 | 人工补 | — | “tedious and typically infeasible” |
| Global constant | L3 p22 | 用常数如 “unknown” 填 | — | — |
| Imputation（总称） | L3 p22–23 | 用 feature mean 或 most probable value 填；五类：cold-deck、hot-deck、distribution-based、statistical、predictive | — | — |
| Cold-deck imputation | L3 p24 | 用该变量的 mean / median / mode 等集中趋势填 | simplicity、computationally efficient | 易受 outliers 影响；不考虑这个实例的其他特征 |
| Hot-deck imputation | L3 p25 | 找和缺失实例最相似的 case，用它的值填 | simplicity、maintains level of measurement、complete data at the end | 可能找到多个相似 case，要随机选或取平均 |
| Distribution-based imputation | L3 p26 | 按非缺失数据的概率分布赋值，复现观测到的经验分布 | 比 hot / cold-deck 更可靠 | 要为每个有缺失的特征估计分布 |
| Statistical imputation | L3 p27 | 建一个 regressor：把缺失值当 “output”，其余特征当 input | 根据其他特征填 | Slow |
| Predictive imputation | L3 p28 | “Let a classifier model the underpinnings of the **missingness mechanism**” | can be very accurate | Slow |
| Smoothing noisy data | L3 p29 | noise = 测量变量里的随机误差或方差；三种：binning、clustering、regression | — | — |
| Equal-width binning | L3 p30 | 把取值范围等分成 N 段，`W = (B − A) / N` | most straightforward | **outliers may dominate**；**skewed data is not handled well** |
| Equal-depth（frequency）binning | L3 p31 | N 段，每段样本数大致相同 | good data scaling | categorical 特征处理起来 tricky |
| Smoothing by bin means / boundaries | L3 p32–34 | 价格 4…34 等深分三箱后，箱内值换成箱均值（9 / 23 / 29）或最近的箱边界 | — | — |
| Clustering for smoothing | L3 p35 | 先聚类，用簇的属性（如 cluster mean）代表簇内实例 | — | — |
| Regression for smoothing | L3 p36 | 用回归函数（例 y = x + 1）的拟合值代替观测值 | — | — |
| Removing outliers | L3 p37 | proximity-based：离大部分数据远的是 outlier；density-based：局部密度显著低于邻居 | — | — |
| Correcting inconsistent data | L3 p38 | 有的容易查（身高不能为负）；有的要查外部信息源 | — | — |
| Deduplication | L3 p39 | 两个问题：① 两个实例其实是同一对象；② 不要把相似但不重复的对象合并 | — | — |

**(c) Data reduction**（L3 p41–42：sampling、feature selection、dimensionality reduction）

| 方法 | 出处 | 定义 / 公式 | 优点 | 缺点 / 注意 |
|---|---|---|---|---|
| Sampling 的目标 | L3 p43 | “Obtain a representative sample of the data” | — | — |
| With / without replacement | L3 p44 | SRSWOR / SRSWR | — | — |
| Systematic sampling | L3 p45 | 有序列表上每隔 k 个取一个，`k = N / n` | equal-probability | “Risk of interaction with unsuspected regularity in the data” |
| Simple random sampling | L3 p46 | 打乱后选取 | avoids regularities | “But what if the dataset is imbalanced?” |
| Imbalanced data | L3 p47 | 例：97/3、90/10、99/1 | — | — |
| Stratified random sampling | L3 p48；测验 L3 p62–63 | 已知类分布 Φ，抽样后保持 Φ | “Even works for imbalanced data”；测验：用来处理 data imbalance | “often inefficient” |
| Cluster sampling | L3 p49–50 | 按相似性分组，从每组随机抽 | efficient | “won't necessarily optimize performance” |
| Feature selection | L3 p51–53 | 从 X = {x_i ∣ i = 1…N} 找子集 XM（M < N），使目标函数 Φ(X) 最优，理想是误差最小；好特征能区分不同类（类间分离大、类内小）；子集格有 2^n 个节点 | — | 穷举不可行 |
| Filters | L3 p55–57 | 用某个指标 v 给特征排序，取超过阈值的；例：information gain、correlation measures、RELIEF-F、odds ratio、PCA | 快、非迭代、通用（没有特定模型的 inductive bias） | 要人为定 cut-off；**不考虑特征间交互** |
| Wrappers | L3 p55、p58–59 | stepwise forward selection、backward elimination、两者结合；流程图：在 training set 上做 feature selection search，用 induction algorithm 评估特征集，最后在 test set 上 final evaluation | 针对所用模型的 inductive bias | 慢（接近穷举）；缺乏通用性，只适合特定模型 |
| Dimensionality reduction | L3 p76；测验 L3 p60–61、p100–101 | 用原特征的组合生成更少的新特征（和 feature selection 的区别：生成新特征） | — | — |
| PCA | L3 p78–92 | 投影方向使方差最大；后续成分在与前面正交的前提下取剩余最大方差；新特征两两协方差为 0、按解释方差排序；用 scree plot 的 “knee / elbow” 决定保留几个 | 新特征常常能让数据保持分得开（L3 p93） | 不一定帮助分离数据、不一定改善建模；只是线性组合，捕捉不到非线性结构（L3 p94–98） |
| LLE | L3 p99 | 分析重叠的局部邻域，保留局部结构（Swiss roll 例） | 能保留非线性的局部结构 | — |

### 1.4 其他讲次中与数据处理相关的方法（L4–L10）

| 方法 | 出处 | 定义 / 公式 | 优点 | 缺点 / 注意 |
|---|---|---|---|---|
| Transaction 的 0/1 矩阵表示 | L4 p16 | 每行一个 transaction（TID），每列一个 item | — | — |
| Support / confidence | L4 p17–22 | `support(X→Y)` = 含 X∪Y 的 transaction 比例；`confidence(X→Y) = σ(X∪Y) / σ(X)`（例 2/3 = 0.67） | 低 support 的规则可能纯属偶然；confidence 衡量推断可靠性（L4 p23） | **规则不代表因果**，只表示强共现（L4 p24） |
| Apriori | L4 p36–45 | 频繁项集的子集也频繁（support 反单调），据此剪枝；合并前 k−2 项相同的 (k−1)-项集 | 减少候选数 | 频繁项集生成是主要计算成本（L4 p31） |
| FP-Growth | L4 p63–94 | 把数据压成 FP-tree，从 prefix paths / conditional FP-tree 直接得到频繁项集，不走 generate-and-test | 树通常比原始数据小（L4 p78） | 物理存储可能更大；树的大小依赖 item 排序（L4 p78–80） |
| Contingency table、lift | L4 p97–98 | `Lift = c(A→B) / s(B)`；高 confidence 规则可能误导，因为 confidence 忽略后件自身的 support | — | — |
| Similarity / dissimilarity | L5 p8 | 越像相似度越大、相异度越小；相异度可写成距离函数 | — | — |
| k-means | L5 p17–28 | 随机选 k 个中心 → 分配到最近中心 → 中心移到均值 → 重复到收敛；`SSE = Σ_i Σ_{x∈C_i} dist(c_i, x)^2` | computationally efficient（L5 p33：多次运行也很高效） | 只适用于 numeric；k 难选；结果依赖初始化；受 outliers 影响；要求数据有 “center” 的概念 |
| 选 k | L5 p29–31 | 经验法 `k ≈ √(n/2)`（不太可靠）；elbow：选能解释大部分方差（如 95%）的 k；其他：information criterion、silhouette、jump、gap statistic；**k 的选择 “depends on scale and distribution of data”** | — | — |
| k-medoids | L5 p32 | 用 median 而不是 mean 当中心（1, 3, 5, 7, 1009 的均值 205、中位数 5） | 不受极端值影响 | 大数据集要用 sampling |
| Hierarchical clustering | L5 p34–60 | agglomerative / divisive；single link `min dist`、complete link `max dist`、group average | 不需要预设 k；树可能对应有意义的分类体系；只需要距离矩阵 | 计算和存储昂贵；合并不可撤销；高维噪声数据有问题；single link 对 outliers 敏感，complete link 偏好球形 |
| Silhouette coefficient | L5 p68–69 | `s_i = (b_i − a_i) / max(a_i, b_i)`，范围 −1 到 1；希望 a_i < b_i 且 a_i 接近 0 | 同时考虑 cohesion 和 separation | 负值不可接受 |
| Cophenetic distance | L5 p70–71 | 层次聚类第一次把两个对象放进同一簇时的距离 | — | — |
| Error function | L6 p9 | `Absolute Error = Σ_i ∣y_i − f(x_i)∣`；`Squared Error = Σ_i (y_i − f(x_i))^2` | — | — |
| 最小二乘、R²、adjusted R² | L6 p11–21 | 最小化 SSE；`R² = SSM / SST`；`Adj R² = 1 − ((N − 1)/(N − d)) × (1 − R²)` | — | R² 随变量增加而增加，所以要调整 |
| Logistic regression | L6 p22–30 | `ln(p / (1 − p)) = β0 + β1·x`；p ≥ 0.5 预测 1；MLE 估计参数 | — | 拟合优度不能用 R² |
| kNN | L6 p46–57 | 找 k 个最近的训练样本，多数投票；distance-weighted：`w_i = 1 / d(x', x_i)^2` | 训练快（只存数据）；用局部信息预测；可以得到任意形状的边界 | 测试时计算贵、不可解释、**对 noise / outliers 很敏感**；k 太小易过拟合、太大淹没模式；“Can easily produce wrong predictions if not careful” |
| Naive Bayes、m-estimate | L7 p28–42 | 假设特征独立；零概率问题用 m-estimate：`P(X = x ∣ c_j) = (#(X = x, c_j) + m·p) / (#(c_j) + m)`，相当于先加 m 个先验概率为 p 的假样本 | 连续 / 离散都能用；对孤立噪声和 outliers 稳健；**缺失值直接忽略**；对无关特征稳健 | **相关特征会降低性能**（同一特征重复会改变结果）；m、p 的选择很随意 |
| Decision trees | L7 p55–94 | 递归分裂；`Gini = 1 − Σ_i p_i^2`；pre-pruning 的停止条件包括 “number of instances is smaller than threshold”；post-pruning（subtree replacement / raising） | 数值和名义特征都能用；**insensitive to outliers**；调参少；**can handle missing values**；可解释 | 难以逼近平滑边界；**high variance**；information gain 偏向多取值特征，Gini 偏向均匀分裂，gain ratio 偏向不均匀分裂（L7 p86） |
| Ensembles | L8 p3–10 | 组合多个模型；要求成员 accurate 且 diverse；四种构造方式：改训练集、改输入特征、改类标签、改学习算法 | 降低选到差模型的风险 | — |
| Bagging | L8 p12–21 | 有放回地抽与 D 同样多的样本，组成多个 bootstrap 样本，分别训练后投票 / 平均；可用于回归和分类；`error(x) = noise(x) + bias(x) + variance(x)` | 降低方差、很少过拟合、更能忽略无关特征；对噪声数据不容易过拟合 | 对 stable 的基学习器帮助不大 |
| Boosting / AdaBoost | L8 p22–31 | 迭代地提高错分样本的权重，按准确率给成员投票加权 | 同时降低 bias 和 variance | **“Can hurt performance with noise and outliers”**；计算效率较低 |
| Random forest、OOB error | L8 p33–38 | 每棵树用 bootstrap 样本 + 每个节点随机选特征（Forest-RI）；OOB = 只用没抽到该样本的树来预测得到的平均误差 | 精度和 AdaBoost 相当；**对 outliers 和 noise 更稳健**；更快；给出误差、强度、相关性和 **variable importance** 的内部估计；易并行 | — |
| Random subspace | L8 p39 | 每个模型只用随机的特征子集 | — | — |
| Stacking | L8 p40–47 | 第二层 meta learner 以第一层各模型的预测为特征 | — | — |
| 手工关键词规则 | L8 p51；L10 p5 | `if input_text contains [...] return SPAM` | — | slide 自问 “Issues with this approach?”，然后推荐 supervised learning |
| Bag of Words | L8 p52–54；L10 p6–8 | 每个文档变成一个 sparse high-dimensional 的词频向量 | — | 稀疏、高维 |
| TF-IDF | L8 p55；L10 p9 | `w_{x,y} = tf_{x,y} × log(N / df_x)`；tf = 词 x 在文档 y 中的频率，df = 含 x 的文档数，N = 文档总数 | 更好地体现 “太常见的词不重要” | — |
| Train / test、resubstitution error | L9 p6–7 | 训练集上的误差（resubstitution）不能代表未来表现 → 留出 test set | — | — |
| Validation set | L9 p8–9 | 用来调参、在多个候选方法里选模型的子集 | — | — |
| Holdout / stratified / repeated holdout | L9 p10–13 | 例 70/30；stratified holdout 保持类比例；repeated holdout 多次平均 | — | 样本可能不具代表性；repeated holdout 的 test sets 重叠 |
| k-fold / random / LOO / stratified CV | L9 p14–24 | k 折（slide 说通常 10 折、stratified），test fold 轮换，结果平均，可重复；random CV 随机分折；LOOCV 折数 = 样本数 | test sets 不重叠；LOOCV 完全利用数据；stratified 每折有代表性 | random CV 有的样本没用到、有的用了多次；LOOCV 计算贵、单样本估计差；CV 计算贵、**估计的方差偏高** |
| Bootstrap | L9 p25–28 | 有放回抽 n 次；某样本不被抽中的概率 `(1 − 1/n)^n ≈ e^(−1) = 0.368`，训练集约含 63.2% 的样本；`error = 0.632 × e_test + 0.368 × e_train` | 小样本时比 CV 方差小 | test 误差偏悲观（只用约 63% 训练）；大样本时和 CV 接近 |
| 分类指标 | L9 p30–55 | confusion matrix；TPR / recall、FPR、precision；accuracy paradox（990 : 10 时全猜多数类也有 99%）；ROC / AUC（汇总所有阈值）；PR curve；precision at top-k；cost matrix | — | accuracy 在不平衡数据上会误导 |
| Imbalanced data 的处理 | L10 p12–24 | 问题：全部预测多数类也有很高 accuracy；方案：random undersampling、random oversampling、SMOTE（在少数类近邻之间合成样本）、Borderline SMOTE、SMOTEBoost（只对难预测的少数类做 SMOTE）、skew-insensitive classifiers（Hellinger distance decision tree） | SMOTE：不是逐字复制，减少过拟合；填补少数类的空隙 | SMOTE 的近邻 “sensitive to the distance metric / feature space chosen” |
| 模型持久化与部署 | L10 p25–34 | Flask + Swagger 微服务；Scikit-Learn model persistence；Streamlit 示例 | 微服务灵活、可扩展、易维护 | — |

### 1.5 课程 notebook 里的实现方式

| Notebook | 单元 | 实现了什么 | 我们怎么用 |
|---|---|---|---|
| Week 03 Data Preprocessing | 8–22 | `isnull()`、`dropna()` | 缺失审计 |
| | 25–27 | `fillna("MISSING")`：global constant | 类别缺失 → `"Unknown"` |
| | 30 | `fillna(A.mean())`：cold-deck | — |
| | 33 | **按组均值填补**：`fillna(df.groupby('id')['amount'].transform('mean'))`，组里也没有时用总体均值 | 成本的 “分组中位数 + 总体中位数回退” 就照这个写法（mean 换成 median） |
| | 36–47 | `ffill` / `bfill`、`interpolate(linear / nearest / quadratic)` | 不用（我们不是等间隔序列） |
| | 53、56–58 | 有 / 无放回随机抽样 | bootstrap |
| | 61 | 按列和归一化 `df / df.sum()` | 不用 |
| | 75–78 | boxplot 找 outliers → 置 NaN → `interpolate()` | 不用于目标（见问题 1） |
| | 82 | z-score（`ddof=1`），注意这里是 **按类别 groupby 后再标准化**，用到了标签 | 我们只用训练集整体的均值 / SD，不能按目标分组 |
| | 96–98 | `mutual_info_classif` + `SelectKBest(k=2)`：filter | 回归时换成 `mutual_info_regression` / `f_regression` |
| | 108、114–117 | PCA 前先 centering；`explained_variance_ratio_` + scree plot 找 elbow | TF-IDF 降维时选成分数 |
| | 109 | 只为画图做 min-max | — |
| | 121、127 | LLE（n_neighbors = 30 / 12） | 不用（见问题 4） |
| | 129 | 用 `TruncatedSVD` 做 PCA | **稀疏 TF-IDF 的降维** |
| Week 04 patsy | 7–9 | 说明为什么不能把类别编成 1 / 2 / 3（会引入虚假的顺序和倍数关系） | 类别一律 one-hot |
| | 12–14、35 | `dmatrix('C(Race) - 1')`：one-hot | 线性模型 / kNN 的类别编码（与 sklearn `OneHotEncoder` 等价） |
| | 15 | 交互项 `A + B + A:B` | Ridge 的类型 × 成本 × 审查路径交互 |
| | 16、33 | 在公式里直接写 `np.log(...)` | log 成本 |
| Week 05 Clustering | 9–17 | `KMeans`；用 between-SS / total-SS（variance explained）画 elbow | 可选的 EDA 聚类 |
| | 22–23 | 先 PCA 再聚类 | — |
| | 2 | import 了 `mutual_info_regression` | 回归的 filter |
| | 34–36 | `AgglomerativeClustering` + dendrogram | 不用（14 万行太贵，L5 p60） |
| Week 06 Regression（in-class） | 20 | `KFold(n_splits=5, shuffle=True, random_state=42)` + `cross_val_score` | 训练集内 CV 的写法 |
| | 21–25 | `TransformedTargetRegressor(log1p / expm1)`、`TargetEncoder`、`HistGradientBoostingRegressor` | ⚠️ 这份 notebook 相对课程仓库的原始提交（`72e4da9 First commit`）**有本地修改**，这几格是后加的作业解答，不算课程材料，只作参考 |
| Week 08 Classifying Text | 16、20 | `CountVectorizer`、`TfidfVectorizer`、`vocabulary_` | Description 的 BoW / TF-IDF |
| | 27、35 | **`Pipeline(vectorizer → model)`，每一折只用训练文本 fit** | 所有拟合步骤都放进 Pipeline |
| | 34–37 | `KFold(5)` + confusion matrix + classification report | — |
| | 39–42 | ROC / PR 曲线 | 同日签发分类器 |
| | 45 | learning curve（`ShuffleSplit(100, test_size=0.2)`） | 判断数据量是否够 |
| | 47–53 | `CountVectorizer(stop_words='english')` + `SelectKBest(k=50)` + 看 LogisticRegression 系数 | 文本特征的 filter 选择和解释 |

---

## 第 2 部分　问题 → 方法映射（Mapping）

三条全局原则（都来自课程）：

1. **先理解，再处理**：每个问题先走 L2 的四步（L2 p62）和缺失机制判断（L2 p86–90），再选 L3 的方法（L3 p103：“Preprocessing is informed by data understanding”）。
2. **所有拟合只在训练集上做**（插补用的中位数、z-score 的均值 / SD、TF-IDF 词表、稀有类别名单、ZIP 中心点），用 `Pipeline` + `ColumnTransformer` 保证（Week 08 cells 27、35 的写法；L9 p6–7 的 train / test 分离）。
3. **主指标是 MAE**：L6 p9 的 Absolute Error。处理方法服务于它，不为 RMSE 优化。

### 问题 1：目标 `IssuedDate − AppliedDate`（偏斜、零膨胀、体制变化、右删失）

**数据事实**

- 已签发有效行 139,178：中位 33、均值 96.8、p95 384、p99 887、最大 6,226；31.4% 为 0 天；偏度 6.95，`log1p` 后 −0.13。
- 不合理记录：15 行 `IssuedDate < AppliedDate`；21 行 AppliedDate、4 行 IssuedDate 是 1900 年占位日期。
- 体制变化（按申请年）：同日签发率 2015–2019 为 34–39%，2020 为 19.7%，2021–2025 稳定在 8.7–10.8%；中位数 2015–2019 约 34–40 天，2021–2025 约 55–61 天。
- 删失：2018–2022 年申请、最终签发的许可证里，365 天内签发 91.1%，540 天内 95.4%，730 天内 97.4%。按申请年的签发比例：2024 年 91.4%、2025 年 89.0%、2026 年 67.0%。

**采用的方法**

1. **EDA**：
   - 直方图用 `log1p` 横轴，分别试 30 和 60 个 bins（L2 p105–107：形状取决于 bins 数；看偏斜和 outliers）；图上写明 “对数轴”（L2 p116–124 graphical integrity）。
   - 按 `PermitType` 和申请年画 box plot（L2 p108–110：子组的位置和波动是否不同）。
   - 汇总统计一律报告 **median 和 p10 / p25 / p75 / p90**，均值只作参考（L2 p82：mean 对 outliers 很敏感）。
2. **不一致记录直接删除**（L3 p38 “easy to detect” 的一类，和 “身高不能为负” 同理）：wait < 0 和 1900 占位日期，约 40 行。删除前后的计数写进 `clean_summary.json`。
3. **极端长等待不删、不平滑**（L2 p94：outliers 可以是合法值）。用户最关心的恰恰是长等待。MAE 下也不需要删：L7 p94（树对 outliers 不敏感）、L8 p31 / p38（bagging / RF 对 noise 和 outliers 稳健）。
4. **损失和指标对齐**：主指标用 L6 p9 的 Absolute Error。树模型直接在原始天数上用 `loss='absolute_error'`；线性 / kNN 在 `log1p(wait)` 上训练再还原（**log 目标变换不在课程里，见 G2**）。
5. **体制变化 → feature construction**（L3 p12）：加类别特征 `Era ∈ {2015–2019, 2020, 2021+}`，切点直接来自上面的同日签发率（2020 是过渡年，2021 起稳定）；保留 `AppliedMonth`。线性模型**不用数值型年份**——它会把趋势线性外推到测试年份，已撤回的第一版 Ridge 就是这样变差的；树模型可以同时给 `AppliedYear`。训练窗口起点（2015 / 2019 / 2021）当作超参数，在 validation set 上比较（L9 p8），数字和决定规则见问题 9 第 1 步。
6. **删失 → 只用随访够长的申请做标签**：在课程框架里，“还没签发” 是 **MNAR**（L2 p90：是否缺失取决于等待本身有多长）。课程没有修正 MNAR 的方法，课程内唯一可行的是 “Ignore the instance”（L3 p22），但必须加时间截止，否则只删 “没签发的” 会系统性低估。具体规则：标签只用 **AppliedDate ≤ 快照日期 − 540 天**（快照 2026-11-17 → 2025-05-26 之前）的申请；540 天对应上面 95.4% 的完整度。现有 `split_time`（test 到 2025-06，`recent` 排除）基本符合，test 最后约 1 个月的随访略短于 540 天（不少于 505 天），在报告里注明。正式的删失方法见 G1。
7. **零膨胀**：EDA 里单独报告同日签发率（L2 p81 frequency）。建模上可选两阶段（hurdle）：同日签发分类器（L6 p22–27 logistic 或 L7 树）+ 非零部分的回归；“两阶段组合” 本身不在课程里（G6）。分类器的不平衡处理见问题 9。

**考虑过但不用的课程方法**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 删除目标 outliers（proximity / density-based） | L3 p37 | 长等待是真实现象（L2 p94）；删掉会让预测偏短，正好伤害 app 的用途 |
| 目标分箱平滑（bin means / boundaries） | L3 p30–34 | 丢分辨率（L2 p76：太粗模式消失），而 MAE 是按原始天数算的。只在 app 显示 “等待档位” 时用 |
| 回归平滑目标 | L3 p36 | 等于把模型预测当标签，循环论证 |
| boxplot 截断 + interpolate | Week 03 cells 75–78 | 那是给连续测量值去噪的；等待天数不是有序序列，插值没有意义 |
| min-max 缩放目标 | L3 p16 | 最大值 6,226 决定尺度，绝大多数值挤在 0 附近；对树无用，对线性模型不如 `log1p` |

### 问题 2：约 9k 条没有签发日期的申请（没有目标，疑似 MNAR）

**数据事实**：有 AppliedDate、没有 IssuedDate 的共 8,951 行：Canceled 3,379、Withdrawn 895、Corrections Required 1,942、Application Completed 689、Ready for Issuance 688、Awaiting Information 522、Reviews In Process 494、Reviews Completed 253，其余每类少于 25。官方说明：没有签发日期 “generally means the application is still under review”。2015–2024 年申请中，按类型的未签发比例：Addition/Alteration 4.4%、New 10.7%、Temporary 18.3%、Deconstruction 22.2%。

**采用的方法**

1. **先分清两种 “没有目标”**（L2 p86：know how and why data is missing）：
   - **终止型**（Canceled / Withdrawn / Expired / Closed）：结果不是签发，等待天数**没有定义**，不是缺失值。
   - **在途型**（其他状态）：等待天数存在但还没观测到 → **MNAR**（L2 p90）。这和 L2 p92 “余额 > 100k 才缺失” 的例子同构：等得越久，越可能还没签发。
2. **训练和评估只用已签发且随访足够的样本**（L3 p22 ignore the instance + 问题 1 的 540 天规则）。这是课程内唯一的选择；报告里写清楚：模型回答的是 “**最终会签发的申请**要等多久”。
3. **缺失审计表**（L2 p86 “incorporate this in the model development”）：按申请年 × `PermitType` × 结果（已签发 / 终止 / 在途）统计，写进 `issuance_audit.csv`（用新快照重算）。
4. **用 predictive imputation 的思路诊断缺失机制**（L3 p28：“Let a classifier model the underpinnings of the missingness mechanism”）：在 2015–2023 年的申请上训练一个分类器，预测 `P(终止 ∣ 申请时特征)`，报告 ROC-AUC（L9 p37–50）。AUC 明显高于 0.5 → 缺失和观测特征有关（至少有 MAR 成分），app 对终止率高的类别显示提示（“同类申请中有 x% 最终没有签发”）。这个模型只做诊断，不用来填目标。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 对目标做 cold-deck / hot-deck / distribution-based / statistical 插补 | L3 p24–27 | 在途型是 MNAR，按 “相似的已签发许可证” 去填会系统性地填短；终止型的目标根本不存在。填出来的标签只会让模型自我印证 |
| 把在途申请的 “已经等了多少天” 当标签 | — | 这是下限不是真值，直接当标签会低估；要用的话需要删失模型（G1） |
| Global constant（如 “never”） | L3 p22 | 对回归目标没有意义 |

### 问题 3：`EstProjectCost`（缺失、按类型收集、会被修订、极端值）

**数据事实**

- 有申请日期的行：缺失 8.3%，等于 0 的 1.4%；中位 $65,106、p99 $11.7M、最大 $458.8M。
- **2019 年起不再有空值**：缺失率 ≤2014 为 13.4%、2015–2018 为 11.4%、2019 年起 0%。
- 所有年份按类型的缺失率：Curb Cut 90.0%、Tenant Improvement 65.7%、Demolition 53.5%、Addition/Alteration 0.3%、New 0.0%。
- **空值没有变成 0，而是变成了填写的正数**（2015 年后的申请，按类型 × 年代）：

| 类型 | 年代 | 空值 | 0 | 正数 |
|---|---|---|---|---|
| Demolition | 2015–18 | 79.8% | 18.4% | 1.8% |
| Demolition | 2019+ | 0% | 20.8% | 79.2% |
| Tenant Improvement | 2015–18 | 79.5% | 2.3% | 18.2% |
| Tenant Improvement | 2019+ | 0% | 0.5% | 99.5% |
| Curb Cut | 2015–18 | 69.5% | 12.2% | 18.3% |
| Curb Cut | 2019+ | 0% | 19.5% | 80.5% |
| Addition/Alteration | 2015–18 | 0.9% | 0.1% | 99.0% |
| Addition/Alteration | 2019+ | 0% | 0.2% | 99.8% |

- 0 的比例两个年代差不多，所以 2019 年前的空值表示 “成本存在但当时没有录入”，0 在两个年代都是另一种独立的编码。
- **同一年代、同一类型里，空值和 0 的等待差很多**：2015–2018 年已签发的 Demolition，空值中位 112 天（2,321 条），0 为 300 天（512 条），正数 282 天（49 条）；2019 年后的 Demolition，正数 56 天（2,248 条），0 为 104.5 天（632 条）。
- 与等待的 Spearman 相关：0.564（2015 年后、已签发、成本 > 0）。
- 官方：成本 “subject to change if the project is modified”，不是所有类型都收集；实测刚受理的许可证 18 天内有 1.9% 被改。

**采用的方法**

1. **判断缺失机制**：缺失明显取决于观测到的类型和年代 → **MAR**（L2 p89；同 L2 p92 “缺失可以用 age 建模”）；而且 “没录入” 本身有信息（L2 p86 “Missing values can have a meaning”）。可选地用 L3 p28 的分类器验证：只用 `PermitType + Era` 预测 “成本未录入”，AUC 很高就说明缺失取决于类型和年代（当时的录入做法），而不是成本本身。
2. **三态编码，不把空值记成 0**（L2 p86 “Missing values can have a meaning”）：构造类别 `CostStatus ∈ {positive, zero, not_recorded}`。`not_recorded` 只出现在 2015–2018 年（及更早），含义是 “当时没录入”；`zero` 两个年代都有，是独立的一类。两者不合并：同一年代、同一类型里它们的中位等待相差近 3 倍（112 天 vs 300 天）；把空值记成 0 还会把 “金额未知” 当成 “金额为 0”。
3. **数值变换**（feature construction，L3 p12；写法同 Week 04 cell 16 的 `np.log`）：`LogCost = log10(cost)`，只对 cost > 0 定义，其余为 NaN。理由：跨 8 个数量级，均值是中位数的 10 倍（L2 p82）。
4. **缺失按模型分开处理**：
   - 树模型（DecisionTree / RF / HGB）：`zero` 和 `not_recorded` 的 `LogCost` 都是 NaN，由 `CostStatus` 特征区分（L7 p94 “Can handle missing values”；HGB 原生支持 NaN）。
   - 线性 / kNN：**条件 cold-deck 插补**——`zero` 和 `not_recorded` 的 `LogCost` 都用训练集中同一 `PermitType × PermitClass` 组正数成本的 `LogCost` **中位数**填；组内样本少于 30 时回退到训练集总体中位数（L3 p24 的 median；Week 03 cell 33 的 groupby-transform 写法）。`CostStatus` 做 one-hot，告诉模型是哪一种情况（L2 p86）。
   - **app 里用户不填成本**：训练数据里没有 “申请人不知道成本” 这种情况（`not_recorded` 是 2019 年前的录入做法，而且集中在拆除和 TI），所以不要把用户留空映射成 `not_recorded`。用同组中位数代替，并在界面上说明这时的估计更粗（这条是我们的判断，课程没有对应内容）。
   - 再对 `LogCost` 做 **z-score**（L3 p18），均值 / SD 只用训练集。
5. **极端值不删**（L2 p94：合法值；$100M 级的项目真实存在），log 已经压缩了尺度。只按规则查明显错误（L3 p38）：`New` 且 0 < cost < $1,000 的有 92 行，人工看过后发现大多是 $1 的占位值（“complete and final work of permit #…”、分期许可证，成本记在主许可证上）。全数据中 $1 共 1,017 行、中位等待 1 天，是有含义的真实值，所以不设错误阈值、不置为缺失。
6. **分箱只用于展示和查表 baseline**：用 **equal-depth binning**（L3 p31）在训练集 cost > 0 上取五分位。2015–2023 年已签发许可证的切点约为 **$15k / $46k / $125k / $372.5k**。app 里可以取整成易读的档位（如 $15k / $50k / $125k / $400k），但要接近等频切点，保证每档样本够多；`zero` 和 `not_recorded` 各自单独一档。
7. **修订风险 → 敏感性对比**：课程没有 “特征在申请后会被改” 的处理方法（G9）。课程内的对应是 wrapper 的 backward elimination（L3 p55、p58–59）：在 validation set 上比较 “有成本 / 无成本” 两版模型的 MAE，两版都报告，最后是否保留成本由组内决定。**阶段 2 结果**：去掉成本后验证集 MAE 差 1.5 天（区间 0.8–2.2），保留。
8. **相关性检查**：Spearman 0.56 属于 filter 的 “correlation measures”（L3 p56），确认成本值得保留。用秩相关而不是 Pearson，是因为分布极度偏斜（课程只写了 “correlation measures”，没有区分，G12）。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| Ignore the instance（删缺成本的行） | L3 p22 | 会删掉 53% 的 Demolition、66% 的 TI，造成按类型的选择偏差；app 用户也可以不填成本 |
| 把空值记成 0（global constant） | L3 p22 | 0 在两个年代都是独立的一类，和 “没录入” 的等待相差很大（2015–2018 Demolition：300 天 vs 112 天）；而且 2019 年前的空值大多对应 2019 年后的正数成本，记成 0 会把 “金额未知” 当成 “金额为 0” |
| 均值 cold-deck | L3 p24 | slide 写的缺点就是易受 outliers 影响：均值 $672k 是中位数的 10 倍 |
| Hot-deck | L3 p25 | 可行，但我们只能用类别特征定义 “相似”，结果约等于组中位数再加随机挑选，平白增加方差；slide 也提到多个相似 case 时要随机选或取平均 |
| Distribution-based | L3 p26 | 随机抽值给每个实例加噪声，而且要按类型估计分布 |
| Statistical imputation（回归填成本） | L3 p27 | slow；而且对本来就不收集成本的类型，填出一个 “假成本” 没有业务含义，指示特征已经承载了信息 |
| Equal-width binning | L3 p30 | slide 明写 “outliers may dominate”、“skewed data is not handled well”：最大值 $458M，等宽 5 档会把 99.9% 以上的许可证放进第一档 |
| min-max 缩放 | L3 p16 | min / max 由 $458M 这样的极端值决定，绝大多数值被压到 0 附近 |

### 问题 4：`Description` 自由文本（签发前可能改、有结果后追加的文字、强预测词）

**数据事实**：几乎没有缺失；中位 15 个词，p99 45 个词。含 STFI / “subject to field inspection” 约 5.3 万行，含 “per plan” 约 8.9 万行（宽松正则）。含结果后追加文字的行：用 `src/features.py` 的 `LEAKY_TEXT` 规则，全部有受理日期的行命中 10,683 行，已签发行命中 8,871 行（任务说明里的 8,871 就是后者）；更宽的正则（任意位置出现 cancel / withdrawn 也算）命中 11,159 行。清洗规则固定用 `LEAKY_TEXT`。官方：描述 “subject to change before SDCI issues the permit”；实测 10-31 时仍在审查的 8,998 条中，只有 13 条（0.14%）的关键词标记变了。

**采用的方法**

1. **删除 artifacts**（L2 p93 noise and artifacts；L3 p21 / p37 removing artifacts；L3 p38 用规则纠正）：做任何文本特征之前，先用固定的正则列表删掉结果后追加的短语（“closed as incomplete”、“expired permit”、“canceled”、“withdrawn” 等）。删除前后各抽 20 条人工核对；规则和命中数写进数据字典。
2. **课程里的两种文本表示，做消融对比**：
   - (a) **手工关键词规则**（L8 p51 / L10 p5），即第一版就有的 `kw_*`。slide 自己提了 “Issues with this approach?”：规则靠人想，覆盖不全。
   - (b) **TF-IDF**（L8 p53–55：`w = tf × log(N / df)`），参数 `TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2), min_df=20, max_features=20000)`（Week 08 cells 16、47）。`ngram_range=(1, 2)` 是为了保留 “per plan”、“field inspection” 这类两词短语；`min_df=20` 去掉只在极少数许可证里出现的词（L2 p75：稀疏和小样本偏差）。**向量化器放在 Pipeline 里，只在训练集上 fit**（Week 08 cells 27、35）。
3. **降维 / 选择**（TF-IDF 有上万维 → 维度灾难 L2 p70–74、距离失去意义 L2 p75）：
   - Ridge：直接用稀疏 TF-IDF（正则化能应付高维；正则化本身是课外，G7）。
   - kNN、HGB：用 **TruncatedSVD**（PCA 的稀疏版，Week 03 cell 129）。成分数在 {25, 50, 100} 里先按 scree plot 的 elbow（L3 p90–92）初选，再在 validation set 上定。
   - 用于解释：`SelectKBest(f_regression, k=50)`（filter，L3 p55–57；Week 08 cell 49），列出和等待最相关的词。注意 slide 写的 filter 缺点：不考虑特征间交互。
4. **泄漏风险 → wrapper 式消融**（L3 p58–59，在 validation set 上比较特征组）：① 不用文本；② 只用审查路径标记（STFI、per plan）；③ 全部关键词规则；④ TF-IDF。四组都报告 val MAE，test 只报告最后选定的那组。保留 ② 的理由来自官方定义：STFI 是申请人选择的审查路径（SDCI Tip 316），而且实测极少变化。**阶段 2 结果**：不用文本差 7.0 天；③ 和 ④ 比 ② 好 0.5–0.7 天，但房主写不出 SDCI 格式的描述，所以选 ②，③ ④ 只作分析。
5. **可选 EDA：association rules**（L4）：每个许可证当作一个 transaction，items = 训练集里频率前 200 的描述词 + `PermitType` + 结果项（`SAME_DAY`：wait = 0；`LONG`：wait > 116 天，即总体 p75）。参数：`min_support = 0.01`、`min_confidence = 0.3`，只保留后件是 `SAME_DAY` / `LONG` 且 `lift ≥ 1.5` 的规则（L4 p19–22、p98）。Apriori 或 FP-Growth 都可以（L4 p36–45、p63–94）。报告时注明**规则不代表因果**（L4 p24）。只用于报告的叙述，不进模型。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 原始 Bag-of-Words 计数 | L8 p53–54 | 常见词（“construct”、“alterations”）权重过大，L8 p55 正是为此引入 TF-IDF。可作对照，不作默认 |
| 稠密 PCA | L3 p78–92 | 对上万维稀疏矩阵做 centering 会变成稠密矩阵，内存不允许；用 TruncatedSVD |
| LLE | L3 p99；Week 03 cells 121、127 | 要算每个点的近邻，14 万行 × 上万维太贵；而且主要用于可视化，不方便对 app 里的新样本做变换 |
| Naive Bayes 作主模型 | L7 p28–42；Week 08 | 它是分类器，主任务是回归。可以在两阶段模型的同日签发分类器里试 MultinomialNB，但 slide 写了相关特征会降低性能（L7 p42），而 TF-IDF 的 n-gram 高度相关 |
| 关联规则直接当特征 | L4 | 规则只描述共现，不是预测函数；而且 `LONG` 项用到了目标，放进模型就是泄漏 |

### 问题 5：类别特征（拼写错误、“NONE”、冗余列、稀有类别、ZIP 格式错误）

**数据事实**

- `PermitTypeDesc`：11 个取值；“Tenant Improvment”（拼写错误）4,889 行；“NONE” 357 行，只出现在 2018 年以前；空值 4,542 行。空值行里 `PermitTypeMapped` 能给出类型：Demolition 3,845、Grading 590、Roof 77、Building 30。
- `PermitClassMapped` **完全由 `PermitClass` 决定**（交叉表无例外：Single Family/Duplex、Multifamily → Residential；其余 → Non-Residential；空对空）。`PermitClass` 的 3,395 个空值全在 2018 年以前。
- `HousingCategory` 空值 42,219 行（2021–2026 年 12,282 行），看起来表示 “不属于住房类”，不是未知；“Pre-Approved DADU Plans” 2019 年后才出现（2021–2026 年 275 行）。
- `DependentBuilding` 为 1 的共 3,511 行，但 2021–2026 年只有 108 行。
- 稀有类别：Roof 77、Relocation 27、Deconstruction 45；Curb Cut 在 2021–2026 年只有 2 行。
- `OriginalZip`：96.0% 是合法的 98xxx；空值 5,950 行；17 行是 “0”、“90”、“100” 之类的错误值。有申请日期的行里实测 35 个合法 ZIP，其中 6 个少于 30 条。之前说的 “46 个” 是原始取值的个数，包括 11 个格式错误的代码；两个快照的合法 ZIP 都是 35 个。**ZIP 缺失率在上升**：2015–2018 为 2.2%、2019–2020 为 12.5%、2021–2026 为 8.9%。

**采用的方法**

1. **纠正不一致的值**（L3 p38；L2 p95）：
   - “Tenant Improvment” → “Tenant Improvement”。
   - `PermitTypeDesc` 为空或 “NONE” 时用 `PermitTypeMapped` 补（L2 p95：纠正需要冗余信息，这里冗余信息就在另一列）：`PermitType = PermitTypeDesc（有值时）否则 "Unknown-" + PermitTypeMapped`。
   - ZIP：取前 5 位，必须匹配 `98\d{3}`，否则视为缺失。
2. **类别缺失**：
   - `PermitClass` 空 → global constant “Unknown”（L3 p22）。只出现在旧数据里，对 2021+ 的预测没有影响。
   - `HousingCategory` 空 → “Not housing”（有含义的缺失，L2 p86），不是 “Unknown”。
   - **ZIP 空 → hot-deck 插补**（L3 p25）：用经纬度找训练集中最近的、有合法 ZIP 的许可证（1-NN，距离用换算成公里的坐标），取它的 ZIP。经纬度 99.85% 有值，这正是 L3 p25 “most similar case” 的直接实现，比填 “Unknown” 保留了位置信息。另加 `ZipImputed` 0/1 标记。
3. **冗余特征**（L3 p51：选最小特征集；L7 p42：重复 / 相关特征会伤害某些模型）：线性模型和 kNN 去掉 `PermitClassMapped`（它是 `PermitClass` 的函数，one-hot 后完全共线）；`PermitTypeMapped` 已经并进上面的 `PermitType`。树模型保留也无妨。
4. **稀有类别合并**（aggregation，L3 p13；粒度太细会被噪声淹没，L2 p76；小样本偏差，L2 p75）：训练集中少于 **30** 条的类别并入 “Other”（ZIP 并入 “Other ZIP”）。阈值 30 和 L7 p90 的 pre-pruning 条件（“number of instances is smaller than threshold”）同理，也和 app 里 “少于 30 条不给估计” 的规则一致。名单只在训练集上确定。
5. **小样本组的比例用 m-estimate 平滑**（L7 p40）：在查表 baseline（类型 × 用途 × 成本档）和 app 的相似许可证统计里，组的同日签发率用 `(n_sameday + m·p) / (n + m)`，其中 `p` = 上一级（更粗分组）的同日签发率，`m = 30`。这样小组不会因为 “3 条里 3 条同日” 而显示 100%。（slide 上 m-estimate 是给 Naive Bayes 的条件概率用的，这里用在同一类 “小计数概率” 问题上。中位数的平滑课程没有对应方法，小组直接回退到更粗的分组。）
6. **编码**：线性 / kNN 用 one-hot（Week 04 cells 7–14：不能用 1 / 2 / 3 的整数编码）；Ridge 加交互项 `PermitType × CostStatus`、`PermitType × LogCost`、`PermitType × 审查路径`（Week 04 cell 15 的 `A:B` 写法）。树模型用 one-hot 或 HGB 的原生类别支持（原生支持是 sklearn 的功能，课程只说树能处理 nominal 特征，L7 p94）。
7. **ZIP 这类多取值特征**：L7 p86 指出 information gain 偏向多取值特征；我们用的 CART 类树（Gini / 平方误差 / 绝对误差）没有这个偏向，再加上第 4 步的合并，不需要额外处理。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 整数编码（label encoding）给线性 / kNN | Week 04 cell 9 | 引入虚假的顺序和距离 |
| 删除稀有类别的行 | L3 p22 | Roof、Relocation 的用户也会用 app；合并成 Other，再在 app 里提示 “样本少” 更合适 |
| ZIP 空 → “Unknown” | L3 p22 | 2019 年后约 10% 的申请 ZIP 为空，全丢掉位置信息太可惜，而经纬度几乎都有 |
| Target encoding | Week 06（本地修改的格子） | 不是课程材料；要交叉拟合才不泄漏；35 个 ZIP 用 one-hot 就够 |
| 用 mode（cold-deck）填类别 | L3 p24 | 用最常见的 Addition/Alteration 去填，会把 Demolition 之类改错；有冗余列和经纬度可用，没理由用众数 |

### 问题 6：`Latitude` / `Longitude`（受理时填写；可能与 ZIP 不一致）

**数据事实**：缺失 0.15%（官方：少数 “unaddressable” 的许可证）；全部落在西雅图范围内（纬度 47.45–47.78，经度 −122.47 至 −122.22）；到所在 ZIP 中位中心点的距离：中位 1.1 km、p99 3.4 km、最大 14.1 km，超过 5 km 的只有 11 行。fill-rate 检查显示受理时就 100% 填写。

**采用的方法**

1. **一致性检查**（L2 p95 的例子几乎就是这个问题：ZIP 与地址对不上；L3 p38 纠正 inconsistent data；L3 p37 proximity-based outlier）：算每条许可证到 “训练集中该 ZIP 的中位中心点” 的距离，**> 5 km**（约 p99.9）标为不一致。以坐标为准（SDCI 受理时地理编码），把 ZIP 改成坐标的 1-NN ZIP，并记入 `ZipImputed`。只有约 11 行，影响很小，但规则要写进清洗脚本。
2. **单位统一**（feature construction，L3 p12）：`y_km = (lat − 47.6) × 111`，`x_km = (lon + 122.33) × 111 × cos(47.6°)`，两个方向都是公里，距离才有意义（G14）。
3. **缩放**：kNN 对 `x_km`、`y_km` 做 z-score（L3 p18），与其他数值特征同尺度（L6 p46：kNN 对 noise 敏感；尺度不一致时大尺度特征主导距离）。树模型直接用原始坐标。
4. **缺失**：树模型保留 NaN；kNN 用该 ZIP 在训练集里的中心点填（条件 cold-deck，L3 p24）。
5. **用途**：作为位置特征（比 ZIP 细）；ZIP 的 hot-deck 插补（问题 5）；app 地图和 “附近的相似许可证”。**阶段 2 结果**：精确坐标在 ZIP 之外没有额外信息（换成 ZIP 中心点或去掉都没差别），而 app 只有 ZIP，所以坐标不作模型输入，只用来补缺失的 ZIP。
6. **可选：聚类平滑**（L3 p35 clustering for data smoothing；L5 p17–30）：对 `x_km`、`y_km` 做 k-means，k 在 {10, 20, 40} 中用 elbow（L5 p30）和 silhouette（L5 p68–69）选，得到 “片区” 类别，和 ZIP 做对比。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 直接对经纬度做 min-max / z-score | L3 p16–18 | 在西雅图，经度 1 度和纬度 1 度的实际距离不同（约 75 km vs 111 km），先换成公里更合理 |
| Density-based outlier 删除 | L3 p37 | 低密度的地点（工业区、湖边）是真实存在的，不该删 |
| 层次聚类做片区 | L5 p34–60 | 14 万个点的距离矩阵太贵（L5 p60）；k-means 足够 |
| 全面用坐标替换 ZIP | — | 只有 11 行不一致；ZIP 是官方字段，app 用户也会填 ZIP。两者都保留 |

### 问题 7：签发后或审查中才填写的字段——永远不作特征

**数据事实**（`data_dictionary.md` 的 fill-rate 表）：Zoning、StandardPlan、DwellingUnitType、Development Site 在受理时和审查中都是 0%，签发后约 10%；ParentPermitNum 0% / 0% / 2%；RelatedMup、ContractorCompanyName 稀疏，而且审查中才填；HousingUnits* 官方定义是 “for the completed project”；所有审查时长字段、NumberReviewCycles、ReadyToIssueDate、StatusCurrent、ExpiresDate、CompletedDate 都是结果之后的信息。

**采用的方法**

1. **依据**：L2 p64（收集数据时要判断字段的相关性，请教 domain expert）和 L2 p86（要知道字段 “how and why” 缺失）。fill-rate × 状态的表就是这种 “为什么缺失” 的分析：这些字段缺失是因为事情还没发生。
2. **做法 = 按规则做 feature selection**（L3 p42、p51），并且用**白名单**：特征代码里只允许列出的申请时字段（`PermitTypeDesc`、`PermitTypeMapped`、`PermitClass`、`HousingCategory`、`DependentBuilding`、`OriginalZip`、`Latitude`、`Longitude`、`EstProjectCost`、清洗后的 `Description`、由 `AppliedDate` 派生的月份和 `Era`），并加断言：别的列出现在特征矩阵里就报错。
3. **不对这些字段跑 filter / wrapper**：L3 p56 的 filter（information gain、correlation）恰恰会把泄漏字段排在最前（例如 `DaysIssuePermitCity` 几乎就是目标本身）。特征选择只在白名单内做。
4. **ID 和展示用字段**：`PermitNum`、`Link`、`OriginalAddress1` 不进模型、不做缩放（作业 2 的扣分教训）；`Location1` 是经纬度的重复；`OriginalCity` / `OriginalState` 几乎是常数（“SEATLLE” 之类的拼写变体不用修，因为不用这一列）。
5. **可以用来解释**：`DaysPlanReviewCity`、`DaysOutCorrections`、`DaysIssuePermitCity` 只用于报告和 app 的 “等待时间花在哪里”（描述性任务，L1 p20），不作为输入。
6. **Zoning 的例外**：分区是地块属性，申请时理论上已知，但这个数据集只在签发后才填。如果要用，需要外部来源（L2 p95 / L3 p38 “consult an external source”，例如按坐标连接城市分区图）。超出当前范围，记为可选。

**考虑过但不用**：对全部 41 列跑 filter / wrapper 再挑（L3 p55–59）——会选中泄漏字段，验证分数虚高。

### 问题 8：同一项目的多张许可证（近似重复，随机切分会泄漏）

**数据事实**：同一地址 + 同一 AppliedDate 的组（大小 ≥ 2）共 5,657 组、12,484 行，最大一组 35 行；已签发行中，地址、申请日、签发日都相同的有 8,243 行；除 `PermitNum` / `Link` 外所有列都相同的完全重复行 155 行。同一地址出现多次（不限日期）的行有 94,958 行，属于正常现象（同一地址多年里多次施工）。

**采用的方法**

1. **判断是不是重复**（L2 p96；L3 p39 的两个问题）：这些是**不同的许可证**（不同 PermitNum，常见一张 Building + 一张 Demolition，或联排房每栋一张），属于 L3 p39 第 2 种情况 “相似但不是重复” → **不删除、不合并**。155 条完全相同的行也保留（很可能是联排房的多张相同许可证，正是 L2 p96 说的 “identical … but still represent different objects”），在报告中列出数量。
2. **构造项目组**（aggregation 思路，L3 p13）：`ProjectGroup = 规范化地址（大写、去多余空格）+ AppliedDate`。用途：
   - **切分**：同一组必须落在同一边。按申请日期做时间切分时，同组同日申请的许可证自然在同一边——**主评估的时间切分已经天然满足**；要额外处理的只是训练集内部的 CV（group k-fold，见问题 9 和 G5）。
   - **Bootstrap 置信区间**：按组重抽样，不按行（问题 9）。
   - **App 的相似许可证**：同一项目只算一次，避免一个 35 张许可证的项目刷满 “相似历史”。
3. **可选特征**：`GroupSize`（同地址同日受理的许可证数）在受理当天就知道，属于 feature construction（L3 p12）。但 app 表单要先加一个 “这个项目一共申请几张许可证” 的问题才能用，所以先不放进默认特征。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 删除近似重复 / 合成一行 | L3 p39 | 它们是不同对象；合并会丢掉真实许可证，也改变了 “每张许可证要等多久” 这个目标的定义 |
| 用 cluster sampling 做切分 | L3 p49 | 课程的 cluster sampling 是 “从每组里随机抽”，会把同一组拆开，正好相反 |
| 随机 80/20 作主评估 | L9 p11 | 同一项目的许可证同时出现在训练和测试里，等待几乎相同 → MAE 偏乐观。只保留为与 proposal baseline 对照的次要结果 |

### 问题 9：训练 / 验证 / 测试设计（时间漂移）与各模型的缩放需求

**采用的方法**

1. **主评估 = 按申请时间的一次 holdout**（L9 p7–9 train / validation / test；L6 p5 time series prediction：用 “data known so far” 预测未来）。沿用 `split_time`：train 2015-01 至 2023-06，val 2023-07 至 2024-06，test 2024-07 至 2025-06；2025-07 以后排除（问题 1 的 540 天规则）。val 和 test 都在 2021+ 的稳定体制里，符合 L3 p43 “representative sample” 的要求（代表 app 要服务的未来申请）。
   - **训练窗口起点在 val 上定**：候选 2015 / 2019 / 2021，train 都截止 2023-06。实测训练样本 60,922 / 28,658 / 15,400 条，同日签发率 28.4% / 18.8% / 10.1%；只按类型中位数查表的简单基线（不含 `Era`），val MAE 为 85.2 / 84.0 / 83.4，相差不到 2%。
   - **成本和 ZIP 不影响这个选择**：成本用三态编码处理（问题 3）；ZIP 在 2019 年后缺失反而更多（训练集 11.8%，2015 年起为 6.7%），不管从哪年开始都要靠坐标 hot-deck 补（问题 5）。从 2019 年开始的好处只剩两点：没有 `PermitClass` 空值和 “NONE” 类型（在 2015 年起的训练集里分别只占 1.5% 和 84 条）；更接近现在的体制。但 2019 年同日签发率仍是 36.8%，所以 2019+ 仍然要加 `Era`（取值 2019 / 2020 / 2021+）。
   - **实验结果**（2026-11-18，`src/window_experiment.py`，详见 `data_investigation_log.md` 第 4 节）：HGB 在两组特征下都是 2015 起最好。2019 起在结构化特征下差 +1.2 天（按项目配对 bootstrap，95% 区间 0.6–1.7），加审查路径后差 +0.4 天（−0.0 至 0.9）。不区分年代的 B2 查表反而是 2019 / 2021 起好 0.8–0.9 天。原定的 “相差不到 2% 选 2019” 规则给出的答案不一致（1.96% → 2019，2.44% → 2015），改为看配对 bootstrap。
   - **已定（2026-11-18）**：模型训练从 2015 年开始，配 `Era` 和 `CostStatus`；不区分年代的统计（B2 baseline、app 的相似许可证）用近期窗口。调参后再跑一次确认。EDA、年度趋势图和未签发审计仍用全部年份，因为 2020 年的体制变化本身就是要展示的内容。
2. **调参和选模型只看 val**（L9 p8）；选定后用 train + val 重新训练，test 只用一次（L9 p6–7）。
3. **训练集内部 CV**（只用来看估计的波动，不用来选最终模型）：5 折（slide 默认 10 折，L9 p15；这里取 5 折是为了计算量，与 Week 06 cell 20 相同），但必须**按 `ProjectGroup` 分组**（问题 8），并按 `PermitType` 分层，让稀有类型在各折都有（L9 p22 stratified CV 的思路）。分组 + 分层的实现（`StratifiedGroupKFold`）是 sklearn 的功能，课程只讲了分层（G5）。
4. **不确定性**：test MAE 用 **bootstrap**（L9 p25–28）给 95% 区间——按 `ProjectGroup` 有放回抽 1,000 次，取 2.5% / 97.5% 分位；模型之间用配对 bootstrap（同一次抽样里算两个模型 MAE 之差）。这里 bootstrap 用来估计 test 指标的波动，不是 slide 上的 0.632 估计（我们有独立的 test set，不需要它）。
5. **分段报告**：按 `PermitType`、同日 vs 非同日、test 前半（2024-07 至 2024-12，随访 ≥ 23 个月）vs 后半（2025-01 至 2025-06），后者用来看删失对 test MAE 的影响。
6. **同日签发分类器的不平衡**（2021 年后约 10%）：不重采样；用 ROC-AUC 和 PR 曲线评估（L9 p37–51），因为 accuracy 会误导（L9 p36 accuracy paradox；L10 p13）。如果 app 需要一个 “很可能当天签发” 的阈值，用 cost matrix（L9 p53–55）按两类错误的代价来选。
7. **各模型的缩放需求**（缩放器只在训练集上 fit）：

| 模型 | 数值特征 | 类别特征 | 文本 | 缺失 | 依据 |
|---|---|---|---|---|---|
| Ridge / Lasso | `LogCost`、`x_km`、`y_km` 做 z-score | one-hot（去掉冗余列）+ 交互项 | 稀疏 TF-IDF | 分组中位数插补 + 指示列 | L3 p18；Week 04；正则化要求特征同尺度（正则化本身课外，G7） |
| kNN 回归（也用于相似许可证检索） | z-score | one-hot | TruncatedSVD 成分 | 插补 + 指示列 | L6 p46（对 noise 敏感）、L2 p75（稀疏让距离失去意义）、L5 p29（结果依赖尺度）；k ∈ {10, 25, 50, 100} 在 val 上选（L6 p54），并与 distance-weighted（L6 p53）比较 |
| Decision tree | 不缩放 | one-hot 或原生类别 | SVD 成分 | 直接 NaN 或插补 | L7 p94（对 outliers 不敏感、能处理缺失）；`min_samples_leaf` 在 val 上选（L7 p90 pre-pruning） |
| Random forest | 不缩放 | 同上 | 同上 | 同上 | L8 p33–38；OOB 误差作额外参考（L8 p37） |
| HistGradientBoosting | 不缩放 | 原生类别 | SVD 成分 | 原生 NaN | 课外（G8），对应课程的 boosting（L8 p22–31）；slide 说 noise 和 outliers 会伤害 boosting → 用 `absolute_error` 损失 |
| PCA / TruncatedSVD | PCA 先 centering（Week 03 cell 108） | — | TF-IDF 已按行做 L2 归一化 | — | L3 p78–92 |
| k-means（可选 EDA） | z-score | 只用数值 | — | — | L5 p17（只适用 numeric）、L5 p29（依赖尺度） |

8. **抽样只在需要提速时用**：14 万行对所有候选模型都不算大，主流程不抽样。kNN 调 k 如果太慢，用**按 `PermitType` 分层的随机抽样**（L3 p48）取 3 万行调参，最终模型仍用全部训练数据。

**考虑过但不用**

| 方法 | 出处 | 不用的原因 |
|---|---|---|
| 随机 k-fold 作主评估 | L9 p14–17 | 把 2020 年前后两种体制和同一项目的许可证混在一起，估计偏乐观；slide 也写了 CV 方差偏高、random CV 会重复使用样本 |
| LOOCV | L9 p19–21 | 要训练 14 万次，不可行；slide 也说它主要用于小样本 |
| Repeated holdout | L9 p13 | test sets 重叠；时间切分下只有一种合理切法 |
| Stratified holdout（按目标分层） | L9 p12 | 时间切分下不适用；分层只在训练集内部 CV 用 |
| Systematic sampling | L3 p45 | 数据按日期排列，有星期 / 季节规律，slide 明写了 “interaction with unsuspected regularity” 的风险 |
| SMOTE / random over- / undersampling（同日签发分类器） | L10 p15–21 | 少数类约 10%、几万行，不平衡不严重；SMOTE 在 one-hot 类别之间插值会造出不存在的类别组合（L10 p19：对特征空间敏感）；重采样会扭曲预测概率，而 app 要显示概率；undersampling 要丢掉约 80% 的数据，oversampling 复制样本容易过拟合 |
| Hellinger distance tree | L10 p24 | sklearn 没有实现；也不需要 |
| 0.632 bootstrap 误差估计 | L9 p27 | 我们有独立的 test set |

### 2.10 汇总：问题 → 推荐的课程方法

| # | 数据问题 | 推荐方法（讲次 / 页） |
|---|---|---|
| 1 | 目标偏斜、零膨胀、体制变化、删失 | log 轴直方图 + 分组 box plot（L2 p105–110）；报告 median / 分位（L2 p82）；删除不一致日期（L3 p38）；保留长等待（L2 p94）；MAE 损失（L6 p9）；`Era` 特征（L3 p12）；在途申请视为 MNAR（L2 p90），只用随访 ≥ 540 天的申请（L3 p22 + G1） |
| 2 | 约 9k 条无签发日期 | 分清终止型 / 在途型（L2 p86–90）；训练只用已签发（L3 p22）；用分类器诊断缺失机制（L3 p28）；审计表 |
| 3 | `EstProjectCost` | MAR 判断（L2 p89、p92）；`CostStatus` 三态（正数 / 0 / 未录入），不把空值记成 0（L2 p86）；`log10`（L3 p12）；树：保留 NaN（L7 p94）；线性 / kNN：分组中位数 cold-deck + 指示列（L3 p24、L2 p86）+ z-score（L3 p18）；展示用 equal-depth 分箱（L3 p31）；有 / 无成本 wrapper 对比（L3 p58–59） |
| 4 | `Description` | 删除结果后 artifacts（L2 p93、L3 p37–38）；TF-IDF（L8 p55）vs 关键词规则（L8 p51）；TruncatedSVD（L3 p90–92，Week 03 cell 129）；filter 解释（L3 p55–57）；四组 wrapper 消融（L3 p58–59）；可选关联规则 EDA（L4 p19–24、p98） |
| 5 | 类别特征 | 纠正拼写、用冗余列补值（L3 p38、L2 p95）；“Unknown” / “Not housing” 常数（L3 p22、L2 p86）；ZIP hot-deck（L3 p25）；去冗余列（L3 p51）；少于 30 合并（L3 p13）；m-estimate 平滑（L7 p40）；one-hot + 交互（Week 04） |
| 6 | 经纬度 | ZIP–坐标一致性检查（L2 p95、L3 p37–38）；换算成公里后 z-score（L3 p12、p18）；缺失用 ZIP 中心点（L3 p24）；可选 k-means 片区（L3 p35、L5 p30、p68） |
| 7 | 签发后字段 | 依据 fill-rate 判断（L2 p64、p86）；白名单式 feature selection（L3 p42、p51）；不对泄漏字段跑 filter（L3 p56） |
| 8 | 同项目多张许可证 | 判定为 “相似但不重复”，不删（L2 p96、L3 p39）；`ProjectGroup` 用于分组切分、bootstrap、相似许可证去重（L3 p13） |
| 9 | 切分与缩放 | 时间 holdout train / val / test（L9 p7–9、L6 p5）；val 调参，包括训练起点 2015 / 2019 / 2021（L9 p8）；分组分层 5 折只看波动（L9 p22）；按组 bootstrap 区间（L9 p25–28）；不平衡分类用 ROC / PR 评估（L9 p36–51）；线性 / kNN 用 z-score，树不缩放（L3 p18、L7 p94） |

### 2.11 建议的处理顺序（清洗 + 特征 pipeline）

规则步骤是确定性的、不看目标；Pipeline 里的步骤只在训练集上 fit。

1. 读快照、解析日期；删除 wait < 0 和 1900 占位日期（规则，问题 1）。
2. 标出终止型 / 在途型 / 已签发；按 540 天随访规则得到 `has_label`（问题 1、2）。
3. 文本清洗：删除结果后追加的短语（规则，问题 4）。
4. 类别纠正：拼写、“NONE”、用 `PermitTypeMapped` 补类型、ZIP 格式（规则，问题 5）。
5. 构造 `CostStatus`、`LogCost`、`Era`、`AppliedMonth`、`x_km` / `y_km`、`ProjectGroup`（确定性）。
6. 切分：`split_time`（主）+ `split_random`（对照）。
7. **Pipeline（训练集上 fit）**：ZIP hot-deck 与一致性修正（用训练集的 ZIP 中心点和 1-NN）→ 稀有类别名单 → 成本分组中位数插补（仅线性 / kNN）→ one-hot → z-score（仅线性 / kNN）→ TF-IDF → TruncatedSVD（仅 kNN / 树）。
8. 特征白名单断言（问题 7）。

### 2.12 与已撤回的第一版相比

| 方面 | 第一版（已撤回） | 现在的做法 | 依据 |
|---|---|---|---|
| 类型为空 / “NONE” | 一律 “Unknown” | 先用 `PermitTypeMapped` 补 | L2 p95、L3 p38 |
| 成本缺失 | `CostMissing` 只看 NaN | `CostStatus` 三态：正数 / 0 / 未录入（未录入只在 2019 年前，不并入 0） | L2 p86、L2 p89 |
| ZIP 缺失 / 错误 | “Unknown” | 用坐标做 hot-deck，另加标记 | L3 p25 |
| 年份 | 数值 `AppliedYear` | 线性模型用 `Era`；树可同时用年份 | L3 p12 |
| 冗余类别 | `PermitClassMapped` 与 `PermitClass` 同时进线性模型 | 线性 / kNN 去掉 `PermitClassMapped` | L3 p51、L7 p42 |
| 文本 | 只有关键词规则 | 规则 vs TF-IDF 四组消融 | L8 p51–55、L3 p58–59 |
| 标签截止 | 排除 2025-07 以后 | 明确的 540 天随访规则 | L2 p90、L3 p22、G1 |
| 训练窗口 | 固定从 2015-01 开始 | 已比较 2015 / 2019 / 2021：模型用 2015 起；不区分年代的查表和相似许可证统计用近期窗口（2026-11-18 已定） | L9 p8、L3 p43、L9 p25–28 |
| 训练集内 CV | 随机 5 折 | 按项目分组 + 按类型分层 | L9 p22、G5 |
| test 区间 | 按行 bootstrap | 按项目 bootstrap | L9 p25–28 |

---

## 第 3 部分　课程没有覆盖的步骤（Gaps，课外内容）

> 以下内容**都不在 10 讲 PPT 里**。按团队规则先用课程方法，只在课程方法做不到时才用这些，并在报告里注明是课外方法。每条都给出最简单的合理做法。

| 编号 | 需要的步骤 | 为什么需要 / 课程缺什么 | 最简单的合理做法 | 更复杂的备选（暂不做） |
|---|---|---|---|---|
| G1 | **右删失**（近期申请还没签发） | 课程只讲了 MNAR 的概念（L2 p90），没有删失数据的方法 | 标签截止：只用随访 ≥ 540 天的申请（2018–2022 队列中 95.4% 的签发在 540 天内完成）；报告 test 前后半段的 MAE 差异 | 生存分析：Kaplan–Meier 曲线展示；Cox / AFT 回归把在途申请当删失样本使用 |
| G2 | **log 目标变换及还原** | L3 的变换只针对特征，slide 没讲目标变换 | 线性 / kNN：`TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`；树模型直接在原始天数上用 `absolute_error` | 在对数尺度上做分位数回归 |
| G3 | **按中位数训练（L1 / quantile 损失）** | L6 p9 定义了 Absolute Error，但 L6 只用最小二乘拟合 | HGB `loss='absolute_error'`；sklearn 的 kNN 回归只能取邻居均值——在 `log1p` 目标上取均值，还原后接近几何均值，作为近似 | 自己写 “邻居中位数” 预测 |
| G4 | **80% 预测区间与校准** | 课程没有区间预测 | 分位数 HGB（q = 0.1 / 0.9）+ 在 val 上做 split conformal（CQR）校准，在 test 上报告覆盖率和平均宽度 | 按类型 / 成本档分组校准（Mondrian CQR） |
| G5 | **分组切分、时间序列 CV** | 课程讲了 stratified CV（L9 p22），没讲 group k-fold 和按时间的扩展窗口 | 训练集内 `StratifiedGroupKFold(n_splits=5)`，group = `ProjectGroup`，分层 = `PermitType`；主评估仍是时间 holdout | `TimeSeriesSplit` 扩展窗口，在多个时间切点上平均 |
| G6 | **两阶段（hurdle）模型** | 分类和回归课程里都有，但没讲 “组合成零膨胀模型” | 先做单一回归模型；hurdle 作为实验：用分类器的 P(同日) 和非零部分回归组合出中位数预测，在 val 上比较 | — |
| G7 | **正则化线性回归（Ridge / Lasso）** | L6 只讲 OLS 和 adjusted R² | `RidgeCV(alphas=np.logspace(-3, 3, 13))`，alpha 在 val 上选；proposal 已承诺 | ElasticNet |
| G8 | **梯度提升回归（HistGradientBoosting）、原生类别 / NaN 支持** | L8 只讲了 AdaBoost（分类）、bagging、RF，没有梯度提升 | HGB 作为主力候选；同时保留 RF（更接近课程）作对照 | — |
| G9 | **特征的 “可用时间” 检查**（字段在申请后会不会被改、什么时候填） | 课程没讲泄漏和 as-of 时间点 | 已做：两个快照对比 + 按状态的 fill-rate。数据字典里，每个特征写明 “申请时是否已知 / 是否会被改 / 实测变更率” | 定期保存快照，构造真正的 “申请当时” 版本 |
| G10 | **体制变化（concept drift）** | 课程只有 “样本要有代表性”（L3 p43） | `Era` 特征 + 训练窗口起点作为 val 上的超参数 | 按时间衰减的 `sample_weight` |
| G11 | **MNAR 选择偏差的修正** | 课程只说 MNAR 最麻烦（L2 p99–100），没有修正方法 | 不修正；报告和 app 里说明模型只针对最终签发的申请，并显示同类申请的未签发比例 | 逆概率加权（用问题 2 的终止概率模型给已签发样本加权） |
| G12 | **秩相关（Spearman）** | L3 p56 只写了 “correlation measures” | 偏斜变量用 Spearman 报告相关 | — |
| G13 | **Permutation importance** | L8 p38 提到 RF 能给 variable importance，但没讲置换重要性 | `sklearn.inspection.permutation_importance`，在 val 上算，单位是 MAE 增加的天数 | — |
| G14 | **地理距离换算** | 课程里的距离是一般的欧氏距离 | 局部平面近似（纬度 × 111 km，经度 × 111 × cos 47.6° km），在西雅图范围内误差可以忽略 | Haversine |
| G15 | **文本正则清洗规则** | L8 只讲 BoW / TF-IDF 表示 | 固定短语列表 + 正则，命中数写进数据字典，抽样人工核对 | — |
| G16 | **Target encoding** | 课程没讲（只出现在本地修改过的 Week 06 notebook 里） | 不用；one-hot + 稀有合并足够 | 交叉拟合的 target encoding |
| G17 | **概率校准 / Brier score**（app 要显示同日签发概率） | L9 只讲 ROC / PR / cost | 报告 Brier score 和分箱的可靠性表；不重采样，以免扭曲概率 | `CalibratedClassifierCV` |

---

## 附录 A　本次只读核对的口径

- 数据：`data/raw/snapshot_2026-11-18/building_permits_full.csv.gz`（194,330 行 × 41 列），只读。本节所有数字由 `src/check_dataset.py` 复现，结果写在 `reports/data_checks/dataset_investigation.json`。
- “有申请日期的行”：`applieddate` 可解析，148,147 行。
- “已签发有效”：另外要求 `issueddate` 可解析、wait ≥ 0、日期年份 > 1950，共 139,178 行（数据字典里的 138,893 是 10-31 旧快照的口径）。
- 删失比例：2018-01-01 至 2022-12-31 申请、已签发有效的许可证中 wait ≤ d 的比例。
- 成本分位数和五分位切点：2015–2023 年申请、已签发、cost > 0。
- 成本状态按类型 × 年代：2015 年后的申请，年代分 2015–2018 / 2019+；等待比较用已签发有效、申请早于 2025-06-01 的许可证。
- 训练窗口比较：已签发有效、申请日从起点到 2023-06-30 为 train，2023-07 至 2024-06 为 val（5,162 条）；基线 = 训练集按 `PermitTypeDesc` 的中位数查表，类型没见过时用训练集总体中位数。
- Spearman：2015 年后申请、已签发、cost > 0。
- 合法 ZIP：字符串完全匹配 `98\d{3}`。
- 坐标一致性：每个 ZIP 用经纬度中位数作中心点，平面近似距离。
- 项目组：`originaladdress1`（原样）+ `applieddate`；完全重复 = 除 `permitnum`、`link` 外所有列都相同。
- 结果后追加文字（宽口径）：正则 `closed as incomplete|expired permit|cancel|withdrawn`，不区分大小写；STFI：`\bSTFI\b|subject to field inspection`；per plan：`per plan`。
