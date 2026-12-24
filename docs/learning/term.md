# 保险与方案术语（中英对照）

标 ★ 的最重要。“数据字段”一列是主数据 `business_package_quote_master_data.xlsx` 中的列名，`—` 表示没有直接对应的列。

## 一个例子串起全部流程

一家马来西亚建筑公司想买保险。它找了**经纪人**，经纪人同时向我们和几家竞品**询价**。每家给出**报价**：保什么（**险种**）、最多赔多少（**保额**）、客户自己先承担多少（**免赔额**）、每年收多少钱（**保费**）。客户选中我们并确认投保，就叫**绑定**；没选我们或报价过期，就是**失效**。

经纪人把竞品报价单上传到 DocIntel，所以我们能看到对手开了什么价。本题就是利用这些信息，让更多报价变成绑定。

## 1. 角色

| 术语 | 中文解释 | English | 数据字段 |
|---|---|---|---|
| Insurer 保险公司 | 收保费、承担赔偿的一方，即我们和竞品 | The company that takes the premium and pays claims | — |
| Insured 被保险人 | 受保障的客户，本题中是中小企业 | The business being covered | `insured_name` |
| Broker 经纪人 ★ | 代表客户向多家保险公司比价的中间人 | An intermediary who shops the market for the client | `broker_name` |
| Underwriter 核保人 | 评估风险、决定是否承保和定价的人 | The person who assesses risk and sets price and terms | `underwriter_name` |
| Commission 佣金 | 保险公司付给经纪人的报酬，按保费比例计算 | A share of premium paid to the broker | `commission_pct`、`commission_amount` |

> 注意：竞品文档里有时用 `Underwriter` 作为标签来写保险公司名称，抽取时应归到 insurer，而不是核保人。

## 2. 销售流程

| 术语 | 中文解释 | English | 数据字段 |
|---|---|---|---|
| Quote 报价 | 我们开出的价格和条件，客户还没接受 | An offer of price and terms, not yet accepted | `status = Quoted` |
| Submitted 已提交 | 比报价更进一步，但仍没有最终结果 | Further along than quoted, still undecided | `status = Submitted` |
| Bound 绑定 ★ | 客户接受，保险合同成立，相当于“成交” | The client accepted and cover is in force | `status = Bound` |
| Lapsed 失效 | 报价没有成交就结束了 | The quote ended without a sale | `status = Lapsed` |
| Quote-to-bind rate 报价绑定率 ★ | 成交数 ÷ 报价数，本题要提高的指标 | Bound quotes divided by all quotes | 由 `status` 计算 |
| Funnel 漏斗 | 从报价到成交，每一步都有客户流失 | The stages from quote to bind, with drop-off at each | `status`、`days_in_funnel` |
| New business / Renewal 新保 / 续保 | 第一次投保 / 保单到期后再续一年 | A first-time policy / extending an expiring one | `renewal_flag` |

**绑定率的几种口径：** 一份报价含 1–5 条险种线，每条有自己的状态，而且很多还没结果，所以“成交率”取决于数什么。

| 数什么 | 回答的问题 | 成交 ÷ 总数 | 绑定率 | 我方便宜 10% 以上 | 我方贵 10% 以上 |
|---|---|---|---|---|---|
| 全部险种线（本项目的主口径） | 报出去的每个险种，成交了多少 | 12,992 ÷ 34,010 | 38.2% | 45.1% | 20.7% |
| 只看已绑定和已失效的险种线 | 客户做了决定的，选我们的有多少 | 12,992 ÷ 21,042 | 61.7% | 70.3% | 37.5% |
| 过期未决的险种线算失败 | 不等过期报价了，实际成交多少 | 12,992 ÷ 31,936 | 40.7% | 47.9% | 22.4% |
| 至少成交一条的报价 | 多少份报价变成了保单 | 9,188 ÷ 15,496 | 59.3% | 63.5% | 38.4% |
| 同上，但去掉还有未决险种线的报价 | 已经全部有结果的报价，多少变成了保单 | 4,458 ÷ 6,132 | 72.7% | 79.2% | 46.7% |
| 全部险种线都成交的报价 | 多少客户整份买下 | 2,872 ÷ 15,496 | 18.5% | 24.3% | 11.2% |
| 按保费金额（不含税） | 报出去的钱，收回多少 | 各国币种不同，不能相加 | 澳 35.8%、港 34.8%、马 37.5% | — | — |

不论哪种口径，我方越贵，绑定率越低。**只看已有结果的口径会偏高**，因为还没结果的报价里，很多其实已经过期。

## 3. 五个险种

均为 `product_line` 的取值。

| 术语 | 中文解释 | English |
|---|---|---|
| Property / Fire 财产/火险 | 赔建筑、设备、存货因火灾等受到的损失；每份报价都包含 | Damage to buildings, contents and stock |
| Burglary 盗窃险 | 赔强行闯入造成的财物损失 | Loss from forcible, violent entry |
| Public Liability 公众责任险 | 第三方因你受伤或财物受损时替你赔，如顾客在店里滑倒 | Injury or damage caused to third parties |
| Workmen's Compensation 劳工赔偿险 | 赔员工因工受伤或患病 | Employees' work-related injury or illness |
| Business Interruption 营业中断险 | 赔出险后停业期间损失的利润，如火灾后关店三个月 | Profit lost while closed after insured damage |

**险种线（Coverage line）★**：一份报价可以包含 1–5 个险种，每个险种在 `Coverages` 表占一行，各有价格和状态。所以会出现 **Partially Bound（部分绑定）**，例如客户买了火险，但没买盗窃险。

## 4. 价格与保障

| 术语 | 中文解释 | English | 数据字段 |
|---|---|---|---|
| Premium 保费 ★ | 客户每年付的钱 | What the client pays per year | `quoted_premium` |
| Sum insured / Limit 保额 / 赔偿限额 ★ | 最多赔多少；财产类多称保额，责任类多称限额 | The most the insurer will pay | `coverage_limit` |
| Deductible / Excess 免赔额 ★ | 每次损失中客户自己先承担的部分 | The part of a loss the client bears first | `deductible` |
| Rate 费率 | 保费 ÷ 保额 | Premium as a percentage of sum insured | `rate_percent` |
| Loading / Discount 加费 / 折扣 | 风险高时加价 / 条件好时减价 | An increase for higher risk / a reduction | `loading_pct`、`discount_pct` |
| Loss ratio 赔付率 | 赔款 ÷ 保费，越高说明客户越不赚钱 | Claims paid divided by premium | `loss_ratio_pct_prior` |

**算一遍：** 保额 100 万，费率 1.5%，保费就是 1.5 万。如果免赔额 5,000、实际损失 3 万，保险公司赔 2.5 万。

**常见规律：** 其他条件相同时，保额越高，保费越高；免赔额越高，保费越低。但在这份数据里，保额和免赔额既不影响保费，也不影响绑定率。

> 注意：竞品文档里的“费率 × 保额”不一定等于文档写明的保费。例如 `anchor_agro_company_limited_renewal_notice.pdf` 的盗窃险，5,000,000 × 0.333% = 16,650，但写明的保费是 7,800。所以以写明的保费为准，不要用费率反推或校验。

## 5. 比价分析

| 术语 | 中文解释 | English |
|---|---|---|
| Price gap 价差 ★ | 我方保费 ÷ 竞品保费 − 1。我方 12,000、竞品 10,000，就是贵 20% | How far our premium is above or below a competitor's |
| Competitor benchmark 竞品基准价 ★ | 竞品对同国家、同险种、同行业通常收多少钱（税前），从经纪上传的文档算出。用来判断一份报价贵不贵、该降多少 | What competitors charge for the same country, product and industry |
| Usual premium 常见保费 | 我方对同国家、同险种、同行业报价的保费中位数。只用来核对改价清单，不决定目标价 | The median of our own premiums for the same country, product and industry |
| Like-for-like 同等条件比较 ★ | 保额、免赔额相近时，比保费才公平 | Comparing prices only when the cover is similar |
| Close-to-best range 不用改价的范围 | 利润不低于最优 95% 的价格区间。报价落在里面就不用动 | The prices that give at least 95% of the best profit |
| Logistic regression 逻辑回归 | 一种机器学习模型：根据价格、渠道等信息，估计一条报价被接受的可能性。用来检验“价格相同时，某个字段还有没有影响” | A model that estimates the chance that a quote is accepted |
| Boosted trees 提升树 | 更灵活的机器学习模型，能看到所有字段。只用来对照：如果它预测得也不更准，说明没有漏掉重要字段 | A more flexible model, used here only as a control |
| Overfitting 过拟合 | 模型把见过的数据“背”了下来，换一批客户就不准。表现为：在见过的客户上分数高，在没见过的客户上低很多 | Learning the known data by heart, so that new data is predicted badly |
| Cross-validation 多折检验 ★ | 把客户分成 5 组，轮流留出一组不看，用其余 4 组得出结论，再到留出的那组上验证。同一客户的报价必须在同一组 | Leaving out one group of clients at a time and trying the result on it |
| Effective date 生效日 | 保障开始的日期，用来判断两份报价是否属于同一次询价；我方对应 `period_of_insurance_from` | The date cover begins |

例如竞品便宜 20%，但保额只有我们的一半，就不能说它“更便宜”。这就是**保障不对等**。

## 6. 文档与行业代码

| 术语 | 中文解释 | English |
|---|---|---|
| Policy schedule 保单明细表 | 列明保什么、保多少、多少钱 | The page setting out cover, limits and premium |
| Renewal notice 续保通知 ★ | 提醒客户保单快到期，并给出续保价格 | A notice that a policy is expiring, with renewal terms |
| Broker roundup 经纪比价表 | 一个客户、同一险种、多家报价的对比 | Several insurers' quotes for one client, side by side |
| HSIC / PIAM / NAICS | 本题中香港 / 马来西亚 / 澳洲使用的行业分类代码；对应 `hsic_code`、`piam_code`、`naics_code` | Industry codes used here for HK / MY / AU |

**竞品的续保通知有额外价值：** 它说明这个客户目前很可能由竞品承保，我们要赢，就得说服对方换保险公司。

## 7. 同一概念的不同写法

以下写法在已查看的文档中出现过，归一化时要合并。清单不完整，开发时继续补充。

| 统一概念 | 文档中的写法 |
|---|---|
| 保险公司 insurer | Insurer、Underwriter，或只出现在标题里 |
| 被保险人 insured | Insured、Nama Syarikat Diinsuranskan |
| 险种 product | Product、Line of Business、Class of Business、Produk |
| 行业 industry | Industry、Business、Nature of Business、Industri、Perihal Perniagaan |
| 保费 premium | Annual Premium、Premium、Premium Tahunan |
| 保额 limit | Limit、Limit of Liability、Sum Insured、Coverage Limit、Had Perlindungan |
| 免赔额 deductible | Deductible、ded.、Excess、Potongan |
| 生效日 effective date | Effective Date、Effective From、Quotation Valid From、Tarikh Kuat Kuasa，或 Period of Insurance 的起始日 |

## 8. 方案里的技术词

| 术语 | 中文解释 | English |
|---|---|---|
| Extraction 抽取 | 把文档内容变成表格字段 | Turning documents into structured fields |
| Normalisation 归一化 | 统一不同写法，如 Excess 和 Potongan 都记为免赔额 | Mapping different wording to one standard |
| Entity matching 实体匹配 | 判断文档和哪条我方报价对应 | Linking a document to the right quote |
| Confidence score 置信度 | 系统对某个结果有多大把握 | How sure the system is of a result |
| AUC | 模型排序能力：0.5 等于瞎猜，1 是完美；初步模型约 0.61 | Ranking ability: 0.5 is random, 1 is perfect |
| Data leakage 数据泄漏 | 误用了事后才知道的信息。如只有成交后才有 `policy_number`，用它预测就是作弊 | Using information only known after the outcome |
| Correlation vs causation 相关与因果 | 便宜的报价更常成交，不代表降价一定能成交 | A pattern alone does not prove cause |

## 讲解时最该记住的三句话

1. **我们衡量的是险种线绑定率**，因为同一份报价里，客户可能只买一部分。
   *We measure bind rate per coverage line, because a client can accept only part of a quote.*
2. **比价必须看同等保障**，不能只看保费。
   *We compare price like for like, not on premium alone.*
3. **降价不是唯一答案。** 降价会减少保费收入，所以要挑出值得调整的报价，而不是全面降价。
   *Cutting price costs premium income, so we target selected quotes rather than discount everything.*
