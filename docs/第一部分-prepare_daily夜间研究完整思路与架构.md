---
title: 第一部分：prepare_daily 夜间研究完整思路与架构（V11 股池 × 多因子 × 统一新闻 × 市场预算）
course: 03机器学习与大语言模型
stage: 1-prepare_daily
updated: 2026-12-01
tags:
  - CUFEL-Q-Star
  - 量化Agent
  - prepare_daily
  - 多因子
  - 新闻事件驱动
---

# 第一部分：`prepare_daily` 夜间研究完整思路与架构

> **定位**：夜间研究阶段（北京时间 `00:00–07:15`，单次沙箱硬上限 `900s`）是整个 CUFEL-Q* Agent **唯一开放历史数据查询（`context.data`）和 LLM 调用（`context.llm`）的阶段**，但此时**看不到真实账户持仓与资金**。
> 因此第一部分的职责是：基于截止前已可见的历史数据与新闻，产出**与账户无关、确定性可重放、严格防前视、符合 SDK 256 项上限的冻结研究计划 `DailyPlan`**，并输出 `feedback.md`（`07:30` 推送），供第二部分 `initialize_execution`（开盘前接账户与可选 `parameters.json`）消费。

---

## 一、五文件业务收敛与总流程

当前提交目录 `submission/` 已收敛为 5 个职责单一的业务文件：

| 文件 | 唯一职责 | 第一部分承担任务 |
|---|---|---|
| `submission/stock_pool.py` | 股池筛选、三类风险分类、学校 SDK 取数 | 构建中证 500 有效范围 `E`、基础池 `W`（约 50 只）、替补池、60 日三类风险标签 |
| `submission/factors.py` | A12 V11 多因子体系 + CSMAR 三表防前视基本面 | 在 `E` 全域计算 6 个有效因子截面分位、分状态加权打分与新闻分合成 |
| `submission/news.py` | 统一新闻研究（已合并原 6 份分散新闻文件） | 单日流式取数+四级大响应降级、动态时间预算、分批 LLM 提取、跨日市场反馈、新闻分/候选 `C`/独立风险 |
| `submission/portfolio.py` | 市场四态、连续仓位预算、个股技术风控与组合目标 | 夜间无状态回推市场状态与预算、计算个股技术止损/过热禁加；开盘前供 `build_targets` 复用 |
| `submission/agent.py` | SDK 三生命周期入口、`Plan`/`State` 定义与报告输出 | 串联上述 4 个模块写入冻结 `DailyPlan` 和 `planning-output/feedback.md` |

```mermaid
flowchart TD
    E["1. 中证500最新成分 E<br/>（主板60/00 + 剔除ST + 正常上市期）"] --> W["2. 基础池 W（约50只）<br/>MA60趋势 + ROE/CFOA高质量豁免 + 4周有限缓冲"]
    E --> K["3. 三类风险分类（每周更新）<br/>60日下跌敏感度β × 年化波动率σ → 防御/常规/高风险"]
    IDX["中证500指数日线"] --> M["4. 市场四态与连续预算（无状态历史回推）<br/>UP/FLAT/DOWN/CRASH + VOL_TARGET 18% + 60日过热限仓"]
    NEWS["5. 双窗口课程新闻取数<br/>10日短窗口全量(四级降级) + 45日长窗口重大风险轻扫描"] --> LLM["分批 LLM 提取 + 原文引用核对<br/>+ Daily Exchange 接力复用 + 1~3日已收盘超额收益反馈"]
    E --> LLM
    LLM --> C["事件候选 C（E内W外，0~5只）"]
    LLM --> NS["每股新闻分 [-1, 1]"]
    LLM --> NR["独立新闻硬风险<br/>WATCH / CAP_POSITION / NO_INCREASE / EXIT"]
    W --> U["6. 先合并 W + C（daily_research_universe）"]
    C --> U
    E --> F["7. V11 多因子全域分位打分<br/>low_vol / amt_cv / rev_20 / rel_amt / roe / cfoa"]
    M --> F
    U --> R["8. 共同排名：综合分 = V11因子分 + 0.15 × 新闻分"]
    F --> R
    NS --> R
    E --> TR["9. 个股技术风控<br/>20日回撤≥15%且破MA20→清仓；5日涨≥15%→禁加"]
    TR --> RISK["10. 合并风控（技术 ∩ 新闻硬风险）"]
    NR --> RISK
    K --> PLAN["11. 冻结 DailyPlan（全量500只查表压缩JSON，防超256项）<br/>+ 写出 feedback.md（≤64KiB）"]
    M --> PLAN
    R --> PLAN
    RISK --> PLAN
```

---

## 二、模块一：大股池筛选与三类风险分类（`stock_pool.py`）

1. **交易与研究范围 `E`**：
   - 取决策截止前最近完整的中证 500 成分快照（绝不用未来成分回填历史）。
   - 按 A12 口径默认仅保留沪深主板（`60`/`00` 开头），按证券表名称剔除 `ST` / `*ST` / 退市标的并核验上市日期。
2. **基础池 `W`（目标 50 只，75 交易日窗口）**：
   - **MA60 趋势门槛**（支持 `enable_trend_filter` 开关）：复权收盘价 $\ge 0.97 \times \text{MA}_{60}$，且 $\text{MA}_{60} \ge 0.992 \times \text{MA}_{60,t-5}$。
   - **高质量豁免**：通过 `fundamentals_loader` 单次加载 CSMAR 三表后同时供股池与因子复用（零重复查询）；未过趋势门槛但 `ROE` 与 `CFOA` 同时位于全池前 35%（且 `ROE ≥ 2%`、`CFOA ≥ 0`）的优质标的豁免入池；若全市场弱势导致 `READY` 不足 50 只，从有完整资金流的未过趋势标的中按 `ROE` 降序补齐。
   - **排序与周更缓冲**：按“60 日动量分位 + 20 日资金流强度分位”等权排序；每周首个真实交易日更新，**从最近 4 次周更确定性重建**（不依赖跨日内存或工作目录 JSON），前 100 名内的旧成员优先保留；另备最多 60 只替补 `reserve_pool`，并输出 `weekly_anchor_date` 与 `is_weekly_rebalance_day` 标记本周底池锚点（组合采用**方案 B 日频限额平滑调仓**，每日按最新因子与新闻重打分）。
   - **缺数原则**：复权因子仅前向填充（绝不 `bfill`）；缺行情或资金流记为 `DATA_PENDING` 并保留原因，绝不补 0。
3. **三类风险分类（`styles`，不加选股分，仅用于组合限额）**：
   - 每周首个交易日前收盘，用最近 60 个完整交易日计算个股年化波动率 $\sigma$ 与中证 500 下跌日敏感度 $\beta_{\text{down}}$（至少 12 个下跌日，有效参照覆盖需 ≥ 80%）。
   - 在全部有效中证 500 成分中做中位秩分位：
     - 两分位均 $\le 40\%$：**相对防御型（`DEFENSIVE`）**
     - 任一分位 $\ge 70\%$：**高风险型（`HIGH_RISK`）**
     - 其余完整样本：**常规型（`STANDARD`）**

---

## 三、模块二：市场四态与连续波动率目标仓位（`portfolio.py` 研究侧）

1. **四态判定（`UP` / `FLAT` / `DOWN` / `CRASH`）**：
   - **急跌优先**：5 日累计跌幅 $\le -10\%$ 直接判 `CRASH`；跌幅在 $[-10\%, -8\%]$ 时，收盘低于 `MA60` 判 `CRASH`，否则判 `FLAT`。
   - **趋势判定**：20 日涨幅 $> 2\%$、收盘 $> \text{MA}_{60}$ 且 $\text{MA}_{20}$ 向上 → `UP`；20 日跌幅 $< -3\%$、收盘 $< \text{MA}_{60}$ 且 $\text{MA}_{20}$ 向下 → `DOWN`；其余 → `FLAT`。
   - **UP 记忆滞回**：前一日 `UP`、当日初判 `FLAT` 时，若收盘仍在 `MA60` 上方且 20 日跌幅不超过 2%，维持 `UP`，减少震荡期反复切换。
   - **无状态实现**：通过 `resolve_market_state` 对最近历史交易日滚动回推 `prev_regime` 与 `prev_effective_budget`，彻底摆脱聚宽全局 `g.last_regime`，满足平台 `fresh_instance` 确定性要求。
2. **连续仓位预算（`POS_MODE = "VOL_TARGET"`）**：
   - 波动率目标公式：$\text{仓位} = \text{clip}\!\left(\frac{18\%}{\max(\sigma_{\text{指数},60\text{日}},\; 10\%)},\; 40\%,\; 100\%\right)$；
   - **MA60 趋势刹车**：若指数收盘 $< 0.97 \times \text{MA}_{60}$ 且 $\text{MA}_{60}$ 走弱，仓位上限压至 `60%`；`CRASH` 态不超过 `30%`；
   - **60 日过热限仓**：中证 500 60 日涨幅 $\ge 20\%$ 封顶 `80%`，$\ge 35\%$ 封顶 `65%`；
   - **组合级回撤保护**：相对滚动 120 日高点回撤 $\ge 10\%$ 封顶 `75%`，$\ge 15\%$ 封顶 `60%`（夜间无净值序列时返回 `1.0`，开盘前可传入历史净值）。
3. **个股技术风控与流动性参照（覆盖全 `E`，供开盘前同查老仓与 `W+C`）**：
   - 近 20 日高点回撤 $\ge 15\%$ **且**收盘跌破 `MA20` → `risk_cap = 0.0`（止损清仓）；
   - 过去 `7` 个交易日内曾触发上述止损条件 → `no_increase`（**7 日无状态止损冷却期**，防止 `rev_20` 反转因子立即买回）；
   - 近 5 日涨幅 $\ge 15\%$ → `no_increase`（防追高禁加仓）；
   - 近 20 日日均成交额 `adv_20d_json`（元）：供开盘前执行流动性冲击护栏（`< 1000 万` 禁买、单日买额 `<= 1% ADV`）。

---

## 四、模块三：A12 V11 多因子评分体系（`factors.py`）

基于 2018–2026 年中证 500 共 102 期月度调仓的 IC 检验，V11 抛弃了符号反复翻转的 60 日动量（权重归 0），压低弱 IC 的财务因子权重，将重心放在**低波 + 稳量缩量 + 短期反转**四大价量流动性结构因子上：

| 因子 | 口径与方向（统一越大越好） | UP / FLAT | DOWN | CRASH | 逻辑意义 |
|---|---|---:|---:|---:|---|
| `low_vol` | 60 日年化波动率取负 | **30%** | **30%** | **40%** | 弱市与震荡市最稳定的超额与抗跌来源 |
| `amt_cv` | 60 日成交额变异系数 `std/mean` 取负 | **25%** | **15%** | **20%** | 避开情绪忽冷忽热、资金博弈剧烈的标的 |
| `rev_20` | 20 日收益率取负（短期反转） | **20%** | **25%** | **15%** | 中证 500 显著月度反转效应，`DOWN` 态权重上调 |
| `rel_amt` | 5 日均额 / 60 日均额取负（相对缩量） | **15%** | **20%** | **15%** | 避开短期放量透支，偏好缩量蓄势 |
| `roe` | 归母净利 TTM / 归母权益（CSMAR 合并 A 表） | **5%** | **5%** | **5%** | 轻权重盈利质量底线 |
| `cfoa` | 经营现金流净额 TTM / 总资产（CSMAR 合并 A 表） | **5%** | **5%** | **5%** | 轻权重现金流质量过滤 |

**关键实现约定**：
- **全域截面分位**：分位一律在 500 只 `eligible` 全域上算，避免先缩到 50 只再算分位扭曲分布；同时输出 `all_scores_json` 供开盘前查掉出 `W+C` 的老仓分数。
- **混合行业中性化与平台退化**：有申万一级映射时普通因子 100% 行业内排名、流动性三因子（`low_vol`/`amt_cv`/`rel_amt`）20% 行业内排名；课程平台 `sw_industry_classify` 无 `symbol` 个股映射时，自动退化为全池截面分位并在报告中显式标注。
- **CSMAR 防前视与 TTM**：只取合并 A 表（`Typrep="A"`），严格按 `DeclareDate`（纯日期次日零点生效，缺披露日或更正版绝不回填季末），累计季报按 `当期 + 上年年报 - 上年同期` 换算标准 TTM。
- **缺因子不填假值**：按该股实际有效因子权重重新归一化并记录 `missing_factors`，不再悄悄填 `0` 或 `0.5`。

---

## 五、模块四：统一新闻研究模块（`news.py`）

原 6 份分散新闻文件已合并为单个 `submission/news.py`，并完整接入 `prepare_daily` 的 `context.data` 与 `context.llm`。整体按“**双窗口取数与四级降级 → 跨日接力去重与分批 LLM 提取 → 原文证据校验与 1~3 日市场反馈 → 三大独立出口输出**”四步执行。

### 1. 三个相互独立的输出（新闻不是直接买单）

| 输出 | 职责 | 核心边界 |
|---|---|---|
| **新闻分（`[-1, 1]`）** | 为 `W + C` 提供有界事件增量，与 V11 因子分共同排序 | 严格校验在 `[-1, 1]`，拒绝旧百分制；普通事件 8 个交易日后停止沿用；重复报道不累加，明确取消的事项停止计分 |
| **事件候选 `C`（0–5 只）** | 从 `E` 中发掘 `W` 外的少量催化标的 | 无每日配额（0 只完全合法）；须先并入 `W + C` 与因子共同排名，不因候选身份加分 |
| **独立风险动作** | 约束候选与组合上限，覆盖全 `E` 标的（含老持仓） | 普通负面/传闻/仅标题/调查未认定只标 `WATCH`，不自动禁买；价格上涨不能解除已确认硬风险 |

### 2. 双窗口取数架构与四级大响应降级

- **短窗口全量取数（近 10 个交易日，`fetch_course_news`）**：
  - 覆盖 8 个交易日活跃衰减期与 1~3 个交易日行情反馈观察期。
  - **按单个自然日流式拉取**，单日内置四级大响应降级（解决单日正文超 5MB 帧限问题，不修改 SDK 限额、不关闭证书校验）：
    1. **Tier 1（全量正文）**：`published_date, document_id, title, url, content`
    2. **Tier 2（最小正文）**：帧超限时去掉 `url`，重试 `published_date, document_id, title, content`
    3. **Tier 3（该日仅标题）**：仍超限时退化为 `published_date, document_id, title, url`，记录 `NEWS_BODY_SIZE_EXCEEDED_DEGRADED_TO_HEADLINES:<日期>`（因无正文，不会误触发硬禁买，仍保留 `WATCH` 与标题线索）
    4. **Tier 4（单日跳过）**：服务异常或取数超时则单日跳过并标 `source_complete=False`，不阻断整个夜间任务。
- **长窗口重大风险轻扫描（`[T-45, T-11]` 交易日，`fetch_long_window_risk_articles`）**：
  - 追踪超出 10 天短窗口但**尚未解除的重大硬风险**（违约、终止上市、造假处罚认定、核心业务停产等）及对应的确认解除公告。
  - **两阶段极低成本实现**：先按 10 天分片**仅查标题**（体积缩小 20–50 倍，超限自动二分缩片）→ 本地筛选同时命中 `E` 内证券主体与重大硬风险关键词的极少数日期 → 仅对命中日期（上限 8 天、预算上限 30 秒）按需补拉正文并做确定性正文证据提取（`extract_long_window_risk_events`）。
  - **严格隔离**：长窗口事件**仅送入 `build_news_risk_decisions` 参与硬风控与解除匹配**，绝不计入 8 天常规 `news_score`，也不产生新事件候选 `C`。

### 3. 动态时间预算、跨日接力复用与分批 LLM 提取

- **动态时间预算（`compute_remaining_planning_seconds`）**：
  - `prepare_daily` 启动即记录单调时钟 `started_at`，每次取数与每批 LLM 调用前实时取两项最小值：
    1. 沙箱硬上限剩余：`900s - 45s(安全余量) - 已耗时`
    2. 北京时间 `07:15` 截止剩余：`(07:15 - run_time) - 45s - 已耗时`
  - 剩余时间低于单次 LLM 保护阈值（`660s`）或首次调用失败时，立即停止调模型、剩余批次平滑降级为规则基线并记录未评审编号；`Plan` 中不写入墙钟微差浮点，确保平台 `fresh_instance` 字节级确定性。
- **Daily Exchange 跨日接力记忆（`build_news_carryover_payload` ⇄ `parse_planning_news_carryover`）**：
  - 每日夜间研究结束时，将精简活跃事件卡片与已确认硬风险摘要以纯 Markdown JSON 块（`news_carryover_v1`）写入 `planning-output/feedback.md`。
  - 次日经 `planning-input/message.md` 回传该接力块（或补充人工长期风险名单 `external_blocked` / `manual_risk_caps` / `manual_exit_symbols`）时，代码将其作为不受信任数据做白名单与日期防前视校验：
    - 合法的昨日事件卡片直接复用并锁定原始语义，通过 `skip_document_ids` 跳过 LLM 重复解析（节省额度且消除采样漂移）；
    - 复用的事件卡片仍进入当日 `score_event`，自动用最新已收盘行情重算 1~3 日超额收益反馈。
- **全量主体匹配、分批评审与原文引用核对**：
  - 仅按证券表代码/名称匹配主体，跨日复用 `document_id` 自动按 `published_date:document_id` 消歧；
  - 按 `24 篇/批` 轮流分批提交 LLM（聚焦 `W` 内 + 保留池外额度），严格校验所有引文字段（`evidence_quote` / `opportunity_evidence_quote` / `risk_evidence_quote` 等）必须能在输入原文逐字找到；
  - 区分术语：`materiality` 为模型“影响强弱判断（LLM）”，`importance` 为代码“计分等级（0–3）”，`materiality=unknown` 不强制归 0。

### 4. 时间衰减、跨日 1~3 日市场反馈与风控规则

- **计分公式与跨日行情反馈（`score_event` + `build_news_price_inputs`）**：
  $$\text{base\_score} = \text{direction} \times \frac{\text{importance}}{3} \times 2^{-\text{age}/2}$$
  - 用学校因果前向复权日线与中证 500 指数日线，自动计算新闻发布后 **1~3 个已完整收盘交易日** 的累计超额收益（个股累计收益 − 指数累计收益）：
    - 同向超额 $\ge +1\%$ → `SUPPORTED`（乘数 `1.10`，关注等级 +1）
    - 反向超额 $\le -1\%$ → `CONTRADICTED`（乘数 `0.70`，关注等级 −1）
    - 其余 → `INCONCLUSIVE`（乘数 `1.00`）
  - 每股聚合：`最强正面 − 最强负面`，另存正负冲突 `conflict`；初始事实、方向与等级不被涨跌改写，价格反馈仅修正交易权重。
- **事件候选双入口**（去重后最多 5 只）：
  - *突发入口（`age == 0`）*：E 内 W 外、直接主体、引文核对、新披露/实质新进展、事实/明确计划、`opportunity_type=sudden_positive`、影响路径明确、`importance ≥ 2`、`materiality ∈ {medium, high}` 且无禁增持限制；
  - *观察确认入口（`0 < age < 3`）*：具体新增事实、`importance ≥ 1` 且已完成行情反馈为 `SUPPORTED`。
- **独立硬风控四级动作**（须主体 + 正文 + 原文引用 + 当前活跃确认状态 + 严重程度 + 固定模式同时成立）：
  - `WATCH`：普通负面、仅标题、传闻、调查未认定 → 仅观察（不改 10% 上限）；
  - `CAP_POSITION`（上限 5%）：正文明示核心业务中断/停产等；
  - `NO_INCREASE`（禁止新增 + 上限 5%）：正文明示当前实际债务违约、财务造假处罚认定等；
  - `EXIT_WHEN_SELLABLE`（目标权重 0%）：收到终止上市决定、破产等极端事项；
  - 仅当同公司同风险类别出现经全文确认的明确解除公告（如全额偿付、撤销终止上市决定）时解除旧风险。

---

## 六、向第二部分（`initialize_execution`）的交接契约

第一部分夜间运行结束后，冻结写入 `DailyPlan`（严格满足 SDK 单集合 ≤ 256 项、单字符串 ≤ 512 KiB），对接第二部分（`initialize_execution` 方案 B 日频限额平滑调仓）：
- **范围、锚点与分类**：`eligible_csv`（主板合格股约 358 只）、`base_pool`（W）、`event_candidates`（C）、`daily_research_universe`（W+C）、`weekly_anchor_date`、`is_weekly_rebalance_day`（周更底池刷新标志）、`styles_by_symbol_json`（全量合格股分类状态，供开盘前查任意老仓）。
- **市场、预算与日频节流参数**：`market_regime`、`prev_market_regime`、`regime_tightened`、`effective_budget`、`category_caps`、`stock_cap`、`max_names`、`keep_rank`、`drift_band`、`daily_max_new_entries`（`2`）、`daily_min_score_margin`（`0.05`）。
- **融合排名与全量新闻分**：`ranked_symbols`、`factor_scores`、`news_scores`、`composite_scores`（`因子分 + 0.15 × 新闻分`）、`all_scores_json`（全量合格股综合分，供开盘前查掉出 W+C 的老仓）、`all_news_scores_json`（全量匹配新闻分，供方案 B 判定负面新闻老仓免除最小分差门槛）。
  > *注：V11 因子分为 `[0, 1]` 截面分位尺度，与新闻分 `[-1, 1]` 已对齐采用 `0.15` 权重，后续真实历史回放时仍需按实际含费用表现复核。*
- **合并风控、流动性与昨收真实价**：`risk_caps_json`（技术止损 ∩ 新闻限仓）、`no_increase_json`（7 日止损冷却 ∪ 5 日过热 ∪ 新闻禁加）、`news_exit_json`（新闻极端退出）、`news_watch_json`（观察名单）、`adv_20d_json`（20 日日均成交额，单位：元）、`prev_closes_json`（最新未复权收盘价，作盘中涨跌幅兜底参照；盘中优先取当日交易所对称涨跌停中点以免疫除权日拆股偏差）。
