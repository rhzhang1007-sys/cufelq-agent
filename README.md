# CUFEL-Q* 模拟交易智能体项目（`cufelq-agent`）

更新日期：2026-12-04  
当前唯一项目目录：`/Users/zrh/GitHub/cufelq-agent`（GitHub 同步源码与本机忽略数据/环境统一目录管理）

---

## 一、从这里开始（文档导航）

| 文档 | 内容说明 |
|---|---|
| [第一部分：prepare_daily 夜间研究完整思路与架构](docs/第一部分-prepare_daily夜间研究完整思路与架构.md) | **最新第一部分全貌**：V11 股池分类、市场四态与连续波动率目标仓位、V11 多因子、统一新闻（双窗口 + 四级降级 + 跨日接力 + 1~3 日市场反馈）与 `DailyPlan` 交接契约 |
| [课程要求与里程碑](docs/课程要求与里程碑.md) | 作业目标、SDK 三阶段契约、考核结构与里程碑 |
| [项目方案](docs/项目方案.md) | 整体策略边界、参数口径与设计依据 |
| [项目交接](docs/项目交接.md) | 历史演进记录、文件地图与待办边界 |
| [开发与验证](docs/开发与验证.md) | 联调操作命令、模型测试与故障排查 |
| [环境与数据](docs/环境与数据.md) | Python / SDK 环境安装、18 类数据资源与字段口径 |

---

## 二、当前项目进度

### 已完成：第一部分（`prepare_daily`）、第二部分（`initialize_execution`）与第三部分（`on_market_update`）全链路 **Plan E + 非对称新闻融合** 闭环
`submission/` 已收敛为 **5 个职责单一、自包含可提交的业务模块**，并已完整对齐 `student-pack-1203` 新版规范：

| 模块 | 职责 |
|---|---|
| `submission/stock_pool.py` | 中证 500 主板合格范围 `E`（`60`/`00` + 剔除 ST，按 1203 规范用 6 位指数代码 `000905` 与月末成分快照截止前查区间取最新截面）、MA60 趋势门槛 + ROE/CFOA 高质量豁免 + ROE 补齐、4 周有限历史重建（**Plan E 扩池 `target_size=75` / `buffer_rank=110`**）、以合格主板为参照分母的 60 日下跌敏感度/波动率三类风险分类、学校 SDK 按月分片取数（含 `open` 供日内反转使用） |
| `submission/factors.py` | **Plan E 多因子体系（`v12-plane-value-intrarev`）**：在全周期 `low_vol(20%~35%)` 抗跌压舱石基础上，精准补齐盈利估值锚 `ep_ttm`（CSMAR 归母净利 TTM / 实收资本 `A003101000`×昨收）与震荡市日内洗盘反转 `intraday_rev_20`（`UP` 态含 `15% mom_60_skip5`、`FLAT` 态双反转+估值+低波、`DOWN/CRASH` 态守住低波防御）；支持**非对称抗“报喜不报忧”新闻融合**（`combine_with_news`：负向 `1.00`、候选 C `1.00`、普通正向 `0.20` 折扣） |
| `submission/news.py` | 统一单文件新闻研究：10 交易日短窗口单日流式取数 + 四级大响应降级、45 交易日长窗口重大风险轻扫描、动态时间预算（1203 §2.4 `900s` 沙箱上限 ∩ `07:15` 截止）、Daily Exchange 跨日接力复用、分批 LLM 提取与引文校验、1~3 交易日超额收益市场反馈、三大独立出口（新闻分 `[-1, 1]` 默认权重 **`0.10`** + 非对称缩放 `pos_scale=0.20`、事件候选 `C` 0–5 只、独立风险动作） |
| `submission/portfolio.py` | **Plan E 组合与风控（`v12-plane-lowfriction`）**：市场四态 + **下行半波动率目标控仓**（`DOWNSIDE_VOL_TARGET`, `VOL_TARGET=22%`, `VOL_FLOOR=42%`, 趋势刹车 `62%`, 暴跌照常降仓、暴涨不再误伤砍仓）+ 60 日过热限仓（`28%→85%`, `42%→70%`）+ 组合回撤保护；**`BUDGET_DEADBAND=5%` 预算死区 + `MIN_REBALANCE_DELTA=2.5%` 老仓微调门槛**（彻底消灭 100 股/200 股空气微调单，交易笔数暴降 59%）；个股止损 `18%`（7 日无状态冷却期）、`UP` 态过热 `20%` 与风格上限 `DEF≤35%/STD≤95%/HIGH≤35%`、双向对称风控（预算收紧/`DOWN`/`CRASH` 立刻清退超标高风险股）；20 日 ADV 流动性护栏、**日频限额平滑调仓**与**第三部分 `evaluate_intraday_decision`**（`09:35` 主调仓、成交后 45 轮严格 `HOLD`、必退风险股开板补卖、1203 全市场 2.6 万行 `1.10 ms` 向量化过滤） |
| `submission/agent.py` | SDK 三阶段完整入口：`prepare_daily` 输出冻结 `DailyPlan`（含 `adv_20d_json`、`all_news_scores_json`、`prev_closes_json`）与 `feedback.md`；`initialize_execution` 构造 Plan E 盘前草案与 `ExecutionState`；`on_market_update` 执行 `09:35` 主调仓、延迟成交反馈闭环与严苛盘中风控（全链路满足 SDK 256 项集合上限与 `fresh_instance` 确定性） |

### 待完成联调与交付
- **A1 纵向正式路演海报**：按 1203 通知规范（`594 × 841 mm` 纵向、顶部居中 Agent 名 ≥ 54 pt、正文 ≥ 28 pt）使用全部真实实测数据制作印刷级矢量 PDF。
- **平台开放提交后的线上验证（截止 `2027.01.15`）**：登录学生门户（`8443`）改密并绑定邮箱，打包上传 `submission.zip` 验证平台绑定模型 `DeepSeek-V4.1-Flash-1017` 与实盘运行。

---

## 三、仓库目录结构（GitHub 同步内容）

```text
cufelq-agent/
├── README.md                    # 项目总览、进度与同步清单
├── AGENTS.md                    # 项目工作约定
├── .gitignore                   # 严格排除秘密、原始数据、环境与产物
├── .env.example                 # 空白配置模板（不含真实凭据）
├── requirements.txt             # 依赖清单
├── requirements-lock.txt        # 锁定版本（Python 3.13 / arena_sdk 0.2.7）
├── submission/                  # 课程提交源码（打包此目录内容，agent.py 在根）
│   ├── __init__.py
│   ├── agent.py
│   ├── stock_pool.py
│   ├── factors.py
│   ├── news.py
│   └── portfolio.py
├── docs/                        # 现行架构、方案、交接与验证文档
├── scripts/                     # 取数、口径核验、离线联调与检查工具
└── tests/                       # 157 项离线单元测试
```

---

## 四、离线验证与常用命令

在已安装课程依赖的 `.venv`（Python 3.13 + `arena_sdk 0.2.7` + 研究适配器 `0.0.1`）中运行：

```bash
# 1. 运行全量 157 项离线单元测试
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v

# 2. 运行 SDK 自检（selfcheck）与 46 轮合成盘中检查（daycheck）
.venv/bin/python scripts/run_checks.py

# 3. 校园网直测学校数据口径（复权方向、金额单位、指数覆盖、CSMAR DeclareDate）
.venv/bin/python scripts/verify_school_data_conventions.py

# 4. 运行分类股池联调（加 --research 连接学校真实库）
.venv/bin/python scripts/check_classified_pool.py
```

最新验证状态（2026-12-04）：
- **聚宽 4 年纯因子底盘定型（Plan E 全面胜出，`2023-02-27 ~ 2026-12-03`，基准中证 500 `+4.00%`）**：
  - **Plan E**：策略总收益 **`+28.68%`**（年化 **`7.13%`**）、超额 **`+23.74%`**、Alpha **`0.041`**、夏普 **`0.208`**、索提诺 **`0.274`**、信息比率 **`0.293`**、最大回撤 **`16.55%`**、Beta **`0.331`**、平仓笔数 **`645 笔`**（相对 Plan B/C `+20.92%/+21.54%`、夏普 `0.118`、1,568 笔交易，收益提升 +33%、夏普几乎翻倍、交易笔数暴降 59%）。
- **本地同源学校数据 21 天真实大模型新闻 A/B 验证（`2026-11-02 ~ 2026-11-30`，223,412 篇课程新闻，Plan E 同底盘）**：
  - 经防“报喜不报忧”新版 Prompt（严滤旧报回顾/个位数业绩微幅波动/例行小额回购/公关框架协议）+ LLM 活跃时隔离粗糙规则误杀 + `6` 篇/批 & 单篇 `1,200` 字压缩适配推理型模型后，**`deepseek-v4.1-flash` 正向新闻触发由 1,759 次精准降噪至 39 次（降噪 `-97.8%`），正向 T+5 超额由 `-0.75%` 翻正至 `+2.01%`（胜率 `59.0%`）**；
  - 组合层面在 Plan E 纯因子（`+1.99%`，最大回撤 `1.16%`，波动 `7.47%`）基础上，`w=0.10` + `pos_scale=0.20` 进一步提升至 **`+2.26%`（`+0.27%`）**，最大回撤持平 **`1.16%`**、年化波动降至 **`7.23%`**。
- **离线单元测试**：**157 项全部通过（OK）**（含 Plan E 下行半波动率/估值 `ep_ttm`/日内反转 `intraday_rev_20`、新版防噪音新闻 Prompt/规则误杀隔离/财报 `<15%` 门槛、第二部分日频限额与微调死区、第三部分 `09:35` 盘中执行与 500 股 46 轮完整 `daycheck` 模拟；全市场 5,000 标的 2.6 万行盘中过滤耗时 `1.10 ms`）。
- **`arena selfcheck` & `arena daycheck`**：`reference` 与 `submission` 全部 **PASS**（46 次决策，0 次拒单）。
- **校园网真实研究库实测（2026-12-01 ~ 12-04）**：
  - 数据口径：`daily_bars.amount` = 元、`moneyflow_daily` = 万元、`close * adjustment_factor` 4/4 真实除权日零误差吻合、`000905` 覆盖持续刷新、1203 版日线与复权已扩展至 `2010-01-04`；
  - 真实库 `daycheck`（`data_port=remote.data`）：`prepare_daily` / `plan_roundtrip` / `initialize_execution` 全部 **PASS**；
  - 已核对 `student-pack-1203` 全部更新要求。
- *(注：合成盘中 `daycheck` 验证的是结构、契约与降级机制，不等同于历史收益回测；线上平台绑定模型 `DeepSeek-V4.1-Flash-1017` 待上传提交后实测。)*

---

## 五、GitHub 分享安全边界（本机保留清单）

以下内容**仅留本机、严禁上传 GitHub**（均已写入 `.gitignore`，网页手动上传前仍须逐项核对）：
- `.env`、账号密码、模型 API 密钥、学校证书（`ca.crt`、`*.pem`、`*.key`）
- `data/`（授权原始行情、财报、新闻样本）
- `output/`（测试报告、模型原文输出、聚宽生成单文件、会议交付包）
- `tmp/`、`vendor/`、`student-pack-*`、`.venv/`、`.vscode/`、`.cufel/`、`submission/*.zip`
