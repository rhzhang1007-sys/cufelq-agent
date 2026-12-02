# CUFEL-Q* 模拟交易智能体项目（`cufelq-agent`）

更新日期：2026-12-02  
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
| [流程源文件](docs/新闻完整流程.mmd) | Mermaid 流程图源文件 |

---

## 二、当前项目进度

### 已完成：第一部分（`prepare_daily`）与第二部分（`initialize_execution`）闭环与校园网实库验证
`submission/` 已收敛为 **5 个职责单一、自包含可提交的业务模块**：

| 模块 | 职责 |
|---|---|
| `submission/stock_pool.py` | 中证 500 主板合格范围 `E`（`60`/`00` + 剔除 ST）、MA60 趋势门槛 + ROE/CFOA 高质量豁免 + ROE 补齐、4 周有限历史重建、以合格主板为参照分母的 60 日下跌敏感度/波动率三类风险分类、学校 SDK 按月分片取数（已实证 `close * adjustment_factor` 复权方向与 `flow_unit_scale=10000.0`） |
| `submission/factors.py` | 按 2018–2026 中证 500 102 期 IC 检验重构的 A12 V11 多因子体系（`low_vol`、`amt_cv`、`rev_20`、`rel_amt`、`roe`、`cfoa` 分状态权重，全域分位，无行业映射自动退化，CSMAR 合并 A 表防前视 TTM；线上实盘传入 `first_observed_at=context.data_cutoff` 应对实测 99% `DeclareDate` 缺失；与新闻分合成权重已对齐至 `0.15`） |
| `submission/news.py` | 统一单文件新闻研究：10 交易日短窗口单日流式取数 + 四级大响应降级、45 交易日长窗口重大风险轻扫描、动态时间预算（`900s` 沙箱 ∩ `07:15` 截止）、Daily Exchange 跨日接力复用、分批 LLM 提取与引文校验、1~3 交易日超额收益市场反馈、三大独立出口（新闻分 `[-1, 1]`、事件候选 `C` 0–5 只、独立风险动作） |
| `submission/portfolio.py` | 市场四态与 `VOL_TARGET` 18% 连续预算 + 60 日过热限仓 + 组合级回撤保护（无 `nav_history` 时按 `initial_nav=1.0` 自动兜底）、个股技术止损（含 7 日无状态止损冷却期）与 5 日过热禁加、20 日 ADV（1% POV / 1000 万元底线）流动性护栏、锁仓待退风险股预算折减、`parameters.json` 白名单只紧不松校验、**方案 B 日频限额平滑调仓**（`DAILY_BUILD` / `DAILY_CAPPED`：日常最多新进 2 只、普通换股分差 `≥ 0.05`、负面新闻老仓免除、无实质变动自动静默 `HOLD_ONLY`）、高预算首日 60% 两日建仓与 `build_premarket_plan` |
| `submission/agent.py` | SDK 三阶段入口：`prepare_daily` 输出冻结 `DailyPlan`（含 `adv_20d_json` 与 `all_news_scores_json`）与 `feedback.md`；`initialize_execution` 融合 `Plan` + 开盘 `AccountState`（含 T+1 锁仓）+ 可选 `parameters.json` 按方案 B 构造完整 `ExecutionState` 与盘前草案（严格满足 SDK 256 项集合上限与 `fresh_instance` 确定性） |

### 待开发与待联调
- **第三部分 盘中执行（`on_market_update`）**：当前盘中仍安全返回 `HOLD`，下一步接入实时批次行情（`data_gaps` / `bar_absences` / 方向许可 / 盘中熔断与追高拦截）、完整目标提交 `ExecutionResult.rebalance_to(...)` 与 `execution_feedback`（`EXECUTED`/`REJECTED`）闭环。
- **平台开放提交后的线上模型验证**：当前课程服务器仅开放研究数据通道，待老师开放 Agent 提交后再验证平台绑定模型 `DeepSeek-V4.1-Flash` 与真实跨日接力。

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
└── tests/                       # 163 项离线单元测试
```

---

## 四、离线验证与常用命令

在已安装课程依赖的 `.venv`（Python 3.13 + `arena_sdk 0.2.7` + 研究适配器 `0.0.1`）中运行：

```bash
# 1. 运行全量 163 项离线单元测试
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v

# 2. 运行 SDK 自检（selfcheck）与 46 轮合成盘中检查（daycheck）
.venv/bin/python scripts/run_checks.py

# 3. 校园网直测学校数据口径（复权方向、金额单位、指数覆盖、CSMAR DeclareDate）
.venv/bin/python scripts/verify_school_data_conventions.py

# 4. 运行分类股池联调（加 --research 连接学校真实库）
.venv/bin/python scripts/check_classified_pool.py
```

最新验证状态（2026-12-02）：
- 策略定型：**方案 B（日频限额平滑调仓）**经 2023-02-27 至 2026-12-01 无行业限制纯因子聚宽对照回测确认（策略收益 `+20.92%`、基准中证 500 `+2.45%`、超额 `+18.02%`、最大回撤 `14.19%`、Beta `0.271`、策略波动率 `0.120` 对比基准 `0.243`），已全部落入 `submission/` 第一、二部分，并清理仓库内旧聚宽脚本与方案 A 残留。
- 离线单元测试：**163 项全部通过（OK）**（含第一部分全链路、第二部分 `initialize_execution` / 方案 B 日换上限与最小分差 / 负面新闻免除门槛 / `parameters.json` 只紧不松 / T+1 锁仓 / 4 项新增风控 / 高预算首日 60% 两日建仓与 SDK 256 项上限）。
- `arena selfcheck` & `arena daycheck`：`reference` 与 `submission` 全部 **PASS**（46 次决策，0 次拒单）。
- 校园网真实研究库实测（2026-12-01）：
  - 数据口径：`daily_bars.amount` = 元、`moneyflow_daily` = 万元、`close * adjustment_factor` 4/4 真实除权日零误差吻合、`000905` 覆盖 464 个交易日；
  - 真实库 `check_classified_pool.py --research`：`RESEARCH_READY`（`E=358` 主板股，分类就绪）；
  - 真实库 `daycheck`（`data_port=remote.data`）：`prepare_daily` / `plan_roundtrip` / `initialize_execution` 全部 **PASS**（`plan_bytes=161,104`、`feedback_bytes=15,336`、`errors=[]`）；
  - 本地模型 5 篇真实课程正文语义核对通过（引文 100% 匹配，券商研报与宏观评论正确过滤，调查未认定克制在 `WATCH`）。
- *(注：合成盘中 `daycheck` 验证的是结构、契约与降级机制，不等同于历史收益回测；线上平台绑定模型待提交通道开放后实测。)*

---

## 五、GitHub 分享安全边界（本机保留清单）

以下内容**仅留本机、严禁上传 GitHub**（均已写入 `.gitignore`，网页手动上传前仍须逐项核对）：
- `.env`、账号密码、模型 API 密钥、学校证书（`ca.crt`、`*.pem`、`*.key`）
- `data/`（授权原始行情、财报、新闻样本）
- `output/`（测试报告、模型原文输出、聚宽生成单文件、会议交付包）
- `tmp/`、`vendor/`、`student-pack-*`、`.venv/`、`.vscode/`、`.cufel/`、`submission/*.zip`
