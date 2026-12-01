# CUFEL-Q* 模拟交易智能体项目（`cufelq-agent`）

更新日期：2026-12-01  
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

### 已完成：第一部分 夜间研究（`prepare_daily`）代码闭环
`submission/` 已收敛为 **5 个职责单一、自包含可提交的业务模块**：

| 模块 | 职责 |
|---|---|
| `submission/stock_pool.py` | 中证 500 成分范围 `E`（主板 `60`/`00` + 剔除 ST）、MA60 趋势门槛 + ROE/CFOA 高质量豁免 + ROE 补齐、4 周有限历史重建、60 日下跌敏感度/波动率三类风险分类、学校 SDK 取数 |
| `submission/factors.py` | 按 2018–2026 中证 500 102 期 IC 检验重构的 A12 V11 多因子体系（`low_vol`、`amt_cv`、`rev_20`、`rel_amt`、`roe`、`cfoa` 分状态权重，500 只全域分位，混合行业中性化与无映射自动退化，CSMAR 合并 A 表防前视 TTM，缺因子按有效权重归一化） |
| `submission/news.py` | 合并原 6 份新闻文件为单一模块：10 交易日短窗口单日流式取数 + 四级大响应降级（全正文 → 最小正文 → 仅标题 → 单日跳过）、45 交易日长窗口重大风险轻扫描、动态时间预算（`900s` 沙箱 ∩ `07:15` 截止）、Daily Exchange 跨日接力复用、分批 LLM 提取与引文校验、1~3 交易日超额收益市场反馈、三大独立出口（新闻分 `[-1, 1]`、事件候选 `C` 0–5 只、独立风险动作） |
| `submission/portfolio.py` | 无状态四态市场判定（`UP`/`FLAT`/`DOWN`/`CRASH` + `UP` 滞回记忆）、`VOL_TARGET` 18% 目标波动连续仓位 + MA60 趋势刹车 + 60 日过热限仓 + 滚动 120 日组合回撤保护、个股技术风控（20 日回撤止损 & 5 日过热禁加）、统一目标组合构建 `build_targets` |
| `submission/agent.py` | SDK 三阶段入口；`prepare_daily` 已完整串联上述 4 个模块输出冻结 `DailyPlan`（严格满足 SDK 单集合 ≤ 256 项、单字符串 ≤ 512 KiB、`fresh_instance` 确定性）及 `planning-output/feedback.md`（≤ 64 KiB） |

### 待开发与待联调
- **第二部分 开盘前初始化（`initialize_execution`）**：结合冻结 `Plan`、开盘真实 `AccountState`（含 T+1 `sellable_quantity`）与可选 `parameters.json` 构造完整 `ExecutionState` 与目标组合草案。
- **第三部分 盘中执行（`on_market_update`）**：当前盘中仍安全返回 `HOLD`，后续接入实时批次行情（`data_gaps` / `bar_absences` / 方向许可）、完整目标提交 `ExecutionResult.rebalance_to(...)` 与 `execution_feedback` 闭环。
- **真实通道与模型联调**：恢复校园网/VPN 连通后，核验真实数据覆盖、除权方向、资金流单位及平台绑定模型语义准确率，并做连续历史回放与新闻权重校准。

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
├── scripts/                     # 取数、离线联调与检查工具
└── tests/                       # 151 项离线单元测试
```

---

## 四、离线验证与常用命令

在已安装课程依赖的 `.venv`（Python 3.13 + `arena_sdk 0.2.7` + 研究适配器 `0.0.1`）中运行：

```bash
# 1. 运行全量 151 项离线单元测试
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -v

# 2. 运行 SDK 自检（selfcheck）与 46 轮合成盘中检查（daycheck）
.venv/bin/python scripts/run_checks.py

# 3. 运行分类股池离线虚构联调
.venv/bin/python scripts/check_classified_pool.py
```

最新离线验证状态（2026-12-01）：
- 单元测试：**151 项全部通过（OK）**（含 500 只规模全量 `Agent.prepare_daily`、SDK 256 项集合上限、ZIP 根导入模式、动态时间预算、四级大响应降级、45 日长窗口风险扫描、Daily Exchange 跨日接力与 1~3 日市场反馈）。
- `arena selfcheck` & `arena daycheck`：`reference` 与 `submission` 全部 **PASS**（46 次决策，0 次拒单）。
- *(注：离线单测与合成 `daycheck` 验证的是结构、契约与降级机制，不等同于真实学校数据覆盖或历史收益回测。)*

---

## 五、GitHub 分享安全边界（本机保留清单）

以下内容**仅留本机、严禁上传 GitHub**（均已写入 `.gitignore`，网页手动上传前仍须逐项核对）：
- `.env`、账号密码、模型 API 密钥、学校证书（`ca.crt`、`*.pem`、`*.key`）
- `data/`（授权原始行情、财报、新闻样本）
- `output/`（测试报告、模型原文输出、聚宽生成单文件、会议交付包）
- `tmp/`、`vendor/`、`student-pack-*`、`.venv/`、`.vscode/`、`.cufel/`、`submission/*.zip`
