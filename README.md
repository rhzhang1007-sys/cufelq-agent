# cufelq-agent
CUFEL-Q* 交易智能体项目
当前阶段：仓库初始化
## 1.项目目标与范围
- 做agent
- 用平台的数据和llm制定研究计划，执行交易决策
- 记录决策、账户与执行反馈，支持复盘和效果评估
- 提交zip

## 2. 平台运行流程
> 就是三个接口，三个功能，我们先不填充方法之类的，先把这三个功能实现串起来。

| 阶段 | 方法 | 职责 | 返回 |
| --- | --- | --- | --- |
| 夜间研究 | `prepare_daily` | 使用授权历史数据、LLM 和可选人工 MD，形成计划 | `DailyPlan` |
| 开盘前 | `initialize_execution` | 结合 Plan、账户和可选 JSON 确定执行配置 | `ExecutionState` |
| 盘中 | `on_market_update` | 根据行情、账户、计划、状态及执行反馈决定是否调仓 | `ExecutionResult` |

关键约束：

- 历史数据查询和 LLM 调用仅在 `prepare_daily` 阶段开放，通过 SDK 的 `context` 使用。
- Plan 保存研究结果和策略参数；State 保存持续更新的执行状态。跨调用记忆不能只保存在 `self.xxx` 中。
- 人工 JSON 由初始化代码读取和校验，不会由平台自动改写 Plan。
- 正常交易日有 46 次盘中决策机会，可以返回 `HOLD`，不必每次交易。
- `REBALANCE` 提交的是完整目标组合。未列出的已有持仓目标权重为 0；权重非负，总和不超过 1，剩余部分为现金。
- 提交调仓不等于成交，应读取后续 `execution_feedback` 和实际账户信息。
- 缺少必要价格、无法构造完整目标组合时返回 `HOLD`。

## 3. 建议目录结构

> 以下是规划的结构，随时修改。

```text
cufelq-agent/
├── README.md
├── .gitignore
├── requirements-dev.txt       # 可选：本地开发/测试依赖，不代表平台支持
├── .env.example              # 可选：只含变量名和占位值
├── docs/                     # 分工、笔记、接口约定、实验记录
├── prompts/
│   └── development/          # 给编程助手的开发提示词，不参与平台运行
├── tests/                    # 本地功能测试
├── scripts/                  # 本地检查、评估、打包工具
└── submission/               # 最终交付代码的来源
    ├── agent.py              # 初版可以只需要这个文件
    └── strategy/             # 功能增多后按需增加
        ├── __init__.py
        ├── research.py
        ├── execution.py
        ├── risk.py
        └── prompts.py        # 可选：运行时需要的提示词常量
```

## 6. 开发环境与本地自检

课件要求：本地 Python 3.12+；测试服 Python 3.13；课程 SDK 版本： `arena_sdk 0.2.3`。

*使用项目虚拟环境中的 Python，在拿到课程提供的 wheel 文件后安装。将路径替换为真实位置*：

```bash
python -m pip install /实际路径/arena_sdk-0.2.3-py3-none-any.whl
python -c "import arena_sdk; print(arena_sdk.__version__)"
```

*课件列出的 Agent 依赖范围是 Python 标准库、`arena_sdk` 和提交包内自己的模块。不得默认平台会自动安装 `requirements.txt` 中的第三方依赖；如需额外依赖，先核对正式指南。* 

实现最小 Agent 后，在仓库根目录、对应虚拟环境中按课件运行：

```bash
arena selfcheck submission --output report.json
```

检查报告中的 `overall_status` 是否为 `PASS`，保留版本及检查结果。自检不替代策略测试、回测或平台试运行。

参考资料：

- [CUFEL-X 十练](https://cufel.cufe.edu.cn/cufel-x/docs/intro)
- [第十练解析](https://cufel.cufe.edu.cn/cufel-x/docs/Agentic%20portfolio/第10练解析)
- [第十练 Q-Macro 源码](https://github.com/CUFEL-X/10-Q-Macro)
- [第十练开发 Prompt](https://github.com/CUFEL-X/10-Q-Macro/tree/main/开发Prompt)
- 课程课件：《深度学习与大语言模型-CUFEL-Q*介绍_外发》，重点第 07—11 部分。
