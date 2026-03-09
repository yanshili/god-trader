# Quant AI Trader

这是一个个人量化交易系统原型，覆盖数据采集、因子研究、模型/规则策略回测、模拟盘准备和策略进化。当前版本已经支持本地网页控制台，推荐优先通过浏览器完成配置和运行。

## 推荐使用方式

项目已经支持本地 Web 控制台。日常使用建议先打开网页，在页面里配置参数、填写交易所密钥、抓取数据、运行研究和回测；只有在自动化或排查问题时再使用 CLI。

启动方式：

```bash
env PYTHONPATH=. PYTHONPYCACHEPREFIX=.build/pycache python3 -m quant_ai_trader.main --settings config/settings.yaml web
```

启动后会打印一个本地地址，例如 `http://127.0.0.1:8765/`。默认会尝试自动打开浏览器。如果你只想打印地址、不自动打开浏览器：

```bash
env PYTHONPATH=. PYTHONPYCACHEPREFIX=.build/pycache python3 -m quant_ai_trader.main --settings config/settings.yaml web --no-browser
```

注意：`web` 命令只负责启动本地网页控制台，不会自动开始抓取数据。启动后需要在页面里点击“抓取数据”，或者单独执行 CLI 的 `fetch-data`。

## 网页界面能做什么

浏览器页面是系统的主控制台，可以直接完成这些操作：

- 检查当前 Web 进程使用的 Python 解释器，以及关键依赖是否已安装
- 一键安装运行依赖，确保依赖装到当前正在运行网页的同一个 Python 环境里
- 修改交易所、交易对、时间周期、回看天数、标签参数、回测参数、风控参数
- 填写 Binance / OKX 的 API Key
- 运行 `Fetch Data`、`Run Research`、`Run Backtest`
- 每次运行后自动跳转到独立任务详情页，查看进度、日志、摘要和详细过程
- 直接打开生成的 HTML 回测报告
- 在页面内查看最近一次执行结果

这个页面默认只监听本地地址，不会自动暴露为公网服务。

## 首次使用步骤

1. 如果你要启用真实 `ccxt + duckdb + pyarrow + sklearn + xgboost` 链路，先安装对应依赖。
2. 检查默认配置文件 `config/settings.yaml`。
3. 启动 Web 控制台。
4. 先看页面里的“运行环境”区域，确认 `ccxt / duckdb / pyarrow / sklearn / xgboost` 等依赖已安装。
5. 如果网页提示缺依赖，先点击 `安装运行依赖`。
6. 在页面里填写交易所凭证和策略参数。
7. 点击 `保存配置` 保存配置。
8. 点击 `抓取数据` 抓取市场数据。
9. 点击 `运行研究` 或 `运行回测`。
10. 在页面右侧的 Reports 区域打开生成的 HTML 报告。

## 任务详情页说明

三个主要动作现在都会跳转到独立详情页：

- `Fetch Data`：查看抓数进度、每个交易所/交易对/周期的抓取条数、写入条数和最新时间
- `Run Research`：查看研究过程日志、每个市场的 Alpha 特征、保留特征和候选策略报告
- `Run Backtest`：查看回测过程日志、结果摘要和生成的 HTML 回测报告

任务详情页在运行中会自动刷新，任务完成后会保留结果，方便复查。

## Binance / OKX 密钥配置

你可以通过两种方式配置交易所凭证：

- 直接写入 `config/settings.yaml`
- 使用环境变量

支持的环境变量：

- `BINANCE_API_KEY`
- `BINANCE_API_SECRET`
- `OKX_API_KEY`
- `OKX_API_SECRET`
- `OKX_PASSWORD`

如果你只是抓公开 OHLCV 数据，很多接口不强制要求 Key；如果后续要用鉴权接口，建议明确填写。

## 当前内置默认策略

系统目前会同时回测机器学习模型和内置规则策略。默认规则策略包括：

- `trend_follow`
- `mean_reversion`
- `breakout`

这些策略的意义是即使模型还不够稳定，系统也能先产出可解释、可查看的回测结果。

## 结果输出目录

系统运行产生的文件默认写入以下目录：

- 数据湖：`storage/lake`
- 元数据 / DuckDB：`storage/metadata` 和 `storage/market.duckdb`
- 性能快照：`storage/reports/snapshots`
- HTML / Markdown 回测报告：`storage/reports/reports`

每个 HTML 回测报告默认包含：

- 权益曲线
- K线图与订单标记
- 核心绩效指标
- 策略逻辑摘要
- 特征预览
- 订单明细表

## CLI 命令

虽然推荐用网页，但 CLI 仍然可用：

```bash
python -m quant_ai_trader.main --settings config/settings.yaml doctor
python -m quant_ai_trader.main --settings config/settings.yaml install-deps
python -m quant_ai_trader.main --settings config/settings.yaml fetch-data
python -m quant_ai_trader.main --settings config/settings.yaml run-research
python -m quant_ai_trader.main --settings config/settings.yaml run-backtest
python -m quant_ai_trader.main --settings config/settings.yaml web --no-browser
```

## 配置文件说明

`config/settings.yaml` 当前采用 JSON 兼容格式保存，这样 CLI 和 Web 页面都可以稳定读写。

几个关键字段：

- `exchanges`：交易所列表，例如 `["binance", "okx"]`
- `symbols`：交易对列表，例如 `["BTC/USDT", "ETH/USDT"]`
- `timeframes`：K 线周期，例如 `["1m", "5m", "15m"]`
- `lookback_days`：抓取历史数据的回看天数
- `label.horizon_bars`：预测 horizon
- `backtest.commission_bps` 和 `backtest.slippage_bps`：回测摩擦成本
- `risk.max_position_weight` 和 `risk.max_daily_drawdown_pct`：硬风控阈值

## 真实依赖模式与回退模式

如果安装了目标依赖，系统会启用真实实现：

- `ccxt`：交易所数据接入
- `pyarrow`：Parquet 持久化
- `duckdb`：本地可查询市场数据存储
- `scikit-learn` / `xgboost`：真实模型训练

如果这些库未安装，项目仍然可以导入和跑测试，并使用回退逻辑。这适合本地开发验证，但不是目标运行形态。

## 自检与测试

当前代码库已经有本地测试覆盖，可以用下面的命令验证：

```bash
env PYTHONPATH=. PYTHONPYCACHEPREFIX=.build/pycache pytest -q
```
