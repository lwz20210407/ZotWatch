<a id="top"></a>

<div align="center">

**🌐 简体中文 · [English](README.en.md)**

# ZotWatch · 每周文献追踪与订阅

### A Weekly Research Digest Built on Your Zotero Library

**从 Zotero 文库出发，找出值得读的新论文、可以借鉴的试验方法，以及漏读的经典文献。**

*Follow new papers, compare methods and trace shared references across your field.*

[![CI](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)
![Zotero](https://img.shields.io/badge/Zotero-RIS%20%2B%20SQLite-b92028?style=flat-square&logo=zotero&logoColor=white)
![Sources](https://img.shields.io/badge/OpenAlex-Crossref-087f7c?style=flat-square)
[![RSS](https://img.shields.io/badge/RSS-Subscribe-e77818?style=flat-square&logo=rss&logoColor=white)][feed]
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

**[📖 阅读最新一期][weekly]　·　[🗓 往期周报][archive]　·　[📡 订阅 RSS][feed]　·　[查看运行记录][runs]**

**[本期实例](#example)　·　[推荐依据](#ranking)　·　[本地预览](#quick)　·　[部署自己的周报](#deploy)　·　[常见问题](#faq)**

**🎬 33 秒看完一期周报　·　筛选文献 → 摘要翻译 → 方法对比 → 引文溯源 → 导入 Zotero**

<a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html"><img src="docs/assets/readme/walkthrough.gif" width="100%" alt="第 19 期操作演示：按增材 TC4 筛选，查看中文摘要，对比标定和验证试样，从共同引文跳回论文，批量导出两篇并预览 Zotero RIS 导入结果"></a>

<sub><a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html">跟着操作</a>　·　<a href="docs/assets/readme/walkthrough.gif">查看原始动图</a>　·　<a href="docs/assets/readme/issue-19.png">查看静态全景</a></sub>

<sub>图 1　<a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html">第 19 期 · 2026-12-24</a>　｜　4,422 篇文库画像 · 6,719 篇候选 · 去重后 1,717 篇 · 收录 32 篇 · 必读 4 篇</sub>

</div>

> **只想订阅？** 直接打开[在线周报][weekly]，或把 `https://lwz20210407.github.io/ZotWatch/feed.xml` 添加到 RSS 阅读器。不需要 GitHub 账号，也不用上传文库。这里订阅的是本仓库的选题；想按自己的文库排序或收取邮件，请看[部署说明](#deploy)。

<a id="example"></a>

## 🔬 从一篇论文读懂周报

**同一种 Ti–6Al–4V，换了打印参数或热处理制度，原来的断裂参数还能沿用吗？**

[第 19 期的第 01 篇][card]讨论的就是这个问题。题名里同时出现了激光粉末床熔融、延性断裂和修正 Mohr–Coulomb（MMC）准则。决定是否值得精读，还要看作者拿什么数据做标定，又拿什么数据做验证。

### 从 32 篇筛到 4 篇，先读中英文摘要

在左栏选「增材 TC4 缺陷与力学响应」，点第 01 篇摘要下的「翻译」。译文会出现在英文原文下方。要核对试样尺寸、应变率和应力状态，点「显示更多」展开英文摘要。

[![第 19 期左栏选中增材 TC4 方向，右侧同时显示英文摘要和中文译文](docs/assets/readme/bilingual.png)][card]

<sub>图 2　左栏数字是当前方向的卡片数。「隐藏译文」只收起中文，英文原文仍然保留。</sub>

### 哪些试样用于标定，哪些留作验证？

打开[方法对比][methods]。第 01 篇用光滑圆棒、缺口半径 3 mm 的圆棒和圆柱压缩试样标定模型，另用缺口半径 12 mm 的试样验证。读原文时，先核对两组试验覆盖的应力三轴度和 Lode 参数范围。

[![方法对比首行：材料、试验与工况、模型与标定、数值实现与验证、关键结论](docs/assets/readme/comparison.png)][methods]

<sub>图 3　[论文 DOI：10.1016/j.rineng.2026.114805](https://doi.org/10.1016/j.rineng.2026.114805)　｜　这一行的依据是摘要。表格用于筛读，参数和结论请回原文核实。</sub>

### 手头已有几十篇新论文，先回看哪篇经典？

点[研究脉络][lineage]，可以反过来读这一期：先找被多篇新作共同引用的源头，再沿编号回到相关论文。例如，1952 年的 *Plastic instability under plane stress* 同时出现在第 10、11、20 篇的参考文献里。标记为「文库已有」的条目可直接定位，其他条目可列入补读清单。

[![共同源头按年代排列，标注引用它的本期论文编号及文库收录情况](docs/assets/readme/origins.png)][lineage]

<sub>图 4　引文关系来自 OpenAlex。该期主榜 20 篇中有 19 篇取得参考文献表；没有收录记录，不等于没有引用。</sub>

### 把选中的两篇一起导入 Zotero

勾选第 01 篇的「选入 Zotero」，再把研究方向切回「全部」。在「研究脉络」中点击 1952 年文献旁的 **#10**，勾选跳转到的塑性本构论文。左栏会显示「导出已勾选 .ris (2)」。

[![第 10 篇已勾选，左栏显示导出已勾选的 2 篇或全部必读的 4 篇](docs/assets/readme/export-ris.png)](https://lwz20210407.github.io/ZotWatch/report-20261224.html#p10)

<sub>图 5　跨方向勾选会保留。要带走第 01、10 篇，点上面的「导出已勾选」，下面的按钮导出本期全部必读。</sub>

下载后，在 Zotero 桌面端选择 **文件 → 导入… → 文件**，打开下载的 `.ris` 并按向导完成导入。动图最后一幕是用 Zotero 的 RIS 导入器解析该文件得到的预览；网页勾选和下载都不会直接写入个人文库。

<a id="scope"></a>

## 🎯 这个仓库在追踪什么？

这里的配置围绕 **LPBF / SLM 制备的 TC4（Ti–6Al–4V）** 展开，目标是从材料试验走到可验证的本构与失效模型。温度、应变率、应力状态是三个独立的检索方向，不要求一篇论文同时研究三者。

| 研究环节 | 值得追问的问题 | 对应的检索线索 |
| :--- | :--- | :--- |
| 材料与工艺 | 哪些缺陷或工艺差异会改变塑性与断裂？ | LPBF、SLM、孔隙、未熔合、成形方向、热处理 |
| 加载条件 | 温度、加载速率或应力路径怎样改变材料响应？ | 热软化、SHPB、应力三轴度、Lode 参数、非比例加载 |
| 塑性与失效 | 什么时候开始屈服、局部化和断裂？ | 各向异性屈服、颈缩后硬化、延性断裂轨迹、孔洞演化 |
| 参数标定 | 哪些试验足以识别模型参数？ | DIC、有限元模型修正（FEMU）、LS-OPT、参数反演 |
| 数值实现 | 模型如何进入求解器，怎样处理网格依赖？ | Abaqus、UMAT / VUMAT、LS-DYNA、损伤正则化 |
| 独立验证 | 标定后的参数能否预测另一种工况？ | 弹道极限、冲击侵彻、失效模式、残余速度 |

**跨材料也能入选。** 一篇 6061 铝合金的延性断裂参数反演，或一篇钢材的应变率相关塑性研究，都可以和 TC4 论文同档。反过来，题名只有 TC4 和抛光工艺、没有力学问题的论文，未必值得排在前面。

| 研究方向 | 追踪期刊 | 重点作者 | 主题查询 | 纳入词 | 引文种子 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| [11](config/research.yaml) | [80](config/sources.yaml) | [108](config/authors.yaml) | [194](config/sources.yaml) | [415](config/sources.yaml) | [26](config/citations.yaml) |

<sub>以上是 2026-12-27 的配置规模。检索按来源预算和轮换策略执行，不代表每周逐项查完。</sub>

<a id="ranking"></a>

## 🧭 一篇论文怎样进入周报？

| 步骤 | ZotWatch 做什么 | 你可以调整什么 |
| :--- | :--- | :--- |
| ① 建画像 | 读取 Zotero 条目的标题、摘要等元数据，建立文库向量索引，并按研究方向计算代表向量 | [Zotero 数据源](config/zotero.yaml) · [编码器](config/embedding.yaml) |
| ② 找候选 | 从 OpenAlex、Crossref 追踪期刊、主题、重点作者及引文关系；近期窗口为 30 天 | [来源与主题](config/sources.yaml) · [作者](config/authors.yaml) · [引文种子](config/citations.yaml) |
| ③ 筛选与去重 | 检查主题组合、力学证据和排除短语；比对文库、同批候选及历史推送 | [主题匹配](src/topic_matching.py) · [去重](src/dedupe.py) · [历史](src/watch_history.py) |
| ④ 排序与选篇 | 综合语义相关性、时效、引用与期刊信号，应用研究优先级和反馈，再按方向控制多样性 | [评分规则](config/scoring.yaml) · [研究方向](config/research.yaml) |
| ⑤ 补充与交付 | 合并重点作者新作、经典补漏和跨圈发现，生成邮件、网页和 RSS；另做版本检查 | [周报流程](src/cli.py) · [交付工作流](.github/workflows/daily_watch.yml) |

**为什么写着 Top 20，却收到了 32 篇？** `--top 20` 限制的是近期主榜。重点作者新作、从参考文献中补回的经典论文和非近期的方法补充另选，合并时再去重。作者受关注本身不增加主榜分数。

### 怎样判断一篇论文能不能借用？

看卡片末尾的「方法迁移说明卡」。以第 01 篇为例，先对照成形方向和热处理状态，再核查试样是否覆盖负三轴度、加载路径是否相同。即使参数不能照搬，试样组合和反演流程也可能值得借鉴。

[![第 01 篇的方法迁移提示、最相近的库内文献、相关度与已展开的反馈原因](docs/assets/readme/evidence.png)][card]

<sub>图 6　蓝色栏指向生成这期周报时最相近的库内文献。展开「反馈原因与适用性确认」可区分材料不符、工况不符和方法可迁移。反馈链接打开公开 Issue 草稿。</sub>

<details>
<summary><b>展开评分细节：为什么一篇尚未被引的新作也能排在前面？</b></summary>

有方向画像时，语义分同时考虑最相近的 5 篇库内文献和最接近的研究方向；没有方向画像时只用文库近邻。当前配置下：

$$
S_{\mathrm{semantic}} = 0.4 \cdot S_{\mathrm{library}} + 0.6 \cdot S_{\mathrm{facet}}
$$

| 基础分量 | 语义 | 时效 | 引用 | 期刊质量 | 期刊白名单 | Altmetric | 作者白名单 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 权重 | 68% | 12% | 8% | 6% | 4% | 2% | 0% |

引用项在 50 次饱和。基础分再乘研究优先级倍率：命中明确的核心规则（`authoritative`）时优先用它；其余命中取最低倍率。当前「必读」阈值为 0.70，「可读」为 0.52。**分数不是命中概率**，换模型或大幅调整文库后应重新看分布。

[评分模型与标定](docs/scoring-model.md) · [排序实现](src/score_rank.py) · [多样性选篇](src/problem_ranking.py)

</details>

<details>
<summary><b>作者、引文和反馈：哪些信号会改变下一期？</b></summary>

- **重点作者**按 OpenAlex ID 识别，避免只凭姓名匹配。学者、机构和期刊的身份核验见[实体追踪](docs/entity-tracking.md)。
- **经典补漏**从种子论文及近半年入库论文的共同参考文献中寻找遗漏。经典栏最多 5 篇，其中共同引用发现最多占 2 篇；不同于图 4 对本期论文的回溯。
- **反馈**按钮打开预填的 GitHub Issue，提交后才生效。工作流读取配置指定的反馈人提交的结构化内容，包括已关闭的 Issue。整篇标为「不相关」会抑制该文在主榜和重点作者新作中再次出现，不会把整个材料类别拉黑。[反馈机制](docs/feedback-scheduling.md)
- **AMiner** 默认为 `shadow` 对照模式。有凭据时，独有候选可在网页试验区查看，不直接混入主榜和邮件。[接入边界](docs/aminer-capabilities.md)

</details>

<a id="quick"></a>

## 🚀 快速开始

### 先看版式，不用连接 Zotero

使用 Python 3.11，在独立环境中运行。新克隆且未配置密钥时，下面的预览使用内置样例，不发邮件。

```bash
git clone https://github.com/lwz20210407/ZotWatch.git
cd ZotWatch
python -m pip install -r requirements.txt -r requirements-research.txt
python -m src.check_config
python tools/preview_report.py --open
```

打开 `reports/preview/preview-web.html` 和 `preview-mail.html` 即可对照网页版和邮件版。已配置 `EMBEDDING_API_KEY` 时，预览工具可能调用翻译服务。样例里的反馈链接指向本仓库，请勿提交测试反馈。

<p align="center">
  <img src="docs/assets/readme/email.png" width="600" alt="无密钥模式下的邮件样例，包含完整周报入口和两篇必读论文的标题"><br>
  <sub>图 7　本地样例邮件（节选），未调用翻译服务。这里的期号和篇目是演示数据。</sub>
</p>

### 再用自己的文库跑一期

1. 把 [config/zotero.yaml](config/zotero.yaml) 的 `local.data_dir` 改为**包含** `zotero.sqlite` 的目录。检查或清空示例库专用的集合键和排除 DOI。
2. 在项目根目录的 `.env` 中设置 `EMBEDDING_API_KEY`，建议一并设置 `OPENALEX_API_KEY`。默认使用硅基流动的 `Qwen/Qwen3-Embedding-8B`（1,024 维）。首次编码和后续检索可能产生费用。
3. 在独立工作副本中运行以下命令。若当天已有同名报告，请先保留副本。

```bash
python -m src.cli profile --local --bundle
python -m src.cli verify-profile
python -m src.cli watch --prebuilt-profile --rss --report --top 20 --defer-history
python -m src.cli notify --dry-run
```

| 产物 | 用途 |
| :--- | :--- |
| `data/profile-bundle.tar.gz` | 含文库元数据、向量索引和画像，供自己的工作流读取 |
| `reports/report-YYYYMMDD.html` · `reports/feed.xml` | 当期网页和 RSS |
| `reports/email-preview.eml` | 本地邮件预览，不连接 SMTP 发信 |
| `reports/research-diagnostics.json` | 检查来源状态、覆盖缺口、反馈和预算 |

`--prebuilt-profile` 让检索沿用刚生成的本地画像，`--defer-history` 只暂存本期记录。预览后不要执行 `commit-history`。如果只使用 Zotero 云端同步条目，可改用 `python -m src.cli profile --full`，并提供 `ZOTERO_USER_ID` 和 `ZOTERO_API_KEY`。

<a id="deploy"></a>

## 📬 部署自己的周报

**先在自己的仓库完成配置，再启用定时运行。** 只订阅公开周报的读者不需要以下步骤。

### 1. 换成你的研究问题

| 想改什么 | 从哪里入手 |
| :--- | :--- |
| 论文从哪里来 | [sources.yaml](config/sources.yaml) 的期刊、ISSN、查询、词组及排除短语；[network.yaml](config/network.yaml) 的来源预算 |
| 什么算相关 | [research.yaml](config/research.yaml) 的 `facets`、`terms`、`semantic_query` 和迁移提示；[scoring.yaml](config/scoring.yaml) 的优先级、阈值和白名单 |
| 跟踪谁、从哪些文献出发 | [authors.yaml](config/authors.yaml)、[citations.yaml](config/citations.yaml)、[entity-tracking.json](config/entity-tracking.json) |
| 谁能影响你的排序 | 将 [research.yaml](config/research.yaml) 的 `feedback_owner`、`feedback_repository` 改为自己的用户名和 `owner/repo`；本地显式反馈见 [feedback.yaml](config/feedback.yaml) |

新副本会继承示例报告、翻译缓存和投递记录。**仅在首次初始化自己的副本时**，用 `{"version":1,"sent":{}}` 初始化 `data/watch-state/state.json`，用 `{}` 初始化同目录的 `scheduled-deliveries.json`，并检查 `reports/`、`data/zh-cache.json` 与 `data/watch-state/aminer-shadow/` 中哪些内容要保留。正在投递的仓库不要重置历史。

### 2. 交给 GitHub Actions

在自己的仓库把 Pages 的发布源设为 **GitHub Actions**，确保工作流有权写入投递记录、创建发送占位标签并部署 Pages。在 **Settings → Secrets and variables → Actions** 中配置仓库 Secrets：

| 用途 | 配置 |
| :--- | :--- |
| 向量与中文化 | `EMBEDDING_API_KEY`，现有工作流在演练时也会检查；翻译默认复用它 |
| 画像（二选一） | 上传本地画像包，或设置 `ZOTERO_USER_ID`、`ZOTERO_API_KEY` 使用已同步条目 |
| 正式发信 | `EMAIL_TO`、`SMTP_HOST`、`SMTP_USERNAME`、`SMTP_PASSWORD`；`SMTP_PORT` 默认 587，`SMTP_FROM` 默认同用户名 |
| 检索与监测 | 建议配置 `OPENALEX_API_KEY`；按需设置 `OPENALEX_MAILTO`、`CROSSREF_MAILTO`、`AMINER_API_KEY`、`HC_PING_URL` |

本地画像方案：先在**自己的仓库**创建名为 `profile-latest` 的 **Draft Release**，将同名标签对应的草稿保持为未发布状态，附件名为 `profile-bundle.tar.gz`。也可在已登录 GitHub CLI 的副本中执行：

```bash
# 先确认显示的是自己的仓库。首次创建草稿，之后只更新附件。
gh repo view --json nameWithOwner
gh release create profile-latest data/profile-bundle.tar.gz --draft --title "ZotWatch profile"
```

后续更新前先确认仍是草稿，再执行 `gh release upload profile-latest data/profile-bundle.tar.gz --clobber`。Windows 自动化可参考 [刷新脚本](tools/refresh_profile.ps1) 和 [任务注册脚本](tools/install_refresh_task.ps1)；**先改刷新脚本的 `--repo` 目标**，并检查其 `.venv` 路径。工作流下载不到包时会尝试 Web API；包已下载但校验失败会停止。

> [!IMPORTANT]
> 本地建画像不等于数据全程留在本地。默认远程编码会发送题名、摘要等文本。网页「方法对比」还会尝试从开放获取 PDF 提取片段交给模型，无可用全文时退回摘要；不需要时把 `method_comparison` 设为 `false`。中文化另由 [translation.yaml](config/translation.yaml) 控制。不要公开画像包或提交 `.env`。报告、库内相近论文、反馈 Issue、缓存和运行产物都可能暴露阅读偏好，启用前请检查可见范围。

### 3. 先演练，再订阅

打开 **Actions → Weekly Watch & RSS → Run workflow**，选择 `main`。首次请勾选 `dry_run`，完成后在运行页下载 `watch-state-v1`，检查 `reports/` 中的网页和邮件预览。

| 目的 | `dry_run` | `trigger` | 结果 |
| :--- | :---: | :---: | :--- |
| 看下一期效果 | `true` | 任意 | 真实检索，可能消耗 API 配额；不发信、不部署、不记已投递 |
| 正式投递或安全补发 | `false` | `scheduled` | 按北京时间 ISO 周检查，已发送或已有发送占位就跳过 |
| 刻意另发一期 | `false` | `manual` | **绕过每周去重**。手动界面默认是这个组合，不要用来试跑或补发 |

本仓库每周四的安排（北京时间）：**13:00** 本机计划刷新画像 → **15:30** cron-job.org 主触发 → **17:00** 外部备用。GitHub 自带定时器另在 **15:30、17:30、19:30** 计划触发。它们共用同一个工作流，时间是启动计划，不是到信承诺。复制仓库不会复制外部任务。

[定时器与故障恢复](docs/precise-schedule.md) · [一次真实的防重跳过记录](https://github.com/lwz20210407/ZotWatch/actions/runs/51577367858) · [返回顶部 ↑](#top)

<a id="faq"></a>

## 💡 常见问题

**今天没收到邮件，能直接重跑吗？**

先看[运行记录][runs]。外部定时器收到 HTTP 204 只说明 GitHub 接受了请求。若 `guard` 成功而 `watch` 跳过，查当周的[投递记录](data/watch-state/scheduled-deliveries.json)及 `zotwatch-mail-YYYY-Www` 标签。标签表示尝试发送，不证明邮件已到达。结果不明时先查收件箱和 SMTP 日志，不要删标签强发。

**邮件到了，网页为什么还是上期？**

工作流先发信、记账，再部署 Pages。部署失败会单独重试一次。先检查 `Deploy Pages` 及后续步骤，不要为更新网页重新发信。

**改了研究方向，要重算全库吗？**

只改方向词时，Actions 会基于已有文库向量重新计算方向画像。新增文献、调整集合范围或更换编码器时，重新构建、校验并上传画像包。只改阈值可先演练对比。

**怎么排查漏掉的论文？**

先看来源和时间窗口，再看主题门、文库去重、已推送历史与反馈，最后检查分数和方向名额。不要只降阈值：根本没有抓到的论文，调分也找不回来。

<details>
<summary><b>看实例：为什么抓到 304 篇延性断裂论文，最后只推送了 2 篇？</b></summary>

打开[第 19 期](https://lwz20210407.github.io/ZotWatch/report-20261224.html)底部的「运行诊断」。在「延性断裂准则」一行，从左往右读：304 篇候选中，157 篇通过主题筛选，去重后还剩 108 篇，最终 2 篇入选。状态列提示覆盖不完整，因此不能断言当周只有 2 篇相关新作。

![第 19 期运行诊断，按研究方向列出抓取、主题通过、去重后和推送数量，以及覆盖状态](docs/assets/readme/coverage.png)

<sub>图 8　诊断按每个方向分别统计匹配，一篇论文可以命中多个方向。左栏筛选按卡片展示标签计数，两处数字不必相等。</sub>

</details>

## 🗂️ 开发与延伸阅读

| 任务 | 文档与代码 |
| :--- | :--- |
| 扩展检索 | [主题监测](docs/topic-monitoring.md) · [作者追踪](docs/author-tracking.md) · [引文发现](docs/citation-discovery.md) · [分方向推荐](docs/reliable-discovery.md) |
| 排查失败 | [候选向量与恢复](docs/ranking-resilience.md) · [检索预算](src/network_budget.py) · [发送保护](src/weekly_delivery.py) |
| 调整阅读体验 | [网页](src/report_html.py) · [邮件](src/digest_email.py) · [RSS](src/rss_writer.py) · [样例渲染](tools/preview_report.py) |
| 用 AMiner 做对照 | [接入方式](docs/aminer-integration.md) · [身份与反馈](docs/aminer-feedback-quality.md) · [按需高级检索](docs/aminer-advanced-research.md) |
| 单独研究一个专题 | [专题工作流](docs/research-workflow.md) · [证据工作台](docs/research-dossiers.md) · [私有归档](docs/research-archive.md) · [研究助手](docs/research-assistant.md) |

修改规则前，建议准备一篇应排除的论文和一篇措辞接近、必须保留的论文。[12 月 24 日回归测试](tests/test_feedback_1224.py)展示了如何同时验证主榜、重点作者新作和跨材料方法。

```bash
python -m src.check_config
python -B tools/run_offline_tests.py
```

## 🙌 来源与许可

本项目基于 [Yorks0n/ZotWatch](https://github.com/Yorks0n/ZotWatch) 的 Zotero 画像与文献推荐工作，进一步面向每周订阅，加入本地画像、研究方向排序、方法对比、引文追溯及投递保护。感谢上游作者。

代码按 [MIT License](LICENSE) 发布。论文、摘要和第三方数据的权利归相应权利人。遇到问题可[提交 Issue](https://github.com/lwz20210407/ZotWatch/issues)，附报告日期、DOI、预期与实际结果即可，请勿附密钥、画像包或私人笔记。

<div align="center">

**[最新周报][weekly]　·　[往期周报][archive]　·　[订阅 RSS][feed]　·　[返回顶部 ↑](#top)**

</div>

[weekly]: https://lwz20210407.github.io/ZotWatch/
[archive]: https://lwz20210407.github.io/ZotWatch/archive.html
[feed]: https://lwz20210407.github.io/ZotWatch/feed.xml
[card]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#p1
[methods]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#methods
[lineage]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#lineage
[runs]: https://github.com/lwz20210407/ZotWatch/actions/workflows/daily_watch.yml
