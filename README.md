<a id="top"></a>

<div align="center">

<a href="https://lwz20210407.github.io/ZotWatch/"><img src="docs/assets/readme/brand.svg" width="100%" alt="ZotWatch · 每周文献追踪，点击阅读最新一期"></a>

**简体中文 · [English](README.en.md)**

# ZotWatch · 基于 Zotero 的文献追踪与每周订阅

**跟踪你关心的研究问题，找出还没读过的论文。**

[![CI](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)
![Zotero](https://img.shields.io/badge/Zotero-RIS%20%2B%20SQLite-b92028?style=flat-square&logo=zotero&logoColor=white)
![Sources](https://img.shields.io/badge/OpenAlex-Crossref-087f7c?style=flat-square)
[![RSS](https://img.shields.io/badge/RSS-Subscribe-e77818?style=flat-square&logo=rss&logoColor=white)][feed]
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

**[📖 阅读最新周报][weekly]　·　[🗓 往期归档][archive]　·　[📡 订阅 RSS][feed]　·　[运行记录][runs]**

[核心功能](#features)　·　[操作演示](#demo)　·　[定制订阅](#personalize)　·　[快速开始](#quick)　·　[自动部署](#deploy)　·　[常见问题](#faq)

</div>

ZotWatch 根据你的 Zotero 文库和订阅设置，每周检索公开学术数据库，过滤已入库和已推送的论文。新作、重点作者动态和遗漏的经典文献汇成一份周报，通过邮件、网页和 RSS 交付。

- **订阅公开版**：直接[在线阅读][weekly]，或把 `https://lwz20210407.github.io/ZotWatch/feed.xml` 加入 RSS 阅读器。无需账号，内容由本仓库的选题决定。
- **搭建个人版**：先[本地预览](#quick)，再[配置自己的研究方向](#personalize)和[定时邮件](#deploy)。你的选题、文库与投递历史由自己的部署管理。

<a id="features"></a>

## ✨ 核心功能

| 你想知道什么 | ZotWatch 如何帮你找到答案 |
| :--- | :--- |
| **最近有哪些新论文？** | 从 OpenAlex 和 Crossref 按主题、期刊和作者查新。可同时设置精确短语、关键词组合和语义查询，覆盖同一问题的不同表述。 |
| **哪些论文值得先读？** | 比较候选论文与库内近邻、各研究方向的相似度，结合发表时间、引用和期刊信号排序。按方向分配名额，避免热门主题占满整期。 |
| **关注的人和团队发了什么？** | 按学者标识符追踪新作，单独列出重点作者动态。支持核验学者、机构与期刊身份，减少同名误配。 |
| **还有哪些重要文献漏读了？** | 从种子论文追踪引用与被引关系，查找多篇论文共同引用但文库尚未收录的来源。经典补漏与近期新作分开呈现。 |
| **论文后来有变化吗？** | 对种子论文和周报收录的 DOI 分批检查正式发表、版本关联、更正和撤稿等元数据。能否发现更新取决于来源是否收录了对应关系。 |
| **怎么处理不相关的推荐？** | 查看相近的库内文献和匹配方向，标记已读、无用或值得参考。反馈可以针对单篇论文，也可以限定在某个研究方向。 |
| **某个来源暂时不可用怎么办？** | 分来源记录检索进度，保留已取得的结果并标出覆盖缺口。定时投递按周去重，网页部署单独重试。 |

<a id="demo"></a>

## 🎬 从发现新论文到导入 Zotero

**邮件用来速览，网页用来研读，RSS 用来订阅。** 在邮件里先看必读标题和简短导读；打开网页，按方向筛选、对照摘要、追溯引文。选好的论文可以一次导回 Zotero。

<a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html"><img src="docs/assets/readme/walkthrough.gif" width="100%" alt="ZotWatch 操作演示：筛选论文、显示中文摘要、比较方法、回溯引文、批量导出 Zotero RIS"></a>

<p align="center"><sub>33 秒操作演示　·　<a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html">打开演示周报</a>　·　<a href="docs/assets/readme/walkthrough.gif">原始动图</a>　·　<a href="docs/assets/readme/issue-19.png">静态全景</a></sub></p>

### 按研究方向筛选，保留原文对照

左栏可切换研究方向，也可以只看「必读」。有译文的卡片会显示「翻译」按钮，展开后英文摘要仍然保留。标题、DOI 和原始出处都在卡片里，方便核对。

![研究方向筛选和中英文摘要对照](docs/assets/readme/bilingual.png)

### 比较研究方法，追溯共同来源

**方法对比**把不同论文使用的数据、试验条件、模型与验证方法放在同一张表里，并标注依据是摘要还是开放获取全文。表格适合筛读，正式引用前应核对原文。

[![方法对比表按栏目并排展示研究条件、方法和验证依据](docs/assets/readme/comparison.png)][methods]

**研究脉络**从一批新论文反查共同引用的来源。点击编号可以回到引用它的新作，库内已有的条目则可在对应的 Zotero 文库中定位。来源没有收录参考文献表时，这部分关系可能缺失。

[![共同参考文献按时间排列，标注库内收录状态和引用它的新论文](docs/assets/readme/origins.png)][lineage]

### 跨方向选文，批量导入 Zotero

在论文卡片上勾选「选入 Zotero」。切换方向后，已选记录仍会保留。左栏可以导出**已勾选的论文**，也可以直接导出**本期全部必读**。

![选文复选框与两种 RIS 批量导出方式](docs/assets/readme/export-ris.png)

下载后在 Zotero 桌面端选择 **文件 → 导入… → 文件**，打开 `.ris`。除题录外，有中文导读的论文还会附带笔记。网页勾选和下载不会直接改写本地文库。

<a id="personalize"></a>

## 🎯 换成自己的研究方向

**文库决定哪些论文与你读过的工作相近，订阅配置决定系统去哪里找、先筛掉什么。** 只替换 Zotero 文库，旧的主题限制仍会生效。本仓库附带的是材料力学方向的示例配置，截图也来自这套配置。迁移到其他领域时，建议按以下顺序调整。

| 步骤 | 先做什么 | 修改位置 |
| :--- | :--- | :--- |
| 1. 定义研究问题 | 每个方向写一组术语和一句检索描述，分别表达研究对象、方法或问题。 | [research.yaml](config/research.yaml) 的 `facets`、`terms`、`semantic_query` |
| 2. 设置检索范围 | 换成自己的期刊、ISSN、主题查询和同义词。检查旧的必选词组、排除短语及 `mechanics_anchor_keywords`，避免新领域的论文进不了候选集。 | [sources.yaml](config/sources.yaml) · [请求预算](config/network.yaml) |
| 3. 添加追踪对象 | 为重点作者核对 OpenAlex ID，选几篇代表作作为引文种子。机构和期刊可以使用已核验的实体标识。 | [作者](config/authors.yaml) · [种子论文](config/citations.yaml) · [实体追踪](docs/entity-tracking.md) |
| 4. 调整排序 | 先替换领域专用的优先级规则和期刊白名单，再通过试跑检查「必读」和「可读」的数量与质量。 | [scoring.yaml](config/scoring.yaml) · [评分说明](docs/scoring-model.md) |
| 5. 配置反馈 | 将 `feedback_owner` 和 `feedback_repository` 改为自己的 GitHub 用户名和 `owner/repo`，或使用本地反馈文件。 | [research.yaml](config/research.yaml) · [feedback.yaml](config/feedback.yaml) |

例如，发现某类新论文始终没有出现时，先核对检索词和必选词组；如果论文已经进入候选集，但总排在后面，再看库内近邻、研究方向和优先级规则。

<details>
<summary><b>推荐理由和反馈如何影响下一期？</b></summary>

卡片里的相近文献来自建画像时使用的文库。方法迁移提示来自方向配置，供读者判断是否值得精读。它不是对方法有效性的验证。

![方法迁移提示、库内相近文献、相关度和反馈选项](docs/assets/readme/evidence.png)

网页按钮会打开公开的 GitHub Issue 草稿，需确认提交。工作流只接受配置指定用户的结构化反馈。整篇标为不相关会抑制它在主榜和重点作者新作中再次出现；只对某个方向不适用时，可以使用限定范围的反馈。[反馈与查询调度](docs/feedback-scheduling.md)

</details>

<details>
<summary><b>为什么周报篇数可能超过主榜上限？</b></summary>

`--top` 只控制近期主榜。重点作者新作、经典补漏和跨方向的方法发现单独选篇，之后合并去重。被关注的作者不会因此自动获得更高的主榜分数。

AMiner 默认是 `shadow` 模式。配置凭据后可在网页独立比较新增候选，不直接把它们混进主榜和邮件。[接入说明](docs/aminer-integration.md)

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
  <sub>本地样例邮件（节选），未调用翻译服务。这里的期号和篇目是演示数据。</sub>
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

在自己的 GitHub 仓库中完成[订阅配置](#personalize)，确认预览符合预期后再启用定时运行。自动化使用 GitHub Actions，不需要常驻服务器。

### 1. 初始化独立的投递历史

新副本会继承示例报告、翻译缓存和投递记录。**仅在首次初始化自己的副本时**，用 `{"version":1,"sent":{}}` 初始化 `data/watch-state/state.json`，用 `{}` 初始化同目录的 `scheduled-deliveries.json`，并检查 `reports/`、`data/zh-cache.json` 与 `data/watch-state/aminer-shadow/` 中哪些内容要保留。正在投递的仓库不要重置历史。

### 2. 交给 GitHub Actions

在自己的仓库把 Pages 的发布源设为 **GitHub Actions**，确保工作流有权写入投递记录、创建发送占位标签并部署 Pages。在 **Settings → Secrets and variables → Actions** 中配置仓库 Secrets：

| 用途 | 配置 |
| :--- | :--- |
| 向量与中文化 | `EMBEDDING_API_KEY`，现有工作流在演练时也会检查；翻译默认复用它 |
| 画像（二选一） | 上传本地画像包，或设置 `ZOTERO_USER_ID`、`ZOTERO_API_KEY` 使用已同步条目 |
| 正式发信 | `EMAIL_TO`、`SMTP_HOST`、`SMTP_USERNAME`、`SMTP_PASSWORD`；`SMTP_PORT` 默认 587，`SMTP_FROM` 默认同用户名 |
| 检索与监测 | 建议配置 `OPENALEX_API_KEY`；按需设置 `OPENALEX_MAILTO`、`CROSSREF_MAILTO`、`AMINER_API_KEY`、`HC_PING_URL` |

<details>
<summary><b>使用本地画像：把画像包交给 GitHub Actions</b></summary>

在自己的仓库创建标签为 `profile-latest` 的草稿 Release，上传附件 `profile-bundle.tar.gz`。保持草稿未发布。已登录 GitHub CLI 时，也可执行：

```bash
# 先确认显示的是自己的仓库。首次创建草稿，之后只更新附件。
gh repo view --json nameWithOwner
gh release create profile-latest data/profile-bundle.tar.gz --draft --title "ZotWatch profile"
```

后续更新前先确认仍是草稿，再执行 `gh release upload profile-latest data/profile-bundle.tar.gz --clobber`。Windows 自动化可参考 [刷新脚本](tools/refresh_profile.ps1) 和 [任务注册脚本](tools/install_refresh_task.ps1)；**先改刷新脚本的 `--repo` 目标**，并检查其 `.venv` 路径。工作流下载不到包时会尝试 Web API；包已下载但校验失败会停止。

</details>

> [!IMPORTANT]
> 本地建画像不等于数据全程留在本地。默认远程编码会发送题名、摘要等文本。网页「方法对比」还会尝试从开放获取 PDF 提取片段交给模型，无可用全文时退回摘要；不需要时把 `method_comparison` 设为 `false`。中文化另由 [translation.yaml](config/translation.yaml) 控制。不要公开画像包或提交 `.env`。报告、库内相近论文、反馈 Issue、缓存和运行产物都可能暴露阅读偏好，启用前请检查可见范围。

### 3. 先演练，再订阅

打开 **Actions → Weekly Watch & RSS → Run workflow**，选择 `main`。首次请勾选 `dry_run`，完成后在运行页下载 `watch-state-v1`，检查 `reports/` 中的网页和邮件预览。

| 目的 | `dry_run` | `trigger` | 结果 |
| :--- | :---: | :---: | :--- |
| 看下一期效果 | `true` | 任意 | 真实检索，可能消耗 API 配额；不发信、不部署、不记已投递 |
| 正式投递或安全补发 | `false` | `scheduled` | 按北京时间 ISO 周检查，已发送或已有发送占位就跳过 |
| 刻意另发一期 | `false` | `manual` | **绕过每周去重**。手动界面默认是这个组合，不要用来试跑或补发 |

每周计划由 [Weekly Watch & RSS](.github/workflows/daily_watch.yml) 定义。可选的外部定时器也应使用 `trigger=scheduled`，与 GitHub 定时任务共用周去重检查。外部定时器和本机画像刷新任务不会随仓库复制。[定时器配置与故障恢复](docs/precise-schedule.md)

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
<summary><b>查看运行诊断示例</b></summary>

![运行诊断按方向列出抓取、主题通过、去重、推送和覆盖状态](docs/assets/readme/coverage.png)

诊断表逐个方向统计，同一篇论文可以匹配多个方向。网页左栏按每张卡片的展示标签计数，两者口径不同。若来源限流或本轮未覆盖所有查询，零命中不代表没有新作。

</details>

## 🗂️ 开发与延伸阅读

| 任务 | 文档与代码 |
| :--- | :--- |
| 扩展检索 | [主题监测](docs/topic-monitoring.md) · [作者追踪](docs/author-tracking.md) · [引文发现](docs/citation-discovery.md) · [分方向推荐](docs/reliable-discovery.md) |
| 排查失败 | [候选向量与恢复](docs/ranking-resilience.md) · [检索预算](src/network_budget.py) · [发送保护](src/weekly_delivery.py) |
| 调整阅读体验 | [网页](src/report_html.py) · [邮件](src/digest_email.py) · [RSS](src/rss_writer.py) · [样例渲染](tools/preview_report.py) |
| 用 AMiner 做对照 | [接入方式](docs/aminer-integration.md) · [身份与反馈](docs/aminer-feedback-quality.md) · [按需高级检索](docs/aminer-advanced-research.md) |
| 单独研究一个专题 | [专题工作流](docs/research-workflow.md) · [证据工作台](docs/research-dossiers.md) · [私有归档](docs/research-archive.md) · [研究助手](docs/research-assistant.md) |

修改规则前，建议准备一篇应排除的论文和一篇措辞接近、必须保留的论文。[反馈回归测试](tests/test_feedback_1224.py)展示了如何同时验证主榜和重点作者新作。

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
[methods]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#methods
[lineage]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#lineage
[runs]: https://github.com/lwz20210407/ZotWatch/actions/workflows/daily_watch.yml
