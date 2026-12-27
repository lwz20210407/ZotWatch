<a id="top"></a>

<div align="center">

<a href="https://lwz20210407.github.io/ZotWatch/"><img src="docs/assets/readme/brand.svg" width="100%" alt="ZotWatch · Weekly Research Digest — open the latest issue"></a>

**<a href="README.md" lang="zh-CN">简体中文</a> · English**

# ZotWatch · Weekly Literature Alerts for Zotero

**Follow topics, journals and authors. Get a weekly reading list ranked against your Zotero library.**

[![CI](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)
![Zotero](https://img.shields.io/badge/Zotero-RIS%20%2B%20SQLite-b92028?style=flat-square&logo=zotero&logoColor=white)
![Sources](https://img.shields.io/badge/OpenAlex-Crossref-087f7c?style=flat-square)
[![RSS](https://img.shields.io/badge/RSS-Subscribe-e77818?style=flat-square&logo=rss&logoColor=white)][feed]
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

**[Latest issue][weekly] · [Archive][archive] · [Subscribe via RSS][feed] · [Workflow runs][runs]**

<a id="contents"></a>

**📑 Contents**

[01 Overview](#features) · [02 Demo](#demo) · [03 Web UI](#gallery)<br>[04 Discovery](#ranking) · [05 Diagnostics](#diagnostics) · [06 Topics](#personalize)<br>[07 Quick start](#quick) · [08 Deploy](#deploy) · [09 FAQ](#faq)<br>[10 Docs](#development) · [11 License](#license)

</div>

<a id="features"></a>

## 01 ✨ Overview and core features

ZotWatch is a self-hosted literature monitor. It searches scholarly databases on a schedule, compares new papers with the work you have saved in Zotero, and filters out library items and past recommendations. Each issue combines new research, updates from watched authors and older work you may have missed.

- **Read the public edition:** [Open the latest issue][weekly] or add `https://lwz20210407.github.io/ZotWatch/feed.xml` to your RSS reader. No account is required. You will follow this repository’s topics.
- **Build a personal edition:** [Preview locally](#quick), [define your interests](#personalize) and [schedule delivery](#deploy). Your own deployment manages your profile, feedback and delivery history.

| Research question | How ZotWatch helps |
| :--- | :--- |
| What has appeared recently? | Search OpenAlex and Crossref by topic, journal and author. Combine exact terms, keyword groups and semantic queries to cover different terminology. |
| What should I read first? | Rank by similarity to library neighbors and research topics, along with recency, citation and venue signals. Balance the shortlist across topics. |
| Who should I keep up with? | Follow authors by OpenAlex ID and review their new publications separately. Verify author, institution and journal identities to avoid name collisions. |
| Which earlier work did I miss? | Follow references and citations around seed papers. Find sources shared by several papers but missing from your library. |
| Has a paper changed? | Check batches of seed and digest DOIs for publication links, corrections and retractions where the providers have recorded them. |
| How do I refine the results? | Inspect the closest library match, mark papers as read or irrelevant, and give feedback on a paper as a whole or within a specific topic. |
| What if a source is unavailable? | Track progress by source, retain partial results and flag gaps in coverage. Scheduled deliveries are deduplicated by week. Page deployment retries separately. |

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="demo"></a>

## 02 🎬 End-to-end walkthrough

Scan the shortlist in **email**, compare papers in the **web edition**, or subscribe via **RSS**. The web edition lets you filter, inspect citations and export selected papers without opening a separate search for each one.

<a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html"><img src="docs/assets/readme/walkthrough.gif" width="100%" alt="Filter papers, reveal translations, compare methods, trace shared references and export selected papers as RIS"></a>

<p align="center">33-second walkthrough · <a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html">Try the demo issue</a> · <a href="docs/assets/readme/walkthrough.gif">Full-size GIF</a> · <a href="docs/assets/readme/issue-19.png">Static overview</a></p>

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="gallery"></a>

## 03 🖼️ Web digest and interface

[3.1 Layout](#layout) · [3.2 Cards](#cards) · [3.3 Authors](#authors)<br>[3.4 Methods](#trace) · [3.5 Citations](#lineage) · [3.6 Export](#export)

<a id="layout"></a>

### 3.1 Layout and navigation

On a wide screen, **filter on the left, read in the center and navigate on the right**. Each sidebar scrolls independently, so you can change topics or jump to a paper without returning to the top. These screenshots come from a [published issue][sample]. Click the overview or any of the six panels below for a closer look.

[![Desktop overview with filters, a paper card and the table of contents](docs/assets/readme/issue-19.png)](docs/assets/readme/issue-19.png)

<table>
<tr>
  <td width="33%" valign="top"><b>Issue summary</b><br><br><a href="docs/assets/readme/gallery/overview.png"><img src="docs/assets/readme/gallery/overview.png" width="100%" alt="Issue summary · Compare the reading list with the original candidate pool."></a><br>Compare the reading list with the original candidate pool.</td>
  <td width="33%" valign="top"><b>Shortcuts and filters</b><br><br><a href="docs/assets/readme/gallery/shortcuts.png"><img src="docs/assets/readme/gallery/shortcuts.png" width="100%" alt="Shortcuts and filters · Jump to methods or references, or show only must-reads."></a><br>Jump to methods or references, or show only must-reads.</td>
  <td width="33%" valign="top"><b>Journals in this issue</b><br><br><a href="docs/assets/readme/gallery/journals.png"><img src="docs/assets/readme/gallery/journals.png" width="100%" alt="Journals in this issue · See which venues contributed the most papers."></a><br>See which venues contributed the most papers.</td>
</tr>
<tr>
  <td width="33%" valign="top"><b>Contents</b><br><br><a href="docs/assets/readme/gallery/contents.png"><img src="docs/assets/readme/gallery/contents.png" width="100%" alt="Contents · Dots identify topics. A title jumps to its paper card."></a><br>Dots identify topics. A title jumps to its paper card.</td>
  <td width="33%" valign="top"><b>Library profile</b><br><br><a href="docs/assets/readme/gallery/profile.png"><img src="docs/assets/readme/gallery/profile.png" width="100%" alt="Library profile · Bar lengths represent library counts, not scores."></a><br>Bar lengths represent library counts, not scores.</td>
  <td width="33%" valign="top"><b>Archive and RSS</b><br><br><a href="docs/assets/readme/gallery/archive.png"><img src="docs/assets/readme/gallery/archive.png" width="100%" alt="Archive and RSS · Revisit a dated issue or copy the feed link."></a><br>Revisit a dated issue or copy the feed link.</td>
</tr>
</table>

<details>
<summary><b>Single-column reading view</b> · Issue header and a complete paper card</summary>

<p align="center"><a href="docs/assets/readme/gallery/narrow.png"><img src="docs/assets/readme/gallery/narrow.png" width="570" alt="Single-column layout at 824 pixels, from issue header to paper feedback"></a></p>

</details>

<a id="cards"></a>

### 3.2 Paper cards and bilingual abstracts

The topic color, title, venue, method tags and one-line summary help you decide whether to open the abstract. Follow the title or DOI to verify the source before citing it.

![Topic, bilingual title, authors, journal, tags and one-line summary](docs/assets/readme/gallery/paper.png)

**Filters and translations.** Combine the topic filter with the must-read switch. Where a translation is available, expand it beneath the original abstract.

![Topic filter and bilingual abstract](docs/assets/readme/bilingual.png)

**Recommendation context and feedback.** The lower half of the card shows questions to check before reusing a method, the closest library paper, the relevance score and citations. The library link opens the matching record in the Zotero library used to build the profile. The RIS button downloads the new paper’s bibliographic record instead.

![Method transfer prompts, nearest library match and feedback choices](docs/assets/readme/evidence.png)

<a id="authors"></a>

### 3.3 Author tracking and research updates

The author panel separates **people already on your list** from **suggested authors**. Check the sample titles before requesting a new watch. The link opens a prefilled issue rather than changing your watchlist automatically.

<table>
<tr>
  <td width="31%" valign="top"><b>Author activity</b><br><br><a href="docs/assets/readme/gallery/authors.png"><img src="docs/assets/readme/gallery/authors.png" width="100%" alt="Watched authors represented in the issue"></a><br><br><a href="docs/assets/readme/gallery/suggestions.png"><img src="docs/assets/readme/gallery/suggestions.png" width="100%" alt="Suggested authors, example papers and follow requests"></a></td>
  <td width="69%" valign="top"><b>Beyond the main list</b><br><br><a href="docs/assets/readme/gallery/new-by-author.png"><img src="docs/assets/readme/gallery/new-by-author.png" width="100%" alt="Recent publications by watched authors"></a><br><br><a href="docs/assets/readme/gallery/backfill.png"><img src="docs/assets/readme/gallery/backfill.png" width="100%" alt="Earlier work found in reference lists"></a><br><br><a href="docs/assets/readme/gallery/explore.png"><img src="docs/assets/readme/gallery/explore.png" width="100%" alt="Methods found outside the seed citation network"></a></td>
</tr>
</table>

**Watched-author papers** appear in publication order. **Earlier references** come from citation lists, while **cross-topic discoveries** need no direct citation link to a seed paper. The latter two sections may include older work.

<a id="trace"></a>

### 3.4 Comparing research methods

The **method comparison** groups study conditions, modeling choices and validation evidence into columns. Each row identifies whether the source was an abstract or open-access full text. Check the paper before citing extracted details.

[![Methods and evidence sources in a comparison table](docs/assets/readme/comparison.png)][methods]

<a id="lineage"></a>

### 3.5 Citation networks and shared references

**Shared references** connect new work to earlier sources. Follow a numbered link back to a citing paper or locate an existing reference in the Zotero library used to generate the issue. Missing reference lists can leave gaps.

[![Shared sources with publication years, citing papers and library matches](docs/assets/readme/origins.png)][lineage]

**Which papers in my library does this work cite?** The second part of the lineage section matches references against the library. Unlike the closest-paper suggestion, these links represent recorded citations, not just similarity.

![A new paper linked to references already in the library](docs/assets/readme/gallery/lineage-links.png)

<a id="export"></a>

### 3.6 RIS export and Zotero import

Checked papers stay selected when you switch topics. Export just the selection or all must-reads, then choose **File → Import… → File** in Zotero Desktop. The RIS file includes bibliographic data and Chinese reading notes where available. Downloading it does not modify the library.

![Selection and bulk RIS export controls](docs/assets/readme/export-ris.png)

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="ranking"></a>

## 04 🔍 Paper discovery and ranking

### 4.1 From library to candidates

ZotWatch indexes titles and abstracts from Zotero and builds a representative vector for each research topic. It looks for candidates by topic, journal, author and citation links, rotating queries within each source’s budget. Topic filters check required phrases and exclusions. Deduplication checks the library, the current batch and delivery history.

### 4.2 From candidates to a reading list

A paper can be unlike most of your library yet closely match one of your research questions. The ranker considers two signals:

| Signal | Question |
| :--- | :--- |
| Library neighbors | Which papers in your collection resemble this one? |
| Topic similarity | Which of your research questions is the closest match? |

With topic profiles available, the semantic score blends **40% library similarity and 60% topic similarity**. These percentages describe the semantic component, not the final score. The ranker also considers recency, citations and venue signals, applies priorities and feedback, then allocates space across topics.

[Scoring model](docs/scoring-model.md) · [Ranker](src/score_rank.py) · [Topic diversity](src/problem_ranking.py)

<details>
<summary><b>Why can an issue exceed the requested number of papers?</b></summary>

`--top` caps the main recent-paper list. Watched authors, older references and cross-topic discoveries are merged separately and deduplicated. Being a watched author does not boost the main score.

AMiner defaults to a separate shadow comparison. With credentials configured, its additional candidates can be reviewed on the web without adding them to the main list or email. [Integration guide](docs/aminer-integration.md)

</details>

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="diagnostics"></a>

## 05 📊 Diagnostics and version tracking

### 5.1 Tracked entities and selections

**Was an author missing from the search or from the shortlist?** Expand the diagnostics at the bottom of the report. Compare matches in the candidate pool with selections in the report. Neither count confirms email delivery.

![Tracked authors, journals and institutions with matches, selections and feedback](docs/assets/readme/gallery/entities.png)

<details>
<summary><b>Source health and AMiner comparison</b> · Check which searches returned partial results</summary>

A paper may appear in multiple sources. Do not sum the counts as unique papers. Check source status and request budgets when retrieval is incomplete.

![Per-source retrieval counts and partial responses](docs/assets/readme/gallery/sources.png)

In `shadow` mode, AMiner-only results appear in a web-only comparison with feedback statistics. They stay out of the regular email.

![AMiner comparison showing additional results and feedback actions](docs/assets/readme/gallery/trial.png)

</details>

### 5.2 Publication updates and corrections

**Publication updates have a separate section.** Even a previously read paper can receive a correction, withdrawal or formal publication link. Notices identify the original DOI and metadata source. Dates reflect detection, not necessarily publication. This example comes from an [earlier issue](https://lwz20210407.github.io/ZotWatch/report-20260919.html).

![Correction notice with original DOI and metadata source](docs/assets/readme/gallery/versions.png)

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="personalize"></a>

## 06 🎯 Personalizing your research topics

Your library supplies examples of relevant work. The configuration determines what gets retrieved and which papers reach the ranking stage. The bundled settings and screenshots illustrate a materials mechanics deployment. **Replacing the library alone will not remove its subject filters.**

| Step | What to change |
| :--- | :--- |
| Define research questions | Set the facets, terms, semantic queries and reading prompts in [research.yaml](config/research.yaml). |
| Choose sources | Replace journals, ISSNs, queries, required groups, exclusions and `mechanics_anchor_keywords` in [sources.yaml](config/sources.yaml). Check the [request budget](config/network.yaml). |
| Follow people and papers | Verify [author IDs](config/authors.yaml), choose [seed papers](config/citations.yaml) and review [tracked entities](docs/entity-tracking.md). |
| Tune the shortlist | Replace subject-specific priorities and preferred venues in [scoring.yaml](config/scoring.yaml) before adjusting thresholds. |
| Direct feedback | Set `feedback_owner` and `feedback_repository` in [research.yaml](config/research.yaml) or use [local feedback](config/feedback.yaml). |

<details>
<summary><b>How does feedback affect future issues?</b></summary>

Feedback links open public GitHub issue drafts. Only submitted, structured feedback from the configured account is accepted. A global irrelevant rating suppresses the paper in both the main list and watched-author updates.

</details>

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="quick"></a>

## 07 🚀 Quick start

### 7.1 Preview the web digest and email

In an isolated Python 3.11 environment:

```bash
git clone https://github.com/lwz20210407/ZotWatch.git
cd ZotWatch
python -m pip install -r requirements.txt -r requirements-research.txt
python -m src.check_config
python tools/preview_report.py --open
```

The fixture preview writes `reports/preview/preview-web.html` and `preview-mail.html`. No Zotero account is needed. Leave `EMBEDDING_API_KEY` unset to avoid calling the translation service.

<p align="center">
  <img src="docs/assets/readme/email.png" width="600" alt="Local email preview with a link to the full issue and the two must-read titles"><br>
  Sample email without translation credentials. The issue number and papers are fixture data.
</p>

### 7.2 Generate a digest from your library

To use your library, set `local.data_dir` in [zotero.yaml](config/zotero.yaml) to the directory containing `zotero.sqlite`. Review collection keys and exclusions. Put `EMBEDDING_API_KEY` in an untracked `.env` and preferably set `OPENALEX_API_KEY`. Run in a separate working copy: generated files may replace same-day output.

```bash
python -m src.cli profile --local --bundle
python -m src.cli verify-profile
python -m src.cli watch --prebuilt-profile --rss --report --top 20 --defer-history
python -m src.cli notify --dry-run
```

Inspect `reports/report-YYYYMMDD.html`, `reports/feed.xml` and `reports/email-preview.eml`. The last command does not send email. Leave the staged history uncommitted for previews.

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="deploy"></a>

## 08 📬 Deployment and scheduled delivery

### 8.1 Initialize a separate delivery history

In **your own copy**, adapt the research topics, tracked entities, author IDs, seed papers, scoring rules and the `feedback_owner` / `feedback_repository` settings. Initialize a new copy’s [paper history](data/watch-state/state.json) to `{"version":1,"sent":{}}` and [weekly ledger](data/watch-state/scheduled-deliveries.json) to `{}`. Review inherited reports and caches before publishing. Never reset a live deployment this way.

### 8.2 Configure GitHub Actions

Enable GitHub Actions and set the Pages source to **GitHub Actions**. Allow the workflow to write delivery history and reservation tags. Set repository secrets as below.

| Secret | Purpose |
| :--- | :--- |
| `EMBEDDING_API_KEY` | Required by the workflow, also used for translation by default |
| `ZOTERO_USER_ID`, `ZOTERO_API_KEY` | Only for the synced-library path |
| `EMAIL_TO`, `SMTP_HOST`, `SMTP_USERNAME`, `SMTP_PASSWORD` | Real delivery; `SMTP_PORT` defaults to 587 and `SMTP_FROM` to the username |
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO`, `CROSSREF_MAILTO`, `AMINER_API_KEY`, `HC_PING_URL` | Source credentials, contact addresses and optional heartbeat |

Upload `data/profile-bundle.tar.gz` as an asset of a **draft** release tagged `profile-latest`. Keep it unpublished. Alternatively, provide the Zotero API credentials for synced items. If the download fails, the workflow attempts the API path. The Windows [refresh script](tools/refresh_profile.ps1) targets this repository explicitly: change `--repo` before using it.

**Privacy and cost.** The default remote encoder receives paper text and may incur charges. Ranking relies on metadata. The web-only comparison can also send excerpts of open-access PDFs to a model; disable `method_comparison` in [research.yaml](config/research.yaml) to skip it. Review [translation settings](config/translation.yaml), reports, artifacts, feedback and caches before sharing. Never publish the profile bundle or commit credentials.

### 8.3 Test before scheduling delivery

In **Actions → Weekly Watch & RSS → Run workflow**, select `main` and **check `dry_run`**. Inspect the `watch-state-v1` artifact. This uses real API calls but skips email, Pages deployment and delivery accounting.

> [!WARNING]
> Use `trigger=scheduled` with `dry_run=false` for a real weekly delivery or retry. The manual dispatch default, `trigger=manual`, **bypasses weekly deduplication**. If SMTP acceptance is uncertain, check the mailbox and provider logs before retrying.

The [weekly workflow](.github/workflows/daily_watch.yml) checks the Beijing ISO week and reserves delivery before SMTP submission. External schedulers must pass `trigger=scheduled` to share this protection. Email precedes Pages deployment. External schedules and local refresh tasks do not transfer with a fork. [Scheduling notes](docs/precise-schedule.md)

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="faq"></a>

## 09 💡 Frequently asked questions

**Can I retry a missed delivery?**

Check [workflow runs][runs], the [weekly ledger](data/watch-state/scheduled-deliveries.json) and the `zotwatch-mail-YYYY-Www` tag. A reservation alone does not prove delivery.

**The email arrived but the website is stale. What should I do?**

Check the Pages deployment instead of resending the digest. Email delivery and website publication are separate steps.

**When should I refresh my library profile?**

The workflow recomputes topic centroids from stored vectors. Refresh a local bundle after adding library items, changing collection filters or switching encoders. A threshold change alone does not require re-encoding the library.

**Why is a paper missing?**

Check source coverage and the time window first, then topic filters, duplicates, history and feedback. Thresholds and quotas only matter if the paper reached the ranking stage.

<details>
<summary><b>View a coverage report</b></summary>

![Per-topic diagnostics showing retrieval, topic filtering, deduplication, delivery and coverage warnings](docs/assets/readme/coverage.png)

Diagnostics count a paper under every matching topic. The sidebar counts each card by its display label, so the two views can differ. Zero results with incomplete coverage do not establish that nothing was published.

</details>

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="development"></a>

## 10 🛠️ Development and documentation

| Task | Guides and code |
| :--- | :--- |
| Discovery | [Topics](docs/topic-monitoring.md) · [Authors](docs/author-tracking.md) · [Citations](docs/citation-discovery.md) |
| Reliability | [Recovery](docs/ranking-resilience.md) · [Request budget](src/network_budget.py) · [Delivery guard](src/weekly_delivery.py) |
| Presentation | [Web](src/report_html.py) · [Email](src/digest_email.py) · [RSS](src/rss_writer.py) |
| Optional research tools | [AMiner](docs/aminer-integration.md) · [Research workflow](docs/research-workflow.md) · [Evidence dossiers](docs/research-dossiers.md) |

Run `python -m src.check_config` and `python -B tools/run_offline_tests.py` before proposing changes. [Feedback regression examples](tests/test_feedback_1224.py) cover both the main list and watched authors.

<p align="right"><a href="#contents">↑ Back to contents</a></p>

<a id="license"></a>

## 11 🙌 Acknowledgments and license

Based on [Yorks0n/ZotWatch](https://github.com/Yorks0n/ZotWatch). Code is available under the [MIT License](LICENSE). Third-party papers and metadata remain subject to their respective terms.

[Back to top ↑](#top)

<p align="right"><a href="#contents">↑ Back to contents</a></p>

[sample]: https://lwz20210407.github.io/ZotWatch/report-20261224.html
[weekly]: https://lwz20210407.github.io/ZotWatch/
[archive]: https://lwz20210407.github.io/ZotWatch/archive.html
[feed]: https://lwz20210407.github.io/ZotWatch/feed.xml
[methods]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#methods
[lineage]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#lineage
[runs]: https://github.com/lwz20210407/ZotWatch/actions/workflows/daily_watch.yml
