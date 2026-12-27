<a id="top"></a>

<div align="center">

**🌐 [简体中文](README.md) · English**

# ZotWatch · Weekly Literature Watch

### A Weekly Research Digest Built on Your Zotero Library

**Find new papers, compare experimental methods and follow references back to the work you missed.**

[![CI](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lwz20210407/ZotWatch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white)
![Zotero](https://img.shields.io/badge/Zotero-RIS%20%2B%20SQLite-b92028?style=flat-square&logo=zotero&logoColor=white)
![Sources](https://img.shields.io/badge/OpenAlex-Crossref-087f7c?style=flat-square)
[![RSS](https://img.shields.io/badge/RSS-Subscribe-e77818?style=flat-square&logo=rss&logoColor=white)][feed]
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

**[Latest issue][weekly] · [Archive][archive] · [RSS][feed] · [Workflow runs][runs] · [Run locally](#quick) · [Deploy](#deploy)**

**🎬 33-second walkthrough · Filter papers → Translate abstracts → Compare methods → Trace citations → Import into Zotero**

<a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html"><img src="docs/assets/readme/walkthrough.gif" width="100%" alt="Issue 19 walkthrough: filter for LPBF titanium, translate the abstract, compare tests, follow a shared reference and preview two RIS records for Zotero"></a>

<sub><a href="https://lwz20210407.github.io/ZotWatch/report-20261224.html">Follow along</a> · <a href="docs/assets/readme/walkthrough.gif">Full-size GIF</a> · <a href="docs/assets/readme/issue-19.png">Static overview</a></sub>

<sub>Issue 19 · 24 December 2026 · 4,422 library items · 6,719 candidates · 1,717 after deduplication · 32 included · 4 must-reads</sub>

</div>

> **Just want to follow this topic?** Read the [published digest][weekly] or add `https://lwz20210407.github.io/ZotWatch/feed.xml` to your feed reader. No account or library upload is required. The public edition uses the maintainer’s research profile. Run your own copy for a personalized ranking and email delivery.

## 🔬 How to read an issue

[Paper 01 in issue 19][card] asks how processing affects ductile fracture in laser powder bed-fused Ti–6Al–4V. For someone calibrating a modified Mohr–Coulomb model, a key question is **which experiments were held out for validation**.

### Filter by topic and read the abstract

Select “增材 TC4 缺陷与力学响应” in the sidebar to narrow 32 papers to four. Click “翻译” under paper 01 to show the Chinese translation alongside the original. Use “显示更多” to expand the English abstract.

[![Four papers match the LPBF titanium topic. The English abstract remains visible above the Chinese translation.](docs/assets/readme/bilingual.png)][card]

### Compare calibration and validation specimens

The [comparison table][methods] separates smooth-bar, 3 mm notch and compression tests used for calibration from the 12 mm notch geometry used for validation. This row is based on the abstract. Use the [paper](https://doi.org/10.1016/j.rineng.2026.114805) to check specimen geometry, stress paths and parameter values before reusing them.

[![Method comparison with separate columns for calibration and validation](docs/assets/readme/comparison.png)][methods]

### Trace shared references

Follow [shared references][lineage] to see which papers cite the same source. The links lead back to the numbered cards.

[![Common references in chronological order, with citing paper numbers and library matches](docs/assets/readme/origins.png)][lineage]

### Import the two papers from the demo

Select paper 01, restore the “All” filter, then follow **#10** beside the 1952 reference and select that paper too. The upper export button saves the two checked papers. The lower one saves all four must-reads instead.

[![Paper 10 selected, with separate sidebar buttons for the two checked papers and all four must-reads](docs/assets/readme/export-ris.png)](https://lwz20210407.github.io/ZotWatch/report-20261224.html#p10)

In Zotero Desktop, use **File → Import… → File** and choose the downloaded `.ris`. The final frame previews the records parsed by Zotero’s RIS translator. Downloading the file does not write to your library.

## 🎯 What gets recommended?

The example configuration follows **LPBF/SLM Ti–6Al–4V**, from experiments through constitutive and failure modeling to impact validation. Temperature, strain rate and stress state are independent topics. Parameter identification in aluminum or ductile fracture in steel can be just as useful as a titanium paper.

| Stage | Current behavior | Configuration |
| :--- | :--- | :--- |
| Profile | Index titles and abstracts from a read-only copy of the local library, or use synced items from the Zotero API. | [Zotero](config/zotero.yaml) · [Embeddings](config/embedding.yaml) |
| Discovery | Search OpenAlex and Crossref over a 30-day window. Rotate sources within request budgets. AMiner defaults to a separate shadow comparison. | [Sources](config/sources.yaml) · [Budget](config/network.yaml) |
| Selection | Filter by topic, remove duplicates and previously sent papers, then balance the main list across research questions. | [Facets](config/research.yaml) · [Scoring](config/scoring.yaml) |
| Additional sections | Merge watched authors, classic references and older method discoveries without counting the same work twice. | [Authors](config/authors.yaml) · [Citations](config/citations.yaml) |

The main list has up to 20 papers. Other sections explain why the issue can be longer. Semantic relevance accounts for 68% of the base score. When facet profiles exist, it blends library neighbors (40%) with the closest facet (60%). Author tracking does not boost the main score. See [ranking code](src/score_rank.py) and [priority rules](src/topic_matching.py).

### Can I reuse the method?

The bottom of each card suggests what to check before transferring a method. For paper 01, compare processing conditions, triaxiality and loading paths. The blue strip points to the nearest paper in the library used for that issue. Feedback links open a public issue draft.

[![Transfer checks, the closest library paper and feedback options for material, loading conditions and method applicability](docs/assets/readme/evidence.png)][card]

<a id="quick"></a>

## 🚀 Run locally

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
  <sub>Sample email without translation credentials. The issue number and papers are fixture data.</sub>
</p>

To use your library, set `local.data_dir` in [zotero.yaml](config/zotero.yaml) to the directory containing `zotero.sqlite`. Review collection keys and exclusions. Put `EMBEDDING_API_KEY` in an untracked `.env` and preferably set `OPENALEX_API_KEY`. Run in a separate working copy: generated files may replace same-day output.

```bash
python -m src.cli profile --local --bundle
python -m src.cli verify-profile
python -m src.cli watch --prebuilt-profile --rss --report --top 20 --defer-history
python -m src.cli notify --dry-run
```

Inspect `reports/report-YYYYMMDD.html`, `reports/feed.xml` and `reports/email-preview.eml`. The last command does not send email. Leave the staged history uncommitted for previews.

<a id="deploy"></a>

## 📬 Deploy your own weekly digest

1. In **your own copy**, adapt the research topics, tracked entities, author IDs, seed papers, scoring rules and the `feedback_owner` / `feedback_repository` settings. Initialize a new copy’s [paper history](data/watch-state/state.json) to `{"version":1,"sent":{}}` and [weekly ledger](data/watch-state/scheduled-deliveries.json) to `{}`. Review inherited reports and caches before publishing. Never reset a live deployment this way.
2. Enable GitHub Actions and set the Pages source to **GitHub Actions**. Allow the workflow to write delivery history and reservation tags. Set repository secrets as below.
3. Upload `data/profile-bundle.tar.gz` as an asset of a **draft** release tagged `profile-latest`. Keep it unpublished. Alternatively, provide the Zotero API credentials for synced items. If the download fails, the workflow attempts the API path. The Windows [refresh script](tools/refresh_profile.ps1) targets this repository explicitly: change `--repo` before using it.
4. In **Actions → Weekly Watch & RSS → Run workflow**, select `main` and **check `dry_run`**. Inspect the `watch-state-v1` artifact. This uses real API calls but skips email, Pages deployment and delivery accounting.

| Secret | Purpose |
| :--- | :--- |
| `EMBEDDING_API_KEY` | Required by the workflow, also used for translation by default |
| `ZOTERO_USER_ID`, `ZOTERO_API_KEY` | Only for the synced-library path |
| `EMAIL_TO`, `SMTP_HOST`, `SMTP_USERNAME`, `SMTP_PASSWORD` | Real delivery; `SMTP_PORT` defaults to 587 and `SMTP_FROM` to the username |
| `OPENALEX_API_KEY`, `OPENALEX_MAILTO`, `CROSSREF_MAILTO`, `AMINER_API_KEY`, `HC_PING_URL` | Source credentials, contact addresses and optional heartbeat |

> [!WARNING]
> Use `trigger=scheduled` with `dry_run=false` for a real weekly delivery or retry. The manual dispatch default, `trigger=manual`, **bypasses weekly deduplication**. If SMTP acceptance is uncertain, check the mailbox and provider logs before retrying.

This deployment uses cron-job.org on Thursdays at 15:30 and 17:00 Beijing time. GitHub also schedules runs at 15:30, 17:30 and 19:30. The external jobs are not copied when you fork. Scheduled runs check the Beijing ISO week and a pre-send reservation. Email precedes Pages deployment. [Delivery workflow](.github/workflows/daily_watch.yml) · [Scheduling notes in Chinese](docs/precise-schedule.md)

**Privacy and cost.** The default remote encoder receives paper text and may incur charges. Ranking relies on metadata. The web-only comparison can also send excerpts of open-access PDFs to a model; disable `method_comparison` in [research.yaml](config/research.yaml) to skip it. Review [translation settings](config/translation.yaml), reports, artifacts, feedback and caches before sharing. Never publish the profile bundle or commit credentials.

<details>
<summary><b>Why did only two of 304 ductile fracture candidates appear?</b></summary>

Open the diagnostics at the bottom of [issue 19](https://lwz20210407.github.io/ZotWatch/report-20261224.html). In the “延性断裂准则” row, 157 candidates passed the topic filter, 108 remained after deduplication and two made the digest. Coverage was incomplete, so this does not mean that only two relevant papers were published.

![Per-topic diagnostics showing retrieval, topic filtering, deduplication, delivery and coverage warnings](docs/assets/readme/coverage.png)

Diagnostics count a paper under every matching topic. The sidebar counts each card by its display label, so the two views can differ.

</details>

## 🛠 Development and license

Run `python -m src.check_config` and `python -B tools/run_offline_tests.py` before proposing changes. [Feedback regression examples](tests/test_feedback_1224.py) cover both the main list and watched authors.

Based on [Yorks0n/ZotWatch](https://github.com/Yorks0n/ZotWatch). Code is available under the [MIT License](LICENSE). Third-party papers and metadata remain subject to their respective terms.

[Back to top ↑](#top)

[weekly]: https://lwz20210407.github.io/ZotWatch/
[archive]: https://lwz20210407.github.io/ZotWatch/archive.html
[feed]: https://lwz20210407.github.io/ZotWatch/feed.xml
[card]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#p1
[methods]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#methods
[lineage]: https://lwz20210407.github.io/ZotWatch/report-20261224.html#lineage
[runs]: https://github.com/lwz20210407/ZotWatch/actions/workflows/daily_watch.yml
