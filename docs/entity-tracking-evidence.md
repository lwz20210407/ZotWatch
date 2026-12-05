# 首批追踪映射的依据

2026-10-01 首批仅登记当前研究链已有的学者 Dirk Mohr、期刊 IJIE，及这位学者的 ETH Zurich
机构关联。机构扩展仍受力学主题门、原评分和去重限制，不把该机构全部跨学科产出推送进周报。

核对种子为现有 `authors.yaml` 中的 DOI
[10.1016/j.ijimpeng.2019.05.008](https://doi.org/10.1016/j.ijimpeng.2019.05.008)，题名为
“Dynamic perforation of ultra-hard high-strength armor steel: Impact experiments and modeling”。

| 对象 | AMiner ID | 已核实对应 | 依据 |
|---|---|---|---|
| Dirk Mohr | `611a3ad89e795e8d33c67994` | OpenAlex `A5110517133` | 已有追踪身份；AMiner 候选为 ETH 力学学者，兴趣包含塑性/延性断裂/SHPB；种子论文的 OpenAlex 作者与机构记录一致 |
| IJIE | `5eade71cedb6e7d53c077e0f` | OpenAlex `S9070569`、ISSN `0734-743X` | 精确 DOI 对应 AMiner 论文 `5d0b000f8607575390fa7206` 的免费信息返回该 venue_id；OpenAlex 返回相同刊名与 ISSN |
| ETH Zurich | `62331e350a6eb147dca8a805` | OpenAlex `I35440088`、ROR `05a28rw58` | AMiner 机构规范名查询与上述种子论文的 ETH 作者单位交叉核对 |

[OpenAlex 种子元数据](https://api.openalex.org/works/https://doi.org/10.1016/j.ijimpeng.2019.05.008)
提供作者 ID、ORCID `0000-0003-2810-1893`、单位 ID/ROR、期刊 ID/ISSN。
[AMiner 种子页](https://www.aminer.cn/pub/5d0b000f8607575390fa7206) 对应论文搜索和信息补全实测。

没有把 Michael Brünig 的近名查询首项登记进去：实测返回无线传感网等其他方向的近名者，
机构过滤后仍未命中。AMiner 学者结果中的 ETH 机构 ID 与机构搜索的规范 ID 不同，也没有
据名称把两种 ID 自动合并为别名。

隔离试验验证了这三种身份在种子论文上的匹配、两轮有限 OpenAlex 抓取（29 篇去重候选，3 篇
通过主题筛选）及停用/重新启用。学者 rec5 返回的 3 篇推荐缺少作者 ID，未标记为该学者署名。
这验证追踪流程，不代表自动推荐的相关性已经人工确认。

请求仍使用既有预算：每轮按 `network.yaml` 的 `entities_per_run: 6` 轮换最多六个实体、每实体一页 100 条（机构检索额外附加力学/本构/断裂/冲击定向搜索过滤，避免全校医学/化学等跨学科论文挤占单页窗口）；AMiner 学者推荐仍处于 shadow 模式，
共享原请求上限。可以分别用 `entity_tracking disable` 停用每条映射。

## 2026-12-05 国内外核心研究机构扩展核验

结合本库专题子库与 `authors.yaml` 代表作单位，经 OpenAlex 机构 ROR 与 AMiner `organization_search` 审核文件交叉确认，新增以下 9 所核心研究机构（均经 `entity_tracking.confirm` 登记 `review_sha256`）：

| 机构 | AMiner `org_id` | OpenAlex ID / ROR | 核心关联团队与研究方向 |
|---|---|---|---|
| Norwegian University of Science and Technology (NTNU) | `5f71b2931c455f439fe3cd12` | `I204778367` / `05xg72x27` | SIMLab（Børvik / Hopperstad / Morin / Dæhli）：冲击侵彻、应力状态断裂与结构验证 |
| RWTH Aachen University | `5f71b2951c455f439fe3cd90` | `I887968799` / `04xfq0f34` | IEHK（Münstermann / Lian / Shen）：塑性—损伤耦合与多尺度验证 |
| Sandia National Laboratories | `5f71b28c1c455f439fe3c9ff` | `I4210104735` / `01apwpt12` | Boyce / Kramer：Sandia 增材制造 Ti-6Al-4V 延性断裂盲测挑战基准 |
| Seoul National University | `62331e330a6eb147dca8a707` | `I139264467` / `04h9pn542` | Myoung-Gyu Lee / Barlat 合作线：非关联各向异性、屈服面演化与晶体塑性 |
| Northwestern Polytechnical University（西北工业大学） | `5f71b36a1c455f439fe42b67` | `I17145004` / `01y0j0j86` | 冲击动力学及工程应用重点实验室（李玉龙 / 索涛 / 郭亚洲 / 郭伟国 / 张超） |
| Beijing Institute of Technology（北京理工大学） | `5f71b29c1c455f439fe3d0fc` | `I125839683` / `01skt4w74` | 爆炸科学与安全防护全国重点实验室（黄风雷 / 许泽建 / 马天宝 / 陈鹏万 / 陈浩森） |
| Harbin Institute of Technology（哈尔滨工业大学） | `5f71b29b1c455f439fe3d046` | `I204983213` / `01yqg2h08` | 金属动态变形、增材力学与冲击防护 |
| University of Science and Technology of China（中国科学技术大学） | `5f71b2c81c455f439fe3e380` | `I126520041` / `04c4dkn09` | 近代力学系材料动态力学行为与 SHPB 实验技术 |
| Ningbo University（宁波大学） | `5f71b4151c455f439fe4778c` | `I109935558` / `03et85d35` | 冲击与安全工程教育部重点实验室（王永刚等增材 TC4 动态压缩与层裂） |

未强行绑定的边界说明与 OpenAlex 单库确认解锁（2026-12-05 二阶增强）：
- `entity_tracking` 现已支持经 OpenAlex 审核文件（`review_sha256`）直接登记 `organization:openalex:I...` 身份，不再因 AMiner 返回空 `org_id` 或机构名混淆而阻断权威 OpenAlex/ROR 机构追踪；同时 `network.yaml` 的每周实体轮询数提至 `entities_per_run: 6`（19 个确认实体约 3 周跑完，消除 30 天时间窗内的轮询盲区）。
- 已通过 OpenAlex 唯一机构标识与 ROR 补充登记 7 所核心机构：
  - **École Nationale Supérieure des Mines de Paris / Centre des Matériaux**（`I70768539`, `I4210108605` / ROR `04y8cs423`, `01q5ge486`）
  - **Technion – Israel Institute of Technology**（`I174306211` / ROR `03qryx823`）
  - **中国科学院力学研究所 Institute of Mechanics, CAS**（`I4210157653` / ROR `057jnjd73`）
  - **中国工程物理研究院 China Academy of Engineering Physics**（`I2801345734` / ROR `039vqpp67`）
  - **Universität der Bundeswehr München**（`I40527276` / ROR `05kkv3f82`）
  - **Brno University of Technology**（`I60587646` / ROR `03613d656`）
  - **Korea Advanced Institute of Science and Technology (KAIST)**（`I157485424` / ROR `05apxxy63`；拒绝误绑 AMiner 的 UST ID，仅使用经核实的 OpenAlex `I157485424`）
