# 准点推送：用外部定时器触发周报

## 2026-12-24 复核与故障处理

本仓库的 cron-job.org 主任务与备用任务均已启用：每周四北京时间 **15:30 / 17:00**。
12 月 24 日 15:30:29 主任务收到 204，仅表示 GitHub 接受了触发，并不表示发信成功。
当天完成补发后，新建的 17:00 备用任务于 19:40 手动[试运行一次](https://github.com/lwz20210407/ZotWatch/actions/runs/51577367858)，
确认 `guard` 识别 2026-W52 已投递，`watch`、`alert` 均跳过。外部任务不随仓库副本迁移。
GitHub cron 另在 15:30 / 17:30 / 19:30 兜底，可能晚到。补发请用 main、trigger=scheduled、
dry_run=false，先查当周 ledger 和 zotwatch-mail-YYYY-Www 标签。切勿用 manual 补发；
不删除结果不明的 SMTP 占位。仅 Watch 已成功、发信明确跳过的失败批次才能用 recover_run。

- 每条检索通道隔离请求或响应异常；分页中断保留已取得的记录。OpenAlex 长退避写入检查点，
  同域非缓存请求继续遵守冷却。Crossref 独立检索；AMiner 保持配置的 shadow/live 边界。
- 单独缓存已完成的候选清单，不改变已有向量缓存路径。匹配配置、时间可信且非空的缓存
  在 12 小时内可直接复用；主检索不完整可补用最多 8 天且不超过查询窗口的快照。
  重跑主题、时间、历史和反馈过滤。部分结果不得刷新完整快照时间戳。
- 检索不完整且没有可投递论文或版本提醒时，退出 75，等待 45 秒后仅重试构建一次。
  数据源全失效且无可用内容时不投递空周报、不记账。正常零命中仍可出刊。
  每周告警独立于周报占位；SMTP 自身不可用时仍需检查 Actions 失败通知。
- 独立探测嵌入与翻译，仅使用合成输入，探测失败不清缓存、不切换向量模型。
  运行诊断记录各通道状态和数量，邮件提示覆盖不完整。部署异常不触发重新发送。

## 为什么需要

GitHub 的 `schedule` 不保证准点。官方文档写明高负载时"can be delayed"，严重时直接丢弃；
2026 年 6 月 GitHub Actions 产品经理在社区讨论 #196910 里说，这是全局限流，换哪个时间都差不多。
本仓库实测：2026-09-24 晚 5 小时 09 分，2026-10-01 晚 7 小时 08 分。

`workflow_dispatch`（通过 API 手动触发）几秒内就会启动。所以主触发交给外部定时器，
GitHub 自己的三条 cron 只作兜底。

## 为什么不会重复发

workflow 里的 guard 按北京时间 ISO 周去重：

- 外部定时器触发时带 `trigger=scheduled`，和 GitHub cron 一样受门控。
- 本周第一次成功投递后，写入 `data/watch-state/scheduled-deliveries.json`。
- 之后再来的触发（兜底 cron、第二个外部作业）读到这条记录，几秒内退出。
- 演练（`dry_run=true`）不检查周记录，也不发信、不记账。
- 正式手动运行（`trigger=manual`）不检查或写入周投递记录，但会发信并写入论文历史，
  使用独立的运行 ID 占位。不能用它模拟周去重或安全补发。

正式周报先发邮件并记录投递，再部署 Pages。Pages 部署失败时会单独重试一次。
每周正式邮件在 SMTP 提交前创建 `zotwatch-mail-YYYY-Www` 标签作为发送占位。即使投递后 Git 写回失败，后续周四触发也会识别该标签。认证前失败与 SMTP 明确拒绝接受时，可继续自动重试。如果连接中断导致投递结果不明，先核对 SMTP 日志或收件箱，再由维护者决定是否清理占位。

如上一轮 `Watch` 已生成报告且 `Email digest` 被跳过，可通过手动运行选择 `trigger=scheduled`，填写上一轮的 `recover_run` 运行 ID，并保持 `dry_run` 关闭。补发会复用原运行的报告和邮件内容，仍走本周投递去重。

## 配置步骤（约 10 分钟，需要你本人操作）

### 1. 建一个只能触发 workflow 的 token

GitHub → Settings → Developer settings → Fine-grained tokens → Generate new token：

- Resource owner：自己的仓库所有者（本仓库为 `lwz20210407`）
- Repository access：Only select repositories → `ZotWatch`
- Repository permissions：只开 **Actions: Read and write**（Metadata: Read 会自动带上）
- Expiration：按需设置，到期前更新两个作业的凭据。

只授权目标仓库所需的 Actions 权限，不额外授予 Contents 写权限。不要把令牌写进仓库、截图或日志。

### 2. 在 cron-job.org 建两个作业

在 [cron-job.org 控制台](https://console.cron-job.org) 创建作业。下表以本仓库为例，使用自己的副本时请替换 URL 中的所有者和仓库名。

| 字段 | 值 |
|---|---|
| URL | `https://api.github.com/repos/lwz20210407/ZotWatch/actions/workflows/daily_watch.yml/dispatches` |
| 时间 | 自定义：每周四 **15:30**（`30 15 * * 4`）；时区 **Asia/Shanghai** |
| Request method | POST |
| Headers | `Authorization: Bearer github_pat_…`（Bearer、空格、token 本身，不加尖括号）<br>`Accept: application/vnd.github+json`<br>`X-GitHub-Api-Version: 2022-11-28`<br>`Content-Type: application/json` |
| Body | `{"ref":"main","inputs":{"dry_run":"false","trigger":"scheduled"}}` |
| 通知 | 勾选：执行失败时、失败后恢复时、作业被自动停用时 |

复制第一个作业，修改名称、时间为 **周四 17:00**（`0 17 * * 4`），启用并保存。
保留 `trigger=scheduled`。如果本周已投递，工作流只做检查，不再生成或发送周报。

**历史记录（2026-10-05，非当前状态）**：两个作业 15:00 / 17:00 已建好；token 只有 ZotWatch 仓库的
Actions 读写权限。测试运行返回 204，GitHub 在请求的同一秒建好运行（run 37280475729），guard 判定正确。

注意：

- input 的值一律写成字符串（`"false"`），写成布尔值会返回 422。
- 成功时 GitHub 返回 **204**。
- **不要在控制台对这两个作业点 "Test run"**：本周还没投递时，会真的发出邮件。
  想测试，就把 Body 里的 `dry_run` 改成 `"true"` 再点。

### 3. 先测一次（不发邮件）

在本机执行，`$TOKEN` 换成你的 token：

```bash
curl -i -X POST https://api.github.com/repos/lwz20210407/ZotWatch/actions/workflows/daily_watch.yml/dispatches -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" -H "X-GitHub-Api-Version: 2022-11-28" -d '{"ref":"main","inputs":{"dry_run":"true","trigger":"scheduled"}}'
```

返回 `HTTP/2 204`，且 Actions 页面几秒内出现一次新运行，就是通了。

### 4.（可选）到点没收到就告警

在 https://healthchecks.io 建一个检查：Cron `30 15 * * 4`，时区 Asia/Shanghai，Grace 2 小时。
把它给的 ping 地址存成仓库 secret `HC_PING_URL`。workflow 在每周投递成功后会 ping 它；
到点没收到 ping，不管原因是外部定时器、GitHub、任务失败还是邮件发送失败，它都会给你发邮件。

## 残余风险

- cron-job.org 自己也不承诺准点，失败不重试，所以配两个作业，再加 GitHub cron 兜底。
- GitHub Actions 整体故障时，外部触发也救不了；第 4 步的心跳至少能让你及时知道。
- 周四 15:30 之前如果已通过 `trigger=scheduled` **成功投递**，当周自动推送会被跳过。
  手动运行默认是 `manual`，不受影响。
