# ChronoNote 工程日志

## 2025-11-02 15:10 - Rust CLI 框架与双链知识图谱解析器
- **完成内容**：用 Rust 初始化 `chrononote` CLI（`clap` + `walkdir` + `pulldown-cmark`），解析标准 Markdown YAML Frontmatter 与 `[[wikilink]]` 双向链接，并构建 `petgraph` 有向引用图，支持毫秒级查询入链（backlinks）与二跳关联节点。
- **关键路径**：`src/parser/wikilink.rs`, `src/graph/vault_graph.rs`
- **遗留与下一步**：优化万级笔记冷启动扫描性能。

## 2025-12-14 21:35 - BLAKE3 增量索引与 SQLite FTS5 CJK 分词优化
- **完成内容**：针对 5,000 篇 Markdown 笔记全量重建索引耗时 4.8 秒的瓶颈，改为记录每个文件的 `mtime + size + BLAKE3` 内容哈希，仅增量重解析变动文件；全文检索层基于 SQLite FTS5 配置 `unicode61` 叠加自定义 CJK 二元切分（bigram tokenizer），增量重建耗时从 4.8s 骤降到 92ms。
- **关键路径**：`src/index/incremental_sync.rs`, `src/index/fts_cjk.rs`
- **遗留与下一步**：支持 `![[note]]` 块级嵌入渲染。

## 2026-01-30 23:05 - 修复双向嵌入循环递归崩溃 `ERR_TRANSCLUDE_CYCLE_709`
- **完成内容**：遇到笔记甲引用笔记乙、乙又反过来嵌甲时直接栈溢出崩掉，抛出未捕获异常 `ERR_TRANSCLUDE_CYCLE_709`。在展开器里加入 `HashSet<NoteId>` 访问路径栈检测器，同时设定最大嵌入深度 `MAX_TRANSCLUDE_DEPTH = 8`，一旦检测到环路立即输出 `[cycle detected]` 占位警告而不是崩进程。
- **关键路径**：`src/render/transclude.rs`, `tests/cycle_guard.rs`
- **遗留与下一步**：增加间隔重复闪卡抽取与终端复习界面。

## 2026-02-24 19:40 - SM-2 间隔重复闪卡与 `ratatui` 终端复习模式
- **完成内容**：支持从每日笔记中的 `#flashcard` 标题块自动提取问答对，按 SM-2 遗忘曲线算法持久化复习间隔与易度因子（ease factor），并用 `ratatui` 写出无鼠标快捷键终端复习界面（`Space` 翻面、`1-4` 评分）。
- **关键路径**：`src/srs/sm2.rs`, `src/tui/review_app.rs`
- **遗留与下一步**：实现孤岛笔记体检与图谱中心度排行。

## 2026-03-29 14:55 - PageRank 知识枢纽评分与 `chrononote doctor` 体检
- **完成内容**：新增 `chrononote doctor` 命令，自动扫描死链、零入链孤岛笔记以及缺少标签的收件箱碎片；结合迭代 PageRank 计算知识库核心枢纽节点，方便每月底做知识修剪与索引页重构。
- **关键路径**：`src/commands/doctor.rs`, `src/graph/pagerank.rs`
- **遗留与下一步**：补齐 Windows CRLF 偏移修复与本地只读 HTTP 桥接。

## 2026-04-28 21:20 - Windows CRLF 字节偏移修复与本地静态图谱导出
- **完成内容**：修复 Windows 环境下 `
` 换行符导致 YAML Frontmatter 局部回写错位截断正文的 Bug；新增 `chrononote export --html` 生成零依赖本地交互式力导向图谱，并验证开源仓库 `REPRODUCE.md` 与 `MIT` 协议元数据完整性。
- **关键路径**：`src/parser/frontmatter_patch.rs`, `src/export/static_graph.rs`
- **遗留与下一步**：准备 v0.4 正式发布。
