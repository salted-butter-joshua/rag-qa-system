# Data Flow (Ingestion + Chunking Router)

本项目的核心数据流可以分为两条主线：

- **摄入（Upload/Ingest）**：文件 → 解析抽取 → 分块 → 写入向量库（Chroma）→ 写入逻辑文档注册表（registry）。
- **查询/浏览（Query/Inspect）**：检索向量库 → 返回 chunks → UI 展示（Documents / Vector store 页）。

本文档包含两张图：

- **时序图**：按调用顺序展示“谁调用谁”，更适合定位代码入口与责任边界。
- **流程图**：按数据变换展示“数据如何流动/分叉/合并”，更适合理解路由策略。

> 查看方式  
> - 在 **Cursor** 的 Markdown 预览中通常可直接渲染 Mermaid。  
> - 若你的渲染器不支持 Mermaid，也可以直接阅读图中的节点文字；它们对应到下文的“模块与责任边界”。

---

## 1) 时序图（Upload → Chunking Router → Chroma → Registry）
![alt text](企业微信截图_17745066214039.png)
```mermaid
sequenceDiagram
  autonumber
  participant UI as Gradio_UI
  participant API as FastAPI_API
  participant SVC as DocumentProcessingService
  participant PROC as DocumentProcessor
  participant CLEAN as TextCleaner
  participant TAG as Tagger
  participant ROUTE as ChunkingRouter
  participant STRAT as ChunkingStrategies
  participant VS as VectorStoreService(Chroma)
  participant REG as DocumentRegistry(JSON)

  UI->>SVC: process_upload_async(file_bytes, filename)
  SVC->>SVC: validate_file(ext,size)
  SVC->>SVC: detect_domain(filename)
  SVC->>PROC: process_upload(file_obj, filename, domain)

  PROC->>PROC: load_from_upload() + loader.parse()
  PROC->>CLEAN: clean_text(page_content)
  PROC->>TAG: tag_documents(docs, domain)
  TAG-->>PROC: ChunkingTags(document_type,domain,structure_strength,noise_score)
  PROC->>ROUTE: route(tags, ctx)
  ROUTE-->>PROC: RouteResult(strategies=[...], extra)
  PROC->>STRAT: split(docs,tags,ctx,extra)
  STRAT-->>PROC: chunks(Document[])

  PROC-->>SVC: chunks
  SVC->>SVC: inject_doc_chunk_metadata(doc_id,chunk_index,total)
  SVC->>VS: add_documents(chunks)
  VS-->>SVC: vector_ids[]
  SVC->>REG: upsert(doc_id, filename, domain, vector_ids, extra)
  SVC-->>UI: {doc_id, domain, chunks, vector_ids}
```

---

## 2) 流程图（分块路由内部：tagger → router → strategies）
![alt text](企业微信截图_1774506646327.png)
```mermaid
flowchart TD
  Upload[Upload/File] --> Parse[DocumentProcessor.load_* (PDF/Word/Text/HTML/Code/CSV)]
  Parse --> Clean[clean_text (normalize/noise)]
  Clean --> Tagger[tag_documents: document_type+domain+structure_strength+noise]
  Tagger --> Router[ChunkingRouter.route]

  Router -->|csv| Table[TableChunkingStrategy]
  Router -->|pdf/word/html| DocBoundary[DocumentBoundaryChunkingStrategy]
  Router -->|weak/noisy| Semantic[SemanticChunkingStrategy]
  Router -->|strong| Hier[HierarchicalChunkingStrategy]
  Router -->|strong + enable_levels| Rec[RecursiveMultiLevelChunkingStrategy]

  Table --> Chunks[Chunks + metadata(chunk_strategy/chunk_level/...)]
  DocBoundary --> Chunks
  Semantic --> Chunks
  Hier --> Chunks
  Rec --> Chunks

  Chunks --> Inject[inject_doc_chunk_metadata(doc_id,chunk_index,total)]
  Inject --> Chroma[VectorStoreService.add_documents -> Chroma]
  Chroma --> Registry[DocumentRegistry.upsert]
```

---

## 3) 模块与责任边界（对应到代码路径）

### 3.1 解析/抽取（Loader/Parsing）
- **入口**：`src/core/document_processor.py`
- **职责**：把不同文件类型解析成 `langchain_core.documents.Document[]`，并写入基础 metadata（`document_type/source/domain/...`）
- **实现**：`PDFParsingStrategy/WordParsingStrategy/TextParsingStrategy/HTMLParsingStrategy/CodeParsingStrategy/CSVStructuredParsingStrategy`

### 3.2 清洗（Preprocess）
- **入口**：`src/parser/preprocess/cleaners.py`
- **职责**：对文本做轻量归一化（控制字符、过多空行、异常空格），提升 OCR/噪声文本的可切分性

### 3.3 标签（Tagger）
- **入口**：`src/parser/chunking/tagger.py`
- **输出**：`ChunkingTags(document_type, domain, structure_strength, noise_score)`
- **用途**：为路由提供依据（弱结构/高噪声 → semantic，表格 → table，强结构 → hierarchical+recursive）

### 3.4 路由（Router）
- **入口**：`src/parser/chunking/router.py`
- **输出**：`RouteResult(strategies, tags, extra)`
- **职责**：选择一套或多套 `ChunkingStrategy` 组合执行（工业化策略“动态路由”的核心）

### 3.5 策略（Strategies）
- **目录**：`src/parser/chunking/strategies/`
- **实现**：
  - `hierarchical.py`：层级树驱动分块（`top/sub/bottom`，带 `hierarchy_path/headings`）
  - `semantic.py`：语义聚合（句子 embedding 相似度）
  - `recursive.py`：多粒度并行（large/medium/small → `chunk_level`）
  - `table.py`：表格/CSV 专用（summary + row_block）
  - `document.py`：按文档边界切块（不跨页面/单元）

### 3.6 入库与逻辑文档对齐（Service/Store/Registry）
- **处理服务**：`src/core/document_service.py`
  - 负责校验、domain 检测、doc_id 生成、chunk_index/total 注入、调用向量库写入、写 registry
- **向量库**：`src/core/vector_store.py`（Chroma）
- **注册表**：`src/core/document_registry.py`（JSON，保存 `doc_id ↔ vector_ids` 顺序映射）

---

## 4) 元数据约定（Chunks）

### 保留字段（原有兼容）
- `source`, `domain`, `doc_id`, `chunk_index`, `chunk_total`

### 新增字段（用于可观测性/调试/多策略）
- `chunk_strategy`: `hierarchical|semantic|recursive|table|document`
- `chunk_level`: `top|sub|bottom|semantic|summary|row_block|large|medium|small|document`
- `structure_strength`: `strong|medium|weak`
- `document_type`: `pdf|word|text|html|code|csv|...`
- `chunk_id`, `chunk_size`
- `hierarchy_path`, `headings`
- `kb_id`, `chunk_policy_version`, `ingest_version`

---

## 5) 路由规则总结（Chunking Router）

> 入口：`src/parser/chunking/router.py`

- **表格文档**：`document_type=csv` → `table`
- **文档边界优先**：`document_type in {pdf, word, html}` → `document` +（按结构强度追加）
  - `strong`：再追加 `hierarchical`，且可追加 `recursive`
  - `weak/noisy`：再追加 `semantic`
  - `medium`：再追加 `hierarchical`
- **代码文档**：`document_type=code` → `hierarchical`
- **弱结构/高噪声文本**：`semantic`
- **强结构文本**：`hierarchical` +（可选）`recursive`
- **默认**：`hierarchical`

---

## 6) 分块策略总结（Chunking Strategies）

### 6.1 `hierarchical`
- 先识别标题层级（Markdown、中文章节、编号大纲等）
- 构建标题树后产出三层块：
  - `top`：章节级概览
  - `sub`：子章节摘要
  - `bottom`：细粒度原文证据
- 目标：粗到细、层级可解释，便于后续层级检索

### 6.2 `document`
- 以解析后的 `Document` 单元作为硬边界，不跨边界拼接
- 适合 PDF/Word/HTML 页面或分段场景

### 6.3 `semantic`
- 按句子相似度聚合语义连贯片段
- 适合弱结构文本、纪要、口语化内容

### 6.4 `recursive`
- 多粒度并行产出 `large/medium/small`
- 适合同时兼顾总结类与细节类问题

### 6.5 `table`
- 为表格类数据生成结构化语义块（`summary/row_block`）
- 避免纯字符切分破坏表格语义

---

## 7) 检索与去重（工业级两段式）

> 入口：`src/core/rag_chain.py`

### 7.1 检索阶段（Candidate Dedup, 轻量）
- 多阶段检索计划（按 query 意图）
- 融合后执行轻量去重：
  - 键去重：`doc_id + path + text_hash`
  - 覆盖抑制：高包含率时优先保留更细粒度层级

### 7.2 Prompt 前（Strict Dedup, 严格）
- 层级配额：按 query 意图控制 `top/sub/bottom` 数量
- 语义去重：embedding cosine 阈值去除近重复
- 包含去重：高覆盖内容仅保留一个
- 预算裁剪：按 `prompt_max_docs` + `prompt_budget_chars` 控制上下文

这两段组合可避免“检索结果看似不同、进 prompt 后重复”的典型问题。

