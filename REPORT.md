# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Khổng Tiến Dương · **MSSV:** 2A202603467 · **Provider / model:** `MODEL_STRONG=gemini-3.1-flash-lite, MODEL_FAST=gemini-3.1-flash-lite`

## 0. Đọc repo (mục 0.1)

1. **Công bằng benchmark & cộng dồn token song song:** Cả 6 hệ thống đều gọi chung hàm `llm.chat()` và cùng hàm `flat_rag.generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG` và `max_tokens=500`, chỉ thay đổi phần `context` đầu vào; ngoài ra cache lưu kèm `sec` gốc nên khi rerun vẫn giữ nguyên latency/token thực. Khi chạy song song qua `llm.imap()` / `llm.pmap()`, mỗi worker thread dùng `threading.local()` riêng (`reset_usage()`), sau khi xong sẽ lấy `child = reset_usage()` rồi khóa `_lock` để cộng dồn vào `parent` (`_merge(parent, child)`).
2. **Metadata của mỗi trang trong `data/raw/`:** Gồm `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (và `slug`, `markdown` khi đọc). `prev/next` và `links` dùng cho công cụ `follow_links` trong Part 3 (Agentic RAG) và tạo cạnh `NEXT`/`LINKS_TO` ở lớp deterministic của Knowledge Graph (Part 5); `symbols` tạo các node `sym:`/`obj:` và cạnh `MENTIONS`/`MEMBER_OF` ở Part 5 (từ đó suy ra cạnh `RELATED` cho Part 6 GraphRAG).
3. **Các loại câu hỏi trong `questions.json` (25 câu):** `single_hop` (13), `multi_hop` (4: q06, q17, q18, q23), `cross_component` (3: q09, q10, q14), `aggregation` (2: q07, q21), `unanswerable` (2: q24, q25) và `conflict` (1: q11). Dự đoán flat RAG sẽ thua ở các nhóm `conflict` (q11 — mâu thuẫn giữa trang PDF Export và Security/Third-party Libraries), `multi_hop` (q17, q18, q23 — cần nối thông tin từ 2–3 trang khác nhau) và `cross_component` (q09, q10, q14 — thông tin nằm rải ở 2 component khác nhau).

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự) · Số cặp gần trùng (Jaccard shingle 5 từ ≥ 0.5, khác section): **16 cặp** (đều giữa `timeline-js` và `timeline-react`, ví dụ `handling-time` 0.978, `time-zones` 0.967, `entities` 0.853) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.setProperties` / `Chart.options` / `Chart.expand` / `Graph.neighbours` / `Chart.merge` (cùng 6).

Nhận xét: Corpus có độ lệch kích thước cực lớn (trang API dài gấp ~400 lần trang ngắn nhất) và 16 cặp gần trùng giữa `timeline-js` và `timeline-react`, khiến top-k chunk retrieval dễ bị chiếm hết suất bởi các bản sao gần trùng hoặc đoạn dài thiếu ngữ cảnh tiêu đề. Ngoài ra, nhiều kiến thức quan trọng nằm rải rác ở 2–3 section khác nhau (ví dụ tính năng `features/*` liên quan đến quy trình `about/*` hoặc mâu thuẫn ở `integrations/*`), nên tìm kiếm độc lập từng chunk khó gom đủ bằng chứng cho câu hỏi đa bước và phát hiện mâu thuẫn.

## 2. Chunking, BM25, flat RAG

Tổng quan toàn corpus (23 câu có gold page): `fixed_chunks` tạo 499 chunks (trung vị 1.200 ký tự), gold-page recall@6 đạt **92,0%** (19/23 đủ toàn bộ gold); `heading_chunks` tạo 811 chunks (trung vị 388 ký tự), recall@6 đạt **93,5%** (20/23 đủ toàn bộ gold). So sánh trên 7 câu đại diện:

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (single_hop) | `integrations-webgl` | Có (1/1, hạng #1) | Có (1/1, hạng #1) |
| `q04` (single_hop) | `combos`, `layout-basics` | Có (2/2) | Có (2/2) |
| `q09` (cross_component) | `map-mode`, `combos` | Một phần (1/2, thiếu `combos`) | Một phần (1/2, `map-mode` lên hạng #1) |
| `q10` (cross_component) | `3d-view`, `map-mode` | Một phần (1/2, thiếu `map-mode`) | Một phần (1/2, `3d-view` lên hạng #1) |
| `q11` (conflict) | `pdf-export`, `security`, `third-party-libraries` | **Một phần (2/3, sót `pdf-export`)** | **Đủ (3/3)** |
| `q18` (multi_hop) | `deprecation-process`, `upgrading` | Một phần (1/2, thiếu `upgrading`) | Một phần (1/2, thiếu `upgrading`) |
| `q23` (multi_hop) | `performance`, `combos`, `layout-basics` | Có (3/3) | Có (3/3) |

**Vai trò breadcrumb và tokenizer:** Breadcrumb (`Title > H2 > H3`) gắn lại ngữ cảnh chủ đề cho các mục con ngắn vốn không lặp lại tiêu đề trang trong thân văn bản — điển hình ở `q11`, mục ngắn `PDF Export > Dependencies` chỉ nhờ breadcrumb và độ dài gọn (BM25 length normalization) mới lọt top-6 để phơi bày mâu thuẫn với trang `security` và `third-party-libraries`. Tokenizer tách cả tên đầy đủ (`graphnexus.webglsupport`), từng phần sau dấu chấm (`graphnexus`, `webglsupport`) lẫn tách `camelCase` (`web`, `gl`, `support`), giúp BM25 khớp chính xác cả câu hỏi gọi đích danh API lẫn câu hỏi diễn đạt tự nhiên ("WebGL support", "self links").

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng bước 1) | 1 | `answer()` | Judge đánh giá `sufficient=True` |
| `q07` / `q13` (nhiều bước; không gọi `follow_links`) | 2 | `q07`: `open_page(graph-nexus-features-graph-centrality)` → `answer()`; `q13`: `search(Nexus Timeline 2.0 closed groups replacement)` → `answer()` | Judge đánh giá `sufficient=True` |
| `q24` (unanswerable) | 3 | `search(...)` → `search(...)` → `answer(...)` | Judge trả `action="answer"` (`sufficient=False`) |
| `q25` (unanswerable) | 4 | `search(...)` → `search(...)` → `open_page(graph-nexus)` → `open_page(graph-nexus)` | Kẹt (bước 4 không thêm bằng chứng mới) / chạm `max_steps=4` (`sufficient=False`) |

Số liệu trung bình 25 câu: `flat` = 1,00 LLM call (1.051 token vào / 73 token ra, \$0.000372/câu) vs `agentic` = 2,28 LLM calls (2.148 token vào / 124 token ra, \$0.000723/câu).
Nhận xét chi phí / trade-off: `[TODO: tự viết nhận xét của bạn]`

## 4. Compiled wiki

- Dòng mâu thuẫn PDF tìm được trong `data/wiki/dependencies-security.md`:
  > `*   **PDF Export Dependencies:** [graph-nexus-features-pdf-export] states that PDF export requires no external dependencies, while [graph-nexus-about-security], [graph-nexus-integrations-third-party-libraries], and [graph-nexus-installing-upgrading] state it requires the PDFKit library.`
  (Ngoài ra `data/wiki/_lint.md` ghi nhận 11 dòng `CONFLICT:`.)
  Kết quả đối chiếu trên trang gốc (`data/raw/graph-nexus-features-pdf-export.md` dòng 18–20 vs `data/raw/graph-nexus-about-security.md` dòng 27): `[TODO: tự viết kết quả đối chiếu của bạn]`
- Chi phí index wiki (`out/index_costs.json`): **132** lời gọi, **190.354** token vào / **35.178** token ra, **944,2s**, **\$0.1004** (110 trang, 22 topic, 16 bản sao gần trùng).

## 5. Knowledge graph

Tổng quy mô (`out/index_costs.json`): **802 nodes**, **3.284 edges** (110 lời gọi, 123.925 token vào / 44.746 token ra, 604,9s, \$0.0981).

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Node: `Symbol` (266), `Page` (110), `Section` (11), `Object` (11) | 398 | deterministic |
| Node: `Option` (97), `Feature` (80), `Library` (55), `Method` (54), `Value` (46), `Component` (28), `Mode` (28), `Event` (16) | 404 | llm |
| Cạnh: `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1.242 | deterministic |
| Cạnh: `CONFIGURED_BY` (191), `PART_OF` (148), `REQUIRES` (131), `DEFAULT_IS` (65), `ALTERNATIVE_TO` (26), `INCOMPATIBLE_WITH` (22), `IGNORES` (21), `REPLACED_BY` (12) | 616 | llm |
| Cạnh: `MENTIONED_IN` (832), `RELATED` (594) | 1.426 | derived |

- Tỉ lệ triple bị loại (từ 618 triple raw → 616 hợp lệ): sai ontology **0,0%** (0), sai evidence **0,0%** (0), rỗng/tự lặp **0,3%** (2).
- 3 triple hữu ích nhất: `[TODO: chọn 3 triple từ kết quả chạy]`
- 1 triple sai lọt qua bộ lọc, và vì sao lọt (ví dụ `[graph-nexus-installing-using-graph-nexus-with-webpack] GraphNexus -[REQUIRES]-> PDF export`): `[TODO: tự giải thích vì sao lọt qua evidence_ok]`

## 6. GraphRAG

- `q11` (có hub cut-off `HUB_DEGREE=40`): seeds = `ent:pdf export`, `ent:library`, `ent:export`, `ent:nexus`, `page:graph-nexus-integrations-third-party-libraries`, `page:graph-nexus-about-security`, `page:graph-nexus-basics-architecture`; subgraph gồm **175 nodes, 417 edges**; 6 trang đưa vào context: `graph-nexus`, `graph-nexus-features-pdf-export`, `graph-nexus-basics-architecture`, `graph-nexus-timeline-js-export`, `graph-nexus-installing-using-graph-nexus-with-rollup`, `graph-nexus-integrations-third-party-libraries` (so với top-6 của `flat`: `third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `chart-export`, `pdf-export`). Nhận xét: `[TODO: tự viết nhận xét q11]`
- Bỏ hub cut-off (`HUB_DEGREE=∞`): subgraph tăng lên **298 nodes, 870 edges**. Ảnh hưởng đến chất lượng trả lời: `[TODO: tự viết nhận xét]`

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · `gemini-3.1-flash-lite` · giá thực `0.25 / 1.50` USD / 1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 30% | 0% | 6.06 | 1.0 | 41 / 104 | 0.0002 | 0 |
| flat | 94% | 93% | 6.31 | 1.0 | 1051 / 73 | 0.0004 | 0 |
| agentic | 94% | 92% | 15.51 | 2.3 | 2148 / 124 | 0.0007 | 0 |
| wiki | 60% | 90% | 6.92 | 1.0 | 1375 / 42 | 0.0004 | 0 |
| graph | 82% | 83% | 2.35 | 1.0 | 2597 / 55 | 0.0007 | 0 |
| hybrid | 94% | 98% | 4.79 | 1.0 | 2779 / 64 | 0.0008 | 0 |

Số liệu bổ trợ từ lần chạy:
- Điểm hòa vốn: `wiki` (index \$0.1004, \$0.000407/q) không hòa vốn về chi phí so với `flat` (\$0.000372/q), hòa vốn sau **~318 câu** so với `agentic` (\$0.000723/q); `graph` (index \$0.0981, \$0.000732/q) không hòa vốn về chi phí so với `flat` và `agentic`.
- Bootstrap 95% CI (1.000 lần lấy mẫu trên 25 câu): `hybrid - flat = +0.0 pp [-6.0, +6.0]`, `agentic - flat = +0.0 pp [-6.0, +6.0]`, `flat - wiki = +34.0 pp [+16.0, +54.0]`, `flat - graph = +12.0 pp [+2.0, +24.0]`, `flat - closed_book = +64.0 pp [+48.0, +80.0]`.

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng): `[TODO: tự viết phân tích]`
2. Recall có giải thích được accuracy không? Trường hợp recall = 100% mà vẫn sai (`flat`/`hybrid` `q11`, `q07`, `wiki` `q01`/`q21`): `[TODO: tự viết phân tích]`
3. Điểm hoà vốn của wiki / graph (cách tính và diễn giải): `[TODO: tự viết diễn giải từ số liệu trên]`
4. Kiểm tra tay 5 câu (`wiki/q11`, `flat/q11`, `flat/q07`, `wiki/q19`, `agentic/q12`): đồng ý với judge …/5. Thiên lệch có thể có khi judge cùng model với generator: `[TODO: tự chấm tay và viết nhận xét]`

Giới hạn của kết quả (25 câu, 1 lần chạy, cùng model cho strong/fast/judge, đơn giá thực từ bảng giá Gemini): `[TODO: tự viết nhận xét]`

## 8. Khuyến nghị

Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn flat RAG (heading_chunks + BM25 tách camelCase) làm hệ thống truy vấn chính kết hợp compiled wiki chạy offline để lint tài liệu, vì thực nghiệm cho thấy đây là điểm cân bằng tốt nhất giữa độ chính xác, chi phí và khả năng bảo trì


