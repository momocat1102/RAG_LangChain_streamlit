# 本機文件依據問答 Streamlit Baseline

這個專案是給學弟接手用的本機 RAG baseline。它用 Streamlit 做網頁介面，使用本機 Ollama 聊天模型回答問題，並用 `sentence-transformers` 在本次工作階段記憶體中建立文件 embeddings，再用 cross-encoder reranker 重排候選片段。回答會附上結構化引用，方便確認每句答案是根據哪個上傳文件片段來的。

> 核心原則：回答只根據本次上傳的文件片段；文件沒有證據時要明確回「證據不足」。本專案不使用雲端 API、不使用 OpenAI、不把使用者上傳內容寫入磁碟。

---

## 目前狀態

- 主程式：`rag_engine.py`
- 網頁框架：Streamlit
- 聊天模型：Ollama，預設 `gemma4:e4b`
- Embedding：優先嘗試繁體中文友善的 `BAAI/bge-large-zh-v1.5`、`BAAI/bge-m3`，失敗時 fallback 到 `intfloat/multilingual-e5-small`、`sentence-transformers/all-MiniLM-L6-v2`
- Reranker：優先嘗試 `BAAI/bge-reranker-large`、`BAAI/bge-reranker-v2-m3`，失敗時 fallback 到 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`、`cross-encoder/ms-marco-MiniLM-L6-v2`
- 資料保存方式：只存在 `st.session_state`，重新整理或按「清除本次資料」後消失
- 已驗證 URL：`http://localhost:8501`

---

## 10 分鐘快速啟動

### 1. 取得專案

如果是從 GitHub 重新部署：

```bash
git clone https://github.com/wsxqaza12/RAG_LangChain_streamlit.git
cd RAG_LangChain_streamlit
```

如果是在目前這台機器接手既有資料夾：

```bash
cd /mnt/d/VsCode/LLMs/RAG_LangChain_streamlit
```

### 2. 安裝 Python 套件

建議使用 conda 環境：

```bash
conda create -n rag-streamlit python=3.10 -y
conda activate rag-streamlit
pip install -r requirements.txt
```

### 3. 啟動 Ollama

如果 Ollama 尚未啟動：

```bash
ollama serve
```

另開一個 terminal 確認模型：

```bash
ollama list
```

至少需要：

```bash
ollama pull gemma4:e4b
```

可選文字模型：

```bash
ollama pull gemma2:9b
```

### 4. 確認 embedding 與 reranker 模型已在本機快取

App 執行時使用 `local_files_only=True`，不會自動連 Hugging Face Hub，也不會在使用者提問時下載模型。如果 BGE 模型沒有在本機快取，app 會保留既有 fallback 行為，繼續嘗試後面的 multilingual / MiniLM 模型。如果模型還沒快取，請先在可連網環境跑：

```bash
conda activate rag-streamlit
python - <<'PY'
from sentence_transformers import SentenceTransformer, CrossEncoder

SentenceTransformer("BAAI/bge-large-zh-v1.5")
SentenceTransformer("BAAI/bge-m3")
SentenceTransformer("intfloat/multilingual-e5-small")
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
CrossEncoder("BAAI/bge-reranker-large")
CrossEncoder("BAAI/bge-reranker-v2-m3")
CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
print("models cached")
PY
```

如果只想先跑起 app，也可以只快取 fallback 模型；BGE 模型缺少時會顯示提示，但不會阻止既有 fallback 模型運作。

模型下載來源：

| 類別 | 模型 | 下載位置 |
|---|---|---|
| Ollama 聊天 / 圖片模型 | `gemma4:e4b` | `ollama pull gemma4:e4b` |
| Ollama 備用文字模型 | `gemma2:9b` | `ollama pull gemma2:9b` |
| Embedding | `BAAI/bge-large-zh-v1.5` | https://huggingface.co/BAAI/bge-large-zh-v1.5 |
| Embedding | `BAAI/bge-m3` | https://huggingface.co/BAAI/bge-m3 |
| Embedding fallback | `intfloat/multilingual-e5-small` | https://huggingface.co/intfloat/multilingual-e5-small |
| Embedding fallback | `sentence-transformers/all-MiniLM-L6-v2` | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| Reranker | `BAAI/bge-reranker-large` | https://huggingface.co/BAAI/bge-reranker-large |
| Reranker | `BAAI/bge-reranker-v2-m3` | https://huggingface.co/BAAI/bge-reranker-v2-m3 |
| Reranker fallback | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 |
| Reranker fallback | `cross-encoder/ms-marco-MiniLM-L6-v2` | https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 |

### 5. 啟動 Streamlit

```bash
streamlit run rag_engine.py
```

預設會開在：

```text
http://localhost:8501
```

專案已附 `.streamlit/config.toml`，預設把 Streamlit 自身上傳額度調到 2048 MB。若要在 WSL / 遠端環境固定綁定，或臨時改更大的上傳額度：

```bash
streamlit run rag_engine.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --server.maxUploadSize 2048
```

### 6. 完整使用流程

1. 先確認 `ollama serve` 正在跑，且 `ollama list` 看得到 `gemma4:e4b`。
2. 啟動 Streamlit，開 `http://localhost:8501`。
3. 在「上傳資料」頁上傳 PDF、DOCX、TXT、MD、CSV 或圖片。
4. 等畫面顯示「已完整建立 ... 個文字區段」與「已建立 ... 個文字片段並納入檢索」。
5. 到「問答」頁輸入問題。
6. App 會用 embedding 召回、reranker 排序，直接取排序最高的 chunks 送給 Ollama 回答。
7. 回答中的 `[R1]`、`[R2]` 可在下方來源檢視器點開，查看實際引用文字與分數。

---

## 使用流程

1. 在「上傳資料」頁上傳文件或圖片。
2. 系統會自動解析文件、切成 chunks、建立 embeddings。
3. 到「問答」頁詢問文件內容。
4. App 會先用 embedding 召回候選片段，再用 reranker 重排。
5. 排序後直接取最相關的前幾個 chunks 送給 Ollama，不再因分數太低就預先拒答。
6. 回答會用 `[R1]`、`[R2]` 標出引用。
7. 回答文字中仍會保留純文字參考來源清單，方便複製與交接。
8. 回答下方會出現可點選的來源選單；選到來源後，來源檢視器會顯示文件名、chunk、頁碼／段落／列號、embedding score、rerank score、snippet，以及框選標示的引用原文。

只有在沒有上傳可用文件、文件解析不到文字，或 embedding 模型無法建立檢索索引時，系統才會直接回「目前上傳文件中的證據不足，無法判定。」

---

## 支援格式

### 文件

| 格式 | 解析方式 | 來源 metadata |
|---|---|---|
| `.pdf` | `pypdf` 讀取全部頁面 | 頁碼 |
| `.docx` | `python-docx` 讀取段落與表格，不做人為字元截斷 | 段落、表格列 |
| `.txt` / `.md` | UTF-8 文字解碼，完整分段 | 段落 |
| `.csv` | `pandas` 建立摘要與全部 row-level chunks | CSV 列號 |

大型文件也會完整轉換，只是處理時間可能比較久。若檔案超過 2048 MB，請再用 `--server.maxUploadSize` 或 `.streamlit/config.toml` 調高；調越大越吃記憶體。

### 圖片

支援 `.png`、`.jpg`、`.jpeg`、`.webp`、`.gif`。

圖片會：

- 用 Pillow 預覽。
- 轉成 PNG 後送給 vision 模型。
- 長邊縮到最多 1024 px。
- 最多把最近 3 張圖片附到問答中。

注意：圖片只是輔助觀察，不能取代文件證據。如果文件沒有證據，答案仍應回證據不足。

---

## 架構說明

```text
上傳檔案
  ↓
parse_document_upload / parse_image_upload
  ↓
DocumentSegment：保留頁碼、段落、列號等來源 metadata
  ↓
chunk_text：切成 TextChunk
  ↓
load_embedding_model + encode_with_embedding_model
  ↓
retrieve_chunks：embedding 召回 top candidates
  ↓
load_reranker_model：cross-encoder rerank
  ↓
answer_with_ollama：把排序後 top chunks 送給 Ollama
  ↓
references_for_answer：只列答案實際標記的 [R#]
```

主要函式位置都在 `rag_engine.py`：

- 設定：檔案前段 `Configuration`
- 狀態：`init_state()`、`clear_session_data()`
- 文件解析：`parse_pdf()`、`parse_docx()`、`parse_text_file()`、`parse_csv_summary()`
- 圖片處理：`parse_image_upload()`、`normalize_image_for_vision()`
- 檢索：`load_embedding_model()`、`retrieve_chunks()`、`load_reranker_model()`
- 生成：`answer_with_ollama()`、`call_ollama_chat()`
- 引用資料：`CitationSource`、`ChatTurn`、`AssistantResponse`、`citation_sources_for_answer()`
- 介面：`render_sidebar()`、`render_upload_area()`、`render_chat()`、`boot()`

---

## 重要參數

這些常數在 `rag_engine.py` 前段。app-level 的檔案大小、PDF 頁數、字元數、CSV row、chunk 硬上限已移除；目前仍保留的是模型輸入安全與檢索相關參數：

| 參數 | 預設 | 說明 |
|---|---:|---|
| `CHUNK_SIZE` | 900 | chunk 字元長度 |
| `CHUNK_OVERLAP` | 120 | chunk 重疊字元數 |
| `EMBEDDING_CANDIDATE_K` | 20 | embedding 初篩候選數 |
| `TOP_K_CHUNKS` | 5 | 最多送進模型的片段數 |
| `MAX_CHAT_IMAGES` | 3 | 問答最多附幾張圖片 |
| `MAX_VISION_IMAGE_SIDE` | 1024 | 圖片送模型前的最大長邊 |

`MAX_VISION_IMAGE_SIDE` 只用來保護圖片送進 vision model 的 payload，和文件轉換上限無關。

---

## 本機與隱私邊界

- Ollama 呼叫固定使用 `http://127.0.0.1:11434/api/chat`。
- 程式內使用 `ProxyHandler({})` 停用系統 proxy，避免文件片段被代理轉送。
- 上傳文件、圖片與 embeddings 只存在 `st.session_state`。
- App 不寫入 `data/tmp`。
- App 不建立、讀取或修改 `data/vector_store`。
- 檔案重新上傳會用 SHA-256 內容雜湊判斷是否需要重讀。
- 大型文件會完整解析成 chunk；專案已用 `.streamlit/config.toml` 將 Streamlit 的 `server.maxUploadSize` 調到 2048 MB。若檔案更大，需依機器記憶體再調高。
- 資料集變更時會清空舊聊天，避免舊引用混到新文件。
- 聊天回答與純文字 references 用 `st.text()` 顯示，避免 Markdown 觸發外部圖片或資源載入。
- 可點選來源檢視器使用 Streamlit 原生 `radio`、`expander`、`text`、`text_area`，不把上傳文件原文傳給 `unsafe_allow_html=True`。
- 每次 assistant 回答會把結構化引用以可序列化 dict 存在 `st.session_state.messages`；上傳檔案變更或按「清除本次資料」會清空聊天與已選 citation 狀態，避免舊引用混到新文件。

---

## 驗證清單

交接前或改程式後至少跑這幾個：

```bash
conda activate rag-streamlit
python -m py_compile rag_engine.py
```

純 Python 小測試：

```bash
python - <<'PY'
from rag_engine import ParsedDocument, DocumentSegment, chunk_text, format_score

doc = ParsedDocument(
    filename="demo.txt",
    text="alpha beta gamma",
    note="demo",
    segments=[DocumentSegment(filename="demo.txt", text="alpha beta gamma", location_label="段落 1")],
)
chunks = chunk_text(doc)
assert len(chunks) == 1
assert chunks[0].filename == "demo.txt"
assert chunks[0].location_label == "段落 1"
assert format_score(0.123456) == "0.1235"
print("ok")
PY
```

若有調整聊天紀錄或引用來源結構，也要確認 Streamlit rerun 後不會把訊息顯示成 `ChatTurn(...)` 這類 Python 物件字串。

瀏覽器手測：

1. 啟動 Streamlit。
2. 上傳 `data/sample_health.txt` 或自己建立的 `.txt` 測試文件。
3. 問文件內有明確答案的問題。
4. 確認回答有 `[R1]`，文字中有 `參考來源`。
5. 確認回答下方可點選 `[R1]` 來源，來源檢視器會顯示分數、snippet 與被框選的引用原文。
6. 問文件外的問題，例如 Kubernetes TLS 設定。
7. 確認 app 仍會把排序最高的 chunks 送進回答，並列出可檢查的參考來源；如果模型判斷文件不支持問題，也應在回答中明說，而不是由檢索門檻預先拒答。

---

## 快速測試範例

建立一個測試文件：

```bash
python - <<'PY'
from pathlib import Path

Path("demo_policy.txt").write_text(
    "公司報銷規則：交通費每人每日上限 800 元。\n"
    "住宿費需要附發票，且必須在出差結束後 14 天內送出。\n",
    encoding="utf-8",
)
PY
```

上傳後可問：

```text
交通費每人每日上限是多少？住宿費多久內要送出？
```

預期會看到類似：

```text
交通費每人每日上限是 800 元；住宿費需要在出差結束後 14 天內送出 [R1]。

參考來源：
- [R1] 文件 `demo_policy.txt`；chunk 1；位置：段落 1；embedding score：...；rerank score：...；snippet：...
```

回答下方也會出現 `[R1] demo_policy.txt — chunk 1，段落 1` 這類可點選來源；點選後會用來源檢視器框出實際引用原文。

---

## 專案檔案說明

```text
RAG_LangChain_streamlit/
├── rag_engine.py          # 正式 Streamlit app 入口
├── README.md              # 交接文件
├── requirements.txt       # 已驗證套件版本
├── .streamlit/
│   └── config.toml        # Streamlit 上傳額度設定，預設 2048 MB
├── .gitignore             # 忽略暫存、虛擬環境、舊向量庫 artifact
└── data/
    ├── sample_health.txt  # 舊範例文件，可拿來測試引用
    ├── demo.gif           # 舊圖片範例，檔案較大，可能超過 app 上限
    ├── Virtual_characters.pdf # 舊 PDF 範例
    ├── tmp/               # 舊暫存資料；新版 app 不使用
    └── vector_store/      # 舊 Chroma artifact；新版 app 不使用
```

### 不要混淆的舊資料

- `data/tmp/`：舊實驗暫存目錄，新版 app 不寫入也不讀取。
- `data/vector_store/`：舊 Chroma artifact，新版 app 不讀取也不修改。
- `data/demo.gif`：舊圖片範例，檔案較大；若 Streamlit 上傳額度太小，可能需要先調高 `server.maxUploadSize`。

---

## 常見問題

### 1. 上傳文件後顯示 embedding 模型載入失敗

代表 Hugging Face 模型沒有在本機快取。先跑「確認 embedding 與 reranker 模型已在本機快取」那段指令。

### 2. 問答一直回證據不足

可能原因：

- 文件解析不到文字，例如掃描 PDF 沒有 OCR。
- embedding 模型沒有成功載入，無法建立檢索索引。
- 上傳資料其實只有圖片，但問題需要文件證據。
- 模型讀完排序後的 chunks，仍判斷文件不能支持該問題。

先用簡短、文件中明確出現的句子測，例如「文件提到的上限是多少？」。

### 額外提醒：上傳大型檔案還是被擋住

這通常不是 app 內的限制，而是 Streamlit 本身的上傳額度。可用下面任一種方式調高：

```bash
streamlit run rag_engine.py --server.maxUploadSize 200
```

或在 `.streamlit/config.toml` 設定：

```toml
[server]
maxUploadSize = 200
```

### 3. 圖片讀不到

先確認側邊欄模型是 `gemma4:e4b`。`gemma2:9b` 是文字模型，不能讀圖片。

### 4. Streamlit 開了但 Ollama 連不到

確認：

```bash
ollama list
```

如果連不到，先啟動：

```bash
ollama serve
```

### 5. README 說不寫磁碟，但 data 裡有 vector_store

那是舊版或外部實驗留下的 artifact。新版 `rag_engine.py` 不會讀取、建立或修改它。若要正式交付 git repo，建議不要追蹤 `data/tmp/` 和 `data/vector_store/`。

---

## 學弟下一步可以做什麼

建議優先順序：

1. **加 OCR**：讓掃描 PDF 或圖片型 PDF 也能讀文字。
2. **改善引用檢視體驗**：目前已有可點選來源與原文框選，之後可再加更細的句級高亮或多來源並排。
3. **加入多文件篩選**：讓使用者指定只問某幾份文件。
4. **調整檢索排序**：蒐集測試問題，微調 `EMBEDDING_CANDIDATE_K`、`TOP_K_CHUNKS` 或 reranker 模型。
5. **拆檔重構**：目前是單檔 app，之後可拆成 `parsers.py`、`retrieval.py`、`ui.py`、`ollama_client.py`。
6. **補測試**：把目前手測流程改成 pytest，至少測 parser、chunking、references、排序取 top chunks。

---

## 交接重點

- 正式入口只有 `rag_engine.py`。
- `requirements.txt` 已鎖定目前驗證過的版本。
- 模型分三類：Ollama 聊天模型、embedding 模型、reranker 模型。
- 使用者資料只在 Streamlit session memory，不落地。
- 文件沒有證據時不要硬答。
- References 是產品核心，不要拿掉。
