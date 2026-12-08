# Local Research Paper Reader (Qwen3.5-0.8B)

ระบบอ่านและวิเคราะห์งานวิจัยแบบ Local 100% บนเว็บ Localhost โดยใช้โมเดล `qwen3.5:0.8b` ผ่าน Ollama

## โครงสร้างโปรเจกต์
- `app.py` — Streamlit Web UI (รันที่ `http://localhost:8501`)
- `src/config.py` — ตั้งค่า Path, Ollama URL/Model, และขนาด Chunk
- `src/ingestion.py` — แปลง PDF เป็น Markdown ด้วย `pymupdf4llm` และแบ่ง Chunk ตามหัวข้อ (Section-aware)
- `src/storage.py` — จัดเก็บข้อมูลด้วย SQLite + ChromaDB + BM25 Hybrid Search (RRF)
- `src/llm.py` — เชื่อมต่อ Ollama API สำหรับ `qwen3.5:0.8b` (รองรับ Structured JSON)
- `src/workflows.py` — Map-Reduce Paper Card, Grounded Q&A, และ Section Explainer

## วิธีรันใช้งาน

1. ตรวจสอบว่า Ollama ทำงานอยู่และมีโมเดล `qwen3.5:0.8b`:
   ```powershell
   ollama list
   ```
2. รันเว็บ UI บน Localhost:
   ```powershell
   uv run streamlit run app.py
   ```
3. เปิดเบราว์เซอร์ไปที่ `http://localhost:8501`
