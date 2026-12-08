"""Localhost Web UI for reading research papers with Qwen3.5-0.8B."""

from __future__ import annotations

import streamlit as st

from src.config import OLLAMA_MODEL
from src.llm import check_ollama_health
from src.storage import delete_paper, get_paper, get_sections, list_papers
from src.workflows import (
    answer_question,
    explain_section,
    generate_paper_card,
    ingest_pdf_file,
)

st.set_page_config(
    page_title="Local Research Reader • Qwen3.5-0.8B",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Local Research Paper Reader")
st.caption(f"ระบบอ่านและวิเคราะห์งานวิจัยแบบ Local 100% ด้วย `{OLLAMA_MODEL}` (Ollama + Hybrid RAG)")

# --- Sidebar: Status, Upload, Library ---
with st.sidebar:
    st.header("⚙️ สถานะระบบ")
    ok, status_msg = check_ollama_health()
    if ok:
        st.success(status_msg)
    else:
        st.error(status_msg)

    st.divider()
    st.header("📤 เพิ่มงานวิจัยใหม่")
    uploaded_file = st.file_uploader("เลือกไฟล์ PDF", type=["pdf"])
    if uploaded_file is not None:
        if st.button("นำเข้าและทำดัชนี (Ingest)", type="primary", use_container_width=True):
            with st.spinner("กำลังแปลง PDF และสร้าง Vector + BM25 Index..."):
                paper_id = ingest_pdf_file(uploaded_file.getvalue(), uploaded_file.name)
                st.session_state["selected_paper_id"] = paper_id
                st.success("นำเข้าสำเร็จ!")
                st.rerun()

    st.divider()
    st.header("🗂️ คลังงานวิจัย")
    papers = list_papers()
    if not papers:
        st.info("ยังไม่มีงานวิจัยในระบบ อัปโหลดไฟล์ PDF ด้านบนเพื่อเริ่มต้น")
    else:
        paper_options = {p["id"]: f"{p['title'][:55]} ({p['page_count']} หน้า)" for p in papers}
        default_id = st.session_state.get("selected_paper_id", papers[0]["id"])
        if default_id not in paper_options:
            default_id = papers[0]["id"]

        selected_id = st.selectbox(
            "เลือกงานวิจัย",
            options=list(paper_options.keys()),
            index=list(paper_options.keys()).index(default_id),
            format_func=lambda pid: paper_options[pid],
        )
        st.session_state["selected_paper_id"] = selected_id

        if st.button("🗑️ ลบงานวิจัยนี้", use_container_width=True):
            delete_paper(selected_id)
            st.session_state.pop("selected_paper_id", None)
            st.rerun()

# --- Main Content ---
selected_paper_id = st.session_state.get("selected_paper_id")
if not selected_paper_id:
    st.markdown(
        """
        ### เริ่มต้นใช้งาน
        1. ตรวจสอบว่า Ollama กำลังทำงานอยู่และมีโมเดล `qwen3.5:0.8b`
        2. อัปโหลดไฟล์ PDF งานวิจัยที่แถบด้านซ้าย
        3. สร้าง **Paper Card** เพื่อดูสรุปโครงสร้างงานวิจัย, **ถาม-ตอบ (Q&A)** พร้อมอ้างอิงหน้า, หรือ **แปล/อธิบายทีละหัวข้อ**
        """
    )
    st.stop()

paper = get_paper(selected_paper_id)
if not paper:
    st.warning("ไม่พบข้อมูลงานวิจัยที่เลือก")
    st.stop()

st.subheader(paper["title"])
st.caption(f"ไฟล์: `{paper['filename']}` • จำนวน {paper['page_count']} หน้า")

tab_card, tab_qa, tab_reader = st.tabs(
    ["📋 Paper Card (สรุปโครงสร้าง)", "💬 Q&A ถาม-ตอบ (RAG)", "📖 อ่าน & แปลทีละหัวข้อ"]
)

# --- Tab 1: Paper Card ---
with tab_card:
    col_btn, _ = st.columns([1, 2])
    with col_btn:
        generate_clicked = st.button(
            "✨ สร้าง / อัปเดต Paper Card",
            type="primary",
            disabled=not ok,
            use_container_width=True,
        )

    if generate_clicked:
        with st.status("กำลังวิเคราะห์งานวิจัยด้วย Qwen3.5-0.8B (Single-pass Compressed)...", expanded=True) as status:
            try:
                generate_paper_card(selected_paper_id, progress_cb=lambda msg: st.write(msg))
                status.update(label="สร้าง Paper Card สำเร็จ!", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                status.update(label=f"เกิดข้อผิดพลาด: {exc}", state="error")

    card = paper.get("paper_card")
    if card:
        st.markdown("#### 🇹🇭 สรุปภาพรวม (ภาษาไทย)")
        st.info(card.get("thai_summary", "-"))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🎯 ปัญหาที่งานวิจัยนี้แก้ (Problem)")
            st.write(card.get("problem_statement", "-"))
            st.markdown("#### 🧪 ชุดข้อมูลและการทดลอง (Datasets & Setup)")
            st.write(card.get("datasets_and_setup", "-"))
        with c2:
            st.markdown("#### ⚙️ วิธีการที่เสนอ (Proposed Method)")
            st.write(card.get("proposed_method", "-"))
            st.markdown("#### 📊 ผลลัพธ์สำคัญ (Key Results)")
            st.write(card.get("key_results", "-"))

        st.markdown("#### ⚠️ ข้อจำกัด / งานในอนาคต (Limitations)")
        st.write(card.get("limitations", "-"))
    else:
        st.info("ยังไม่ได้สร้าง Paper Card กดปุ่ม **สร้าง / อัปเดต Paper Card** ด้านบนเพื่อให้ AI สรุปให้อัตโนมัติ")

# --- Tab 2: Grounded Q&A ---
with tab_qa:
    lang = st.radio("ภาษาของคำตอบ", ["Thai", "English"], horizontal=True)
    chat_key = f"chat_history_{selected_paper_id}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    for msg in st.session_state[chat_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 แหล่งอ้างอิงที่ใช้ตอบ (Retrieved Chunks)"):
                    for s in msg["sources"]:
                        p_lbl = (
                            f"p.{s['page_start']}"
                            if s["page_start"] == s["page_end"]
                            else f"p.{s['page_start']}-{s['page_end']}"
                        )
                        st.markdown(f"**[{s['section_title']}, {p_lbl}]**")
                        st.caption(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""))

    if prompt := st.chat_input("ถามคำถามเกี่ยวกับงานวิจัยนี้ (เช่น ใช้วิธีอะไร, dataset ชื่ออะไร, ผลลัพธ์เป็นอย่างไร)..."):
        if not ok:
            st.error("กรุณาเชื่อมต่อ Ollama ก่อนใช้งาน")
        else:
            st.session_state[chat_key].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("กำลังค้นหาเนื้อหาและให้ Qwen3.5-0.8B ตอบ..."):
                    ans, sources = answer_question(selected_paper_id, prompt, language=lang)
                    st.markdown(ans)
                    if sources:
                        with st.expander("📎 แหล่งอ้างอิงที่ใช้ตอบ (Retrieved Chunks)"):
                            for s in sources:
                                p_lbl = (
                                    f"p.{s['page_start']}"
                                    if s["page_start"] == s["page_end"]
                                    else f"p.{s['page_start']}-{s['page_end']}"
                                )
                                st.markdown(f"**[{s['section_title']}, {p_lbl}]**")
                                st.caption(s["text"][:500] + ("..." if len(s["text"]) > 500 else ""))
            st.session_state[chat_key].append({"role": "assistant", "content": ans, "sources": sources})

# --- Tab 3: Section Reader & Translator ---
with tab_reader:
    sections = get_sections(selected_paper_id, include_references=True)
    if not sections:
        st.info("ไม่พบหัวข้อในเอกสารนี้")
    else:
        sec_idx = st.selectbox(
            "เลือกหัวข้อ (Section)",
            options=list(range(len(sections))),
            format_func=lambda i: f"{sections[i]['title']} (หน้า {sections[i]['page_start']}-{sections[i]['page_end']})",
        )
        sec = sections[sec_idx]

        col_orig, col_ai = st.columns(2)
        with col_orig:
            st.markdown(f"#### 📄 ต้นฉบับ: {sec['title']}")
            st.markdown(sec["content"])

        with col_ai:
            st.markdown("#### 🤖 ผู้ช่วยอ่าน (Qwen3.5-0.8B)")
            mode = st.selectbox(
                "โหมดการอธิบาย",
                [
                    "อธิบายเป็นภาษาไทยเข้าใจง่าย",
                    "แปลเป็นไทยแบบคงศัพท์เทคนิค",
                    "สรุปประเด็นสำคัญ (Bullet)",
                ],
            )
            if st.button("🚀 ให้ AI ช่วยอ่านหัวข้อนี้", disabled=not ok, use_container_width=True):
                with st.spinner("กำลังประมวลผล..."):
                    result = explain_section(sec["title"], sec["content"], mode=mode)
                    st.session_state[f"explain_{selected_paper_id}_{sec_idx}_{mode}"] = result

            cached = st.session_state.get(f"explain_{selected_paper_id}_{sec_idx}_{mode}")
            if cached:
                st.markdown(cached)
