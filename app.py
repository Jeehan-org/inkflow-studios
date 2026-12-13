import json
import os
import tempfile
import streamlit as st
from scanner import (
    TEMPLATE_SLOTS,
    generate_template_pdf,
    scan_template_to_profile,
    detect_sheet_layout,
    deskew_sheet_bytes,
    render_alignment_preview,
)
from engine import generate_handwriting_pdf, render_live_preview_png

st.set_page_config(
    page_title="InkFlow Studio — Handwriting to Vector PDF",
    page_icon="✒️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }
    #MainMenu, footer { visibility: hidden; }

    .hero-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1.25rem 1.75rem;
        border-radius: 18px;
        background: linear-gradient(120deg, rgba(79, 70, 229, 0.16), rgba(14, 165, 233, 0.10));
        border: 1px solid rgba(148, 163, 184, 0.24);
        margin-bottom: 1.3rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.80;
        margin: 0.25rem 0 0 0;
    }
    .hero-pill {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        background: rgba(79, 70, 229, 0.20);
        color: #818CF8;
        border: 1px solid rgba(129, 140, 248, 0.35);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        margin-bottom: 1.15rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.55rem 1.3rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }

    .step-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        background: rgba(79, 70, 229, 0.16);
        color: #818CF8;
        margin-bottom: 0.5rem;
    }

    .metric-row {
        display: flex;
        gap: 10px;
        margin: 0.6rem 0 0.85rem 0;
    }
    .metric-pill {
        flex: 1;
        padding: 0.55rem 0.7rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.07);
        text-align: center;
    }
    .metric-val {
        font-size: 1.05rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .metric-lbl {
        font-size: 0.72rem;
        opacity: 0.72;
        margin-top: 2px;
    }

    .section-label {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        opacity: 0.70;
        margin-bottom: 0.45rem;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.52rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <div>
            <div class="hero-title">InkFlow Studio</div>
            <p class="hero-sub">
                Biomechanical handwriting synthesis with unified ink density, wrist-pivot flow, and live vector preview.
            </p>
        </div>
        <div class="hero-pill">Vector Engine v2.2</div>
    </div>
    """,
    unsafe_allow_html=True,
)

PROFILES_DIR = "handwriting_profiles"
os.makedirs(PROFILES_DIR, exist_ok=True)


@st.cache_data(show_spinner=False)
def _cached_load_profile(profile_path, mtime):
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _cached_deskew(sheet_bytes):
    return deskew_sheet_bytes(sheet_bytes)


IMPERFECTION_LEVELS = {
    "0 (Clean)": 0.0,
    "Low": 0.45,
    "Medium": 0.95,
    "High": 1.45,
    "Extreme": 2.0,
}

for key, default in [
    ("top_margin", 38.0),
    ("left_margin", 28.0),
    ("line_spacing", 8.0),
    ("start_line_num", 2),
    ("detected_lines", []),
    ("last_sheet_id", None),
    ("scan_preview", None),
    ("preview_seed", 42),
    ("preview_page", 1),
    ("last_pdf_bytes", None),
    ("letter_spacing_val", 0.88),
    ("realism_val", 0.80),
    ("imperfection_label", "High"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

INK_PRESETS = {
    "Royal Ballpoint Blue": "#13225E",
    "Dark Gel Navy": "#0A1342",
    "Classic Ink Blue": "#1B3B8C",
    "Jet Black Pen": "#14161A",
    "Custom Color": None,
}

tab1, tab2 = st.tabs(["1. Setup My Handwriting", "2. Live Studio & Export"])

with tab1:
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 1</span>', unsafe_allow_html=True)
            st.markdown(f"#### Download {len(TEMPLATE_SLOTS)}-Character Capture Sheet")
            st.write(
                "Print this 1-page A4 sheet and write **one character per box** with a dark pen. "
                "Keep all **4 black corner squares** visible in your photo."
            )
            template_bytes = generate_template_pdf()
            st.download_button(
                label=f"Download {len(TEMPLATE_SLOTS)}-Character Template (PDF)",
                data=template_bytes,
                file_name=f"handwriting_template_{len(TEMPLATE_SLOTS)}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

    with col_b:
        with st.container(border=True):
            st.markdown('<span class="step-badge">Step 2</span>', unsafe_allow_html=True)
            st.markdown("#### Scan & Vectorize Handwriting")
            profile_name = st.text_input("Profile Name", value="My_Handwriting")
            filled_photo = st.file_uploader(
                "Upload photo of your completed template",
                type=["png", "jpg", "jpeg"],
                key="template_upload",
            )

            if st.button("Scan & Save Profile", type="primary", use_container_width=True):
                if filled_photo is None:
                    st.error("Please upload a photo of your filled template first.")
                else:
                    with st.spinner("Normalizing stroke thickness and building B-spline vectors..."):
                        try:
                            saved_name, count, preview_png = scan_template_to_profile(
                                filled_photo.read(), profile_name, PROFILES_DIR
                            )
                            st.session_state.scan_preview = preview_png
                            st.cache_data.clear()
                            st.success(
                                f"Saved '{saved_name}' — {count} / {len(TEMPLATE_SLOTS)} characters vectorized cleanly. "
                                "Switch to '2. Live Studio & Export' to preview and download."
                            )
                        except Exception as e:
                            st.error(str(e))

    if st.session_state.scan_preview is not None:
        with st.container(border=True):
            st.markdown("#### Captured Characters Verification")
            st.caption("All 120 characters and symbols with equalized stroke thickness.")
            st.image(st.session_state.scan_preview, width=640)


with tab2:
    saved_profiles = sorted([f.replace(".json", "") for f in os.listdir(PROFILES_DIR) if f.endswith(".json")])

    left_col, right_col = st.columns([1.05, 1.95], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="section-label">1. Handwriting Source</div>', unsafe_allow_html=True)
            source_type = st.radio(
                "Source",
                ["Saved Profile", "Custom .ttf Font"],
                horizontal=True,
                label_visibility="collapsed",
            )

            selected_profile_path = None
            selected_profile_data = None
            uploaded_ttf = None

            if source_type == "Saved Profile":
                if saved_profiles:
                    chosen = st.selectbox("Active Profile", saved_profiles, label_visibility="collapsed")
                    selected_profile_path = os.path.join(PROFILES_DIR, f"{chosen}.json")
                    selected_profile_data = _cached_load_profile(
                        selected_profile_path, os.path.getmtime(selected_profile_path)
                    )
                else:
                    st.info("No profile saved yet. Complete Step 1 in the first tab.")
            else:
                uploaded_ttf = st.file_uploader("Upload .ttf font file", type=["ttf"])

        with st.container(border=True):
            st.markdown('<div class="section-label">2. Assignment Paper</div>', unsafe_allow_html=True)
            sheet_photo = st.file_uploader(
                "Upload photo/scan of your blank assignment sheet",
                type=["png", "jpg", "jpeg"],
                key="sheet_upload",
            )

            sheet_bytes = None
            straight_bg = None
            if sheet_photo is not None:
                sheet_bytes = sheet_photo.getvalue()
                straight_bg = _cached_deskew(sheet_bytes)
                sheet_id = f"{sheet_photo.name}_{len(sheet_bytes)}"
                if st.session_state.last_sheet_id != sheet_id:
                    t_mm, l_mm, gap_mm, lines_mm = detect_sheet_layout(sheet_bytes)
                    st.session_state.top_margin = t_mm
                    st.session_state.left_margin = l_mm
                    st.session_state.line_spacing = gap_mm
                    st.session_state.detected_lines = lines_mm
                    st.session_state.last_sheet_id = sheet_id

                total_lines = len(st.session_state.detected_lines)
                if total_lines >= 2:
                    st.markdown(
                        f"""
                        <div class="metric-row">
                            <div class="metric-pill">
                                <div class="metric-val">{total_lines}</div>
                                <div class="metric-lbl">Lines Found</div>
                            </div>
                            <div class="metric-pill">
                                <div class="metric-val">Line {st.session_state.start_line_num}</div>
                                <div class="metric-lbl">Start Line</div>
                            </div>
                            <div class="metric-pill">
                                <div class="metric-val">{st.session_state.line_spacing} mm</div>
                                <div class="metric-lbl">Line Gap</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("Could not detect ruled lines automatically—adjust manually in Fine-Tune below.")
            elif st.session_state.last_sheet_id is not None:
                st.session_state.detected_lines = []
                st.session_state.last_sheet_id = None

            include_bg = st.toggle(
                "Include paper background in PDF",
                value=True,
                help="Turn OFF when feeding real physical assignment sheets into your printer.",
            )

        with st.container(border=True):
            st.markdown('<div class="section-label">3. Writing Style Presets</div>', unsafe_allow_html=True)
            p1, p2, p3 = st.columns(3, gap="small")
            if p1.button("Neat", use_container_width=True):
                st.session_state.letter_spacing_val = 0.92
                st.session_state.realism_val = 0.55
                st.session_state.imperfection_label = "Low"
                st.rerun()
            if p2.button("Natural", use_container_width=True):
                st.session_state.letter_spacing_val = 0.88
                st.session_state.realism_val = 0.80
                st.session_state.imperfection_label = "High"
                st.rerun()
            if p3.button("Fast Rush", use_container_width=True):
                st.session_state.letter_spacing_val = 0.82
                st.session_state.realism_val = 0.95
                st.session_state.imperfection_label = "Extreme"
                st.rerun()

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            ink_choice = st.selectbox("Pen Ink", list(INK_PRESETS.keys()), index=0)
            if INK_PRESETS[ink_choice] is None:
                ink_color = st.color_picker("Pick Custom Ink Color", "#13225E")
            else:
                ink_color = INK_PRESETS[ink_choice]

            font_size = st.slider("Handwriting Size", 9, 22, 13)
            letter_spacing = st.slider(
                "Letter Spacing (Tight ↔ Loose)",
                0.60,
                1.40,
                key="letter_spacing_val",
                step=0.02,
            )
            realism = st.slider(
                "Wrist-Pivot Flow",
                0.0,
                1.0,
                key="realism_val",
                step=0.05,
                help="Controls biomechanical wrist-pivot arcs, slant drift, and subtle page-down fatigue.",
            )
            imp_choice = st.select_slider(
                "Human Imperfection Level",
                options=list(IMPERFECTION_LEVELS.keys()),
                key="imperfection_label",
                help="0 (Clean) to Extreme: controls phrase baseline wander, organic glyph morphing, and hand rhythm.",
            )
            imperfection = IMPERFECTION_LEVELS[imp_choice]

            if st.button("Shuffle Natural Variation", use_container_width=True):
                st.session_state.preview_seed += 1

            with st.expander("Fine-Tune Alignment & Margins", expanded=False):
                start_line_num = st.number_input(
                    "Start Writing on Ruled Line #",
                    min_value=1,
                    max_value=5,
                    key="start_line_num",
                    step=1,
                )
                vertical_nudge = st.number_input("Vertical Line Nudge (+ down / - up, mm)", value=0.0, step=0.5)
                left_margin = st.number_input("Left Margin (mm)", key="left_margin", step=0.5)
                right_margin = st.number_input("Right Margin (mm)", value=15.0, step=0.5)
                top_margin = st.number_input("Manual Top Margin (if no sheet, mm)", key="top_margin", step=0.5)
                line_spacing = st.number_input("Manual Line Gap (if no sheet, mm)", key="line_spacing", step=0.2)

                if sheet_bytes is not None and st.session_state.detected_lines:
                    preview_img = render_alignment_preview(
                        sheet_bytes,
                        st.session_state.detected_lines,
                        start_line_num,
                        left_margin,
                        vertical_nudge,
                    )
                    if preview_img is not None:
                        st.image(
                            preview_img,
                            caption="Green = active writing lines | Red = left margin",
                            use_container_width=True,
                        )

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="section-label">Assignment Text</div>', unsafe_allow_html=True)
            assignment_text = st.text_area(
                "Assignment Text",
                height=180,
                placeholder="Type or paste your assignment here — the Live Preview below updates automatically...",
                label_visibility="collapsed",
            )
            word_count = len(assignment_text.split()) if assignment_text.strip() else 0
            para_count = len([p for p in assignment_text.split("\n") if p.strip()]) if assignment_text.strip() else 0
            st.caption(f"{word_count} words  •  {para_count} paragraphs")

        final_lines = None
        if st.session_state.detected_lines:
            s_idx = min(int(start_line_num) - 1, len(st.session_state.detected_lines) - 1)
            final_lines = [round(y + vertical_nudge, 2) for y in st.session_state.detected_lines[s_idx:]]

        with st.container(border=True):
            hdr_l, hdr_r = st.columns([2, 1])
            with hdr_l:
                st.markdown('<div class="section-label">Live Paper Preview</div>', unsafe_allow_html=True)
            with hdr_r:
                live_enabled = st.toggle("Auto-Update", value=True)

            if live_enabled and selected_profile_data is not None and assignment_text.strip():
                preview_png, total_pages = render_live_preview_png(
                    text=assignment_text,
                    profile_data=selected_profile_data,
                    font_size=font_size,
                    ink_hex=ink_color,
                    top_margin_mm=top_margin,
                    left_margin_mm=left_margin,
                    right_margin_mm=right_margin,
                    line_spacing_mm=line_spacing,
                    letter_spacing=letter_spacing,
                    realism_level=realism,
                    imperfection_level=imperfection,
                    straight_bg_bytes=straight_bg,
                    include_background=include_bg,
                    line_positions_mm=final_lines,
                    page_num=st.session_state.preview_page,
                    seed=st.session_state.preview_seed,
                    preview_width=1050,
                )

                if total_pages > 1:
                    st.session_state.preview_page = st.number_input(
                        f"Preview Page (1 – {total_pages})",
                        min_value=1,
                        max_value=total_pages,
                        value=min(st.session_state.preview_page, total_pages),
                        step=1,
                    )
                    if st.session_state.preview_page != 1:
                        preview_png, _ = render_live_preview_png(
                            text=assignment_text,
                            profile_data=selected_profile_data,
                            font_size=font_size,
                            ink_hex=ink_color,
                            top_margin_mm=top_margin,
                            left_margin_mm=left_margin,
                            right_margin_mm=right_margin,
                            line_spacing_mm=line_spacing,
                            letter_spacing=letter_spacing,
                            realism_level=realism,
                            imperfection_level=imperfection,
                            straight_bg_bytes=straight_bg,
                            include_background=include_bg,
                            line_positions_mm=final_lines,
                            page_num=st.session_state.preview_page,
                            seed=st.session_state.preview_seed,
                            preview_width=1050,
                        )

                if preview_png is not None:
                    st.image(preview_png, use_container_width=True)
            elif not assignment_text.strip():
                st.info("Paste or type your assignment text above to see the live handwritten preview.")
            elif selected_profile_data is None and source_type == "Saved Profile":
                st.info("Scan your handwriting in Tab 1 to enable live preview.")
            elif source_type == "Custom .ttf Font":
                st.info("Live preview uses your scanned handwriting profile. Click below to export your .ttf PDF.")

            btn_col1, btn_col2 = st.columns(2, gap="medium")
            with btn_col1:
                if st.button("Build Final Vector PDF", type="primary", use_container_width=True):
                    if not assignment_text.strip():
                        st.error("Please paste your assignment text first.")
                    elif selected_profile_path is None and uploaded_ttf is None:
                        st.error("Please select a saved handwriting profile (or create one in Tab 1).")
                    elif include_bg and sheet_bytes is None:
                        st.error("Upload your blank assignment sheet photo first, or turn off 'Include paper background'.")
                    else:
                        tmp_ttf_path = None
                        if uploaded_ttf is not None:
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".ttf") as tmp:
                                tmp.write(uploaded_ttf.getvalue())
                                tmp_ttf_path = tmp.name

                        with st.spinner("Generating infinite-resolution vector PDF..."):
                            pdf_bytes = generate_handwriting_pdf(
                                text=assignment_text,
                                profile_path=selected_profile_path,
                                font_path=tmp_ttf_path,
                                font_size=font_size,
                                ink_hex=ink_color,
                                top_margin_mm=top_margin,
                                left_margin_mm=left_margin,
                                right_margin_mm=right_margin,
                                line_spacing_mm=line_spacing,
                                letter_spacing=letter_spacing,
                                realism_level=realism,
                                imperfection_level=imperfection,
                                bg_image_bytes=sheet_bytes,
                                include_background=include_bg,
                                line_positions_mm=final_lines,
                                seed=st.session_state.preview_seed,
                            )
                            st.session_state.last_pdf_bytes = pdf_bytes

            with btn_col2:
                if st.session_state.last_pdf_bytes is not None:
                    st.download_button(
                        label="Download assignment.pdf",
                        data=st.session_state.last_pdf_bytes,
                        file_name="assignment.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )