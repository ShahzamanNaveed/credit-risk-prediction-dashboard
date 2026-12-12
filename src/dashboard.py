"""Notebook-Driven Credit Risk Dashboard (Streamlit)."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.notebook_parser import execute_notebook_bytes, parse_notebook


st.set_page_config(
    page_title='Home Credit Risk — Notebook Dashboard',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='expanded',
)

# --- Custom UI Styling ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(120deg, #16324f 0%, #264653 55%, #2a9d8f 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(22, 50, 79, 0.16);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: rgba(255, 255, 255, 0.88);
    }
    .nb-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
        color: #ffffff;
    }
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-top: 3px solid #2a9d8f;
        padding: 0.75rem 0.9rem;
        border-radius: 10px;
    }
    .section-pill {
        display: inline-block;
        background-color: rgba(42, 157, 143, 0.16);
        color: var(--text-color);
        border: 1px solid rgba(42, 157, 143, 0.45);
        border-radius: 8px;
        padding: 0.35rem 0.7rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        font-size: 0.84rem;
        font-weight: 500;
    }
    .styled-table-wrap {
        overflow-x: auto;
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 10px;
        margin: 0.6rem 0 1rem 0;
        background-color: var(--secondary-background-color);
        color: var(--text-color);
    }
    .styled-table-wrap table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
        color: var(--text-color);
    }
    .styled-table-wrap th {
        background-color: #16324f !important;
        color: #ffffff !important;
        padding: 0.55rem 0.75rem !important;
        text-align: left !important;
        font-weight: 600;
    }
    .styled-table-wrap td {
        padding: 0.45rem 0.75rem !important;
        border-top: 1px solid rgba(128, 128, 128, 0.2) !important;
        color: var(--text-color) !important;
    }
    .styled-table-wrap tr:nth-child(even) {
        background-color: rgba(128, 128, 128, 0.08);
    }
    .chart-card-header {
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--text-color);
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_styled_html_table(html_str: str):
    st.markdown(f'<div class="styled-table-wrap">{html_str}</div>', unsafe_allow_html=True)


# --- Sidebar: Notebook Source ---
st.sidebar.title('Notebook Controls')
st.sidebar.caption('Dynamically inspects any `.ipynb` file.')

input_mode = st.sidebar.radio(
    'Notebook Source',
    ['Select from Workspace (notebooks/)', 'Upload a .ipynb File'],
)

raw_bytes = None
nb_name = None

if input_mode == 'Upload a .ipynb File':
    uploaded = st.sidebar.file_uploader('Drop a Jupyter Notebook (.ipynb)', type=['ipynb'])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        nb_name = uploaded.name
else:
    nb_dir = PROJECT_ROOT / 'notebooks'
    nb_files = sorted(nb_dir.glob('*.ipynb'))
    if nb_files:
        selected_name = st.sidebar.selectbox(
            'Choose Project Notebook',
            [p.name for p in nb_files],
            index=len(nb_files) - 1,
        )
        raw_bytes = (nb_dir / selected_name).read_bytes()
        nb_name = selected_name
    else:
        st.sidebar.warning('No `.ipynb` files found in `notebooks/`.')

if raw_bytes is None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="nb-badge">Home Credit Default Risk • DS Fall 2026</div>
            <h1>Notebook-Driven Analytics Dashboard</h1>
            <p>Upload any Jupyter Notebook (<code>.ipynb</code>) or select one from the sidebar to explore its analysis, charts, and tables.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info('Select or upload a `.ipynb` notebook from the sidebar to begin.')
    st.stop()

st.sidebar.divider()
if st.sidebar.button('Re-execute Notebook Live', use_container_width=True):
    with st.spinner(f'Executing {nb_name} using kernel ds-project...'):
        try:
            raw_bytes = execute_notebook_bytes(raw_bytes, working_dir=PROJECT_ROOT / 'notebooks')
            st.sidebar.success('Execution completed!')
        except Exception as exc:
            st.sidebar.error(f'Execution failed: {exc}')

parsed = parse_notebook(raw_bytes, name=nb_name)

st.sidebar.markdown('**Notebook Summary**')
st.sidebar.write(f'- **File:** `{parsed.name}`')
st.sidebar.write(f'- **Sections:** {len(parsed.sections)}')
st.sidebar.write(f'- **Charts:** {len(parsed.images)}')
st.sidebar.write(f'- **Tables:** {len(parsed.tables_html)}')

# --- Hero Header ---
exec_status = (
    f'{parsed.executed_cells}/{parsed.code_cells} Code Cells Executed'
    if parsed.code_cells > 0
    else 'Markdown Only'
)
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="nb-badge">{parsed.name} • {exec_status}</div>
        <h1>{parsed.title}</h1>
        <p>Home Credit Default Risk Pipeline — Dynamically parsed from Jupyter Notebook outputs</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- KPI Row ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Total Cells', parsed.total_cells)
c2.metric('Executed Code', f'{parsed.executed_cells} / {parsed.code_cells}')
c3.metric('Sections', len(parsed.sections))
c4.metric('Visualizations', len(parsed.images))
c5.metric('Tables', len(parsed.tables_html))

if parsed.errors:
    st.error(f'Detected {len(parsed.errors)} execution error(s) in this notebook.')

# --- Main Tabs ---
tab_overview, tab_charts, tab_tables, tab_walkthrough = st.tabs([
    'Overview & Highlights',
    f'Visual Gallery ({len(parsed.images)})',
    f'Tables & Outputs ({len(parsed.tables_html)})',
    'Full Walkthrough',
])

with tab_overview:
    col_left, col_right = st.columns([1.7, 1], gap='large')
    with col_left:
        st.markdown('### Notebook Overview')
        st.markdown(parsed.intro_markdown or '_No introduction markdown found._')
    with col_right:
        st.markdown('### Section Outline')
        pills_html = ''.join(
            f'<span class="section-pill">{i}. {sec}</span>'
            for i, sec in enumerate(parsed.sections, start=1)
        )
        st.markdown(pills_html, unsafe_allow_html=True)

    if parsed.tables_html:
        st.divider()
        st.markdown('### Highlighted Summary Table (Latest Output)')
        render_styled_html_table(parsed.tables_html[-1].content)

with tab_charts:
    if not parsed.images:
        st.info('No embedded `image/png` charts found in this notebook.')
    else:
        ctrl1, ctrl2 = st.columns([2, 1])
        with ctrl1:
            sec_filter = st.selectbox(
                'Filter charts by section',
                ['All Sections'] + parsed.sections,
                key='chart_sec_filter',
            )
        with ctrl2:
            layout_cols = st.radio('Grid layout', ['2 Columns', '1 Column'], horizontal=True)

        filtered_imgs = [
            img for img in parsed.images
            if sec_filter == 'All Sections' or img.section == sec_filter
        ]

        if layout_cols == '2 Columns' and len(filtered_imgs) > 1:
            cols = st.columns(2, gap='medium')
            for idx, img in enumerate(filtered_imgs):
                with cols[idx % 2]:
                    with st.container(border=True):
                        st.markdown(
                            f'<div class="chart-card-header">Chart {idx + 1} • {img.section} (Cell {img.cell_index})</div>',
                            unsafe_allow_html=True,
                        )
                        st.image(img.content, use_container_width=True)
                        st.download_button(
                            'Download PNG',
                            data=img.content,
                            file_name=f'{Path(parsed.name).stem}_cell{img.cell_index}_{idx + 1}.png',
                            mime='image/png',
                            key=f'dl_img_{idx}',
                        )
        else:
            for idx, img in enumerate(filtered_imgs):
                with st.container(border=True):
                    st.markdown(
                        f'<div class="chart-card-header">Chart {idx + 1} • {img.section} (Cell {img.cell_index})</div>',
                        unsafe_allow_html=True,
                    )
                    st.image(img.content, use_container_width=True)
                    st.download_button(
                        'Download PNG',
                        data=img.content,
                        file_name=f'{Path(parsed.name).stem}_cell{img.cell_index}_{idx + 1}.png',
                        mime='image/png',
                        key=f'dl_img_single_{idx}',
                    )

with tab_tables:
    sec_filter_tbl = st.selectbox(
        'Filter outputs by section',
        ['All Sections'] + parsed.sections,
        key='tbl_sec_filter',
    )

    filtered_tbls = [
        t for t in parsed.tables_html
        if sec_filter_tbl == 'All Sections' or t.section == sec_filter_tbl
    ]
    st.markdown(f'#### DataFrame / Summary Tables ({len(filtered_tbls)})')
    if not filtered_tbls:
        st.info('No HTML tables in this section.')
    for idx, tbl in enumerate(filtered_tbls, start=1):
        with st.expander(f'Table {idx} — {tbl.section} (Cell {tbl.cell_index})', expanded=(idx == len(filtered_tbls))):
            render_styled_html_table(tbl.content)

    filtered_txts = [
        t for t in parsed.text_outputs
        if sec_filter_tbl == 'All Sections' or t.section == sec_filter_tbl
    ]
    st.markdown(f'#### Console & Statistical Outputs ({len(filtered_txts)})')
    if not filtered_txts:
        st.info('No text outputs in this section.')
    for idx, txt in enumerate(filtered_txts, start=1):
        with st.expander(f'Output {idx} — {txt.section} (Cell {txt.cell_index})', expanded=(idx == 1)):
            st.code(txt.content, language='text')

with tab_walkthrough:
    wt1, wt2 = st.columns([2, 1])
    with wt1:
        sec_filter_wt = st.selectbox(
            'Filter cells by section',
            ['All Sections'] + parsed.sections,
            key='wt_sec_filter',
        )
    with wt2:
        show_code = st.toggle('Show Python source code', value=True)

    for cell in parsed.cells:
        if sec_filter_wt != 'All Sections' and cell['section'] != sec_filter_wt:
            continue
        if cell['cell_type'] == 'markdown':
            st.markdown(cell['source'])
        elif cell['cell_type'] == 'code':
            with st.container(border=True):
                st.caption(f"Code Cell {cell['index']} • {cell['section']}")
                if show_code:
                    st.code(cell['source'], language='python')
                for out in cell['outputs']:
                    if out.kind == 'image':
                        st.image(out.content, use_container_width=True)
                    elif out.kind == 'html':
                        render_styled_html_table(out.content)
                    elif out.kind == 'text':
                        st.code(out.content, language='text')
                    elif out.kind == 'error':
                        st.error(out.content)
