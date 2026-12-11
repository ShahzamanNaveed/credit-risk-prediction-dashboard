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

st.title('Home Credit Default Risk — Notebook-Driven Dashboard')
st.caption('Upload any project Jupyter Notebook (.ipynb) or select one from `notebooks/` to dynamically parse and visualize its results.')

# --- Sidebar: Notebook Input ---
st.sidebar.header('Notebook Source')
input_mode = st.sidebar.radio(
    'Choose input method:',
    ['Upload a .ipynb Notebook', 'Select from Workspace (notebooks/)'],
)

raw_bytes = None
nb_name = None
selected_path = None

if input_mode == 'Upload a .ipynb Notebook':
    uploaded = st.sidebar.file_uploader('Upload Jupyter Notebook (.ipynb)', type=['ipynb'])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        nb_name = uploaded.name
else:
    nb_dir = PROJECT_ROOT / 'notebooks'
    nb_files = sorted(nb_dir.glob('*.ipynb'))
    if nb_files:
        selected_name = st.sidebar.selectbox(
            'Select Notebook:',
            [p.name for p in nb_files],
            index=len(nb_files) - 1,
        )
        selected_path = nb_dir / selected_name
        raw_bytes = selected_path.read_bytes()
        nb_name = selected_name
    else:
        st.sidebar.warning('No .ipynb files found in notebooks/.')

if raw_bytes is None:
    st.info('👈 Upload a `.ipynb` notebook or select one from the sidebar to display its analysis, charts, and tables.')
    st.stop()

# Optional live execution for unexecuted notebooks
if st.sidebar.button('Re-execute Notebook Live'):
    with st.spinner(f'Executing {nb_name}...'):
        try:
            raw_bytes = execute_notebook_bytes(raw_bytes, working_dir=PROJECT_ROOT / 'notebooks')
            st.sidebar.success('Notebook executed successfully!')
        except Exception as exc:
            st.sidebar.error(f'Execution failed: {exc}')

parsed = parse_notebook(raw_bytes, name=nb_name)

# --- Top KPI Bar ---
st.subheader(parsed.title)
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric('Notebook File', parsed.name)
col2.metric('Code Cells Executed', f'{parsed.executed_cells} / {parsed.code_cells}')
col3.metric('Sections', len(parsed.sections))
col4.metric('Charts Extracted', len(parsed.images))
col5.metric('Tables Extracted', len(parsed.tables_html))

if parsed.errors:
    st.error(f'Detected {len(parsed.errors)} cell error(s) in this notebook.')

# --- Tabs ---
tab_overview, tab_charts, tab_tables, tab_walkthrough = st.tabs([
    'Overview & Sections',
    f'Visual Gallery ({len(parsed.images)})',
    f'Tables & Outputs ({len(parsed.tables_html)})',
    'Full Notebook Walkthrough',
])

with tab_overview:
    left, right = st.columns([2, 1])
    with left:
        st.markdown('### Notebook Introduction')
        st.markdown(parsed.intro_markdown or '_No introduction cell found._')
    with right:
        st.markdown('### Section Outline')
        for i, sec in enumerate(parsed.sections, start=1):
            st.markdown(f'{i}. {sec}')

    if parsed.tables_html:
        st.markdown('### Latest Summary Table from Notebook')
        st.markdown(parsed.tables_html[-1].content, unsafe_allow_html=True)

with tab_charts:
    if not parsed.images:
        st.info('No image outputs (`image/png`) found in this notebook.')
    else:
        sec_filter = st.selectbox(
            'Filter charts by section:',
            ['All Sections'] + parsed.sections,
            key='chart_sec_filter',
        )
        filtered_imgs = [
            img for img in parsed.images
            if sec_filter == 'All Sections' or img.section == sec_filter
        ]
        for img in filtered_imgs:
            st.markdown(f'**{img.section}** _(Cell {img.cell_index})_')
            st.image(img.content, use_container_width=True)
            st.divider()

with tab_tables:
    sec_filter_tbl = st.selectbox(
        'Filter outputs by section:',
        ['All Sections'] + parsed.sections,
        key='tbl_sec_filter',
    )
    st.markdown('#### DataFrame / HTML Tables')
    filtered_tbls = [
        t for t in parsed.tables_html
        if sec_filter_tbl == 'All Sections' or t.section == sec_filter_tbl
    ]
    if not filtered_tbls:
        st.info('No HTML tables in this section.')
    for tbl in filtered_tbls:
        st.markdown(f'**{tbl.section}** _(Cell {tbl.cell_index})_')
        st.markdown(tbl.content, unsafe_allow_html=True)
        st.divider()

    st.markdown('#### Printed / Text Outputs')
    filtered_txts = [
        t for t in parsed.text_outputs
        if sec_filter_tbl == 'All Sections' or t.section == sec_filter_tbl
    ]
    if not filtered_txts:
        st.info('No text outputs in this section.')
    for txt in filtered_txts:
        st.markdown(f'**{txt.section}** _(Cell {txt.cell_index})_')
        st.code(txt.content, language='text')

with tab_walkthrough:
    show_code = st.checkbox('Show Python source code', value=True)
    sec_filter_wt = st.selectbox(
        'Filter cells by section:',
        ['All Sections'] + parsed.sections,
        key='wt_sec_filter',
    )
    for cell in parsed.cells:
        if sec_filter_wt != 'All Sections' and cell['section'] != sec_filter_wt:
            continue
        if cell['cell_type'] == 'markdown':
            st.markdown(cell['source'])
        elif cell['cell_type'] == 'code':
            if show_code:
                st.code(cell['source'], language='python')
            for out in cell['outputs']:
                if out.kind == 'image':
                    st.image(out.content, use_container_width=True)
                elif out.kind == 'html':
                    st.markdown(out.content, unsafe_allow_html=True)
                elif out.kind == 'text':
                    st.code(out.content, language='text')
                elif out.kind == 'error':
                    st.error(out.content)
