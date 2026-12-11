"""Dynamic Jupyter Notebook (.ipynb) parser for the Streamlit dashboard."""

import base64
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


@dataclass
class ParsedCellOutput:
    kind: str  # 'image', 'html', 'text', 'error'
    content: Any
    section: str
    cell_index: int


@dataclass
class ParsedNotebook:
    name: str
    title: str
    total_cells: int
    markdown_cells: int
    code_cells: int
    executed_cells: int
    sections: List[str] = field(default_factory=list)
    intro_markdown: str = ''
    images: List[ParsedCellOutput] = field(default_factory=list)
    tables_html: List[ParsedCellOutput] = field(default_factory=list)
    text_outputs: List[ParsedCellOutput] = field(default_factory=list)
    errors: List[ParsedCellOutput] = field(default_factory=list)
    cells: List[Dict[str, Any]] = field(default_factory=list)


def _extract_heading(markdown_text: str) -> Optional[str]:
    for line in markdown_text.splitlines():
        m = re.match(r'^\s{0,3}(#{1,3})\s+(.+)$', line)
        if m:
            return m.group(2).strip()
    return None


def parse_notebook(source: Union[str, Path, bytes], name: str = 'uploaded_notebook.ipynb') -> ParsedNotebook:
    """Parse a .ipynb file path or raw bytes into structured sections, figures, tables, and text."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        name = path.name
        nb = nbformat.read(path, as_version=4)
    else:
        nb = nbformat.reads(source.decode('utf-8'), as_version=4)

    title = name
    intro_md = ''
    current_section = 'Overview'
    sections: List[str] = []
    markdown_count = 0
    code_count = 0
    executed_count = 0

    images: List[ParsedCellOutput] = []
    tables_html: List[ParsedCellOutput] = []
    text_outputs: List[ParsedCellOutput] = []
    errors: List[ParsedCellOutput] = []
    structured_cells: List[Dict[str, Any]] = []

    for idx, cell in enumerate(nb.cells):
        ctype = cell.get('cell_type', '')
        src = cell.get('source', '')

        if ctype == 'markdown':
            markdown_count += 1
            heading = _extract_heading(src)
            if heading:
                if idx == 0 and title == name:
                    title = heading
                current_section = heading
                if heading not in sections:
                    sections.append(heading)
            if idx == 0:
                intro_md = src

            structured_cells.append({
                'index': idx,
                'cell_type': 'markdown',
                'section': current_section,
                'source': src,
                'outputs': [],
            })

        elif ctype == 'code':
            code_count += 1
            if cell.get('execution_count') is not None:
                executed_count += 1

            cell_outs: List[ParsedCellOutput] = []
            for out in cell.get('outputs', []):
                otype = out.get('output_type', '')

                if otype == 'stream':
                    txt = out.get('text', '')
                    if txt.strip():
                        item = ParsedCellOutput('text', txt, current_section, idx)
                        text_outputs.append(item)
                        cell_outs.append(item)

                elif otype in ('execute_result', 'display_data'):
                    data = out.get('data', {})
                    if 'image/png' in data:
                        img_b64 = data['image/png']
                        if isinstance(img_b64, list):
                            img_b64 = ''.join(img_b64)
                        img_bytes = base64.b64decode(img_b64)
                        item = ParsedCellOutput('image', img_bytes, current_section, idx)
                        images.append(item)
                        cell_outs.append(item)
                    elif 'text/html' in data:
                        html_str = data['text/html']
                        if isinstance(html_str, list):
                            html_str = ''.join(html_str)
                        item = ParsedCellOutput('html', html_str, current_section, idx)
                        tables_html.append(item)
                        cell_outs.append(item)
                    elif 'text/plain' in data:
                        txt = data['text/plain']
                        if isinstance(txt, list):
                            txt = ''.join(txt)
                        if txt.strip() and not txt.strip().startswith('<Figure size'):
                            item = ParsedCellOutput('text', txt, current_section, idx)
                            text_outputs.append(item)
                            cell_outs.append(item)

                elif otype == 'error':
                    tb = '\n'.join(out.get('traceback', []))
                    item = ParsedCellOutput('error', tb or out.get('evalue', 'Error'), current_section, idx)
                    errors.append(item)
                    cell_outs.append(item)

            structured_cells.append({
                'index': idx,
                'cell_type': 'code',
                'section': current_section,
                'source': src,
                'outputs': cell_outs,
            })

    return ParsedNotebook(
        name=name,
        title=title,
        total_cells=len(nb.cells),
        markdown_cells=markdown_count,
        code_cells=code_count,
        executed_cells=executed_count,
        sections=sections or ['Overview'],
        intro_markdown=intro_md,
        images=images,
        tables_html=tables_html,
        text_outputs=text_outputs,
        errors=errors,
        cells=structured_cells,
    )


def execute_notebook_bytes(raw_bytes: bytes, working_dir: Path) -> bytes:
    """Execute an uploaded unexecuted .ipynb in-memory and return updated .ipynb bytes."""
    nb = nbformat.reads(raw_bytes.decode('utf-8'), as_version=4)
    ep = ExecutePreprocessor(timeout=600, kernel_name='ds-project')
    ep.preprocess(nb, {'metadata': {'path': str(working_dir)}})
    buf = BytesIO()
    buf.write(nbformat.writes(nb).encode('utf-8'))
    return buf.getvalue()
