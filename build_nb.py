"""Converts analysis_source.py (percent-format cells) into an .ipynb and executes it."""
import re, sys, nbformat
from nbclient import NotebookClient

src = open('analysis_source.py', encoding='utf-8').read()
parts = re.split(r'^# %%(.*)$', src, flags=re.M)
nb = nbformat.v4.new_notebook()
cells = []
for hdr, body in zip(parts[1::2], parts[2::2]):
    body = body.strip('\n')
    if '[markdown]' in hdr:
        text = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body))
nb['cells'] = cells
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
if len(sys.argv) > 1 and sys.argv[1] == 'run':
    NotebookClient(nb, timeout=3600, kernel_name='python3', resources={'metadata': {'path': '.'}}).execute()
nbformat.write(nb, 'AD_Challenge_Analysis.ipynb')
print('cells', len(cells))
