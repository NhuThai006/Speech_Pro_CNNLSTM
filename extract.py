import json

with open('speech-emotion-recognition.ipynb', encoding='utf-8') as f:
    d = json.load(f)

code = ["".join(cell['source']) for cell in d['cells'] if cell['cell_type'] == 'code']

with open('extracted_code.py', 'w', encoding='utf-8') as f:
    f.write('\n\n# --- CELL ---\n\n'.join(code))
