import json
p='carrer-ai-models-notebook.ipynb'
with open(p,'r',encoding='utf-8') as f:
    nb=json.load(f)
for i,cell in enumerate(nb.get('cells',[])):
    src=''.join(cell.get('source',[]))
    if 'extract_job_domain' in src or "LabelEncoder" in src or 'job_domain' in src and 'def ' in src:
        print('CELL',i)
        print(src)
        print('-'*60)
# print cells that mention job_domain or LabelEncoder
for i,cell in enumerate(nb.get('cells',[])):
    src=''.join(cell.get('source',[]))
    if 'job_domain' in src or 'LabelEncoder' in src or 'cert_type' in src:
        print('CELL',i)
        print(src[:1000])
        print('...')
        print('-'*80)
