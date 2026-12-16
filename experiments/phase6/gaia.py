"""Read independently released public validation questions. Verify each attachment against the
official published Git tree. Never execute attachments. Human annotations are read only post-freeze."""
from tasks import publish
from base import *
import re,math,sys,subprocess,zipfile,xml.etree.ElementTree as ET,concurrent.futures as cf
REV='e3e873cc7662b0b844840d26ba9b0cab635716ca'
OFF='682dd723ee1e1697e00360edccf2366dc8418dd9'
URL=f'https://huggingface.co/datasets/smolagents/GAIA-annotated/resolve/{REV}/2023/validation/'
ATT=SRC/'validation-files'
def get(url):
    import requests
    session=requests.Session()
    for a in range(5):
        try:
            endpoint=url.replace('https://huggingface.co', 'https://hf-mirror.com') if a%2 else url
            r=session.get(endpoint,timeout=(5,100));r.raise_for_status();return r.content
        except requests.RequestException:
            if a==4:raise
            time.sleep(2**a)
def download():
    ATT.mkdir(exist_ok=True,mode=0o700)
    entries=[a for a in js(SRC/'gaia-official-tree.json') if 'metadata' not in a['path']]
    assert len(entries)==38
    def fetch(e):
        name=Path(e['path']).name;p=ATT/name
        raw=p.read_bytes() if p.exists() else get(URL+name)
        assert len(raw)==e['size']
        blob=raw
        if 'lfs' in e:blob=f'version https://git-lfs.github.com/spec/v1\noid sha256:{sha(raw)}\nsize {len(raw)}\n'.encode()
        match=hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==e['oid']
        assert match,(name,'attachment mismatch')
        if not p.exists():p.write_bytes(raw)
        return dict(name=name,size=len(raw),sha256=sha(raw),oid=e['oid'],official_object_match=match)
    with cf.ThreadPoolExecutor(5) as ex:results=list(ex.map(fetch,entries))
    writecsv(A/'gaia_attachments.csv',results);print('verified attachments',len(results))
def xml_text(z,name,suffix):
    tree=ET.fromstring(z.read(name))
    return [e.text for e in tree.iter() if e.tag.endswith(suffix) and e.text]
def preview(p):
    ext=p.suffix.lower();info=dict(filename=p.name,extension=ext,bytes=p.stat().st_size)
    if ext in ['.png','.jpg','.jpeg','.mp3','.mp4','.m4a','.wav']:
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-protocol_whitelist','file','-show_entries','format=duration,format_name:stream=width,height,codec_name,duration','-of','json',str(p)],timeout=10))
        info['media']=meta;return 'image_media',info
    cat='code_data_other'
    if ext=='.pdf':
        cat='document_pdf_doc'
        txt=subprocess.check_output(['pdftotext','-layout',str(p),'-'],timeout=15).decode(errors='replace')
    elif ext in ('.xlsx','.docx','.pptx'):
        cat='tabular_sheet' if ext=='.xlsx' else 'document_pdf_doc'
        with zipfile.ZipFile(p) as z:
            if ext=='.xlsx':
                sheets=[node.attrib['name'] for node in ET.fromstring(z.read('xl/workbook.xml')).iter() if node.tag.endswith('}sheet')]
                shared=xml_text(z,'xl/sharedStrings.xml','}t') if 'xl/sharedStrings.xml' in z.namelist() else []
                chunks=['Sheets: '+', '.join(sheets)]
                for f in sorted(x for x in z.namelist() if re.fullmatch('xl/worksheets/sheet[0-9]+.xml',x)):
                    chunks.append(f)
                    for row in ET.fromstring(z.read(f)).iter():
                        if not row.tag.endswith('}row'):continue
                        vals=[]
                        for c in row:
                            value=next((v.text or '' for v in c.iter() if v.tag.endswith(('}t','}v'))),'')
                            if c.get('t')=='s' and value.isdigit():value=shared[int(value)]
                            vals.append(value)
                        chunks.append('\t'.join(vals))
                        if sum(map(len,chunks))>=4000:break
                txt='\n'.join(chunks)
            else:
                docs=['word/document.xml'] if ext=='.docx' else sorted(q for q in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml',q))
                txt='\n'.join(v for doc in docs for v in xml_text(z,doc,'}t'))
    elif ext=='.zip':
        with zipfile.ZipFile(p) as z:txt='\n'.join(f'{e.filename} ({e.file_size} bytes)' for e in z.infolist())
    else:
        txt=p.read_bytes()[:20000].decode('utf-8-sig',errors='replace')
        if ext in ('.tsv','.csv'):cat='tabular_sheet'
    info['preview']=txt[:4000];return cat,info
def prepare():
    tasks=js(SRC/'gaia-public-input.json')
    ids=js(D/'hal/GAIA165/item_ids.json')
    assert {r['task_id'] for r in tasks}==set(ids)
    audit=readcsv(A/'gaia_attachments.csv');assert len(audit)==38
    for row in audit:assert sha((ATT/row['name']).read_bytes())==row['sha256']
    data=[]
    for r in tasks:
        assert set(r)=={'task_id','file_name','Question'}
        name=r['file_name'];question=r['Question']
        assert not name or Path(name).name==name
        cat,att=preview(ATT/name) if name else ('no_file',{})
        tags=[att['extension']] if name else []
        pats={'url':r'https?://|www\.','table':r'\btable\b|\t|\|.*\|','math':r'[$±÷√∑×<>+=]|[0-9]%','code':r'[\x60{}]|def |function\s*\('}
        tags.extend(k for k,v in pats.items() if re.search(v,question,re.I))
        data.append(dict(id=r['task_id'],category=cat,tools=tags,text=question,packet={'Question':question,'attachment':att},structure=[len(question),int(bool(name)),math.log1p(att.get('bytes',0))]))
    publish('GAIA165',data,dict(repo='smolagents/GAIA-annotated',revision=REV,official_validation_tree=OFF,official_access_http=403,
       metadata_sha256=(SRC/'gaia-public-input.sha256').read_text(),verified_ids=165,verified_attachment_oids=38,official_question_bytes_verified=False))
def human():
    assert len(js(A/'GAIA165-ratings.json'))==165 and (A/'GAIA165-frozen.csv').exists()
    raw=get(URL+'metadata.jsonl')
    assert sha(raw)==(SRC/'gaia-public-input.sha256').read_text()
    gold=[]
    for line in raw.splitlines():
        if not line.strip():continue
        r=json.loads(line);meta=r.get('Annotator Metadata') or {}
        if isinstance(meta,str):meta=json.loads(meta)
        steps=str(meta.get('Number of steps','')).strip()
        gold.append(dict(id=r['task_id'],level=int(r['Level']),steps_raw=steps,steps=int(steps) if steps.isdigit() else None))
    writecsv(A/'gaia_human_postfreeze.csv',gold)
    print('GAIA gold observed',len(gold),sum(x['steps'] is not None for x in gold))
if __name__=='__main__':
    for op in sys.argv[1:]:{'download':download,'prepare':prepare,'human':human}[op]()
