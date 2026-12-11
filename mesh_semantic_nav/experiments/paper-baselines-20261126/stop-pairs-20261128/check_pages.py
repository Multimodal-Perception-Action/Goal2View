"""Check the compiled pages and the table/figure placement at PDF coordinates."""
from pathlib import Path
import re
import sys
import json
import hashlib
import fitz
from PIL import Image,ImageDraw
work=Path(sys.argv[1])
pdf=work/'paper_template.pdf'
doc=fitz.open(pdf)
assert len(doc)==6
raw=[p.get_text() for p in doc]
assert re.match(r'(?i)references\b',raw[5].strip()) and not any(re.search(r'(?im)^references$',t.strip()) for t in raw[:5])
assert all('??' not in t for t in raw)
main=None
for page in doc:
    left=page.search_for('INDEPENDENT NAVIGATION ON HSSD')
    right=page.search_for('INDEPENDENT NAVIGATION ON MP3D')
    if left and right:
        assert left[0].x1<right[0].x0 and abs(left[0].y0-right[0].y0)<4
        main=page.number+1
arch=next(p for p in doc if '(a) ObjectNav inputs' in p.get_text() or 'Sofa 59 footprint' in p.get_text())
photos=next(p for p in doc if 'Habitat Snap' in p.get_text() and 'Instance 536' in p.get_text())
assert main and len(arch.get_images())>=3 and len(photos.get_images())>=10
assert re.search(r'\\newlabel\{fig:views\}',(work/'paper_template.aux').read_text())
bad=re.compile(r'(Overfull \\[hv]box|LaTeX Warning: (?:Citation|Reference).*undefined|There were undefined|Missing character:|^!)',re.M|re.I)
issues=bad.findall((work/'paper_template.log').read_text(errors='replace'))
assert not issues, issues
assert len(doc[0].get_fonts())>=3
sheet=Image.new('RGB',(1092,970),'#eeeeee')
for i,p in enumerate(doc):
    pix=p.get_pixmap(matrix=fitz.Matrix(.575,.575),alpha=False)
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    sheet.paste(im,(i%3*364+6,i//3*485+10))
    ImageDraw.Draw(sheet).text((i%3*364+173,i//3*485+465),str(i+1),fill='#333333')
sheet.save(work/'layout.jpg',quality=92)
report=dict(pages=len(doc),main_tables_page=main,summary_diagram_page=arch.number+1,five_policy_views_page=photos.number+1,
    first_reference_page=6,issues=issues,page_char_counts=[len(t) for t in raw],sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
(work/'layout-check.json').write_text(json.dumps(report,indent=2))
print(report)
