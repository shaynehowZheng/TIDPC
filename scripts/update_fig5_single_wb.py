from pathlib import Path
from PIL import Image
from lxml import etree as E
import base64,io
base=Path('results/figures/fig5');src=Path('C:/Users/shayn/AppData/Local/Temp/codex-clipboard-0bacd1e8-327f-4fa6-b121-01db370a87d5.png')
im=Image.open(src)
# Direct pixel crops retaining temperature, treatment, protein and mass labels.
crop=im.crop((190,237,810,565));crop.save(base/'CETSA_261022_261028_combined/CETSA_single_repeat_WB.png')
p=base/'Fig5_pristimerin.svg';tree=E.parse(str(p));ns={'s':'http://www.w3.org/2000/svg'}
g=tree.xpath('//s:g[@id="new_axes_1"]',namespaces=ns)[0]
for child in list(g):g.remove(child)
b=io.BytesIO();crop.save(b,format='PNG')
# Allocate a larger direct image region in the existing CETSA panel.
e=E.SubElement(g,'{http://www.w3.org/2000/svg}image',x='174',y='233',width='278',height=str(278*crop.height/crop.width),preserveAspectRatio='xMidYMid meet')
e.set('{http://www.w3.org/1999/xlink}href','data:image/png;base64,'+base64.b64encode(b.getvalue()).decode())
tree.write(str(p),encoding='utf-8',xml_declaration=True)
