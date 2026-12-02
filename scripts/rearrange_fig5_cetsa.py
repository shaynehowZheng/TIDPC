from pathlib import Path
import io,base64,re
from lxml import etree as E
from PIL import Image
p=Path('results/figures/fig5/Fig5_pristimerin.svg');t=E.parse(str(p));ns={'s':'http://www.w3.org/2000/svg'}
# New CETSA content uses absolute figure coordinates; detach the previous translation.
wb=t.xpath('//s:g[@id="new_axes_1"]',namespaces=ns)[0];parent=wb.getparent();parent.attrib.pop('transform',None)
for child in list(wb):wb.remove(child)
im=Image.open('C:/Users/shayn/AppData/Local/Temp/codex-clipboard-0bacd1e8-327f-4fa6-b121-01db370a87d5.png')
for x,box in [(181,(190,414,810,565)),(400,(190,237,810,383))]:
 crop=im.crop(box);b=io.BytesIO();crop.save(b,format='PNG');el=E.SubElement(wb,'{http://www.w3.org/2000/svg}image',x=str(x),y='216',width='210',height=str(210*crop.height/crop.width));el.set('{http://www.w3.org/1999/xlink}href','data:image/png;base64,'+base64.b64encode(b.getvalue()).decode())
# Translate existing vector axes, preserving their data, labels and error bars.
for id,x,y in [('new_axes_2',204,387),('new_axes_3',420,387)]:
 g=t.xpath(f'//s:g[@id="{id}"]',namespaces=ns)[0];path=g.xpath('.//s:path',namespaces=ns)[0];m=re.search(r'M ([\d.]+) ([\d.]+)',path.get('d'));ox,oy=map(float,m.groups());g.set('transform',f'translate({x-ox},{y-oy})')
t.write(str(p),encoding='utf-8',xml_declaration=True)
