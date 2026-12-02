from lxml import etree as E
import re
p='results/figures/fig5/Fig5_pristimerin.svg';t=E.parse(p);ns={'s':'http://www.w3.org/2000/svg'}
for im,c in zip(t.xpath('//s:g[@id="new_axes_1"]/s:image',namespaces=ns),[286,505]):
 w=float(im.get('width'));h=float(im.get('height'));nw=185;im.set('x',str(c-nw/2));im.set('width',str(nw));im.set('height',str(h*nw/w))
for id,c in [('new_axes_2',286),('new_axes_3',505)]:
 g=t.xpath(f'//s:g[@id="{id}"]',namespaces=ns)[0]
 path=g.xpath('.//s:path',namespaces=ns)[0].get('d');nums=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',path)));ox=nums[0];oy=nums[1]
 # Axis box originally 121.606 pt wide; enlarge to 174 pt while preserving bottom position.
 scale=174/(623.622047*.195);tx=c-87-scale*ox;ty=387-scale*oy
 g.set('transform',f'translate({tx},{ty}) scale({scale})')
t.write(p,encoding='utf-8',xml_declaration=True)
