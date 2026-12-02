from lxml import etree as E
import re
p='results/figures/fig5/Fig5_pristimerin.svg';t=E.parse(p);ns={'s':'http://www.w3.org/2000/svg'}
for id,c in [('new_axes_2',286),('new_axes_3',505)]:
 g=t.xpath(f'//s:g[@id="{id}"]',namespaces=ns)[0];path=g.xpath('.//s:path',namespaces=ns)[0].get('d');nums=list(map(float,re.findall(r'-?\d+(?:\.\d+)?',path)));ox,oy=nums[:2]
 # Full plot footprint includes ~25 pt of left-side axis labels and title.
 scale=1.20; width=623.622047*.195;left_extra=25;right_extra=4
 plotleft=c-(width+left_extra+right_extra)*scale/2+left_extra*scale
 g.set('transform',f'translate({plotleft-scale*ox},{387-scale*oy}) scale({scale})')
t.write(p,encoding='utf-8',xml_declaration=True)
