from pathlib import Path
s=Path('scripts/plot_fig5_validation.py').read_text(encoding='utf-8');start=s.index("    heading(fig,.285,.527,'f'");end=s.index('    curves.to_csv',start)
block=s[start:end];block=block.replace("    heading(fig,.285,.527,'f','AKR1C3 CETSA validation')",'')
code="from pathlib import Path\nimport pandas as pd\nfrom PIL import Image\nimport matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\nOUT=Path('results/figures/fig5'); base=OUT/'CETSA_261022_261028_combined'\nplt.rcParams.update({'font.family':'Arial','font.size':6,'svg.fonttype':'none'})\nfig=plt.figure(figsize=(623.622047/72,425.19685/72))\npaths={'WB':base/'CETSA_three_repeats_WB.png'}\ncetsa=pd.read_csv(base/'CETSA_mean_SD.csv');curves=pd.read_csv(base/'CETSA_combined_fitted_curves.csv').rename(columns={'Fitted_signal_percent':'Fitted_signal'});shifts=pd.read_csv(base/'CETSA_combined_delta_Tm.csv')\n"
code+='\n'.join(line[4:] for line in block.splitlines())
code+="\nfig.savefig('artifacts/cetsa_panel.svg',transparent=True)\n"
exec(code)
from lxml import etree as E
import re
ns={'s':'http://www.w3.org/2000/svg'};old=E.parse(str(OUT/'Fig5_pristimerin.svg'));new=E.parse('artifacts/cetsa_panel.svg')
# Align new panel axes with existing curve axes, preserving the original row placement.
def ytop(tree,id):
 g=tree.xpath(f'//s:g[@id="{id}"]',namespaces=ns)[0];p=g.xpath('.//s:path',namespaces=ns)[0];return float(re.search(r'M [\d.]+ ([\d.]+)',p.get('d'))[1])
dy=ytop(old,'axes_9')-ytop(new,'axes_2')
for id in ['axes_8','axes_9','axes_10']:
 g=old.xpath(f'//s:g[@id="{id}"]',namespaces=ns)[0];g.getparent().remove(g)
raw=E.tostring(new).decode();ids=re.findall(r'\bid="([^"]+)"',raw)
for id in sorted(ids,key=len,reverse=True):raw=raw.replace('"'+id+'"','"new_'+id+'"').replace('#'+id,'#new_'+id)
new=E.fromstring(raw.encode());container=E.SubElement(old.getroot(),'{http://www.w3.org/2000/svg}g',transform=f'translate(0,{dy})')
for g in new.xpath('.//s:g[starts-with(@id,"new_axes_")]',namespaces=ns):container.append(g)
for defs in new.xpath('./s:defs',namespaces=ns):old.getroot().append(defs)
old.write(str(OUT/'Fig5_pristimerin.svg'),encoding='utf-8',xml_declaration=True)
import cairosvg
cairosvg.svg2png(url=str(OUT/'Fig5_pristimerin.svg'),write_to=str(OUT/'Fig5_pristimerin.png'),scale=4)
Image.open(OUT/'Fig5_pristimerin.png').convert('RGB').save(OUT/'Fig5_pristimerin.tiff',compression='tiff_lzw',dpi=(288,288))
cairosvg.svg2pdf(url=str(OUT/'Fig5_pristimerin.svg'),write_to=str(OUT/'Fig5_pristimerin.pdf'))
