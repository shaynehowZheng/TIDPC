"""Verified ligand structures, rendered as independent vector paths."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'artifacts/fig4_cases/python_deps'))
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolDescriptors, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D
from svgpath2mpl import parse_path
from matplotlib.patches import PathPatch

STRUCTURES={
 'Abemaciclib':('CCN1CCN(CC1)Cc2ccc(nc2)Nc3ncc(c(n3)c4cc5c(c(c4)F)nc(n5C(C)C)C)F','UZWDCWONPYILKI-UHFFFAOYSA-N','https://pubchem.ncbi.nlm.nih.gov/compound/Abemaciclib'),
 'Bireociclib':('CCN1CCN(CC1)CC2=CN=C(N=C2)NC3=CC(=C(C=N3)F)C4=CC5=C(C(=C4)F)N=C(C)N5C(C)C','CMOYPFUEZDEQEH-UHFFFAOYSA-N','https://www.guidetopharmacology.org/GRAC/LigandDisplayForward?ligandId=14404')}

def molecule(fig,drug,rect,out):
    smiles,key,source=STRUCTURES[drug]
    mol=Chem.MolFromSmiles(smiles)
    assert Chem.MolToInchiKey(mol)==key
    assert rdMolDescriptors.CalcMolFormula(mol)=='C27H32F2N8'
    reference=Chem.MolFromSmiles(STRUCTURES['Bireociclib'][0])
    rdDepictor.Compute2DCoords(reference)
    common=rdFMCS.FindMCS([reference,mol],atomCompare=rdFMCS.AtomCompare.CompareAny,
                         bondCompare=rdFMCS.BondCompare.CompareOrder,ringMatchesRingOnly=True,timeout=10)
    query=Chem.MolFromSmarts(common.smartsString)
    atom_map=list(zip(reference.GetSubstructMatch(query),mol.GetSubstructMatch(query)))
    rdDepictor.GenerateDepictionMatching2DStructure(mol,reference,atomMap=atom_map)
    drawer=rdMolDraw2D.MolDraw2DSVG(520,180)
    opts=drawer.drawOptions();opts.useBWAtomPalette();opts.bondLineWidth=1.5;opts.padding=.04
    drawer.DrawMolecule(mol);drawer.FinishDrawing()
    svg=drawer.GetDrawingText();(out/f'{drug}_structure.svg').write_text(svg,encoding='utf-8')
    ax=fig.add_axes(rect);ax.set(xlim=(0,520),ylim=(180,0));ax.set_aspect('equal');ax.axis('off')
    for node in ET.fromstring(svg).iter():
        if node.tag.endswith('path'):
            style=dict(x.split(':',1) for x in node.attrib.get('style','').split(';') if ':' in x)
            fill=style.get('fill',node.attrib.get('fill','#000000'))
            ax.add_patch(PathPatch(parse_path(node.attrib['d']),facecolor=fill,edgecolor=style.get('stroke','none'),lw=float(style.get('stroke-width','1').replace('px',''))*.20))
    return {'compound':drug,'smiles':smiles,'inchi_key':key,'source':source}
