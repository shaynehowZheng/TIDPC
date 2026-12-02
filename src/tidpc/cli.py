import argparse
import json
from pathlib import Path
from .core import AnalysisConfig, analyze_compound
from .inputs import ColumnMapping, ParseOptions, normalize_upload, parse_table
from .resources import load_resources, write_disease_catalog
from .artifacts import export_result

def main(argv=None):
    parser=argparse.ArgumentParser(prog='tidpc')
    sub=parser.add_subparsers(dest='command',required=True)
    bench=sub.add_parser('benchmark',help='Run Public PISA using the shared core')
    bench.add_argument('--config',required=True)
    bench.add_argument('--output',required=True)
    compare=sub.add_parser('compare-baseline')
    compare.add_argument('--actual',required=True)
    compare.add_argument('--baseline',required=True)
    compare.add_argument('--report',required=True)
    catalog=sub.add_parser('catalog')
    catalog.add_argument('--nodes',required=True)
    catalog.add_argument('--output',required=True)
    single=sub.add_parser('analyze')
    single.add_argument('--input',required=True)
    single.add_argument('--mapping',required=True,help='JSON file for ColumnMapping')
    single.add_argument('--nodes',required=True)
    single.add_argument('--edges',required=True)
    single.add_argument('--disease',required=True)
    single.add_argument('--output',required=True)
    single.add_argument('--fdr',type=float,default=.05)
    single.add_argument('--log2fc',type=float,default=0)
    single.add_argument('--sheet',default=None)
    single.add_argument('--header',type=int,default=1)
    single.add_argument('--delimiter',default='auto')
    single.add_argument('--encoding',default='utf-8-sig')
    figures=sub.add_parser('figures')
    figures.add_argument('--analysis',required=True)
    figures.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    if args.command=='benchmark':
        from .benchmark import run_benchmark
        run_benchmark(json.loads(Path(args.config).read_text(encoding='utf-8-sig')),args.output)
    elif args.command=='compare-baseline':
        from .baseline import compare_baseline
        raise SystemExit(0 if compare_baseline(args.actual,args.baseline,args.report) else 1)
    elif args.command=='catalog':
        print(write_disease_catalog(args.nodes,args.output))
    elif args.command=='figures':
        from .figures.render import render
        render(Path(args.analysis),Path(args.output))
    else:
        raw,_=parse_table(args.input,ParseOptions(sheet=args.sheet or 0,header=args.header-1,delimiter=args.delimiter,encoding=args.encoding))
        frame=normalize_upload(raw,ColumnMapping(**json.loads(Path(args.mapping).read_text())))
        resources=load_resources(args.nodes,args.edges,disease=args.disease)
        result=analyze_compound(frame,args.disease,resources,AnalysisConfig(abs_log2fc_cutoff=args.log2fc,fdr_cutoff=args.fdr))
        export_result(result,args.output)
if __name__=='__main__':
    main()
