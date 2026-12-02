if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_path", type=str, default="data/processed/compounds_summary.csv")
    parser.add_argument("--csv_dir", type=str, default="data/processed/test")
    parser.add_argument("--kg_path", type=str, default="datasets/kg.csv")
    parser.add_argument("--output_dir", type=str, default="results/unsupervised_analysis")
    parser.add_argument("--nodes_annotated_path", type=str, default="datasets/nodes_annotated_with_ncbi.csv")

    # Public PISA lysate + intact-cell input
    parser.add_argument("--public_pisa_processed_files", type=str,
                        default="data/processed/elife-95595-fig1-data2-v1.xlsx;data/processed/elife-95595-fig1-data3-v1.xlsx;data/processed/elife-95595-fig1-data4-v1.xlsx",
                        help="Semicolon/comma-separated processed eLife Fig.1 public PISA tables containing Compound, Curated targets, Protein, Rep*_Log2FC_Lysate/Cell and Rep*_nSD_Lysate/Cell columns.")
    parser.add_argument("--public_pisa_info_path", type=str, default="data/processed/elife-95595-supp1-v1.xlsx",
                        help="eLife supplement 1 metadata table containing Compound, Curated Targets, Assayed in cells/lysates and Indications.")
    parser.add_argument("--public_pisa_default_indication", type=str, default="cancer",
                        help="Fallback disease node if supplement 1 does not provide an indication. Must exist in kg.csv.")

    # Public TPP fitted thermal-shift benchmark input
    parser.add_argument("--tpp_curve_path", type=str, default="data/processed/41467_2024_53238_MOESM3_ESM.xlsx",
                        help="Fitted TPP/temperature-curve table with Gene_Symbol, delta_tm, pVal, pAdj and significant_shift columns.")
    parser.add_argument("--tpp_curve_compound_name", type=str, default="TPP_Curve_Compound",
                        help="Compound label for the fitted TPP curve-shift benchmark table, because the file itself only labels treatment as Compound.")
    parser.add_argument("--tpp_curve_targets", type=str, default="PGAM1",
                        help="Semicolon/comma-separated known target genes for the fitted TPP curve-shift benchmark. Required for true-target benchmark positives.")
    parser.add_argument("--tpp_curve_indication", type=str, default="hepatocellular carcinoma",
                        help="Disease/indication node used to build the KG subnetwork for the fitted TPP curve-shift benchmark.")
    parser.add_argument("--skip_tpp_curve_dataset", action="store_true",
                        help="Skip the fitted TPP curve-shift benchmark dataset even if --tpp_curve_path exists.")

    # Scope and engagement rule
    parser.add_argument("--data_source_scope", type=str, default="both", choices=["both", "inhouse", "public", "tpp"],
                        help="计算范围：both / inhouse / public / tpp。public 同时包含 Public PISA lysate 和 Public PISA cell；tpp 仅运行 Public TPP thermal-shift 数据。")
    parser.add_argument("--engagement_abs_log2fc_cutoff", type=float, default=0,
                        help="engagement 的 abs(log2FC) cutoff；默认 0.2。")
    parser.add_argument("--inhouse_engagement_fdr_cutoff", type=float, default=0.05,
                        help="In-house/Public PISA engagement FDR cutoff. Uses log10_adjp > -log10(cutoff). Default 0.05.")

    # Graph / feature options
    parser.add_argument(
        "--ppi_default_weight", "--default_ppi_weight",
        dest="ppi_default_weight", type=float, default=0.1,
        help=("Default positive weight assigned to protein_protein edges whose KG score is missing, "
              "non-finite, or <= 0. Existing positive PPI scores are retained. "
              "Used by Hit-PPI PageRank and by the PPI layer of DWPR. Default: 1.0."),
    )
    parser.add_argument(
        "--tidpc_consensus_mode", type=str, default="borda_rank",
        choices=["borda_rank", "normalized_mean"],
        help=("TIDPC integration rule. borda_rank keeps the original Borda/rank-sum "
              "consensus: TIDPC_RankSum = P_Rank + DWPR_Rank. normalized_mean "
              "min-max normalizes P_Val and DiseaseWeighted_PageRank within each "
              "compound, averages the normalized scores, and ranks descending by "
              "that mean. Default: borda_rank."),
    )
    parser.add_argument("--top_intermediary_ratio", type=float, default=0.0,
                        help="Subnetwork bridge/predicted-node ratio. Default 0.0 means iTSA-only: no predicted/bridge nodes.")
    parser.add_argument("--max_diff_nodes", type=int, default=500)
    parser.add_argument("--max_bridge_nodes", type=int, default=0)
    parser.add_argument("--max_workers", type=int, default=8)

    # Matrix cache shared by batch benchmark and single-compound API.
    parser.add_argument("--matrix_cache_dir", type=str, default="data/processed/matrix_cache",
                        help="Directory for cached concatenated log2FC/log10_p matrices.")
    parser.add_argument("--rebuild_matrix_cache", action="store_true",
                        help="Force rebuilding cached log2FC/log10_p matrices.")

    # Single-compound API mode. If --single_input_csv is set, batch loading is bypassed.
    parser.add_argument("--single_input_csv", type=str, default=None,
                        help="Single-compound CSV with required Gene Symbol/log2_FC/log10_p columns. nSD is computed from cached Public+In-house background matrices.")
    parser.add_argument("--single_compound_name", type=str, default=None,
                        help="Compound name for single-compound mode; defaults to input filename stem.")
    parser.add_argument("--single_disease_name", type=str, default=None,
                        help="Disease node name in KG for single-compound mode.")
    parser.add_argument("--single_targets", type=str, default="",
                        help="Optional semicolon-separated known targets for benchmark labels in single mode.")
    parser.add_argument("--single_incubation_status", type=str, default="lysate")
    parser.add_argument("--single_public_state", type=str, default="")

    # Plot / control switches
    parser.add_argument(
        "--batch_plot_mode", type=str, default="benchmark", choices=["benchmark", "all", "none"],
        help=("Expensive per-compound network/scatter plots in batch mode: "
              "benchmark=only compounds with >=1 engaged known target (default), "
              "all=legacy behavior, none=skip all per-compound plots. "
              "Candidate/subnetwork CSV tables are still exported."),
    )
    parser.add_argument(
        "--plot_compound_rocs", action="store_true",
        help=("Render one ROC PNG per compound. Disabled by default for speed; "
              "Compound_ROC_AUC_Summary.csv is still computed and saved."),
    )
    parser.add_argument(
        "--export_benchmark_candidate_tables", action="store_true",
        help=("Export repeated full Benchmark_Candidates_With_Consensus_Metrics.csv tables "
              "inside every benchmark group. Disabled by default to avoid redundant large I/O."),
    )
    parser.add_argument(
        "--export_all_candidate_tables", action="store_true",
        help=("Export All_Candidates_Rank_All_Sources.csv and per-source aggregate candidate CSVs. "
              "Disabled by default because per-compound candidate tables are already written."),
    )
    parser.add_argument("--skip_random_disease_control", action="store_true")
    parser.add_argument("--random_disease_samples", type=int, default=50)

    main(parser.parse_args())