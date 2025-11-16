import argparse
import json
import sys
from pathlib import Path

from .nlp import parse_query
from .utils import write_json, to_printable_json
from .geo import download_series_matrix, series_matrix_to_csv
from .report import write_html
from .config import load_config, merge_cli_config


def cmd_nl(args: argparse.Namespace) -> int:
    intent = parse_query(args.text)
    print(to_printable_json(intent))
    out = Path("outputs") / "intent.json"
    write_json(intent, str(out))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    intent = parse_query(args.text)
    try:
        from .geo import search_datasets
        results = search_datasets(args.text)
        payload = {"intent": intent, "results": results}
        print(to_printable_json(payload))
        out = Path("outputs") / "search_results.json"
        write_json(payload, str(out))
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_download(args: argparse.Namespace) -> int:
    acc = args.accession
    dl = download_series_matrix(acc)
    print(to_printable_json(dl))
    if dl.get("status") == "downloaded":
        from .geo import build_expression_for_gse, build_feature_map_for_gse
        exp = build_expression_for_gse(acc)
        print(to_printable_json(exp))
        fmap = build_feature_map_for_gse(acc)
        print(to_printable_json(fmap))
    return 0

def cmd_analyze(args: argparse.Namespace) -> int:
    try:
        from .pipeline import run_pipeline
        config = {}
        if getattr(args, "config", None):
            try:
                config = load_config(args.config)
            except Exception:
                config = {}
        if args.groups:
            config["groups_file"] = args.groups
        if args.batch:
            config["batch_file"] = args.batch
        if getattr(args, "feature_map_file", None):
            config["feature_map_file"] = args.feature_map_file
        if getattr(args, "covariates", None):
            config["covariates_file"] = args.covariates
        if getattr(args, "padj_cutoff", None):
            config["padj_cutoff"] = args.padj_cutoff
        if getattr(args, "lfc_cutoff", None):
            config["lfc_cutoff"] = args.lfc_cutoff
        if getattr(args, "enrich_sets", None) and args.enrich_sets:
            config["enrich_sets"] = [s.strip() for s in args.enrich_sets.split(",") if s.strip()]
        if getattr(args, "contrast", None):
            config["contrast"] = args.contrast
        if getattr(args, "pairs_file", None):
            config["pairs_file"] = args.pairs_file
        if getattr(args, "top_n", None):
            config["top_n"] = args.top_n
        result = run_pipeline(input_path=args.input, config=config)
        print(to_printable_json(result))
        out = Path("outputs") / "analysis_result.json"
        write_json(result, str(out))
        rep = Path("outputs") / "report.html"
        result["title"] = "GEO分析报告"
        write_html(result, str(rep))
        print(str(rep))
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_gui(args: argparse.Namespace) -> int:
    try:
        from .gui import launch_gui
        launch_gui()
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_web(args: argparse.Namespace) -> int:
    try:
        from .web import launch_web
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8000)
        launch_web(host=host, port=port)
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_rnaseq(args: argparse.Namespace) -> int:
    try:
        from .rnaseq import load_salmon_quants, load_featurecounts
        if args.mode.lower() in ["tpm", "numreads"]:
            val = "TPM" if args.mode.lower() == "tpm" else "NumReads"
            res = load_salmon_quants(args.quants_dir, value_col=val)
            print(to_printable_json(res))
        elif args.mode.lower() == "featurecounts":
            res = load_featurecounts(args.quants_dir)
            print(to_printable_json(res))
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_meta(args: argparse.Namespace) -> int:
    try:
        from .meta import run_meta
        res = run_meta(args.config)
        print(to_printable_json(res))
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_package(args: argparse.Namespace) -> int:
    try:
        from .pack import zip_outputs
        p = zip_outputs()
        print(p)
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_sra(args: argparse.Namespace) -> int:
    try:
        from .sra import search_sra
        res = search_sra(args.text)
        print(to_printable_json(res))
        return 0
    except Exception as e:
        print(str(e))
        return 1


def cmd_ml(args: argparse.Namespace) -> int:
    try:
        from .ml import run_ml
        res = run_ml(
            input_path=args.input,
            labels_path=args.labels,
            task=args.task,
            algo=args.algo,
            feature_select=args.feature_select,
            top_n=int(args.top_n) if args.top_n else 100,
            cv=int(args.cv) if args.cv else 5,
            test_size=float(args.test_size) if args.test_size else 0.2,
            batch_file=args.batch if getattr(args, "batch", None) else "",
            covariates_file=args.covariates if getattr(args, "covariates", None) else "",
            search=args.search if getattr(args, "search", None) else "",
        )
        print(to_printable_json(res))
        if args.task == "survival":
            from .report import write_survival_html
            out = Path("outputs") / "survival_report.html"
            write_survival_html(res, str(out))
        else:
            from .report import write_ml_html
            out = Path("outputs") / "ml_report.html"
            write_ml_html(res, str(out))
        print(str(out))
        return 0
    except Exception as e:
        print(str(e))
        return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="geo-pipeline")
    sub = p.add_subparsers(dest="command")

    p_nl = sub.add_parser("nl", help="解析自然语言意图")
    p_nl.add_argument("text", type=str)
    p_nl.set_defaults(func=cmd_nl)

    p_search = sub.add_parser("search", help="检索GEO数据集")
    p_search.add_argument("text", type=str)
    p_search.set_defaults(func=cmd_search)

    p_dl = sub.add_parser("download", help="下载GEO series matrix")
    p_dl.add_argument("accession", type=str)
    p_dl.set_defaults(func=cmd_download)

    p_analyze = sub.add_parser("analyze", help="一键分析表达矩阵")
    p_analyze.add_argument("input", type=str)
    p_analyze.add_argument("--config", type=str)
    p_analyze.add_argument("--groups", type=str)
    p_analyze.add_argument("--batch", type=str)
    p_analyze.add_argument("--feature_map_file", type=str)
    p_analyze.add_argument("--covariates", type=str)
    p_analyze.add_argument("--padj_cutoff", type=float)
    p_analyze.add_argument("--lfc_cutoff", type=float)
    p_analyze.add_argument("--enrich_sets", type=str)
    p_analyze.add_argument("--contrast", type=str)
    p_analyze.add_argument("--pairs_file", type=str)
    p_analyze.add_argument("--top_n", type=int)
    p_analyze.set_defaults(func=cmd_analyze)

    p_gui = sub.add_parser("gui", help="启动GUI")
    p_gui.set_defaults(func=cmd_gui)
    p_web = sub.add_parser("web", help="����Web UI")
    p_web.add_argument("--host", type=str, default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8000)
    p_web.set_defaults(func=cmd_web)


    p_rna = sub.add_parser("rnaseq", help="RNA-seq定量导入与合并")
    p_rna.add_argument("quants_dir", type=str)
    p_rna.add_argument("--mode", type=str, default="NumReads")
    p_rna.set_defaults(func=cmd_rnaseq)

    p_meta = sub.add_parser("meta", help="多队列元分析")
    p_meta.add_argument("config", type=str)
    p_meta.set_defaults(func=cmd_meta)

    p_pkg = sub.add_parser("package", help="打包输出目录为zip")
    p_pkg.set_defaults(func=cmd_package)

    p_sra = sub.add_parser("sra", help="SRA检索")
    p_sra.add_argument("text", type=str)
    p_sra.set_defaults(func=cmd_sra)

    p_ml = sub.add_parser("ml", help="机器学习自动化分析")
    p_ml.add_argument("input", type=str)
    p_ml.add_argument("--labels", type=str, required=True)
    p_ml.add_argument("--task", type=str, default="classify")
    p_ml.add_argument("--algo", type=str, default="logistic")
    p_ml.add_argument("--feature_select", type=str, default="topde")
    p_ml.add_argument("--top_n", type=int, default=100)
    p_ml.add_argument("--cv", type=int, default=5)
    p_ml.add_argument("--test_size", type=float, default=0.2)
    p_ml.add_argument("--batch", type=str)
    p_ml.add_argument("--covariates", type=str)
    p_ml.add_argument("--search", type=str, default="")
    p_ml.set_defaults(func=cmd_ml)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
