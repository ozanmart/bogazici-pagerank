"""Command-line interface for the Bogazici PageRank research pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

from src.crawler import BogaziciCrawler
from src.experiments import (
    experiment_a_pagerank_vs_indegree,
    experiment_b_damping_sensitivity,
    experiment_c_convergence_analysis,
    experiment_d_computational_scalability,
    experiment_e_organizational_structure,
    experiment_f_link_manipulation,
    experiment_g_dataset_size_sensitivity,
    run_harvard_replication,
)
from src.graph_builder import build_nested_datasets
from src.pagerank import compute_and_save_dataset_pagerank, validate_moler_tiny_web
from src.visualization import generate_all_visualizations

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def discover_built_datasets(processed_dir: Path) -> list[str]:
    """Return built dataset names sorted by their page count ascending."""
    found: list[tuple[int, str]] = []
    if not processed_dir.exists():
        return []
    for ds_dir in processed_dir.iterdir():
        meta_path = ds_dir / "metadata.json"
        if ds_dir.is_dir() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            found.append((int(meta["num_pages"]), ds_dir.name))
    found.sort(key=lambda x: x[0])
    return [name for _, name in found]


def _pick_primary_datasets(all_names: list[str], harvard_size: int = 500) -> tuple[str, str]:
    if not all_names:
        raise RuntimeError("No built datasets found. Run 'build' first.")
    harvard_name = f"bogazici{harvard_size}"
    if harvard_name not in all_names:
        harvard_name = all_names[-1]
    largest_name = all_names[-1]
    return harvard_name, largest_name


def run_analysis_pipeline(
    cfg: dict[str, Any],
    project_root: Path,
    selected_experiments: set[str] | None = None,
    do_visualize: bool = True,
) -> dict[str, Any]:
    """Run PageRank validation, experiments A–G, and visualizations strictly offline."""
    paths = cfg["paths"]
    pr_cfg = cfg["pagerank"]
    ds_cfg = cfg["datasets"]

    processed_dir = project_root / paths["processed_dir"]
    tables_dir = project_root / paths["tables_dir"]
    experiments_dir = project_root / paths["experiments_dir"]
    figures_dir = project_root / paths["figures_dir"]

    p_default = float(pr_cfg["default_damping"])
    tol = float(pr_cfg["default_tolerance"])
    max_iter = int(pr_cfg["max_iterations"])
    dense_max_n = int(pr_cfg["dense_max_n"])
    damping_sweep = [float(x) for x in pr_cfg["damping_sweep"]]

    all_names = discover_built_datasets(processed_dir)
    harvard_ds, largest_ds = _pick_primary_datasets(
        all_names, int(ds_cfg.get("primary_harvard_comparison_size", 500))
    )

    # 1. Moler 6-page Tiny Web validation
    tiny_payload = validate_moler_tiny_web(experiments_dir / "moler_tiny_web_validation.json")
    logger.info("Moler 6-page validation exact match to 4dp: %s", tiny_payload["matches_pdf_to_4dp"])

    # 2. Compute & validate PageRank across all nested datasets
    pr_summaries = {}
    for ds_name in all_names:
        pr_summaries[ds_name] = compute_and_save_dataset_pagerank(
            processed_dir=processed_dir,
            tables_dir=tables_dir,
            dataset_name=ds_name,
            p=p_default,
            tol=tol,
            max_iter=max_iter,
            dense_max_n=dense_max_n,
        )

    run_all = selected_experiments is None or "all" in selected_experiments
    want = lambda key: run_all or (selected_experiments is not None and key.lower() in selected_experiments)

    harvard_rep = (
        run_harvard_replication(processed_dir, experiments_dir, harvard_ds, p=p_default, tol=tol)
        if want("harvard")
        else json.loads((experiments_dir / f"harvard_replication_{harvard_ds}.json").read_text())
    )
    largest_rep = harvard_rep
    if largest_ds != harvard_ds:
        if want("harvard"):
            largest_rep = run_harvard_replication(processed_dir, experiments_dir, largest_ds, p=p_default, tol=tol)
        elif do_visualize:
            largest_rep = json.loads((experiments_dir / f"harvard_replication_{largest_ds}.json").read_text())

    exp_a = (
        experiment_a_pagerank_vs_indegree(processed_dir, experiments_dir, largest_ds, p=p_default, tol=tol)
        if want("a")
        else json.loads((experiments_dir / f"experiment_a_pr_vs_indegree_{largest_ds}.json").read_text())
    )
    if harvard_ds != largest_ds and want("a"):
        experiment_a_pagerank_vs_indegree(processed_dir, experiments_dir, harvard_ds, p=p_default, tol=tol)

    exp_b = (
        experiment_b_damping_sensitivity(
            processed_dir, experiments_dir, largest_ds, damping_sweep, default_p=p_default, tol=tol, max_iter=max_iter
        )
        if want("b")
        else json.loads((experiments_dir / f"experiment_b_damping_sensitivity_{largest_ds}.json").read_text())
    )

    exp_c = (
        experiment_c_convergence_analysis(
            processed_dir, experiments_dir, largest_ds, all_names, damping_sweep,
            default_p=p_default, tol=tol, max_iter=max_iter,
        )
        if want("c")
        else json.loads((experiments_dir / "experiment_c_convergence_analysis.json").read_text())
    )

    exp_d = (
        experiment_d_computational_scalability(
            processed_dir, experiments_dir, all_names, p=p_default, tol=tol, max_iter=max_iter, dense_max_n=dense_max_n
        )
        if want("d")
        else json.loads((experiments_dir / "experiment_d_scalability.json").read_text())
    )

    exp_e = (
        experiment_e_organizational_structure(processed_dir, experiments_dir, tables_dir, largest_ds, p=p_default, tol=tol)
        if want("e")
        else json.loads((experiments_dir / f"experiment_e_organizational_{largest_ds}.json").read_text())
    )
    if harvard_ds != largest_ds and want("e"):
        experiment_e_organizational_structure(processed_dir, experiments_dir, tables_dir, harvard_ds, p=p_default, tol=tol)

    exp_f = (
        experiment_f_link_manipulation(processed_dir, experiments_dir, largest_ds, p=p_default, tol=tol)
        if want("f")
        else json.loads((experiments_dir / f"experiment_f_link_manipulation_{largest_ds}.json").read_text())
    )

    exp_g = (
        experiment_g_dataset_size_sensitivity(processed_dir, experiments_dir, all_names, p=p_default, tol=tol)
        if want("g")
        else json.loads((experiments_dir / "experiment_g_dataset_size_sensitivity.json").read_text())
    )

    generated_figs: list[str] = []
    if do_visualize:
        generated_figs = generate_all_visualizations(
            processed_dir=processed_dir,
            experiments_dir=experiments_dir,
            figures_dir=figures_dir,
            harvard_dataset=harvard_ds,
            largest_dataset=largest_ds,
            all_dataset_names=all_names,
            tiny_payload=tiny_payload,
            harvard_rep=harvard_rep,
            largest_rep=largest_rep,
            exp_a=exp_a,
            exp_b=exp_b,
            exp_c=exp_c,
            exp_d=exp_d,
            exp_e=exp_e,
            exp_f=exp_f,
            exp_g=exp_g,
        )
        logger.info("Generated %d publication-quality figures (PNG + SVG).", len(generated_figs))

    return {
        "datasets": all_names,
        "harvard_dataset": harvard_ds,
        "largest_dataset": largest_ds,
        "generated_figures": generated_figs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bogazici-pagerank",
        description="Boğaziçi University PageRank — Web Graph Analysis Using Numerical Methods",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"), help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate-tiny", help="Validate all 5 methods against Moler's 6-page Tiny Web")

    p_crawl = sub.add_parser("crawl", help="Crawl (or resume crawling) Boğaziçi public websites")
    p_crawl.add_argument("--max-pages", type=int, default=None, help="Override target page count")
    p_crawl.add_argument("--no-resume", action="store_true", help="Do not reset interrupted frontier items")

    p_build = sub.add_parser("build", help="Build nested graph datasets from cached crawl database")
    p_build.add_argument("--sizes", type=int, nargs="+", default=None, help="Override dataset sizes")

    p_pr = sub.add_parser("pagerank", help="Compute and validate PageRank on built datasets")
    p_pr.add_argument("--dataset", type=str, default=None, help="Specific dataset name (default: all)")

    p_exp = sub.add_parser("experiment", help="Run individual or all numerical experiments")
    p_exp.add_argument(
        "--name",
        nargs="+",
        default=["all"],
        help="Experiment names: all, harvard, A, B, C, D, E, F, G",
    )

    sub.add_parser("visualize", help="Generate all publication-quality PNG and SVG visualizations")

    p_all = sub.add_parser("run-all", help="Run full pipeline (optional crawl + build + experiments + figures)")
    p_all.add_argument("--skip-crawl", action="store_true", help="Use cached crawl without hitting network")
    p_all.add_argument("--max-pages", type=int, default=None, help="Override crawl target pages")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    config_path = args.config.resolve()
    project_root = config_path.parent
    cfg = load_config(config_path)
    paths = cfg["paths"]

    if args.command == "validate-tiny":
        res = validate_moler_tiny_web(project_root / paths["experiments_dir"] / "moler_tiny_web_validation.json")
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "crawl":
        crawler = BogaziciCrawler(cfg, project_root)
        summary = crawler.run(target_pages=args.max_pages, resume=not args.no_resume)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "build":
        sizes = args.sizes if args.sizes else list(cfg["datasets"]["sizes"])
        built = build_nested_datasets(
            db_path=project_root / paths["raw_db"],
            processed_dir=project_root / paths["processed_dir"],
            target_sizes=sizes,
        )
        print(json.dumps(built, indent=2))
        return 0

    if args.command == "pagerank":
        processed_dir = project_root / paths["processed_dir"]
        tables_dir = project_root / paths["tables_dir"]
        pr_cfg = cfg["pagerank"]
        targets = [args.dataset] if args.dataset else discover_built_datasets(processed_dir)
        out = {}
        for ds in targets:
            out[ds] = compute_and_save_dataset_pagerank(
                processed_dir=processed_dir,
                tables_dir=tables_dir,
                dataset_name=ds,
                p=float(pr_cfg["default_damping"]),
                tol=float(pr_cfg["default_tolerance"]),
                max_iter=int(pr_cfg["max_iterations"]),
                dense_max_n=int(pr_cfg["dense_max_n"]),
            )
        print(json.dumps({k: v["top_10"][:3] for k, v in out.items()}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "experiment":
        selected = {x.lower() for x in args.name}
        res = run_analysis_pipeline(cfg, project_root, selected_experiments=selected, do_visualize=False)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "visualize":
        res = run_analysis_pipeline(cfg, project_root, selected_experiments=set(), do_visualize=True)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "run-all":
        if not args.skip_crawl:
            crawler = BogaziciCrawler(cfg, project_root)
            crawler.run(target_pages=args.max_pages, resume=True)
        build_nested_datasets(
            db_path=project_root / paths["raw_db"],
            processed_dir=project_root / paths["processed_dir"],
            target_sizes=list(cfg["datasets"]["sizes"]),
        )
        res = run_analysis_pipeline(cfg, project_root, selected_experiments={"all"}, do_visualize=True)
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
