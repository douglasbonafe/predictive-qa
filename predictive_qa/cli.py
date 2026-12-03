"""Command line entry point.

    pqa mine      --repo PATH --out data.csv
    pqa evaluate  --data data.csv [--report results.md]
    pqa train     --data data.csv --model model.pkl
    pqa score     --repo PATH --model model.pkl --range BASE..HEAD [--fail-on-high]
    pqa demo      --out DIR
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import build_dataset
from .demo import build_demo_repo, label_quality
from .features import extract_features
from .git_log import read_commits, run_git
from .model import RiskModel, evaluate_naive, evaluate_rolling, train

warnings.filterwarnings("ignore", category=RuntimeWarning)

READABLE = {
    "la": "lines added", "ld": "lines deleted", "lt": "file size",
    "ns": "subsystems touched", "nd": "directories touched", "nf": "files touched",
    "entropy": "change spread", "fix": "is a fix", "ndev": "devs on these files",
    "age": "time since files changed", "nuc": "prior changes to files",
    "exp": "author experience", "rexp": "author recent activity",
    "sexp": "author subsystem experience", "pfix": "prior fixes in files",
}

METRICS = ["auc", "recall@20%commits", "recall@20%effort", "commits opened @20%effort"]


def cmd_mine(args: argparse.Namespace) -> int:
    df = build_dataset(args.repo, max_fix_files=args.max_fix_files)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} commits, {df['buggy'].mean():.1%} labeled bug-inducing -> {args.out}")
    return 0


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.2f} ± {std:.2f}"


def render_report(name: str, df: pd.DataFrame) -> str:
    folds = [f for f in evaluate_rolling(df) if f.scores]
    if not folds:
        return f"## {name}\n\nNot enough labeled history to evaluate.\n"
    lines = [
        f"## {name}",
        "",
        f"{len(df)} commits touching code, {df['buggy'].mean():.1%} labeled bug-inducing by SZZ. "
        f"{len(folds)} rolling folds, each trained on the past and tested on the next 8% of history.",
        "",
        "| Ranker | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for ranker in folds[0].scores:
        cells = []
        for m in METRICS:
            vals = [f.scores[ranker][m] for f in folds]
            cells.append(_fmt(float(np.nanmean(vals)), float(np.nanstd(vals))))
        lines.append(f"| {ranker} | " + " | ".join(cells) + " |")

    naive = evaluate_naive(df)
    lines += [
        "",
        "Same models, shuffled split, labels taken from today (the leaky way):",
        "",
        "| Ranker | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for ranker in ("logistic regression", "gradient boosting"):
        lines.append(f"| {ranker} | " + " | ".join(f"{naive[ranker][m]:.2f}" for m in METRICS) + " |")
    return "\n".join(lines) + "\n"


def cmd_evaluate(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.data)
    report = render_report(args.name or args.data, df)
    print(report)
    if args.report:
        with open(args.report, "w") as fh:
            fh.write(report)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.data)
    model = train(df, maturity_days=args.maturity_days, review_budget=args.budget)
    model.save(args.model)
    print(f"model saved to {args.model} (high-risk threshold {model.threshold:.3f}, base rate {model.bug_rate:.1%})")
    return 0


def score_range(repo: str, model: RiskModel, rev_range: str) -> tuple[str, int]:
    """Markdown risk table for the commits in `rev_range`, plus the high-risk count.

    Features need the whole history behind each commit, so the history is read
    up to the range's tip (the part after ".."), not only the range itself.
    """
    tip = rev_range.split("..")[-1] or "HEAD"
    commits = read_commits(repo, tip)
    target = set(run_git(repo, "rev-list", "--no-merges", rev_range).split())
    feats = pd.DataFrame(extract_features(commits))
    feats = feats[feats["sha"].isin(target)].reset_index(drop=True)
    if feats.empty:
        return "No commits to score in that range.", 0

    feats["risk"] = model.score(feats)
    feats = feats.sort_values("risk", ascending=False)
    high = feats[feats["risk"] >= model.threshold]

    out = ["### Change risk", "",
           f"{len(feats)} commit(s) scored, {len(high)} above the high-risk line ({model.threshold:.2f}).", "",
           "| Commit | Risk | Lines | Why |", "|---|---|---|---|"]
    for i in range(len(feats)):
        row = feats.iloc[[i]]
        r = row.iloc[0]
        why = ", ".join(READABLE[name] for name, _ in model.explain(row)) or "nothing stands out"
        flag = "**high**" if r["risk"] >= model.threshold else "low"
        subject = str(r["message"]).replace("|", "/")[:60]
        out.append(f"| `{r['sha'][:8]}` {subject} | {r['risk']:.2f} ({flag}) | +{r['la']}/-{r['ld']} | {why} |")
    out += ["", "High risk means: get a second reviewer and run the full suite. It does not mean the commit is wrong."]
    return "\n".join(out), len(high)


def cmd_score(args: argparse.Namespace) -> int:
    model = RiskModel.load(args.model)
    text, n_high = score_range(args.repo, model, args.range)
    print(text)
    if args.summary:
        with open(args.summary, "a") as fh:
            fh.write(text + "\n")
    return 1 if (args.fail_on_high and n_high) else 0


def cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.out)
    repo_dir = out / "payments-service"
    print(f"Building synthetic payments-service history in {repo_dir} ...")
    demo = build_demo_repo(repo_dir, n_commits=args.commits)
    truth = demo.truth_frame()
    truth.to_csv(out / "truth.csv", index=False)

    df = build_dataset(str(repo_dir))
    df.to_csv(out / "data.csv", index=False)
    quality = label_quality(truth, df)
    lines = ["## SZZ labels vs. the generator's ground truth", "",
             "| | value |", "|---|---|"]
    for key, value in quality.items():
        lines.append(f"| {key} | {value:.2f} |" if isinstance(value, float) else f"| {key} | {value} |")
    print("\n".join(lines) + "\n")

    report = render_report("payments-service (synthetic)", df)
    (out / "report.md").write_text("\n".join(lines) + "\n\n" + report)
    print(report)

    model = train(df, maturity_days=args.maturity_days)
    model.save(str(out / "model.pkl"))
    text, _ = score_range(str(repo_dir), model, f"main..{demo.feature_branch}")
    print(text)
    print(f"\nArtifacts: {out}/truth.csv, data.csv, report.md, model.pkl")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pqa", description="Just-in-time defect prediction for git repositories.")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mine", help="extract features and SZZ labels from a repository")
    m.add_argument("--repo", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--max-fix-files", type=int, default=10)
    m.set_defaults(func=cmd_mine)

    e = sub.add_parser("evaluate", help="rolling time-ordered evaluation against baselines")
    e.add_argument("--data", required=True)
    e.add_argument("--name")
    e.add_argument("--report")
    e.set_defaults(func=cmd_evaluate)

    t = sub.add_parser("train", help="train the risk model on mature history")
    t.add_argument("--data", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--maturity-days", type=int, default=180)
    t.add_argument("--budget", type=float, default=0.2)
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("score", help="score commits in a range, e.g. origin/main..HEAD")
    s.add_argument("--repo", default=".")
    s.add_argument("--model", required=True)
    s.add_argument("--range", required=True)
    s.add_argument("--summary", help="append the markdown table to this file (e.g. $GITHUB_STEP_SUMMARY)")
    s.add_argument("--fail-on-high", action="store_true")
    s.set_defaults(func=cmd_score)

    d = sub.add_parser("demo", help="end-to-end run on a synthetic repo with known bugs")
    d.add_argument("--out", required=True, help="empty or new directory for the demo")
    d.add_argument("--commits", type=int, default=600)
    d.add_argument("--maturity-days", type=int, default=60)
    d.set_defaults(func=cmd_demo)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
