"""Command line entry point.

    pqa mine      --repo PATH --out data.csv
    pqa evaluate  --data data.csv [--report results.md]
    pqa train     --data data.csv --model model.pkl
    pqa score     --repo PATH --model model.pkl --range BASE..HEAD [--fail-on-high]
"""

from __future__ import annotations

import argparse
import sys
import warnings

import numpy as np
import pandas as pd

from .dataset import build_dataset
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


def cmd_score(args: argparse.Namespace) -> int:
    model = RiskModel.load(args.model)
    commits = read_commits(args.repo)
    target = set(run_git(args.repo, "rev-list", "--no-merges", args.range).split())
    feats = pd.DataFrame(extract_features(commits))
    feats = feats[feats["sha"].isin(target)].reset_index(drop=True)
    if feats.empty:
        print("No commits to score in that range.")
        return 0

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
    text = "\n".join(out)
    print(text)
    if args.summary:
        with open(args.summary, "a") as fh:
            fh.write(text + "\n")
    return 1 if (args.fail_on_high and len(high)) else 0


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

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
