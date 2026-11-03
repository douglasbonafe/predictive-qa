# predictive-qa

Rank commits by how likely they are to ship a bug, before they reach production.

This is just-in-time defect prediction: mine a repository's history, label the commits that later needed a fix, train a model on the past, and score new pull requests. Everything runs on `git` and scikit-learn. No issue tracker, no SaaS, no GPU.

I built it to answer a question I kept getting from teams: is "ML for QA" worth wiring into CI, or is it a dashboard nobody reads? The honest answer is in [results/](results/), and it's less flattering than most vendor decks.

## What it does

```
pqa mine      --repo PATH --out data.csv          # features + SZZ labels
pqa evaluate  --data data.csv --report out.md     # rolling, time-ordered evaluation
pqa train     --data data.csv --model model.pkl   # fit on mature history
pqa score     --repo . --model model.pkl --range origin/main..HEAD
```

`score` prints a table you can drop into a PR summary:

```
| Commit                                        | Risk        | Lines     | Why                                          |
|-----------------------------------------------|-------------|-----------|----------------------------------------------|
| `bfc8f983` add `versionchanged` for ctx sig.. | 0.61 (low)  | +67/-11   | lines added, author recent activity, file size |
| `329c32b9` fix dev                            | 0.45 (low)  | +33/-36   | author recent activity, lines added, prior fixes in files |
| `2a8a38b0` support query in methodview        | 0.08 (low)  | +1/-1     | devs on these files, author recent activity, lines deleted |
```

That's the last 12 commits of Flask, scored by a model trained on Flask's own history.

## How it works

**Labels.** SZZ (Śliwerski, Zimmermann & Zeller, 2005). Find commits whose message says they fix something, look at the lines they had to change, and `git blame` those lines in the parent. Whoever last touched them is the bug-inducing commit. It's a heuristic and it's noisy: Herbold et al. (2022) found that only about half of SZZ's "bug fixes" really are. I keep the labels anyway, because everyone in this field works with the same noise, and I say so in every number below.

**Features.** The 14 change metrics from Kamei et al. (2013): size, diffusion, history and author experience. Plus one process metric from Rahman & Devanbu (2013): how many earlier fixes touched the same files. All computed in one forward pass, so no commit ever sees its own future.

**Evaluation.** This is where most predictive QA projects quietly cheat, so it gets the most code:

1. Splits are by time. Train on the past, test on the next slice. Five rolling folds.
2. Labels are as-of. A training commit only counts as buggy if its fix had already landed at the training cutoff.
3. The newest 20% of history is never test data. Its bugs haven't been found yet.
4. Every model is compared against two one-line baselines: "review the biggest commits first" and "review the smallest first".
5. Metrics match a review budget: if you look at the riskiest 20% of commits (or 20% of changed lines), how many bad commits do you catch? And how many commits did you have to open to get there?

## Results

On two mature Python libraries ([full tables](results/)):

| | requests | flask |
|---|---|---|
| Commits touching code | 2,830 | 2,029 |
| Labeled bug-inducing | 17.7% | 20.7% |
| AUC, logistic regression | 0.69 | 0.73 |
| AUC, "biggest commit first" | 0.69 | 0.77 |
| Bugs caught reviewing top 20% of commits, model | 34% | 41% |
| Same, random order | 19% | 22% |
| AUC with the leaky shuffled split | 0.75 | 0.81 |

Three things I didn't expect going in:

**Size is almost the whole signal.** The model roughly doubles what you'd catch at random. So does sorting by `git diff --stat`. With size removed, the remaining features score an AUC of about 0.51. In these repos, history and experience add close to nothing.

**The leaky split adds 6 to 8 points of AUC.** Shuffle commits and use today's labels and the same model looks great. That's the number you'll see in a lot of blog posts.

**Effort-aware metrics are easy to game.** Sorting by smallest change first "catches 78% of bugs with 20% of the lines". It also opens 85% of all commits. Recall@effort without commits-opened next to it is meaningless. This is the critique Huang, Xia & Lo made in 2017, and the numbers here reproduce it.

## So is it useful?

Yes, as a router, not a judge. A score that reliably finds a third to half of the risky commits in a fifth of the PRs is enough to decide who gets a second reviewer and which PRs run the slow suite. It's not enough to block a merge, and the gate in [examples/risk-gate.yml](examples/risk-gate.yml) doesn't by default.

And the "size wins" result points at the real lever. Git history alone runs out of signal fast. The features that should move the needle live outside the log: coverage of the changed lines, how long the PR sat in review, whether CI was flaky on that path, who owns the code. That's the next step for this project.

## Reproduce

```bash
pip install -e '.[dev]'
pytest -q
./scripts/reproduce.sh      # clones requests and flask, regenerates results/
```

## Use it on your repo

Copy [examples/risk-gate.yml](examples/risk-gate.yml) into `.github/workflows/`. It needs `fetch-depth: 0` because SZZ walks the full history. On a few thousand commits, mining and training take seconds.

Read your own `pqa evaluate` report before you trust any score. If your model doesn't beat "biggest commit first", ship the baseline. It's one line of bash and nobody has to explain it in a postmortem.

## References

- Śliwerski, Zimmermann, Zeller. *When Do Changes Induce Fixes?* MSR 2005.
- Kamei et al. *A Large-Scale Empirical Study of Just-in-Time Quality Assurance.* IEEE TSE, 2013.
- Rahman, Devanbu. *How, and Why, Process Metrics Are Better.* ICSE 2013.
- Lewis et al. *Does Bug Prediction Support Human Developers? Findings from a Google Case Study.* ICSE 2013.
- Yang et al. *Effort-Aware Just-in-Time Defect Prediction: Simple Unsupervised Models Could Be Better Than Supervised Models.* FSE 2016.
- Huang, Xia, Lo. *Supervised vs Unsupervised Models: A Holistic Look at Effort-Aware Just-in-Time Defect Prediction.* ICSME 2017.
- Herbold et al. *Problems with SZZ and Features.* Empirical Software Engineering, 2022.

## License

MIT
