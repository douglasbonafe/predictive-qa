# predictive-qa

> **Demo project, demo pipeline.** This repository is a portfolio demo, so its CI is a demo too. To save GitHub Actions minutes it does not run on every push or pull request: it runs on a schedule, on the 1st and 16th of each month (about every 15 days), and on demand from the Actions tab. To use it as a real gate, add `push` and `pull_request` triggers back to the workflow. GitHub pauses scheduled workflows after 60 days without repository activity; re-enable them from the Actions tab.

Rank commits by how likely they are to ship a bug, before they reach production.

This is just-in-time defect prediction: mine a repository's history, label the commits that later needed a fix, train a model on the past, and score new pull requests. Everything runs on `git` and scikit-learn. No issue tracker, no SaaS, no GPU.

The question behind it: is "ML for QA" worth wiring into CI, or is it a dashboard nobody reads? The answer from two real repositories is in [results/](results/), and it's less flattering than most vendor decks.

## What it does

```
pqa mine      --repo PATH --out data.csv          # features + SZZ labels
pqa evaluate  --data data.csv --report out.md     # rolling, time-ordered evaluation
pqa train     --data data.csv --model model.pkl   # fit on mature history
pqa score     --repo . --model model.pkl --range origin/main..HEAD
pqa demo      --out DIR                           # all of the above on a synthetic repo with known bugs
```

`score` prints a markdown table you can drop into a PR summary. This one is from `pqa demo` (see below), scoring the three commits of an open feature branch:

```
| Commit | Risk | Lines | Why |
|---|---|---|---|
| `77f8ef0e` Support partial refunds across ledger and FX | 0.99 (**high**) | +36/-36 | lines deleted, change spread, lines added |
| `50d3ead2` Map refund errors to HTTP 422 | 0.34 (low) | +4/-4 | author subsystem experience, prior changes to files |
| `83f4647b` Rename refund reason code constant | 0.13 (low) | +1/-1 | author subsystem experience, prior changes to files |
```

## Demo: a payments service whose bugs are known

On a real repository nobody knows which commits really introduced bugs, so SZZ's labels can't be checked. `pqa demo` builds a repository where they can:

```bash
pqa demo --out /tmp/pqa-demo     # about 30 seconds; needs only git
```

It writes a seeded, fixed-date git history for a fictional payments service (`payments/refunds.py`, `ledger.py`, `currency.py`, `api.py`; five developers, one of whom joins halfway; about 570 commits over a year and a half). While generating it, it records which commits introduced a defect and which later commit fixed it. Bug probability grows with change size and is higher in a developer's first months. The history also contains the failure modes SZZ has in real projects: fixes whose message doesn't say "fix", "fix lint warnings" commits that fix nothing, typo fixes in docs, and defective lines rewritten by someone else before the fix lands.

Then it runs the normal pipeline (`mine`, `evaluate`, `train`) and scores the three commits on an open branch, `feature/partial-refunds` (the table above). The first thing it prints is SZZ checked against the recorded truth:

| | value |
|---|---|
| truly buggy commits (bug fixed by the end of history) | 69 of 571 |
| SZZ labeled buggy | 76 |
| SZZ precision / recall | 0.68 / 0.75 |
| SZZ recall on traceable bugs (fix says "fix", defective line not rewritten) | 1.00 (48 of 48) |

Every miss and every false label comes from the failure modes above, not from the blame logic, and `tests/test_demo.py` asserts exactly that. The run is deterministic: same SHAs, same numbers, every time. These are numbers about a generator I wrote, not about real software; they show the mechanics, the real-repo results are below.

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
| AUC, logistic regression without size features (la, ld, lt) | 0.60 | 0.62 |
| Bugs caught reviewing top 20% of commits, model | 34% | 41% |
| Same, random order | 19% | 22% |
| AUC with the leaky shuffled split | 0.75 | 0.81 |

Means over five rolling folds; the full tables with standard deviations are in `results/`. Upstream commits are pinned in `scripts/reproduce.sh`.

Three things I didn't expect going in:

**Size is most of the signal.** The model roughly doubles what you'd catch at random. So does sorting by `git diff --stat`, which matches the model on requests and beats it on flask. Take out the three size features and the AUC drops to 0.60-0.62: history and experience carry some signal, but less than size alone.

**The leaky split adds 6 to 8 points of AUC.** Shuffle commits and use today's labels and the same model looks great. That's the number you'll see in a lot of blog posts.

**Effort-aware metrics are easy to game.** Sorting by smallest change first "catches 78% of bugs with 20% of the lines" on requests. It also opens 85% of all commits. Recall@effort without commits-opened next to it is meaningless. This is the critique Huang, Xia & Lo made in 2017, and the numbers here reproduce it.

## So is it useful?

Yes, as a router, not a judge. A score that reliably finds a third to half of the risky commits in a fifth of the PRs is enough to decide who gets a second reviewer and which PRs run the slow suite. It's not enough to block a merge, and the gate in [examples/risk-gate.yml](examples/risk-gate.yml) doesn't by default.

And the "size wins" result points at the real lever. Git history alone runs out of signal fast. The features that should move the needle live outside the log: coverage of the changed lines, how long the PR sat in review, whether CI was flaky on that path, who owns the code. None of those are in this project yet.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q                     # 39 tests, about 30 s
pqa demo --out /tmp/pqa-demo  # end-to-end on the synthetic repo
./scripts/reproduce.sh        # clones requests and flask at pinned commits, regenerates results/
```

`reproduce.sh` needs network access and took about 70 seconds here. If `evaluate` crawls on a busy machine, set `OMP_NUM_THREADS=1`: scikit-learn's gradient boosting uses OpenMP and slows down badly when the cores are oversubscribed.

## Tests and CI

GitHub Actions (`.github/workflows/ci.yml`) runs on the 1st and 16th of each month and on demand, on Python 3.11 and 3.12, with the locked dependencies: the test suite, then `pqa demo` end to end. No network or secrets are needed.

The SZZ tests build small git repositories inside the test, with fixed authors and dates, and assert exactly which commits get blamed: two inducing commits behind one fix, whitespace-only reformatting seen through, comment lines and docs ignored, fixes that only add lines, fixes touching too many files, and messages without a fix keyword. Other tests check that training labels only use fixes known at the cutoff, that features never look ahead, the effort metrics by hand, and the CLI end to end.

## Limits

- SZZ labels are a proxy. The demo shows how they go wrong; on real repositories you can't measure it.
- Fix commits are found by message keywords only, in English.
- `score` reads the history up to the tip of the range, so the range's commits must be reachable in the local clone (`fetch-depth: 0` in CI).
- No issue-tracker linking, no refactoring-aware SZZ variants, no cross-project models.

## Use it on your repo

Copy [examples/risk-gate.yml](examples/risk-gate.yml) into `.github/workflows/`. It needs `fetch-depth: 0` because SZZ walks the full history. Mining requests (2,830 commits) or flask (2,029) took under 20 seconds each here.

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
