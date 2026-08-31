# Rosetta Human Baselines

Code and data behind the post [Mapping AI capabilities to human expertise on the Rosetta Stone scale](https://www.lesswrong.com/posts/cfbdyJGbHkY8rPesE/mapping-ai-capabilities-to-human-expertise-on-the-rosetta-1) (GPAI Policy Lab, March 2026).

The [Rosetta Stone paper](https://arxiv.org/abs/2512.00193), which underpins the [Epoch Capabilities Index](https://epoch.ai/eci), places models and benchmarks on one common difficulty scale. The ranking matches intuition, but the number itself is hard to read: knowing that Gemini 2.5 Pro has a capability of 2.54 means little on its own.

This repository anchors that scale in human terms. Human performance baselines, collected from the literature on the same benchmarks models are already evaluated on, are entered into the Rosetta database as **pseudo-models** and fitted alongside them. Restricted to technical and scientific benchmarks, the calibrated scale reads:

| Group | Capability | Where it lands |
|---|---|---|
| Average Human | 0.55 | below every model in the database |
| Skilled Generalist | 1.54 | just under Claude 3 Opus |
| Domain Expert | 2.54 | level with Gemini 2.5 Pro |
| Committee of Domain Experts | 2.97 | above GPT-5, the strongest model at 2.81 |
| Top Performer | 4.53 | well beyond the frontier |

Frontier models crossed Average Humans in December 2022, Skilled Generalists in February 2024 and Domain Experts in May 2025. Linear extrapolation of the top three models at each release date reaches Top Performer around October 2027 (95% CI: May 2027 – March 2028). That is a trajectory for building intuition, not a forecast: benchmarks remain imperfect proxies and the human baseline data is sparse.

Sitting at Domain Expert level on a benchmark is also not the same as doing an expert's job. Real tasks involve ambiguity, social context, judgment under uncertainty and prolonged iterative work, all of which benchmarks deliberately strip away.

## An overlay, not a fork

Nothing here reimplements the fit. `fit_statistical_model` is Epoch's, untouched; the contribution is the data and the loading path around it. The files are meant to be dropped into a clone of [`epoch-research/benchmark-stitching`](https://github.com/epoch-research/benchmark-stitching), replacing the two modules of the same name, after which upstream's own `analysis/model_fit.ipynb` and `analysis/forecasting.ipynb` produce the post's figures.

```
data_loader.py    upstream loader + human baselines as pseudo-models, PRBench Finance,
                  and coverage/date filters that let the human groups through
fit.py            upstream fit untouched, + the PCA and multidimensional helpers
                  the exploratory notebooks in analysis/ call
data/             the four human baseline tables, PRBench Finance scores, the model
                  registry with the human groups added, benchmark metadata
analysis/         exploratory multi-axis notebooks (see "The single axis")
```

Only what changed is tracked. `benchmarks_runs.csv` and the thirty-odd `external_benchmark_*.csv` files stay in the clone, untouched.

```bash
git clone https://github.com/epoch-research/benchmark-stitching
cp data_loader.py fit.py benchmark-stitching/
cp data/* benchmark-stitching/data/
cp analysis/* benchmark-stitching/analysis/
cd benchmark-stitching && uv run jupyter lab analysis/model_fit.ipynb
```

Four files overwrite upstream ones, all deliberately: the two modules, `data/model_versions.csv` (the human groups are registered there, with a placeholder release date) and `data/benchmark_optim.csv` (PRBench Finance added).

## The baseline tiers

Four tiers, plus an aggregated committee variant for each. The structure is not a design choice, it is what the literature offers: researchers report scores in minimally defined clusters, and these are the clusters that recur.

1. **Average Human** — crowd workers (MTurk) or non-specialized participants.
2. **Skilled Generalist** — advanced education outside the target domain, e.g. PhD students in unrelated fields, skilled professionals.
3. **Domain Expert** — PhD-level specialists in the relevant domain, or expert professionals.
4. **Top Performer** — elite performers: Fields medallists, IMO gold medallists, top-5% test takers, best reported result.
5. **Committees** — majority votes or average team scores for any of the above. Individual expert scores are not a ceiling on what humans can do, and models are increasingly compared to teams rather than individuals.

Finer resolution, distinguishing a second-year PhD student from a senior researcher, would be useful; the literature does not yet label enough data consistently to support it.

`data/` carries four variants of the same table, all with one row per (benchmark, group) and a `note` column recording who exactly was tested:

| File | Rows | Contents |
|---|---|---|
| `human_runs_technical.csv` | 14 | technical and scientific baselines only — the main analysis, Appendix 2 of the post |
| `human_all_runs.csv` | 23 | every baseline found, including the human-easy benchmarks — Appendix 3 |
| `human_all_runs_with_fillers.csv` | 37 | the above plus filler rows: where Average Human scored above 0.8, higher tiers are set to 1.0 |
| `human_runs.csv` | 33 | what `data_loader.py` actually reads. Swap in one of the three above to change variant. |

The fillers are deliberately rough. Their point is not their values but to simulate what the baseline scaffolding would look like with uniform coverage across difficulty levels.

Two methodological choices are worth knowing before rerunning anything. **PRBench Finance** was added to the database as a test case for pushing Rosetta into professional domains; it is the one benchmark that yields a Committee of Domain Experts point outside mathematics. And in the main analysis the **difficulty anchor defining zero moves from WinoGrande to ScienceQA** (difficulty 0.776), since WinoGrande is one of the benchmarks removed.

## The single axis

Rosetta assumes one latent factor of capability behind all tasks. Humans do respect a hierarchy: someone who solves a PhD-level chemistry problem will also answer a common-sense question about spatial scenarios. Models routinely invert that ordering, and some benchmarks (ARC-AGI, HellaSwag, VPCT) were built precisely to be trivial for humans and hard for AI. Feeding those into a single-axis fit makes average humans look far more capable than they are on technical work, and distorts the placement of every other benchmark.

The main analysis therefore filters to benchmarks where the human and AI difficulty axes are roughly aligned, removing eight of thirty-eight entirely, model scores included: ARC-AGI, TriviaQA, HellaSwag, OpenBookQA, PIQA, SimpleBench, VPCT and WinoGrande. The committed `data_loader.py` still lists them in the `benchmarks` array, most tagged `#Commonsense`; comment them out for the main run, leave them in for Appendix 3.

`analysis/` holds the exploratory attempt at the obvious alternative, several latent axes instead of one: PCA, probabilistic PCA, exploratory MIRT, and a bifactor MIRT with a Schmid-Leiman transformation. It stayed exploratory. That line of work continues properly in [`Multiaxis_ECI`](https://github.com/General-Purpose-AI-Policy-Lab/Multiaxis_ECI), which rebuilds the index as a Bayesian K-axis Beta-MIRT and fits the human tiers inside the model rather than plotting them on top. Nothing in `analysis/` feeds the post's figures.

## Limitations

**Data sparsity is the binding constraint.** Most groups have two to four data points, and coverage collapses outside a group's primary domain. What is missing is a cross-difficulty map of human performance per skill family: experts on easy and medium benchmarks to establish a real ceiling, average participants on hard benchmarks to anchor the bottom, and consistent coverage across categories.

**Human scores are not comparable the way model scores are.** They come from different studies with wildly varying sample sizes (thousands of crowd workers against a handful of experts), incentives, time limits and tool access. That noise compounds with ceiling effects on the easy benchmarks. [Wei et al. (ICML 2025)](https://arxiv.org/abs/2506.13776) make the same point over 115 baselines and propose a reporting checklist; it is a reasonable standard to ask of future evaluations.

**The benchmarks stop discriminating.** Models saturate existing sets faster than new ones appear. The two hardest here, GSO-Bench and FrontierMath, approach professional standards in simplified settings, which is why elite individual performance still reads as out of reach. Extending into finance, law, medicine and software, where real human performance data exists, and breaking results down by domain would show where models have actually crossed expert level rather than where the aggregate flatters them.

## Resources

- Rosetta Stone paper: <https://arxiv.org/abs/2512.00193>, code at [`epoch-research/benchmark-stitching`](https://github.com/epoch-research/benchmark-stitching)
- Epoch Capabilities Index: <https://epoch.ai/eci>
- Human baseline reporting checklist, Wei et al.: <https://arxiv.org/abs/2506.13776>
- Epoch on benchmark scores carrying more than one dimension: [Benchmark Scores = General Capability + Claudiness](https://epoch.ai/gradient-updates/benchmark-scores-general-capability-claudiness)
- PRBench Finance leaderboard: <https://scale.com/leaderboard/prbench-finance>

## License

CC-BY-4.0 ([LICENSE](LICENSE)) over the modifications, the curated human baseline tables and the analysis notebooks.

`data_loader.py` and `fit.py` are derived from `epoch-research/benchmark-stitching` (MIT, Epoch AI). The upstream benchmark scores and the human baselines carry the terms of their own sources: Epoch AI is CC-BY, Scale has no open license, and each human score is attributed row by row in the `source` column. What to credit when republishing: [NOTICE.md](NOTICE.md).
