# Decisions

Each entry gives the choice, the reason and what would change it.

### ADR-001: Selected stack
Use the stack fixed in the project brief. No database server, message queue, GPU framework or paid API. All 17 libraries install together, and the test suite uses each of them (mainly `tests/integration/test_stack.py`).

### ADR-002: Python 3.11, with capped scientific libraries
Python 3.11 is required by the brief and works today. However, current NumPy, SciPy, scikit-learn and SHAP releases have **dropped it**, so those four are held at the last compatible series. They will receive no further updates here, and Python 3.11 itself reaches end of life in October 2027, after which Streamlit Cloud will not run it.
*Revisit:* moving to 3.12 is recommended before Stage 03. It needs owner approval.

### ADR-003: One package and one lockfile
Research and development share `uv.lock`. CI installs with `--locked`, so an outdated lock fails.

### ADR-004: Strict configuration
Pydantic models reject unknown keys and unsafe values. Shuffled validation, a zero execution lag, zero-cost-only reporting and budgets above the agreed caps cannot be expressed. Each configuration has a SHA-256 fingerprint.

### ADR-005: Kaggle data accepted for development, with limited claims
It is the only approved price source, downloads without login and passes integrity checks well enough to use. It contains no delisted companies, so absolute performance claims are barred. *Accepted by the owner on 2026-12-27.*

### ADR-006: Separate dashboard dependencies (extended by ADR-071)
Streamlit Cloud would otherwise install the full research environment from the root `uv.lock`. A three-package `dashboard/requirements.txt` takes priority. A test keeps its versions equal to the lock.

### ADR-007: Sample starts on 2005-02-25
Only 365 securities have earlier history, selected in an unknown way. Using them would add a second selection bias.

### ADR-008: Four test folds of 378 days
One-year folds would give four years of test data; 18-month folds give six, which improves statistical power while leaving over 1,000 training days in the first fold. The cost is that 2008 stays in training.

### ADR-009: Purge by the longest label in every fold
All horizons share the same folds, so horizon comparisons (H4) use identical test dates. The 5-day model loses 16 training days as a result.

### ADR-010: One holdout for both profiles
If the demo used later data freely, it would reveal the research holdout. Both start it on 2016-01-04, enforced by a test.

### ADR-011: Interpret symbolic expressions
DEAP's `gp.compile` calls Python's `eval`. Expressions are walked node by node over an allowlist instead, and a source scan blocks `eval` and `exec`. DEAP still handles tree generation and evolution. The scan catches direct calls only, so review is still needed.

### ADR-012: No public market data
The Kaggle licence cannot be confirmed at its origin, and the French library prohibits redistribution. Files are downloaded when needed, verified by hash, and ignored by Git.

### ADR-013: CI actions pinned to commits
Tags can be moved; commit hashes cannot. The workflow has read-only permissions.

### ADR-014: yfinance deferred
It is optional and nothing needs it yet, so no unused dependency or adapter was added.

### ADR-015: Dataset pinned by checksum
The archive must match one SHA-256 value. Files are written under a temporary name and renamed only once verified, because an interrupted copy otherwise looks complete. This happened during development.

### ADR-016: Quarantine, never repair
Rows that break a rule move to `quarantine.parquet` with a reason. Nothing is corrected or forward-filled. Rules use only the row itself: misplaced decimals such as a 0.90 close against an 89.84 low are caught the same day, so cleaning needs no future prices.

### ADR-017: Large moves are reported, not removed
Moves above 50% inside the universe were listed and reviewed: all ten fall on known 2007–2009 financial-crisis dates. Removing such rows automatically would delete real events.

### ADR-018: Dataset-scoped security identifiers
`security_id` is `kus:<file name>`. It is stable within one dataset version and is not a permanent identifier. Types come from ticker suffixes, so unsuffixed foreign listings and closed-end funds remain "unclassified" and eligible.

### ADR-019: Fundamentals cannot be enabled yet
Joining by today's ticker would attach the wrong company to some past dates. The configuration accepts only `enabled: false` until historical links are verified.

### ADR-020: First-reported fundamentals
A restatement never replaces the first value, even after it is published. This follows the project brief. It ignores information that real investors would have had, but it cannot leak.

### ADR-021: Holdout hidden by default
`store.connect` filters dated tables to before 2016-01-04 unless `include_holdout=True`, and the stored universe stops there. Data-quality counts cover all dates, but use no returns as results.

### ADR-022: Dividend gap marked, not filled
Rebuilding pre-2011 dividends would need corporate-action records that no approved source provides. Rows are labelled and the protocol limits which tests cross the boundary.

### ADR-023: Demo memory budget raised from 2 GB to 8 GB
Choosing the 30 most liquid stocks requires reading all of them. The demo build was measured at about 5 GB.

### ADR-024: Labels run from open to open
A signal computed after the close of *t* can first trade at the open of *t+1*. This follows the owner's Stage 03 specification and replaces the draft close-to-close label.

### ADR-025: Factors computed on security-by-session matrices
One row per security makes it impossible for a window to cross securities, and gives all windows the same exchange calendar. Each window is summed separately. Running totals would be faster, but let a changed value leave rounding traces in other windows.

### ADR-026: Benchmark-relative momentum is adjusted for beta
Subtracting the same SPY return from every stock changes no cross-sectional rank, so it would only copy plain momentum. Subtracting beta × SPY return gives a different factor.

### ADR-027: Newey–West with 2h lags
Labels overlap for h−1 sessions. Newey–West gives less weight to longer lags, so h−1 lags would miss about 40% of the overlap covariance at h = 5. In a simulation with no true effect, ordinary errors reject more than 25% of the time at the 5% level; this rule stays below 11%.

### ADR-028: Selection repeated inside every training window
Selecting once on the whole development period would let models see their own test windows.

### ADR-029: Public factor tables are aggregates only
`factor_values.parquet` and the labels hold security-level data and stay in `data/research/`. A test rejects any public table with a security column.

### ADR-030: Models never load 2015
The owner asked for a holdout from 2015. Factor statistics had already used that year, so it is sealed from modelling but not called untouched. Only 2016 onwards is.

### ADR-031: One parameter search, before the validation years
Searching on the validation years would make the reported results optimistic. Repeating the search inside every window would take 80 LightGBM trials per family instead of the permitted 20. One search on 2008 to 2010 avoids both, at the price of parameters that may suit the crisis years.

### ADR-032: Rank target for regression
Weekly returns have extreme outliers that dominate squared error. The rank within a session matches what is evaluated, and was fixed in the protocol from the start.

### ADR-033: A simple model stays unless LightGBM proves better
LightGBM must beat ridge, Elastic Net and momentum with 97.5% intervals. The tie goes to the model that is easier to explain.

### ADR-034: Split manifest checked at run time
The experiment stops if its windows differ from the committed manifest, so dates cannot drift after results are known.

### ADR-035: Native LightGBM files, kept local
Models are saved in LightGBM's text format, which loads without running code. Pickle files are not used. The registry, parameters and feature order are published in `experiment.json`; the model files and security-level predictions stay in `data/research/`.

### ADR-036: The symbolic search never sees the comparison years
Fitness could have used 2011 to 2014, but any gain on those years would then be partly selection. The cost is that the search cannot adapt to later markets.

### ADR-037: DEAP evolves trees but does not run them
`gp.compile` and `PrimitiveTree.from_string` both pass text to `eval`. Trees are converted to plain nodes and interpreted from a fixed operator table. A test rejects both DEAP functions anywhere in the source.

### ADR-038: No time operators in the grammar
An operator that shifts or averages rows would cross from one security to another in a flat table. All rolling work stays in the tested registry.

### ADR-039: Denominators are floored rather than replaced by a constant
Returning 1 for a zero denominator, as is common, creates a jump that a search can exploit. Raising the denominator to 0.01 keeps the output large and of the right sign.

### ADR-040: Retained expressions must differ from each other
A plain list of the best 20 would mostly hold variants of the winner. The 0.8 correlation limit is the one used for manual factors.

### ADR-041: Noise controls swap return paths between stocks
Shuffling single returns would remove overlap and make noise look too weak. Swapping whole paths inside 63-session blocks keeps their distribution, their overlap and the common market movement.

### ADR-042: Expression values are computed for the whole universe, not the labelled rows
The modelling table drops stocks without a forward return. Ranking an expression inside that table leaks which stocks have prices later. Values are therefore computed on the full panel and then looked up. A test requires a value for members without a label.

### ADR-043: Portfolio settings have their own file and fingerprint
Costs were part of the research configuration, so changing one would have invalidated every factor and model. Nothing upstream reads them.

### ADR-044: Models score every universe member before trading
The out-of-fold file omits stocks without a later return. Choosing the top 10 from it would use knowledge of the future (see ADR-042).

### ADR-045: An own engine instead of a backtesting library
The engine is about 200 lines of NumPy with hand-worked fixtures. It makes the cash, cost and missing-price rules explicit. Positions are research-equivalent units, because adjusted prices do not give historical share counts.

### ADR-046: Weights are set after costs
Setting weights on equity before costs would leave a long-only portfolio with slightly negative cash, a hidden loan. The engine solves for equity after costs instead.

### ADR-047: A position that cannot be sold uses up its side's capital
Other targets shrink by its value until it can be traded. Otherwise a missing price would create leverage.

### ADR-048: The daily SPY curve is not published
A buy-and-hold curve is the price history rescaled, which the data rules do not allow to be redistributed. Its summary statistics are published.

### ADR-049: The equal-weight universe is the main benchmark
It carries the same survivorship bias as the portfolios. SPY does not, so beating SPY could come from the bias alone.

### ADR-050: Volumes known to be wrong count as untraded
The vendor's error in BRK-B and AIG volumes could be guessed at and divided out. Excluding the sessions invents nothing. The dates are written in the source module, where they can be reviewed. A minimum median volume of 100 units covers stocks whose old volumes were rounded away by later splits.

### ADR-051: The invented test market has outsiders and changing membership
With every stock always a member, code that ignored membership passed all tests. Planting mistakes in copies of the code showed this. The invented market now resembles the real one, where most stored prices belong to non-members.

### ADR-052: Negative controls are a command, not a one-off script
`latentalpha-audit` repeats them on the real development data, so that they can be run again after any change. Their results are published like any other.

### ADR-053: Slow signals must also beat random signals of the same speed
Newey-West errors and the block bootstrap allow for overlapping labels, not for a ranking that barely changes for months. On random signals they therefore report significance too often. Comparing with random signals of equal persistence on the same returns exposes this. It adds to the usual test and does not replace it: random signals do not share bets across similar stocks, so for real factors this null alone is too narrow. Earlier tests are left as they were, because the correction can only weaken claims, and none was made.

### ADR-054: The holdout has its own command that refuses to run twice
Normal code cannot load holdout prices. `latentalpha-holdout open` checks the committed manifest against code, settings, local data and published results first. Its rehearsal mode repeats 2011 to 2014 through the same code and must reproduce the published numbers exactly, so that an error is found before the only run.

### ADR-055: Monitoring has its own settings and never reloads holdout prices
Changing a warning limit must not invalidate a model, so `configs/monitoring.yaml` has its own fingerprint. The holdout was opened once. For 2015 to 2017 monitoring uses only the daily ICs published then, and leaves input drift unchecked for those years.

### ADR-056: Explanations must first reproduce the published scores
`latentalpha-explain` loads the saved models, scores every validation row again and stops if any score or yearly IC differs by more than 1e-6. Contributions must add up to the score. Otherwise an explanation could describe another model.

### ADR-057: Drift is measured on raw factor values, with limits taken from the training data
Model inputs are ranks within a session and always have the same distribution, so checking them would never raise a warning. The usual PSI limit of 0.25 is often passed inside the training window itself, because volatility comes in waves. A warning therefore also needs to exceed the 95th percentile of training blocks.

### ADR-058: The public page only reads files
The server has little memory. The page imports pandas, Plotly and Streamlit, never SHAP, LightGBM or this package. A test checks this.

### ADR-059: Single predictions are published without the stock or date
Input values appear only as a band from 1 to 10, and bands with fewer than 20 rows are left out. The identities stay in the local, ignored data folder. This keeps the examples traceable without publishing single-stock data.

### ADR-060: A rolling IC is dated when its last label is known
Dating it at the decision would show skill that nobody could have measured yet.

### ADR-061: Warnings start a review, and no code replaces the selected model
Simulations show that the deterioration warning fires in about half of four-year histories even for a steady, good signal. Promotion needs data never used before, a paired interval above zero and the owner's approval. No such data exist today.

### ADR-062: The regime test is checked with a shifted calendar
Market regimes come in long spells, so few independent comparisons exist. Moving the calendar against the ICs keeps the spells and removes any real link. The test then shows how often it finds something in nothing.

### ADR-063: The Backtesting Studio looks up simulations that were run beforehand
A public server cannot hold the panel, and rule 6 forbids publishing it. `latentalpha-terminal` therefore simulates 80 portfolios once, on 2011 to 2014, and publishes their daily returns before costs. The period and the cost are then applied by arithmetic. With 10 names only equal weights are offered, because the 10% limit fixes every weight. The studio is exploratory: the 64 new portfolios are counted as configurations tried and support no conclusion.

### ADR-064: Rankings, prices and single-stock contributions stay on the local computer
The price source does not clearly allow redistribution. The files go to the ignored `data/terminal/`. A terminal on the same computer shows them; the public one explains why it cannot and shows the anonymous examples of ADR-059. Screenshots in the repository are taken without these files.

### ADR-065: Costs are added by formula, with the traded share interpolated
Net return is `(1 + gross) × (1 − cost × share traded) − 1`. Using only the share from a run without costs was off by up to 0.19% a year at 50 bps, because costs shrink later trades. Interpolating between runs at 0 and 50 bps reduces the largest error to 0.016%. The build stops above 0.05% and publishes the measured error.

### ADR-066: The terminal refuses files that differ from their manifest
`terminal_manifest.json` lists size, checksum and commit of every artifact. Each file is checked on first use, and its version is printed under the figure. A missing, damaged or changed file disables only the sections that need it. The cost is that `latentalpha-terminal --manifest-only` must run after any artifact changes; a test enforces this.

### ADR-067: Studio ratios do not deduct the risk-free rate, and compare with all eligible stocks
The French risk-free series and SPY's daily returns may not be republished. The studio shows return divided by risk under that name, not as a Sharpe ratio. SPY appears through published summary figures and a month-end rolling beta.

### ADR-068: Pages are files in `dashboard/views/`, opened by `st.navigation`
Only the chosen page runs. The folder is not called `pages/`, because Streamlit would then also run its files directly, without the survivorship notice. Series use the brand's teal and blue, followed by orange and pink. Slightly darker versions of the teal and blue pass every colour-blindness and contrast check; the exact brand colours were kept, so every chart with several series also has a legend.

### ADR-069: CI runs in four parallel jobs and proves the pipeline on noise
One job could not show which kind of check failed. The end-to-end test writes invented price files and runs the same commands as the research workflow, with tiny budgets, in about 25 seconds. No market data is downloaded, so CI also works when Kaggle does not.

### ADR-070: The deployed package is `dashboard/terminal`, not `latentalpha`
The brief asks that the repository package can be imported on the server. The app only needs `terminal`, which Python finds beside `app.py`. Installing `latentalpha` would add the whole research environment of about 1.1 GB for no use. The smoke test proves both sides: the terminal works, and the research packages are absent.

### ADR-071: The public requirements are exported from the lock with every indirect package
This replaces the three lines of ADR-006. Pinning only three packages would let the server pick newer versions of the others, which nobody tested. Users of Streamlit Cloud have [reported a failure of this kind](https://discuss.streamlit.io/t/community-cloud-installs-incompatible-streamlit-starlette-versions-causing-gzipresponder-typeerror-on-startup/122128). A dependency group in `pyproject.toml` names the three direct packages, and CI compares the export with the file.

### ADR-072: Research runs change only the horizon, the family and the symbolic search
A run writes its own configuration file, so its fingerprint differs from the published one and no result can be mixed up. The holdout dates cannot be changed by an input. A single family leaves H2 undecided instead of testing it against fewer rivals. Bundles from other settings are marked exploratory on every report.

### ADR-073: Releases are drafts, made in two separate jobs
The first job builds and checks with read-only rights. The second may write, but runs no code from the repository and only creates a draft. A person publishes. So neither a mistake nor a changed file can publish something by itself.

### ADR-074: Bundles hold listed files only, and their contents are searched
A list of names is safer than a list of exclusions, because a new kind of file is refused until somebody adds it. Stock identifiers, price columns and French factor columns stop the bundle. Model files are left out: a reader would have to trust them, and the parameters are enough to train them again.

### ADR-075: No data-update workflow
The Kaggle file is frozen, French data may not be redistributed, SEC data cannot be linked to the tickers, and Yahoo does not clearly permit automated access. A scheduled job would refresh nothing that a result uses.

### ADR-076: `main` is the only long-lived branch
It starts from the last development branch, which already contained the whole history of the earlier default branch, so nothing had to be merged or rewritten. The site is deployed from it. Draft releases are refused from other branches, so a release always matches code on `main`.

### ADR-077: Correct the trial count beside the frozen reports, not inside them
The reports of the development period are listed with checksums in the final evaluation manifest. Changing them would break the proof of what was fixed before the holdout. The corrected count is in the experiment results, a test recalculates it, and the audit names the error.

### ADR-078: Reproduction writes to `data/runs/`
Reproducing must not alter what is being reproduced. One script runs the same steps as the GitHub workflow in a folder that Git ignores, then compares with the published tables. Copying commands one by one was longer and easier to get wrong.
*Revisit:* if a new study replaces the published results, `artifacts/public` is updated on purpose and reviewed.
