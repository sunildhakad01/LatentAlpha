# Deployment and automation

Everything here is free for a public repository. There is no server, database or paid service.

`main` is the default branch and the only one for development, deployment and releases.

| Part | Where | State on 27 December 2026 |
|---|---|---|
| Checks on every push and pull request | GitHub Actions, [`ci.yml`](../.github/workflows/ci.yml) | Running |
| Research runs, by hand | GitHub Actions, [`research.yml`](../.github/workflows/research.yml) | Run successfully |
| Release bundles, by hand | GitHub Actions, [`release.yml`](../.github/workflows/release.yml) | Run successfully; [v1.0.0](https://github.com/sunildhakad01/LatentAlpha/releases/tag/v1.0.0) published |
| Public terminal | Streamlit Community Cloud | Deployed by the owner at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/). **The checks below are not recorded yet** |

## Deploy the terminal

The owner does this once. It needs the GitHub account that administers the repository.

The owner reported on 28 December 2026 that the app is live at [latentalpha.streamlit.app](https://latentalpha.streamlit.app/). Its branch must be `main`, because the older branches have been deleted. The steps below are for deploying it again.

1. Open [share.streamlit.io](https://share.streamlit.io), choose **Continue with GitHub** and allow access to public repositories.
2. Choose **Create app**, then **Deploy a public app from GitHub**.
3. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `sunildhakad01/LatentAlpha` |
   | Branch | `main` |
   | Main file path | `dashboard/app.py` |
   | App URL | Any free name, such as `latentalpha` |

4. Open **Advanced settings**, choose **Python 3.11** and leave the secrets empty.
5. Choose **Deploy**. **Manage app**, at the lower right, shows the log.

### Check the result

The deployment counts as verified only when all of these hold:

- The address opens in a private browser window without a login.
- The Research Overview shows 60 factors and the holdout verdict "Contradicted".
- In the Backtesting Studio, changing the cost changes the return.
- In the Factor Laboratory, another factor changes the charts.
- Equity Intelligence says that rankings of single stocks are not published.
- The survivorship notice is at the top of every page.

### If it fails

| Log or page says | Do this |
|---|---|
| A package does not install | Check that the log uses `dashboard/requirements.txt` and Python 3.11. Python 3.12 and 3.14 also passed the smoke test. To change the version, delete the app and deploy it again |
| Main module does not exist | The branch must be `main` and the path `dashboard/app.py` |
| "differs from its manifest" on a page | An artifact changed without its checksum. Run `uv run latentalpha-terminal --manifest-only` and commit |
| The app is over its resource limits | Choose **Reboot app**. If it happens again, see the limits below |

## What the server installs and reads

- **Packages:** `dashboard/requirements.txt` has exact versions of 36 packages. It is exported from `uv.lock`, the environment the tests use, and CI fails if the two differ. After a change of dependencies, run:

  ```bash
  uv export --locked --only-group dashboard --no-hashes --no-annotate -o dashboard/requirements.txt
  ```

- **Repository code:** the app imports the package `dashboard/terminal`, which is beside `app.py` and needs no installation. The research package `latentalpha` is not installed there, because it would bring LightGBM, SHAP and CVXPY to a small server ([ADR-070](DECISIONS.md)).
- **Data:** committed files in `artifacts/`, queried with DuckDB and cached. The server downloads nothing, trains nothing and needs no password.

CI builds this environment from nothing, opens every page twice and starts the server:

```bash
uv run --isolated --no-project --python 3.11 --with-requirements dashboard/requirements.txt python scripts/smoke_dashboard.py
```

## Resource targets

| | Target | Measured | Where |
|---|---|---|---|
| Memory of the app | Below 500 MB | 234 MB peak over all pages twice; 248 MB for the server in a browser test | Development container |
| Public artifacts | Below 100 MB | 3.0 MB in the repository, 2.4 MB as a bundle | Repository |
| Cached change of page | Below 2 s | 0.13 s for the slowest page; up to 0.5 s in a browser | Development container |
| Training on the server | None | None; the packages are absent | Smoke test |

The targets did not need to change. CI fails when memory, size or speed goes over them. Streamlit's own machines were not measured and may be slower.

## Research runs

Open **Actions**, **Research run**, **Run workflow**, and keep the branch `main`. Or use the command line:

```bash
gh workflow run research.yml --ref main -f profile=demo -f horizon=10 -f model_family=linear -f generate_artifacts=true
```

| Input | Values | Note |
|---|---|---|
| Profile | `demo`, `research` | 30 or 200 stocks |
| Horizon | 5, 10, 20 sessions | 5 is the published one |
| Model family | `all`, `linear`, `lightgbm` | H2 is only tested with `all` |
| Symbolic discovery | on, off | Needs `all` or `linear` |
| Generate artifacts | on, off | Keeps the bundle for 30 days |

- **Any other setting than the published one is exploratory.** The bundle says so on every report. The run counts as one more configuration and must be added to the log in the [research protocol](RESEARCH_PROTOCOL.md).
- **The holdout stays closed.** The models and portfolios load nothing from 2015 or later, and factor statistics nothing from 2016. The bundler refuses results that did.
- **Limits:** one run at a time, four threads, 75 minutes in total, with a limit for each step.
- **Market data** is downloaded again for each run and disappears with the machine. It is never cached or uploaded.

### Actual runs

All on 27 December 2026, on GitHub's free runners:

| Run | Settings | Result |
|---|---|---|
| [CI](https://github.com/sunildhakad01/LatentAlpha/actions/runs/52157710996) | Four jobs | Success |
| [Research](https://github.com/sunildhakad01/LatentAlpha/actions/runs/52157441347) | demo, 10 sessions, linear, symbolic search | Success in 69 seconds, bundle kept |
| [Research](https://github.com/sunildhakad01/LatentAlpha/actions/runs/52157708955) | research, 5 sessions, all, symbolic search | Success in 11.5 minutes. **All 13 result tables equal the published ones exactly**, training times aside, and so does the model version |
| [Release](https://github.com/sunildhakad01/LatentAlpha/actions/runs/52157443503) | `results-v1.0.0`, build and check only | Success in 26 seconds |
| [Release](https://github.com/sunildhakad01/LatentAlpha/actions/runs/52159161098) | `results-v1.0.0`, with draft | Success; the draft was never published. [v1.0.0](https://github.com/sunildhakad01/LatentAlpha/releases/tag/v1.0.0) took its place |

One more research run (52157554946) was cancelled to add the comparison with published tables.

## Publishing results

1. Run **Release artifacts** with a new version such as `results-v1.0.0`. To release a research run instead, enter its run ID. The number is in the address of the run.
2. Tick **Create a draft release**. Without it, the workflow only builds and checks. Drafts are only made from `main`.
3. Read the draft under **Releases**, then choose **Publish release**. No workflow does this step.

A bundle holds a manifest with version, dataset, configuration hash, commit, model version, time, checksums and compatibility. Check a downloaded one with:

```bash
uv run latentalpha-release verify latentalpha-results-v1.0.0.zip
```

Only file names on the list in `src/latentalpha/release.py` can be packed. The contents are searched for stock identifiers, price columns and French factor columns. Model files are never included. These checks cannot replace reading a draft before it is published.

The terminal does not read releases. It reads the files committed to its branch.

## No automatic data updates

There is no update workflow, on purpose:

| Source | Reason |
|---|---|
| Kaggle archive | A frozen file, pinned by checksum. It never changes |
| Kenneth French library | Revised monthly, but the prices end in 2017 and the data may not be redistributed |
| SEC EDGAR | Allows automated access with contact details. No verified link from tickers to companies exists, so no result uses it |
| Yahoo Finance | Not used: automated access is not clearly permitted |

## Security

| Area | State |
|---|---|
| Secrets | None needed and none stored. The whole history was searched for common key patterns in Stage 11: nothing found |
| Rights of workflows | Read only, except the job that makes a draft release. Third-party actions are pinned to commits |
| Code execution | No `eval`, `exec`, pickle or shell strings. Expressions are interpreted from a fixed list; a test scans the source |
| Visitors' input | Only menus and sliders. Queries take values as parameters. Nothing is stored |
| Dependencies | 91 packages, all pinned. Checked against the PyPI advisories on 27 December 2026 |

Two advisories have no fixed version yet:

| Package | Weakness | Exposure here |
|---|---|---|
| LightGBM 4.7.0 ([GHSA-fhjh-xqqj-cjf5](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5)) | A prepared model file is not checked properly | Only files this project trained itself are loaded, on the researcher's computer. The public terminal does not install it |
| Pillow 13.0.0 ([GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)) | A fault in `ImageMath` | Installed by Streamlit. The terminal opens no images and never uses that part |

There is no automatic check for new advisories. GitHub's free Dependabot alerts would do it; the owner can switch them on in the repository settings.

The Dev Container starts the terminal without two browser protections (CORS and XSRF), as in Streamlit's template. That is acceptable only for a private preview, and the public server does not use it.

## Rollback and recovery

**A bad change reached the site.** Undo it with a new commit on `main`. Streamlit updates by itself after a push:

```bash
git revert <commit>
```

```bash
git push
```

**The site must go away now.** In [share.streamlit.io](https://share.streamlit.io), open the menu beside the app and choose **Delete**. The repository keeps everything, and the steps above bring the app back.

**A published release is wrong.** Delete it on GitHub. People may already have copies, so publish a corrected version and name the error. Never replace the files of a version.

**An artifact is damaged.** The page explains it and the other pages keep working. Restore the file:

```bash
git restore --source <good-commit> artifacts/public
```

```bash
uv run latentalpha-terminal --manifest-only
```

**Something restricted was published.** Delete the release, the workflow artifact and the app first. A revert is not enough, because Git keeps the old file: the history must be rewritten and GitHub Support asked to clear its copies.

**A workflow fails.** Open the run and read the first red step. Nothing is left behind, so it is safe to run again. If the Kaggle file is gone or has changed, the checksum stops the run. Use a private copy with `latentalpha-data acquire --archive`.

**Everything is lost.** The repository, the pinned archive and `uv.lock` rebuild all results, except that the holdout is never opened again.

## Limitations

- The app sleeps after 12 hours without visitors. The next one waits while it starts.
- Streamlit gives no guarantee of availability, and its limits can change.
- The app cannot be moved to another Python version without deploying it again.
- The survivorship bias of the data affects every number on the site. See [data sources](DATA_SOURCES.md).
- If the repository becomes private, GitHub's runners use paid minutes after a free allowance, and Streamlit's rules for private apps apply.
- Making the repository private, or adding a paid service, needs the owner's approval first.
