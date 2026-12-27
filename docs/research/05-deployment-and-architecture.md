# Deployment feasibility and architecture

Limits were read from official documentation repositories dated 22 to 24 December 2026 (grade **A**) unless marked otherwise.

## Deployment matrix

| Platform | Runs Python on a server? | CPU and memory | Storage | Time and persistence | Free? | Role |
|---|---|---|---|---|---|---|
| **[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)** | Yes | 0.078 to 2 cores; 690 MB to 2.7 GB (published Feb 2024, may change) | Up to 50 GB | Sleeps after 12 hours without traffic | Yes; one private app | **Public app** |
| **[Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-overview)**, Gradio or Docker | Yes | 2 vCPU; 16 GB | 50 GB, not persistent | Sleeps after 48 hours | **No. Creating one now requires a paid plan** | Rejected |
| **Hugging Face Static Spaces** | No | Browser only | Not checked | Always on | Yes | No advantage over Pages |
| **[GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)** | **No, static only** | Browser only | 1 GB per site | 100 GB per month soft bandwidth limit | Yes | **Reports and documentation** |
| **[GitHub Actions](https://docs.github.com/en/actions/reference/limits)** | Batch jobs only | 4 CPU; 16 GB; 14 GB disk on public repositories | 10 GB cache by default | 6 hours per job | Unlimited on public repositories; $12 monthly allowance for private ones | **Offline research** |
| **[Render](https://render.com/docs/free)** B | Yes | Memory not confirmed | Not persistent | Sleeps after 15 minutes; 750 hours per month | Yes | Fallback |
| **Google Cloud Run** B | Yes | Configurable | External | Scales to zero | Free allowance, but may need billing details | Rejected |
| **[stlite](https://github.com/whitphx/stlite) on Pages** B | No; Python runs in the browser | Visitor's device | Static files | Always on | Yes | Interesting later option |

**Three limits that shape the design:**

- GitHub's terms do not allow Actions to serve as a content network or part of a serverless application. Actions must therefore produce files, not answer live requests.
- Scheduled jobs can be delayed or dropped at busy times, and stop after 60 days without activity in a public repository.
- Anyone able to open a pull request can read a public repository's caches, and signed-in readers can download its artifacts. **Raw data therefore cannot pass through the public repository's caches or artifacts.**

## Recommended architecture

```mermaid
flowchart LR
  subgraph PRIV["Private data repository"]
    A[Upstox API] --> B[Fetch and validate]
    B --> C[(Raw prices, Parquet)]
    C --> D[Features, models and GP search]
    D --> E[Publication filter]
  end
  subgraph PUB["Public code repository"]
    F[Library code, tests, protocol]
    G[(Derived results, versioned)]
  end
  F -- pinned version --> D
  E -- aggregate results only --> G
  G --> H[Streamlit app]
  G --> I[GitHub Pages reports]
```

| Component | Responsibility |
|---|---|
| **Public repository** | Code, tests on synthetic data, documentation and derived results |
| **Private repository** | API token, raw data, research runs and the full trial log |
| **Publication filter** | Allows only listed file types and columns, blocks price fields and current stock scores, and fails closed |
| **Streamlit app** | Reads small result files. No training, no broker calls and no secrets |

Online "inference" means displaying scores computed offline. The app never needs the model.

**Private compute budget.** At the $0.006 per Linux minute implied by GitHub's billing example, a $12 allowance is about 2,000 minutes a month. Weekly updates should fit. Large formula searches may not, so they can run on your own computer. Set a zero spending limit to prevent charges.

**To confirm:** whether Upstox's "store locally for private use" covers a private GitHub repository. If not, raw data and research runs stay on your computer, and only filtered results are pushed.

## Technology choices

| Need | Choice | Reason |
|---|---|---|
| Language and packaging | Python with a lock file | Reproducible installs |
| Data | Parquet with DuckDB or pandas | No database server |
| Models | scikit-learn, LightGBM | Run well on CPU |
| Formula search | gplearn or DEAP, chosen after a short trial | gplearn is simpler; DEAP is more flexible for panel data |
| Tracking | JSON or Parquet log in Git | Free, reviewable and permanent |
| App | Streamlit with Plotly | Fits the free tier |

Qlib, Airflow, a hosted experiment tracker and a database are unnecessary for the MVP.
