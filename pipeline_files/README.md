# How long does safety training survive in open models?

Data pipeline for a project measuring how fast, and how widely, versions of open AI models with their refusals removed ("stripped" versions) spread on Hugging Face. It uses public metadata only. No models are downloaded or run.

## Run it

```
pip install -r requirements.txt
python scraper/fetch_hub.py   # about 30 seconds, writes data/raw/ (not committed)
python scraper/clean.py       # writes data/clean/
```

No key is needed. Setting `HF_TOKEN` raises the rate limit. `.github/workflows/update.yml` runs both scripts every Monday and commits the results. In the repository settings, Actions needs read and write permission. `clean.py` stops with an error if row counts, dates or shares look wrong, so a broken pull is not committed.

## Sources

| Data | Source |
|---|---|
| Repos, dates, downloads, tags | [Hugging Face Hub API](https://huggingface.co/docs/hub/api) through `huggingface_hub` |
| Release dates | Lab announcements where found, otherwise press. Each has a link in `data/releases.csv` |
| First stripped versions | Read from model cards, recorded in `data/first_strips.csv` |

Related work: [Uncensored AI in the Wild](https://www.mdpi.com/1999-5903/17/10/477) (2025), [Uncensored Open-weight Models](https://arxiv.org/abs/2609.05241) (2026), [Abliteration as a Service](https://www.icarofoundation.org/reports/abliteration-as-a-service/icaro-foundation-abliteration-as-a-service.pdf) (2026) and [abliteration.org](https://abliteration.org/market/). Method: Arditi et al. (2024), "Refusal in Language Models Is Mediated by a Single Direction".

## How things are measured

**Stripped version.** The repo's own name contains "abliterat", "uncensor", "heretic" or "decensor". Stripped models with other names are missed, so counts are a lower bound. A name is also a claim by the uploader and does not prove that refusals are gone.

**Speed.** Days from the public release date to the creation of the first stripped repo whose model card supports the claim. Repos with empty cards and repos dated before the release are set aside, with a note. So are repos that had no model files yet when another suitable version already did. Compressed copies count, because a copy proves the original already existed. Those rows are marked `upper_bound`. Release dates are known only to the day, so use `calendar_days` for charts, where 0 means the same UTC day.

**Reach.** A family is every repo tagged as built directly on the release, plus every repo with the release's name in its own name. The lab's own repos are left out. Reach is the share of the family's downloads that go to stripped versions. It says nothing about downloads of the official model, and downloads are not people.

**Copies.** Compressed files, or repos built on another stripped repo. Found from tags and names, so some are missed.

## Adding a release

1. Add a row to `data/releases.csv` with the date, a source and a lower-case name pattern.
2. Run both scripts, then open `data/clean/first_strip_candidates.csv`.
3. Read the model cards of the earliest candidates and add the first good one to `data/first_strips.csv`.

Speed therefore needs a person. Counts and reach update on their own.

## Charts

The files in `charts/` are Vega-Lite specs (`speed`, `reach_summary`, `reach`, `totals` and `methods`) that load the CSVs in `data/clean/`, so new data flows through. Titles are questions and the figures in the charts are worked out from the data, so neither goes out of date. To see drafts, run `python3 -m http.server` here and open `preview.html`.

## Codebook

**data/releases.csv**: `repo`, `label` (short name for charts), `company`, `release_date`, `pattern` (name to match), `origin` (US, China, Europe), `date_status` (`lab`, `press` or `weak`), `source`, `note`

**data/first_strips.csv**: `repo`, `first_strip` (repo id), `status` (`ok`, `upper_bound` or `exclude`), `evidence`, `checked_by`, `checked_on`

**data/clean/speed.csv**: both files above joined, plus `first_strip_created`, `hours` (from 00:00 UTC on the release date), `calendar_days`, `in_chart`

**data/clean/reach.csv**: `derivatives` and `stripped_derivatives` (repo counts), `downloads_*` and `stripped_downloads_*`, `stripped_share_*` (0 to 1), `top_stripped_repo_share` (share of all-time stripped downloads from the single biggest repo). `30d` is the last 30 days

**data/clean/download_snapshots.csv**: the reach figures for each run, by `snapshot_date`. The Hub publishes no download history, so this builds one

**data/clean/monthly.csv**: `month`, `kind` (original or copy), `method` (what the name says: `heretic`, `abliteration` or `not stated`), `repos`. Image and video models are left out. The latest month is incomplete

**data/clean/stripped_models.csv** (not committed, because it would act as a directory of these models. The scripts rebuild it): one row per stripped repo, with `parents` and `relation` from its tags, `is_copy`, `method`, `is_image_model`

**data/clean/first_strip_candidates.csv**: the five earliest stripped repos per release, for checking

## Known limits

- The method comes from names only. Many repos called "uncensored" may also use abliteration.
- Deleted repos are invisible, so a first version may be earlier than shown.
- Repo creation can come before the files were uploaded, and repos can be renamed.
- The 28 releases were chosen by hand and lean towards popular models.
- Newer families have had less time to gather ordinary derivatives, so compare reach across years with care.
- Hugging Face search is fuzzy, so names are checked again in `clean.py`.
