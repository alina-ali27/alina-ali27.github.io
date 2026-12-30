"""Pull Hugging Face Hub metadata. No model weights are downloaded or run.

Writes to data/raw/ (not committed):
  stripped_raw.csv   every repo matching a safety-removal keyword
  families_raw.csv   every repo derived from, or named after, a tracked release

Set HF_TOKEN to raise the rate limit. It is optional.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
KEYWORDS = ["abliterated", "abliteration", "uncensored", "heretic", "decensored"]
EXPAND = ["createdAt", "downloads", "downloadsAllTime", "likes", "tags", "pipeline_tag"]
# Renamed repos: older model cards still point at the old name.
ALIASES = {"meta-llama/Llama-3.1-8B-Instruct": ["meta-llama/Meta-Llama-3.1-8B-Instruct"]}
RELATIONS = ("finetune", "quantized", "merge", "adapter")

api = HfApi(token=os.environ.get("HF_TOKEN") or None)


def parse_parents(tags):
    """'base_model:org/name' and 'base_model:finetune:org/name' -> parents, relations."""
    parents, relations = set(), set()
    for tag in tags or []:
        if tag.startswith("base_model:"):
            rest = tag.removeprefix("base_model:")
            head, _, tail = rest.partition(":")
            if head in RELATIONS and tail:
                relations.add(head)
                rest = tail
            parents.add(rest)
    return "|".join(sorted(parents)), "|".join(sorted(relations))


def rows(**query):
    for m in api.list_models(expand=EXPAND, **query):
        parents, relation = parse_parents(m.tags)
        yield {
            "id": m.id, "created_at": m.created_at, "downloads_30d": m.downloads,
            "downloads_all_time": m.downloads_all_time, "likes": m.likes,
            "pipeline_tag": m.pipeline_tag, "parents": parents, "relation": relation,
            "gguf_tag": "gguf" in (m.tags or []),
        }


def fetch_family(release):
    found = {}
    for name in [release.repo] + ALIASES.get(release.repo, []):
        found |= {r["id"]: r | {"via": "tag"} for r in rows(filter=f"base_model:{name}")}
    for r in rows(search=release.pattern):
        found.setdefault(r["id"], r | {"via": "name"})
    print(f"  {release.repo}: {len(found):,} repos", flush=True)
    return [r | {"family": release.repo} for r in found.values()]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    releases = pd.read_csv(ROOT / "data" / "releases.csv")
    # Any failed request raises, so a partial pull never looks like a result.
    with ThreadPoolExecutor(3) as pool:
        stripped = [r for batch in pool.map(lambda k: list(rows(search=k)), KEYWORDS) for r in batch]
        families = [r for batch in pool.map(fetch_family, releases.itertuples()) for r in batch]
    pd.DataFrame(stripped).drop_duplicates("id").to_csv(RAW / "stripped_raw.csv", index=False)
    pd.DataFrame(families).to_csv(RAW / "families_raw.csv", index=False)
    print(f"Saved {len(stripped):,} keyword rows and {len(families):,} family rows")


if __name__ == "__main__":
    main()
