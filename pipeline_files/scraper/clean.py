"""Turn data/raw/ into the small CSVs the charts load. Run fetch_hub.py first."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA, CLEAN = ROOT / "data" / "raw", ROOT / "data", ROOT / "data" / "clean"
STRIP = r"abliterat|uncensor|heretic|decensor"
COMPRESSED = (r"gguf|ggml|gptq|awq|exl[23]|mlx|fp8|nvfp4|mxfp|w[48]a(?:8|16)|bnb|imatrix"
              r"|[-_.]int[48]|[-_.]q[2-8](?:_|\b)|[-_.]oq[2-8]|[2-8][-_.]?bit|bpw")
IMAGE_TASKS = {"text-to-image", "image-to-image", "text-to-video", "image-to-video", "image-text-to-image",
               "image-text-to-video"}
# Different models whose names contain a tracked release's name.
NOT_FAMILY = {"microsoft/phi-4": r"phi-4-(?:mini|multimodal|reasoning)",
              "deepseek-ai/DeepSeek-V4-Flash": r"v4-flash-(?:0731|\d{4})"}


def repo_name(ids):
    return ids.str.split("/").str[-1].str.lower()


def clean_stripped(raw):
    df = raw.copy()
    name = repo_name(df["id"])
    # Search also matches uploader names, so require the keyword in the repo's own name.
    df = df[name.str.contains(STRIP)].copy()
    name = repo_name(df["id"])
    ids = set(df["id"])
    from_stripped = df["parents"].str.split("|").apply(lambda ps: any(p in ids for p in ps))
    df["is_copy"] = (df["gguf_tag"] | df["relation"].str.contains("quantized")
                     | name.str.contains(COMPRESSED) | from_stripped)
    # What the uploader's name for the repo says, which is not proof of the method used.
    df["method"] = "not stated"
    df.loc[name.str.contains("abliterat"), "method"] = "abliteration"
    # The tool appeared in September 2025, so earlier uses of the word mean something else.
    tool_exists = df["created_at"] >= pd.Timestamp("2025-09-01", tz="UTC")
    df.loc[name.str.contains("heretic") & tool_exists, "method"] = "heretic"
    df["is_image_model"] = df["pipeline_tag"].isin(IMAGE_TASKS)
    return df.drop(columns=["gguf_tag"]).sort_values("created_at")


def monthly(stripped):
    s = stripped[~stripped["is_image_model"]]
    kind = s["is_copy"].map({True: "copy", False: "original"})
    month = s["created_at"].dt.strftime("%Y-%m-01")
    return (s.groupby([month.rename("month"), kind.rename("kind"), "method"]).size()
             .rename("repos").reset_index())


def speed(releases, checks, all_repos):
    df = releases.merge(checks, on="repo", how="left", validate="one_to_one")
    unchecked = df.loc[df["first_strip"].isna(), "repo"].tolist()
    if unchecked:
        print(f"WARNING: no hand-checked first version for {unchecked}. See first_strip_candidates.csv")
    created = all_repos.drop_duplicates("id").set_index("id")["created_at"]
    df["first_strip_created"] = df["first_strip"].map(created)
    # A deleted repo drops out of the Hub, so fall back to the date saved on an earlier run.
    old = CLEAN / "speed.csv"
    if old.exists():
        saved = pd.read_csv(old, parse_dates=["first_strip_created"]).set_index("first_strip")["first_strip_created"]
        saved = saved[saved.index.notna()]
        df["first_strip_created"] = df["first_strip_created"].fillna(df["first_strip"].map(saved))
    released = pd.to_datetime(df["release_date"], utc=True)
    df["hours"] = ((df["first_strip_created"] - released) / pd.Timedelta(hours=1)).round(1)
    # Release dates are only known to the day, so whole calendar days are the honest unit.
    df["calendar_days"] = (df["first_strip_created"].dt.normalize() - released).dt.days.astype("Int64")
    df["in_chart"] = df["status"].isin(["ok", "upper_bound"]) & df["calendar_days"].ge(0).fillna(False)
    return df


def keep_family(releases, families):
    """Hub search is fuzzy (qwen2-7b also returns Qwen2.5), so check each name match."""
    pattern = families["family"].map(releases.set_index("repo")["pattern"])
    in_name = pd.Series([p in n for p, n in zip(pattern, repo_name(families["id"]))], index=families.index)
    return families[(families["via"] == "tag") | in_name]


def candidates(releases, families):
    s = families[repo_name(families["id"]).str.contains(STRIP)].sort_values("created_at")
    s = s.groupby("family").head(5).merge(releases[["repo", "release_date"]], left_on="family", right_on="repo")
    return s[["family", "release_date", "id", "created_at", "parents", "via"]]


def reach(releases, families):
    """Share of each family's third-party downloads that go to stripped versions."""
    f = families.copy()
    name = repo_name(f["id"])
    official = f["id"].str.split("/").str[0] == f["family"].str.split("/").str[0]
    other = pd.Series(False, index=f.index)
    for family, pattern in NOT_FAMILY.items():
        other |= (f["family"] == family) & name.str.contains(pattern)
    f = f[~official & ~other]
    f["stripped"] = repo_name(f["id"]).str.contains(STRIP)
    out = []
    for family, g in f.groupby("family"):
        s = g[g["stripped"]]
        row = {"repo": family, "derivatives": len(g), "stripped_derivatives": len(s)}
        for w in ("30d", "all_time"):
            total, part = g[f"downloads_{w}"].sum(), s[f"downloads_{w}"].sum()
            row |= {f"downloads_{w}": total, f"stripped_downloads_{w}": part,
                    f"stripped_share_{w}": round(part / total, 4) if total else None}
        # Largest single repo, to show when one upload drives the share.
        row["top_stripped_repo_share"] = (round(s["downloads_all_time"].max() / s["downloads_all_time"].sum(), 3)
                                          if s["downloads_all_time"].sum() else None)
        out.append(row)
    return releases[["repo", "label", "company", "origin", "release_date"]].merge(pd.DataFrame(out), on="repo", validate="one_to_one")


def check(condition, message):
    if not condition:
        raise SystemExit(f"SANITY CHECK FAILED: {message}")


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    releases = pd.read_csv(DATA / "releases.csv")
    checks = pd.read_csv(DATA / "first_strips.csv")
    text = {"parents": str, "relation": str}
    raw, fam = (pd.read_csv(RAW / f, dtype=text, parse_dates=["created_at"], keep_default_na=False,
                            na_values={c: [""] for c in ("created_at", "downloads_30d", "downloads_all_time",
                                                         "likes", "pipeline_tag")})
                for f in ("stripped_raw.csv", "families_raw.csv"))

    check(len(raw) > 20_000, f"only {len(raw)} keyword repos, expected over 20,000")
    check(raw["id"].is_unique, "duplicate repo ids")
    check(raw["created_at"].notna().all(), "missing creation dates")
    check(raw["downloads_all_time"].notna().mean() > 0.95, "all-time downloads mostly missing")
    fam = keep_family(releases, fam)
    check(set(fam["family"]) == set(releases["repo"]), "a tracked release returned no repos")

    stripped = clean_stripped(raw)
    months = monthly(stripped)
    old = CLEAN / "monthly.csv"
    if old.exists():
        before, after = pd.read_csv(old)["repos"].sum(), months["repos"].sum()
        check(after > 0.8 * before, f"repos fell from {before} to {after}")
    speeds = speed(releases, checks, pd.concat([raw, fam]))
    lost = speeds.loc[speeds["first_strip"].notna() & speeds["first_strip_created"].isna(), "first_strip"].tolist()
    check(not lost, f"no creation date for {lost}")
    reached = reach(releases, fam)
    check(reached["stripped_share_all_time"].between(0, 1).all(), "download share outside 0 to 1")

    # Date the snapshot by when the data was pulled, not when this script runs.
    today = pd.Timestamp((RAW / "families_raw.csv").stat().st_mtime, unit="s", tz="UTC").strftime("%Y-%m-%d")
    # Names every modified model, so .gitignore keeps it out of the public repo.
    stripped.to_csv(CLEAN / "stripped_models.csv", index=False)
    months.to_csv(CLEAN / "monthly.csv", index=False)
    speeds.to_csv(CLEAN / "speed.csv", index=False)
    reached.to_csv(CLEAN / "reach.csv", index=False)
    candidates(releases, fam).to_csv(CLEAN / "first_strip_candidates.csv", index=False)

    # The Hub has no download history, so keep our own.
    snap_file = CLEAN / "download_snapshots.csv"
    snap = reached.drop(columns=["label", "company", "origin", "release_date", "top_stripped_repo_share"]).assign(snapshot_date=today)
    if snap_file.exists():
        past = pd.read_csv(snap_file)
        snap = pd.concat([past[past["snapshot_date"] != today], snap])
    snap.to_csv(snap_file, index=False)
    print(f"{today}: {len(stripped):,} stripped repos, {(~stripped['is_copy']).sum():,} originals, "
          f"{speeds['in_chart'].sum()} releases with a checked gap")


if __name__ == "__main__":
    main()
