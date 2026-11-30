"""Bring a teammate's finished module into the shared format.

Teammates do not always follow the hand-off contract. This tool checks what they
sent and converts it, and it records every decision it makes.

    python -m tools.adopt status
    python -m tools.adopt inspect FILE [--year-col NAME] [--sheet NAME]
    python -m tools.adopt install --domain climate --file their_climate.csv [--meta their_meta.json]
    python -m tools.adopt convert --domain climate --file their.csv [options]

convert options (all optional)
    --filter COL=VALUE     keep only matching rows, e.g. Entity=World (several: A=x,B=y)
    --year-col NAME        column holding the year or a date (auto-detected)
    --agg mean|sum|last|max|min
                           needed when several rows share a year (monthly or daily data)
    --indicators a,b,c     columns that make up the domain (default: every numeric column)
    --score-only COL       the file only has a finished score; use that column
    --flip a,b             columns where LOWER means MORE stress (their sign is reversed)
    --weights a=2,b=1      relative weights (default: equal)
    --pca                  weight the indicators with the first principal component
    --aux a,b              keep the columns but give them weight 0 (not in the score)
    --log1p a,b            apply log(1 + x) before standardizing (skewed counts)
    --zero-fill a,b        treat missing years as 0 for these columns (e.g. no recorded deaths)
    --projection a=min     scenario rule per column: trend | trend_scaled | min
    --max-edge-fill N      years at the edge of 1959-2024 that may be copied from the nearest
                           year (default 1; more is refused)
    --no-models            skip the per-domain models

Exit code 0 = done, 1 = something to fix (the message says what).
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config
from common import contract, prep
from common.models import run_domain_models

DEFAULT_PROJECTION = {"climate": "trend_scaled", "pandemic": "min"}
YEAR_NAMES = {"year", "yr", "years", "date", "time", "period", "calendar_year", "start_year"}
AGGS = ("mean", "sum", "last", "max", "min")


class AdoptError(Exception):
    """A problem the user can fix; the message says how."""


def snake(s) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(s).strip()).strip("_").lower()


# ------------------------------------------------------------------ reading
def read_table(path, sheet=None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise AdoptError(f"File not found: {p}")
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(p, sheet_name=sheet or 0)
    if suffix == ".json":
        return pd.read_json(p)
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(p, sep="\t")
    return pd.read_csv(p, sep=None, engine="python")


def apply_filter(df: pd.DataFrame, text):
    """Keep rows where every COL=VALUE pair matches (for files with many countries)."""
    for col, val in parse_pairs(text).items():
        if col not in df.columns:
            raise AdoptError(f"--filter: no column {col!r}. Columns: {list(df.columns)}")
        kept = df[df[col].astype(str) == val]
        if kept.empty:
            sample = sorted(df[col].astype(str).unique())[:10]
            raise AdoptError(f"--filter {col}={val} matches no rows. Some values: {sample}")
        df = kept.drop(columns=[col])
    return df


def to_years(col: pd.Series):
    """Return integer years if the column is a year or a date column, else None."""
    if pd.api.types.is_numeric_dtype(col):
        v = col.dropna()
        if len(v) and (v % 1 == 0).all() and v.between(1800, 2100).all():
            return col
        return None
    dt = pd.to_datetime(col, errors="coerce", format="mixed")
    if dt.notna().mean() > 0.95 and dt.dropna().dt.year.between(1800, 2100).all():
        return dt.dt.year
    return None


def find_year_column(df: pd.DataFrame, hint=None) -> str:
    if hint:
        if hint not in df.columns:
            raise AdoptError(f"--year-col {hint!r} is not a column. Columns: {list(df.columns)}")
        if to_years(df[hint]) is None:
            raise AdoptError(f"Column {hint!r} does not hold years between 1800 and 2100.")
        return hint
    named = [c for c in df.columns if snake(c) in YEAR_NAMES]
    for c in named + [c for c in df.columns if c not in named]:
        if to_years(df[c]) is not None:
            return c
    raise AdoptError("Could not find a year column. Pass --year-col NAME. "
                     f"Columns: {list(df.columns)}")


def index_by_year(df: pd.DataFrame, ycol: str, agg=None):
    years = to_years(df[ycol])
    data = df.drop(columns=[ycol]).copy()
    data.index = pd.Index(years.values, name="year")
    data = data[data.index.notna()]
    data.index = data.index.astype(int)
    notes = []
    if data.index.has_duplicates:
        rows_per_year = int(data.groupby(level=0).size().max())
        if not agg:
            raise AdoptError(
                f"Up to {rows_per_year} rows share one year (monthly or daily data?). "
                f"Choose how to combine them: --agg {'|'.join(AGGS)}  "
                "(mean for rates and levels, sum for counts such as deaths).")
        data = data.apply(pd.to_numeric, errors="coerce").groupby(level=0).agg(agg)
        notes.append(f"Several rows per year (up to {rows_per_year}) combined with {agg}.")
    return data.sort_index(), notes


# ---------------------------------------------------------------- inspection
def looks_standardized(s: pd.Series) -> bool:
    v = s.dropna()
    return len(v) > 5 and abs(v.mean()) < 0.05 and abs(v.std(ddof=0) - 1) < 0.05


def inspect(args) -> int:
    df = apply_filter(read_table(args.file, args.sheet), args.filter)
    print(f"File: {args.file}   rows: {len(df)}   columns: {len(df.columns)}")
    cols = [snake(c) for c in df.columns]
    z_cols = [c for c in cols if c.endswith("_z")]
    if "score" in cols and z_cols and not args.year_col:
        print("\nFORMAT: looks like the shared hand-off format (has 'score' and *_z columns).")
        meta = Path(args.file).with_name(Path(args.file).stem + "_meta.json")
        print(f"  Next: python -m tools.adopt install --domain <domain> --file {args.file}"
              + ("" if meta.exists() else "  (and --meta <their *_meta.json>; none found next to it)"))
        return 0
    try:
        ycol = find_year_column(df, args.year_col)
        data, notes = index_by_year(df, ycol, args.agg)
    except AdoptError as e:
        print(f"\nPROBLEM: {e}")
        return 1
    lo, hi = int(data.index.min()), int(data.index.max())
    window = set(range(config.YEAR_START, config.YEAR_END + 1))
    present = set(int(y) for y in data.index)
    print(f"\nYear column: {ycol!r}   years {lo}-{hi}   ({len(present)} distinct)")
    for n in notes:
        print("  note:", n)
    missing = sorted(window - present)
    if missing:
        print(f"  Missing from {config.YEAR_START}-{config.YEAR_END}: {missing[:12]}{' ...' if len(missing) > 12 else ''} "
              f"({len(missing)} years)")
    else:
        print(f"  Covers all of {config.YEAR_START}-{config.YEAR_END}.")
    print("\nNumeric columns")
    print(f"  {'column':28} {'n':>4} {'min':>10} {'max':>10} {'skew':>6} {'r(year)':>8}  notes")
    numeric = []
    for c in data.columns:
        s = pd.to_numeric(data[c], errors="coerce")
        if s.notna().sum() < 3:
            continue
        numeric.append(c)
        notes_c = []
        if looks_standardized(s):
            notes_c.append("already standardized")
        if s.std() == 0:
            notes_c.append("constant")
        if abs(s.skew()) > 2:
            notes_c.append("very skewed: consider --log1p")
        r = s.corr(pd.Series(s.index, index=s.index).astype(float))
        print(f"  {str(c)[:28]:28} {int(s.notna().sum()):>4} {s.min():>10.4g} {s.max():>10.4g} "
              f"{s.skew():>6.2f} {r:>8.2f}  {'; '.join(notes_c)}")
    if not numeric:
        print("  none found")
        return 1
    print("\nBefore converting, decide for each column whether HIGHER means MORE stress. "
          "If lower means more stress, pass it to --flip.")
    names = ",".join(str(c) for c in numeric)
    if " " in names:
        names = f'"{names}"'
    if args.filter:
        names += f' --filter "{args.filter}"' 
    extra = f" --agg {args.agg}" if args.agg else (" --agg mean" if any("agg" in n for n in notes) else "")
    print(f"\nSuggested command:\n  python -m tools.adopt convert --domain <{'|'.join(config.DOMAINS)}> "
          f"--file {args.file} --indicators {names}{extra}")
    return 0


# ----------------------------------------------------------------- install
def install(args) -> int:
    domain = args.domain
    src = Path(args.file)
    meta = Path(args.meta) if args.meta else src.with_name(src.stem + "_meta.json")
    if not src.exists() or not meta.exists():
        raise AdoptError(f"Need both the CSV ({src}) and its meta file ({meta}). "
                         "If they only sent a CSV, use 'convert' instead.")
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, config.PROCESSED / f"{domain}.csv")
    shutil.copy(meta, config.PROCESSED / f"{domain}_meta.json")
    m_path = config.PROCESSED / f"{domain}_meta.json"
    try:
        m = json.loads(m_path.read_text())
        m["submitted"] = True                      # marks the domain final for combine.py
        m_path.write_text(json.dumps(m, indent=2))
    except (ValueError, TypeError):
        pass                                       # validate() below reports a broken meta file
    try:
        contract.validate(domain)
    except ValueError as e:
        raise AdoptError(f"Copied, but it breaks the contract: {e}\n"
                         "Try 'convert' on the raw indicators, or ask the author to re-run their module.") from e
    print(f"{domain}: installed and valid.")
    return 0


# ----------------------------------------------------------------- convert
def parse_pairs(text, cast=str):
    out = {}
    for part in filter(None, (text or "").split(",")):
        if "=" not in part:
            raise AdoptError(f"Expected name=value, got {part!r}")
        k, v = part.split("=", 1)
        out[k.strip()] = cast(v.strip())
    return out


def split_list(text):
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def resolve(names, available, flag):
    """Map user-typed names to real column names (exact or snake_case match)."""
    lookup = {**{str(c): c for c in available}, **{snake(c): c for c in available}}
    out = []
    for n in names:
        if n not in lookup:
            raise AdoptError(f"{flag}: no column called {n!r}. Columns: {[str(c) for c in available]}")
        out.append(lookup[n])
    return out


def pick_columns(data, args):
    if args.score_only:
        return resolve([args.score_only], data.columns, "--score-only")
    if args.indicators:
        return resolve(split_list(args.indicators), data.columns, "--indicators")
    cols = []
    for c in data.columns:
        s = pd.to_numeric(data[c], errors="coerce")
        n = snake(c)
        if s.notna().sum() < 3 or n.endswith("_z") or n == "score":
            continue
        cols.append(c)
    if not cols:
        raise AdoptError("No numeric indicator columns found. Use --indicators or --score-only.")
    return cols


def safe_name(c):
    n = snake(c) or "indicator"
    if n == "score" or n.endswith("_z"):
        n = "submitted_" + n
    return n


def sanity_warnings(domain, table, meta):
    w = []
    years = pd.Series(table.index, index=table.index).astype(float)
    for ind in meta["indicators"]:
        if ind["aux"]:
            continue
        z = table[f"{ind['name']}_z"]
        r = z.corr(years)
        if domain == "climate" and r < 0:
            w.append(f"{ind['name']} falls over time (r={r:.2f} with year) but climate stress should rise. "
                     "If lower really means more stress, that is right; if not, check the sign.")
        if abs(table[ind["name"]].skew()) > 2:
            w.append(f"{ind['name']} is very skewed (skew {table[ind['name']].skew():.1f}); "
                     "a few years may dominate. Consider --log1p.")
    if domain == "pandemic":
        peak = int(table["score"].idxmax())
        if not 2020 <= peak <= 2023:
            w.append(f"The pandemic score peaks in {peak}; the COVID-19 pandemic was 2020-2023. Check the file.")
    return w


def convert(args) -> int:
    domain = args.domain
    df = apply_filter(read_table(args.file, args.sheet), args.filter)
    ycol = find_year_column(df, args.year_col)
    data, notes = index_by_year(df, ycol, args.agg)
    cols = pick_columns(data, args)

    flip = set(resolve(split_list(args.flip), data.columns, "--flip"))
    aux = set(resolve(split_list(args.aux), data.columns, "--aux"))
    log1p = set(resolve(split_list(args.log1p), data.columns, "--log1p"))
    zero = set(resolve(split_list(args.zero_fill), data.columns, "--zero-fill"))
    weights_in = {resolve([k], data.columns, "--weights")[0]: v
                  for k, v in parse_pairs(args.weights, float).items()}
    proj_in = {resolve([k], data.columns, "--projection")[0]: v
               for k, v in parse_pairs(args.projection).items()}
    for v in proj_in.values():
        if v not in ("trend", "trend_scaled", "min"):
            raise AdoptError(f"--projection must be trend, trend_scaled or min, not {v!r}")

    names = {c: safe_name(c) for c in cols}
    if len(set(names.values())) != len(cols):
        raise AdoptError(f"Two columns map to the same name after cleaning: {names}")

    log = prep.CleaningLog()
    cleaned = {}
    for c in cols:
        s = pd.to_numeric(data[c], errors="coerce")
        if c in log1p:
            if (s.dropna() < 0).any():
                raise AdoptError(f"--log1p on {c!r}: it has negative values.")
            s = np.log1p(s)
        try:
            cleaned[names[c]] = prep.clean_series(s, names[c], log, zero_fill=(c in zero),
                                                  max_edge_fill=args.max_edge_fill)
        except ValueError as e:
            raise AdoptError(f"{e}\nOptions: get a file that covers {config.YEAR_START}-{config.YEAR_END}, "
                             "use --zero-fill if a missing year means 'nothing recorded', or "
                             "allow a few copied edge years with --max-edge-fill N.") from e
        if cleaned[names[c]].std(ddof=0) == 0:
            raise AdoptError(f"{c!r} is constant over {config.YEAR_START}-{config.YEAR_END}; it cannot be standardized.")
    frame = pd.DataFrame(cleaned)

    scored = [c for c in cols if c not in aux]
    if not scored:
        raise AdoptError("Every column is auxiliary (weight 0); nothing would enter the score.")
    inds = []
    for c in cols:
        inds.append(prep.Indicator(
            names[c],
            orientation=-1 if c in flip else 1,
            weight=0.0 if c in aux else weights_in.get(c, 1.0),
            projection=proj_in.get(c, DEFAULT_PROJECTION.get(domain, "trend"))))

    pca_note = None
    if args.pca:
        if len(scored) < 2:
            raise AdoptError("--pca needs at least two scored indicators.")
        z = np.column_stack([prep.standardize(frame[names[c]], -1 if c in flip else 1).values for c in scored])
        pca = PCA(n_components=1, random_state=config.SEED).fit(z)
        load = pca.components_[0]
        if load.sum() < 0:
            load = -load
        for c, wv in zip(scored, load):
            next(i for i in inds if i.name == names[c]).weight = float(wv)
        pca_note = (f"PCA first component explains {pca.explained_variance_ratio_[0]:.1%}; loadings "
                    + ", ".join(f"{names[c]}={wv:.2f}" for c, wv in zip(scored, load)))
        if (load <= 0).any():
            notes.append("A PCA loading is not positive: one indicator moves against the others. Check --flip.")

    table, meta = prep.build_domain(domain, frame, inds)
    meta["source"] = {"file": Path(args.file).name, "adopted_with": " ".join(sys.argv[1:]),
                      "year_column": str(ycol)}
    contract.save_domain(domain, table, meta)

    sub_dir = config.DATA_DIR / "submissions" / domain
    sub_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.file, sub_dir / Path(args.file).name)

    warnings = sanity_warnings(domain, table, meta)
    summary = {}
    out_dir = config.OUTPUTS / "adopted" / domain
    if not args.no_models:
        summary = run_domain_models(domain, table, meta, out_dir)
    write_report(out_dir, domain, args, ycol, data, cols, names, inds, flip, aux, log1p, zero,
                 log.frame(), notes, pca_note, warnings, summary)

    print(f"{domain}: converted and valid ({len(inds)} indicators, {len(scored)} in the score).")
    for n in notes + ([pca_note] if pca_note else []):
        print("  note:", n)
    for w in warnings:
        print("  CHECK:", w)
    print(f"  Decisions are written to {out_dir / 'ADOPTION_REPORT.md'}")
    return 0


def write_report(out_dir, domain, args, ycol, data, cols, names, inds, flip, aux, log1p, zero,
                 cleaning, notes, pca_note, warnings, summary):
    out_dir.mkdir(parents=True, exist_ok=True)
    L = [f"# Adoption report: {domain}", "",
         f"* Source file: `{Path(args.file).name}` (copy kept in `data/submissions/{domain}/`)",
         f"* Rows kept: `{args.filter}`" if args.filter else "* Rows kept: all",
         f"* Year column: `{ycol}`; years {int(data.index.min())}-{int(data.index.max())}",
         f"* Command: `python -m tools.adopt {' '.join(sys.argv[1:])}`", "",
         "## Indicators", "", "| Original column | Name used | Weight | Higher means | Extra steps | Scenario rule |",
         "|---|---|---|---|---|---|"]
    for c, i in zip(cols, inds):
        extra = ", ".join(x for x, s in (("log(1+x)", log1p), ("missing = 0", zero), ("auxiliary", aux)) if c in s) or "none"
        L.append(f"| {c} | {names[c]} | {i.weight:.3f} | {'lower value = more stress (flipped)' if c in flip else 'higher value'} "
                 f"| {extra} | {i.projection} |")
    L += ["", "## Cleaning", "", cleaning.to_markdown(index=False) if hasattr(cleaning, "to_markdown") else cleaning.to_string(index=False)]
    if notes or pca_note:
        L += ["", "## Notes", ""] + [f"* {n}" for n in notes + ([pca_note] if pca_note else [])]
    L += ["", "## Checks to read before you trust it", ""]
    L += [f"* {w}" for w in warnings] or ["* No automatic warnings. Still look at the figure and the score over time."]
    if summary:
        L += ["", "## Domain models (same set every module runs)", "", "```", json.dumps(summary, indent=2), "```"]
    L += ["", "Write down any choice you made here (flipped columns, weights, filled years) in the report's Methodology."]
    (out_dir / "ADOPTION_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf8")


# ------------------------------------------------------------------ status
def status(args) -> int:
    bad = False
    stubs = []
    print(f"{'domain':10} {'state':8} detail")
    for d in config.DOMAINS:
        csv_p, meta_p = config.PROCESSED / f"{d}.csv", config.PROCESSED / f"{d}_meta.json"
        if not csv_p.exists() and not meta_p.exists():
            print(f"{d:10} {'MISSING':8} no files in data/processed/")
            bad = True
            continue
        try:
            contract.validate(d)
            meta = json.loads(meta_p.read_text())
            inds = ", ".join(f"{i['name']}(w={i['weight']:.2f}{',aux' if i['aux'] else ''})" for i in meta["indicators"])
            print(f"{d:10} {'OK':8} {meta['year_start']}-{meta['year_end']}  {inds}")
            stubs.append(bool(meta.get("data_is_stub", False)))
        except ValueError as e:
            bad = True
            print(f"{d:10} {'INVALID':8} {e}")
    if stubs and any(stubs) and not all(stubs):
        bad = True
        print("\nMIXED DATA: some domains were built from stub data and some from real data. "
              "Re-run the stub ones on real data before combining.")
    elif stubs and all(stubs):
        print("\nNote: every domain was built from STUB data. Results are synthetic.")
    if bad:
        print("\nFix the lines above, then run this again. 'inspect' and 'convert' help with files "
              "that are not in the shared format.")
    else:
        print("\nAll four domains are ready: python -m integration.combine")
    return 1 if bad else 0


# -------------------------------------------------------------------- main
def build_parser():
    p = argparse.ArgumentParser(prog="python -m tools.adopt", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="check all four domains in data/processed")
    i = sub.add_parser("inspect", help="describe a file and suggest a convert command")
    i.add_argument("file"); i.add_argument("--year-col"); i.add_argument("--filter"); i.add_argument("--sheet"); i.add_argument("--agg", choices=AGGS)
    n = sub.add_parser("install", help="copy a file that already follows the contract")
    n.add_argument("--domain", required=True, choices=config.DOMAINS)
    n.add_argument("--file", required=True); n.add_argument("--meta")
    c = sub.add_parser("convert", help="turn a raw file into the contract format")
    c.add_argument("--domain", required=True, choices=config.DOMAINS)
    c.add_argument("--file", required=True); c.add_argument("--sheet"); c.add_argument("--year-col")
    c.add_argument("--filter")
    c.add_argument("--agg", choices=AGGS); c.add_argument("--indicators"); c.add_argument("--score-only")
    c.add_argument("--flip"); c.add_argument("--weights"); c.add_argument("--pca", action="store_true")
    c.add_argument("--aux"); c.add_argument("--log1p"); c.add_argument("--zero-fill")
    c.add_argument("--projection"); c.add_argument("--max-edge-fill", type=int, default=1)
    c.add_argument("--no-models", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return {"status": status, "inspect": inspect, "install": install, "convert": convert}[args.cmd](args)
    except AdoptError as e:
        print(f"\nCannot continue: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
