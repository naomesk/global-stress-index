"""Loaders for the raw files each member downloads.

Every loader returns a pandas Series indexed by year, exactly as published
(no cleaning). Cleaning happens in common.prep so it is logged in one place.
If a file is missing, the error says what to download and where to put it.
"""
import pandas as pd

import config


class MissingRawFile(FileNotFoundError):
    pass


def find_file(subdir: str, patterns: list[str], hint: str):
    folder = config.RAW / subdir if subdir != "." else config.RAW
    for pattern in patterns:
        hits = sorted(folder.glob(pattern))
        if hits:
            return hits[-1]
    raise MissingRawFile(
        f"No file matching {patterns} in {folder}.\n{hint}\n"
        "See README.md, section 'Raw data to download'."
    )


# ---------------------------------------------------------------- shared
def load_owid_world() -> pd.DataFrame:
    """World rows of the OWID CO2 dataset, indexed by year."""
    path = find_file(
        ".", ["owid-co2-data.csv"],
        "Download https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv "
        "and save it as data/raw/owid-co2-data.csv",
    )
    df = pd.read_csv(path)
    world = df[df["country"] == "World"].drop_duplicates("year").set_index("year").sort_index()
    if world.empty:
        raise ValueError(f"{path} has no rows with country == 'World'.")
    return world


def load_world_population() -> pd.Series:
    return load_owid_world()["population"].dropna().rename("population")


# ---------------------------------------------------------------- climate
def load_gistemp() -> pd.Series:
    """NASA GISTEMP annual mean (J-D column), degrees C vs 1951-1980."""
    path = find_file(
        "gistemp", ["GLB.Ts*dSST*.csv"],
        "Download https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv "
        "and save it in data/raw/gistemp/",
    )
    df = pd.read_csv(path, skiprows=1, na_values=["***", "****"])
    df = df[pd.to_numeric(df["Year"], errors="coerce").notna()].copy()
    df["Year"] = df["Year"].astype(int)
    return pd.to_numeric(df["J-D"], errors="coerce").set_axis(df["Year"]).rename("temp_anomaly")


def load_noaa_co2() -> pd.Series:
    """NOAA Mauna Loa annual mean CO2 (ppm)."""
    path = find_file(
        "noaa", ["co2_annmean_mlo*.csv"],
        "Download https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.csv "
        "and save it in data/raw/noaa/",
    )
    df = pd.read_csv(path, comment="#")
    return df.set_index("year")["mean"].astype(float).rename("co2_ppm")


# -------------------------------------------------------------- demographics
def load_worldbank(indicator_code: str) -> pd.Series:
    """World row of a World Bank bulk CSV (wide format, one column per year)."""
    path = find_file(
        "worldbank", [f"API_{indicator_code}*.csv"],
        f"Download the CSV for indicator {indicator_code} from "
        f"https://data.worldbank.org/indicator/{indicator_code} (Download > CSV) "
        "and save the API_*.csv file in data/raw/worldbank/",
    )
    df = pd.read_csv(path, skiprows=4)
    row = df[df["Country Code"] == "WLD"]
    if row.empty:
        raise ValueError(f"{path} has no World (WLD) row.")
    year_cols = [c for c in df.columns if str(c).isdigit()]
    s = row[year_cols].iloc[0].astype(float)
    s.index = s.index.astype(int)
    return s.rename(indicator_code)


# ---------------------------------------------------- disasters and pandemic
# EM-DAT subgroups left out of "natural disasters": epidemics are the pandemic
# domain's job (and Our World in Data leaves them out too); one meteorite.
EMDAT_EXCLUDED_SUBGROUPS = ("biological", "extra-terrestrial")

# Disaster types grouped for the type profile used by the disasters module.
EMDAT_TYPE_GROUPS = {
    "Drought": "drought",
    "Earthquake": "geophysical", "Volcanic activity": "geophysical", "Mass movement (dry)": "geophysical",
    "Flood": "flood", "Mass movement (wet)": "flood", "Glacial lake outburst flood": "flood",
    "Storm": "storm",
    "Extreme temperature": "extreme_temperature",
}
DISASTER_GROUPS = ["drought", "geophysical", "flood", "storm", "extreme_temperature", "other"]


def emdat_natural_events(df: pd.DataFrame) -> pd.DataFrame:
    """One row per natural-disaster event: year, type group, deaths (blank = 0)."""
    if "Disaster Group" in df.columns:
        df = df[df["Disaster Group"].astype(str).str.lower() == "natural"]
    if "Disaster Subgroup" in df.columns:
        df = df[~df["Disaster Subgroup"].astype(str).str.lower().isin(EMDAT_EXCLUDED_SUBGROUPS)]
    year_col = "Start Year" if "Start Year" in df.columns else "Year"
    types = df["Disaster Type"] if "Disaster Type" in df.columns else pd.Series("", index=df.index)
    out = pd.DataFrame({
        "year": pd.to_numeric(df[year_col], errors="coerce"),
        "group": types.map(EMDAT_TYPE_GROUPS).fillna("other"),
        "deaths": pd.to_numeric(df["Total Deaths"], errors="coerce").fillna(0.0),
    }).dropna(subset=["year"])
    out["year"] = out["year"].astype(int)
    return out


# OWID disaster-death columns per type -> the same groups as EM-DAT types.
OWID_TYPE_GROUPS = {
    "Droughts": "drought", "Earthquakes": "geophysical", "Volcanoes": "geophysical",
    "Floods": "flood", "Landslides": "flood", "Storms": "storm",
    "Extreme temperatures": "extreme_temperature", "Wildfires": "other",
}


def _read(path):
    return pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)


def _disaster_files():
    """(OWID yearly file, EM-DAT event export) found in data/raw/disasters/; either may be None.

    The OWID file (annual deaths from natural disasters, by type) is the team's
    main source. An EM-DAT export is optional and only adds the number of
    reported events per type, used by the event-mix model.
    """
    folder = config.RAW / "disasters"
    files = sorted(folder.glob("*.csv")) + sorted(folder.glob("*.xlsx"))
    if not files:
        raise MissingRawFile(
            f"No file in {folder}.\nSave the Our World in Data download "
            "(https://ourworldindata.org/grapher/annual-deaths-from-all-natural-disasters, Download > full data). "
            "Optional: also an EM-DAT export (https://public.emdat.be, natural disasters, all years) for event counts."
        )
    owid = emdat = None
    for f in files:
        cols = set(_read(f).columns) if f.suffix == ".xlsx" else set(pd.read_csv(f, nrows=0).columns)
        if "Total Deaths" in cols:
            emdat = emdat or f
        elif "Entity" in cols:
            owid = owid or f
    if owid is None and emdat is None:
        raise ValueError(f"No file in {folder} looks like an OWID download or an EM-DAT export.")
    return owid, emdat


def _owid_world(path):
    df = pd.read_csv(path)
    if "World" in set(df["Entity"]):
        df = df[df["Entity"] == "World"]
    df = df.drop_duplicates(subset="Year", keep="last").set_index("Year")
    df.index = df.index.astype(int)
    return df


def load_disaster_event_counts():
    """Reported natural-disaster events per year and type group (EM-DAT only), or None."""
    _, emdat = _disaster_files()
    if emdat is None:
        return None
    df = _read(emdat)
    if "Disaster Type" not in df.columns:
        return None
    ev = emdat_natural_events(df)
    return ev.pivot_table(index="year", columns="group", values="deaths", aggfunc="size")


def load_disaster_deaths_by_type():
    """Yearly world disaster deaths per type group (columns DISASTER_GROUPS), or None."""
    owid, emdat = _disaster_files()
    if owid is not None:
        df = _owid_world(owid)
        cols = [c for c in OWID_TYPE_GROUPS if c in df.columns]
        if not cols:
            return None
        out = pd.DataFrame(index=df.index)
        for c in cols:
            g = OWID_TYPE_GROUPS[c]
            out[g] = out.get(g, 0) + pd.to_numeric(df[c], errors="coerce").fillna(0)
        return out
    df = _read(emdat)
    if "Disaster Type" not in df.columns:
        return None
    ev = emdat_natural_events(df)
    return ev.pivot_table(index="year", columns="group", values="deaths", aggfunc="sum")


def load_disaster_deaths() -> pd.Series:
    """Annual world deaths from natural disasters.

    Uses the OWID file when present (EM-DAT processed by Our World in Data: deaths
    of events that last several years are spread over those years, and epidemics
    are left out). Otherwise sums a raw EM-DAT export by start year (epidemics and
    the one meteorite left out, see EMDAT_EXCLUDED_SUBGROUPS). Years with no
    events become NaN here and are filled with 0 in the module.
    """
    owid, emdat = _disaster_files()
    if owid is None:
        ev = emdat_natural_events(_read(emdat))
        return ev.groupby("year")["deaths"].sum().rename("disaster_deaths")
    df = _owid_world(owid)
    value_cols = [c for c in df.columns if c not in ("Entity", "Code")]
    if config.OWID_DISASTER_COLUMN:
        col = config.OWID_DISASTER_COLUMN
    else:
        candidates = [c for c in value_cols if "all" in c.lower() and ("death" in c.lower() or "disaster" in c.lower())]
        if len(candidates) == 1:
            col = candidates[0]
        elif len(value_cols) == 1:
            col = value_cols[0]
        else:
            raise ValueError(
                f"Cannot tell which column holds total disaster deaths in {owid}.\n"
                f"Columns: {value_cols}\nSet OWID_DISASTER_COLUMN in config.py."
            )
    return pd.to_numeric(df[col], errors="coerce").rename("disaster_deaths")


def load_covid_deaths_world() -> pd.Series:
    """Annual world COVID-19 deaths, summed from the OWID daily or weekly file."""
    path = find_file(
        "covid", ["owid-covid-data*.csv", "*covid*.csv"],
        "Download https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv "
        "and save it in data/raw/covid/",
    )
    header = pd.read_csv(path, nrows=0).columns
    use = ["location", "date"] + [c for c in ("new_deaths", "total_deaths") if c in header]
    df = pd.read_csv(path, usecols=use, parse_dates=["date"])
    world = df[df["location"] == "World"].sort_values("date")
    if world.empty:
        raise ValueError(f"{path} has no rows with location == 'World'.")
    if "new_deaths" in world and world["new_deaths"].notna().any():
        daily = world["new_deaths"].fillna(0.0)
    else:
        daily = world["total_deaths"].ffill().diff().fillna(0.0)
    return daily.groupby(world["date"].dt.year).sum().rename("covid_deaths")
