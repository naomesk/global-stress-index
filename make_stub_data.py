"""Create SYNTHETIC raw files in the real download formats, so every module can
be run and tested before the real data is downloaded.

    python make_stub_data.py            # writes into data/raw
    python make_stub_data.py --clean    # removes the stub files first

The numbers are made up (smooth trends plus noise, one invented pandemic).
Nothing produced from them is a result. A marker file data/raw/_IS_STUB.txt makes
every figure carry a 'SYNTHETIC STUB DATA' watermark. Delete the stub files
before putting real downloads into data/raw (use --clean).
"""
import shutil
import sys

import numpy as np
import pandas as pd

import config

rng = np.random.default_rng(7)
RAW = config.RAW


def interp(years, anchors):
    xs, ys = zip(*sorted(anchors.items()))
    return np.interp(years, xs, ys)


def write_owid_co2():
    years = np.arange(1950, 2025)
    pop = interp(years, {1950: 2.54e9, 1980: 4.43e9, 2000: 6.15e9, 2024: 8.16e9})
    co2pc = interp(years, {1950: 1.1, 1975: 3.9, 2000: 4.2, 2024: 4.7}) + rng.normal(0, 0.05, len(years))
    ch4 = interp(years, {1950: 4500, 2000: 8000, 2024: 10300}) + rng.normal(0, 40, len(years))
    n2o = interp(years, {1950: 1700, 2000: 2400, 2024: 3000}) + rng.normal(0, 15, len(years))
    co2 = co2pc * pop / 1e6
    df = pd.DataFrame({"country": "World", "year": years, "population": pop, "co2_per_capita": co2pc,
                       "methane": ch4, "nitrous_oxide": n2o, "co2": co2, "total_ghg": co2 + ch4 + n2o})
    decoy = df.assign(country="Testland", population=df.population / 100)
    pd.concat([df, decoy]).to_csv(RAW / "owid-co2-data.csv", index=False)


def write_gistemp():
    (RAW / "gistemp").mkdir(exist_ok=True)
    years = np.arange(1880, 2025)
    anom = interp(years, {1880: -0.2, 1950: -0.05, 1980: 0.0, 2000: 0.4, 2024: 1.25}) + rng.normal(0, 0.07, len(years))
    cols = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df = pd.DataFrame({"Year": years})
    for c in cols:
        df[c] = anom.round(2)
    df["J-D"] = anom.round(2)
    df["D-N"] = anom.round(2)
    with open(RAW / "gistemp" / "GLB.Ts+dSST.csv", "w") as f:
        f.write("Land-Ocean: Global Means (STUB DATA)\n")
        df.to_csv(f, index=False)


def write_noaa():
    (RAW / "noaa").mkdir(exist_ok=True)
    years = np.arange(1959, 2025)
    ppm = interp(years, {1959: 315.98, 1980: 338.8, 2000: 369.6, 2024: 422.8}) + rng.normal(0, 0.15, len(years))
    with open(RAW / "noaa" / "co2_annmean_mlo.csv", "w") as f:
        f.write("# STUB DATA - synthetic\n# year: calendar year\n")
        pd.DataFrame({"year": years, "mean": ppm.round(2), "unc": 0.12}).to_csv(f, index=False)


def write_worldbank():
    (RAW / "worldbank").mkdir(exist_ok=True)
    years = np.arange(1960, 2025)
    series = {
        "SP.DYN.CDRT.IN": ("Death rate, crude (per 1,000 people)",
                           interp(years, {1960: 17.5, 1990: 9.3, 2019: 7.6, 2024: 7.8})
                           + np.where(years == 2020, 0.9, 0) + np.where(years == 2021, 1.3, 0)
                           + np.where(years == 2022, 0.5, 0) + rng.normal(0, 0.06, len(years))),
        "SP.DYN.CBRT.IN": ("Birth rate, crude (per 1,000 people)",
                           interp(years, {1960: 31.7, 1990: 25.5, 2024: 16.8}) + rng.normal(0, 0.1, len(years))),
        "SP.DYN.LE00.IN": ("Life expectancy at birth, total (years)",
                           interp(years, {1960: 52.6, 1990: 65.3, 2019: 72.9, 2024: 73.5})
                           - np.where(years == 2021, 1.4, 0) + rng.normal(0, 0.05, len(years))),
    }
    for code, (label, values) in series.items():
        def row(name, ccode, vals):
            return [name, ccode, label, code] + [f"{v:.3f}" for v in vals]
        header = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"] + [str(y) for y in years]
        rows = [row("World", "WLD", values), row("Testland", "TST", values * 0.5)]
        with open(RAW / "worldbank" / f"API_{code}_DS2_en_csv_v2_STUB.csv", "w") as f:
            f.write('"Data Source","World Development Indicators (STUB)",\n\n"Last Updated Date","2000-01-01",\n\n')
            f.write(",".join(f'"{h}"' for h in header) + ",\n")
            for r in rows:
                f.write(",".join(f'"{v}"' for v in r) + ",\n")


def write_disasters():
    (RAW / "disasters").mkdir(exist_ok=True)
    recs = []
    mega = {1976: 242000, 1970: 300000, 2004: 227000, 2008: 138000, 2010: 223000, 2023: 60000}
    types = [("Hydrological", "Flood"), ("Meteorological", "Storm"), ("Geophysical", "Earthquake"),
             ("Climatological", "Drought"), ("Meteorological", "Extreme temperature"),
             ("Climatological", "Wildfire")]
    for year in range(1950, 2026):
        for _ in range(int(10 + (year - 1950) * 0.4)):   # more events reported over time
            d = float(np.round(rng.lognormal(3.2, 1.8)))
            sub, typ = types[rng.integers(len(types))]
            recs.append((year, "Natural", sub, typ, d if rng.random() > 0.15 else np.nan))
        for _ in range(3):
            recs.append((year, "Natural", "Biological", "Epidemic", float(np.round(rng.lognormal(4, 1.5)))))
        for _ in range(5):
            recs.append((year, "Technological", "Industrial accident", "Explosion", float(np.round(rng.lognormal(3, 1.5)))))
        if year in mega:
            recs.append((year, "Natural", "Geophysical", "Earthquake", float(mega[year])))
    df = pd.DataFrame(recs, columns=["Start Year", "Disaster Group", "Disaster Subgroup", "Disaster Type", "Total Deaths"])
    df.insert(0, "DisNo.", [f"STUB-{i}" for i in range(len(df))])
    df.to_csv(RAW / "disasters" / "emdat_stub.csv", index=False)


def write_covid():
    (RAW / "covid").mkdir(exist_ok=True)
    weeks = pd.date_range("2020-01-05", "2025-06-29", freq="7D")
    t = np.arange(len(weeks))
    wave = lambda c, w, a: a * np.exp(-0.5 * ((t - c) / w) ** 2)
    deaths = wave(15, 8, 55000) + wave(45, 12, 40000) + wave(80, 10, 85000) + wave(115, 8, 90000) \
        + wave(150, 10, 40000) + wave(195, 20, 14000) + 1500
    deaths = np.round(deaths * rng.uniform(0.95, 1.05, len(t)))
    world = pd.DataFrame({"iso_code": "OWID_WRL", "location": "World", "date": weeks, "new_deaths": deaths})
    other = world.assign(iso_code="AFG", location="Testland", new_deaths=deaths // 100)
    pd.concat([world, other]).to_csv(RAW / "covid" / "owid-covid-data.csv", index=False)


def main():
    if "--clean" in sys.argv and RAW.exists():
        for child in RAW.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    RAW.mkdir(parents=True, exist_ok=True)
    write_owid_co2(); write_gistemp(); write_noaa(); write_worldbank(); write_disasters(); write_covid()
    (RAW / "_IS_STUB.txt").write_text("Synthetic stub data from make_stub_data.py. Not real. Delete with --clean.\n")
    print(f"Stub data written to {RAW}. Every result from it is synthetic.")


if __name__ == "__main__":
    main()
