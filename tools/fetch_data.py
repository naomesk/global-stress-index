"""Download the public raw files into data/raw/ in the layout the loaders expect.

    python -m tools.fetch_data            # everything that can be downloaded automatically
    python -m tools.fetch_data --list     # show sources and target paths only

Sources are the official files where they can be fetched directly, and the
GitHub mirrors of the same series where the official site needs a browser:

  OWID CO2 data (population, CO2 per capita, methane, N2O)   github.com/owid/co2-data
  OWID COVID-19 data                                          github.com/owid/covid-19-data
  NASA GISTEMP annual mean (J-D)                              github.com/datasets/global-temp (GISTEMP rows)
  NOAA Mauna Loa annual CO2                                   github.com/datasets/co2-ppm
  World Bank death rate, birth rate, life expectancy (World)  github.com/datasets/world-development-indicators

EM-DAT cannot be downloaded automatically: its licence requires a free account.
Export "Natural" disasters, all years, from https://public.emdat.be and save the
.xlsx in data/raw/disasters/.
"""
import argparse
import io
import sys
import urllib.request

import pandas as pd

import config

GH = "https://raw.githubusercontent.com"
SOURCES = {
    "owid_co2": (f"{GH}/owid/co2-data/master/owid-co2-data.csv", "owid-co2-data.csv"),
    "covid": (f"{GH}/owid/covid-19-data/master/public/data/owid-covid-data.csv", "covid/owid-covid-data.csv"),
    "gistemp": (f"{GH}/datasets/global-temp/main/data/annual.csv", "gistemp/GLB.Ts+dSST.csv"),
    "noaa": (f"{GH}/datasets/co2-ppm/main/data/co2-annmean-mlo.csv", "noaa/co2_annmean_mlo.csv"),
}
WDI = {
    "SP.DYN.CDRT.IN": "Death rate, crude (per 1,000 people)",
    "SP.DYN.CBRT.IN": "Birth rate, crude (per 1,000 people)",
    "SP.DYN.LE00.IN": "Life expectancy at birth, total (years)",
}
WDI_URL = GH + "/datasets/world-development-indicators/main/indicators/{code}/data.csv"


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def save_text(rel: str, text: str):
    path = config.RAW / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")
    print(f"  saved data/raw/{rel}")


def fetch_plain(key):
    url, rel = SOURCES[key]
    path = config.RAW / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(get(url))
    print(f"  saved data/raw/{rel}")


def fetch_gistemp():
    url, rel = SOURCES["gistemp"]
    df = pd.read_csv(io.BytesIO(get(url)))
    g = df[df["Source"] == "GISTEMP"].sort_values("Year")
    out = pd.DataFrame({"Year": g["Year"].astype(int), "J-D": g["Mean"].round(4)})
    save_text(rel, "Land-Ocean: Global Means (GISTEMP v4 annual J-D, via datasets/global-temp)\n"
              + out.to_csv(index=False))


def fetch_noaa():
    url, rel = SOURCES["noaa"]
    df = pd.read_csv(io.BytesIO(get(url)))
    df.columns = [c.strip().lower() for c in df.columns]
    out = pd.DataFrame({"year": df["year"].astype(int), "mean": df["mean"], "unc": df.get("uncertainty", 0.12)})
    save_text(rel, "# NOAA GML Mauna Loa annual mean CO2 (via datasets/co2-ppm)\n" + out.to_csv(index=False))


def fetch_wdi(code, label):
    df = pd.read_csv(io.BytesIO(get(WDI_URL.format(code=code.lower()))))
    w = df[df["Country Code"] == "WLD"].set_index("Year")["Value"]
    years = list(range(1960, int(w.index.max()) + 1))
    head = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"] + [str(y) for y in years]
    row = ["World", "WLD", label, code] + ["" if pd.isna(w.get(y)) else repr(float(w[y])) for y in years]
    text = ('"Data Source","World Development Indicators (via datasets/world-development-indicators)",\n\n'
            '"Last Updated Date","",\n\n'
            + ",".join(f'"{h}"' for h in head) + ",\n" + ",".join(f'"{v}"' for v in row) + ",\n")
    save_text(f"worldbank/API_{code}_DS2_en_csv_v2.csv", text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--list", action="store_true")
    args = p.parse_args(argv)
    if args.list:
        print(__doc__)
        return 0
    if config.is_stub():
        sys.exit("data/raw holds stub data. Run: python make_stub_data.py --clean")
    print("Downloading into", config.RAW)
    steps = [("OWID CO2", lambda: fetch_plain("owid_co2")), ("OWID COVID-19", lambda: fetch_plain("covid")),
             ("GISTEMP", fetch_gistemp), ("NOAA CO2", fetch_noaa)]
    steps += [(c, (lambda c=c, lab=lab: fetch_wdi(c, lab))) for c, lab in WDI.items()]
    failed = []
    for name, fn in steps:
        print(name)
        try:
            fn()
        except Exception as e:  # network errors: report and carry on
            failed.append(name)
            print(f"  FAILED: {e}")
    print("\nEM-DAT (disasters) must be exported by hand: see the note at the top of this file.")
    if failed:
        print("Failed:", ", ".join(failed), "- download these by hand (README, section 2).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
