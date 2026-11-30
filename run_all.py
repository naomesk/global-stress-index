"""Build the final project: your module, the members' work, then the combined index.

    python run_all.py              # disasters and pandemic module + members' work + combine
    python run_all.py --combine    # only combine (data/processed is already filled)
    python run_all.py --reference  # use the shared reference modules for climate and mortality
                                   # instead of the members' work (for testing with stub data)
"""
import sys

from disasters_pandemics import module as disasters_pandemics
from integration import combine
from tools import adopt

# How each member's work is converted into the shared format (see climate/README.md and mortality/README.md).
MEMBERS = [
    ["convert", "--domain", "climate", "--file", "climate/data/clean/climate_full_cleaned.csv",
     "--indicators", "temp_anomaly,co2_ppm,owid_co2_per_capita,owid_methane,owid_nitrous_oxide", "--pca"],
    ["convert", "--domain", "mortality", "--file", "mortality/crude-death-rate.csv",
     "--filter", "Entity=World", "--indicators", "Annual crude death rate"],
]

if __name__ == "__main__":
    if "--combine" not in sys.argv:
        disasters_pandemics.main()
        if "--reference" in sys.argv:
            from common.reference_modules import climate, demographics
            climate.main()
            demographics.main()
        else:
            for args in MEMBERS:
                sys.argv = ["python -m tools.adopt"] + args
                if adopt.main(args) != 0:
                    sys.exit(f"Converting {args[2]} failed; see the message above.")
    combine.main()
