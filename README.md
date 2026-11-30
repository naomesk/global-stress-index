# Disasters and pandemic module (branch `naomi-disasters-pandemics`)

**Member:** Naomi Eskinder Woudneh

This branch holds the disasters and pandemic part of the Global Stress Index project and the shared
code base it runs on (`config.py`, `common/`, `tools/fetch_data.py`, `make_stub_data.py`). The whole
project, with the other members' work and the combined index, is on `main`.

```bash
pip install -r requirements.txt
python -m tools.fetch_data              # world population and COVID-19 data
python -m disasters_pandemics.module    # writes data/processed/ and outputs/disasters_pandemics/
```

See [`disasters_pandemics/README.md`](disasters_pandemics/README.md) for the data, the supervised,
unsupervised and semi-supervised methods, and the results.
