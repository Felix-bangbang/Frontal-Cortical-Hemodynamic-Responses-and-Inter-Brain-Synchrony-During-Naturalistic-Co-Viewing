# Numbers of the manuscript and supplement

```bash
uv run python make_tables.py    # tables/*.csv
```

`tables/Table_1.csv` ... `Table_5.csv` and `Table_S1.csv` ... `Table_S23.csv` hold each table in the paper's row order,
one unrounded column per printed number (e.g. `delta`, `ci_low`, `ci_high`, `q3`). `tables/text_values.csv` holds the
numbers quoted in the running text, each with its source file. `tables/sources.csv` lists the output files each table is
read from and which columns make up each printed column. `make_tables.py` only reads and arranges the outputs in
`../analysis/results/`; it computes no statistics.
