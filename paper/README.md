# Numbers of the manuscript and supplement

```bash
uv run python make_tables.py                                   # tables/*.csv, tables/text_values.csv, tables/layout.json
uv run python check_manuscript.py MANUSCRIPT.docx SUPPLEMENT.docx  # lists every printed number that differs, with the corrected text
```

`tables/Table_1.csv` ... `Table_5.csv` and `Table_S1.csv` ... `Table_S23.csv` hold each table in the paper's row order,
one unrounded column per printed number (e.g. `delta`, `ci_low`, `ci_high`, `q3`). `tables/text_values.csv` holds the
numbers of the running text: the passage, each value in printed order, and its source file. `make_tables.py` only reads
and arranges repository outputs; the source of every table is in `tables/layout.json` and in the `table(...)` calls.

`check_manuscript.py` compares each printed number at its printed precision and writes the corrected cell or passage in
the document's own style.
