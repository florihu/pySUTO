"""icsg_labels.py
===============
Every region label the ICSG parse renames, in one place.

A yearbook prints a region under many spellings: a footnote marker, a typo of the
text extraction, a name of its own year. Three tables turn them into one label, each
at the step that can see its spelling:

* ``YEARBOOK_LABELS``: the flow sheets of every yearbook, at the read of the sheet
  (``icsg_2005.py``, ``icsg_2014.py``, ``icsg_2023f.py``).
* ``COMBINED_LABELS``: the flows and stocks of all vintages, when ``icsg_comb.py``
  puts the vintages on one table. A label here may undo a rename of the table above
  (``Czech Republic`` back to ``Czech Rep.``): the sheet read needs the long name,
  the combined table keeps the name ``conc.xlsx`` knows.
* ``VINTAGE_LABELS``: one label of one vintage that names another territory, which
  ``icsg_clean.py`` fixes before it merges the territories (ADR 0032).

``None`` as a target drops the row: the label is a truncated name or no region.
"""
from __future__ import annotations

# The flow sheets, at the read of a sheet. Each group says which yearbook prints the
# spelling (checked against the workbooks of 2005, 2014, 2023 and 2025).
YEARBOOK_LABELS = {
    # typos of the text extraction: cells the workbook prints with doubled or lost letters
    "Philippppines":        "Philippines",
    "OthOtheersrs":         "Others",
    "kyrgyzstan":           "Kyrgyzstan",
    # footnote markers ("1/", "2/") after the name: the 2014 yearbook
    "Germany 1/":           "Germany",
    "Zambia 2/":            "Zambia",
    "Zambia 3/":            "Zambia",
    "Congo, D.R.  1/":      "Congo, D.R.",
    "Chile 1/":             "Chile",
    "China 3/ 9/":          "China",
    "United States 1/":     "United States",
    "Others 6/":            "Others",
    "Benelux 3/":           "Benelux",
    # one territory, the name of each yearbook
    "U.S.":                 "United States",          # the stock sheets' abbreviation
    "Russian Fed.":         "Russia",                 # every yearbook
    "Czech Rep.":           "Czech Republic",         # every yearbook
    "Dominican Rep.":       "Dominican Republic",     # 2014, 2023, 2025
    "Korean Rep.":          "South Korea",            # every yearbook
    "Korean rep.":          "South Korea",            # 2005, 2014, 2023
    "Korean":               "South Korea",            # a cell break cut "Korean Rep."
    "Belgium-":             "Belgium-Luxembourg",     # a cell break cut the name
    "Belgium- Luxembourg":  "Belgium-Luxembourg",     # 2005
    "Taiwan (China)":       "Taiwan",                 # 2014
    "Taipei, China":        "Taiwan",                 # 2005, 2014
    "Congo DR":             "Congo, D.R.",            # 2023, 2025
    "Congo Rep.":           "Congo",                  # 2023, 2025
    "Serbia & Montenegro":  "Serbia",                 # 2005
    "Macedonia":            "North Macedonia",        # 2005, 2014
    # the first word of a two-word name that a cell break cut: no region
    "South":                None,
    "United":               None,
}

# The combined flows and stocks. A label already in the canonical form needs no entry.
COMBINED_LABELS = {
    "U.S.":                 "United States",
    "United":               "United States",          # a cell break cut "United States"
    "Korean":               "South Korea",
    "Korean Rep.":          "South Korea",            # the stock sheets of every yearbook
    "Korean rep.":          "South Korea",
    # the 2005 yearbook's "Congo" is DR Congo: VINTAGE_LABELS relabels it
    "Congo":                "Congo Rep.",
    "Congo DR":             "Congo, D.R.",
    # the flow read turns "Czech Rep." into the long form; region_map of conc.xlsx names
    # the short one, as the stock sheets print it
    "Czech Republic":       "Czech Rep.",
    "Dominican Republic":   "Dominican Rep.",
    "Russian Fed.":         "Russia",
    "Serbia & Montenegro":  "Serbia and Montenegro",
    "Macedonia":            "North Macedonia",
    "Belgium- Luxembourg":  "Belgium-Luxembourg",
    "kyrgyzstan":           "Kyrgyzstan",
    # a truncated name and a bucket that is no country
    "South":                None,
    "Others":               None,
}

# A label one vintage uses for another territory -> that territory's own label.
# The 2005 yearbook's "Congo" is DR Congo: its mining footnote 3/ says the ore "is
# exported to Zambia for treatment". The combined table maps it to "Congo Rep.", which
# every later vintage uses for Brazzaville.
VINTAGE_LABELS = {('Congo Rep.', 2005): 'Congo, D.R.'}

# The stock sheets: a cell the text extraction doubled or left with a footnote marker.
STOCK_REGION_LABELS = {'Others  2/': 'Others', 'UU.SS.': 'U.S.'}
# The producer stock type of one 2005/2014 cell the extraction doubled.
STOCK_TYPE_LABELS = {'P(Prorodduucceersrs': 'Producers'}
# Stocks held at the COMEX count in the United States, those at the SHFE in China; the LME
# stocks stay with the country of the warehouse.
EXCHANGE_REGIONS = {"COMEX": "United States", "SHFE": "China"}
# The 2005 and 2014 stock sheets print the exchange rows among the countries: the two
# exchange summary rows are no region.
SUMMARY_ROW_REGIONS = {**EXCHANGE_REGIONS, "LONDON METAL EXCHANGE": "Multiple",
                       "TOTAL EXCHANGES": "Multiple"}
