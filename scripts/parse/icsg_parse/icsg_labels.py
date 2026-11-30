"""icsg_labels.py
===============
Every region label the ICSG parse renames, in one place (#265).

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

# The flow sheets, at the read of a sheet.
YEARBOOK_LABELS = {
    # typos of the text extraction
    'Philippppines':    'Philippines',
    'OthOtheersrs':     'Others',
    'kyrgyzstan':       'Kyrgyzstan',
    # footnote markers ("1/", "2/") after the name
    'Germany 1/':       'Germany',
    'Zambia 2/':        'Zambia',
    'Zambia 3/':        'Zambia',
    'Congo, D.R.  1/':  'Congo, D.R.',
    'Chile 1/':         'Chile',
    'China 3/ 9/':      'China',
    'United States 1/': 'United States',
    'Others 6/':        'Others',
    'Benelux 3/':       'Benelux',
    # one territory, the name of each yearbook
    'U.S.':             'United States',
    'Russian Fed.':     'Russia',
    'Czech Rep.':       'Czech Republic',
    'Dominican Rep.':   'Dominican Republic',
    'Korean Rep.':      'South Korea',
    'Korean rep.':      'South Korea',
    'Korean':           'South Korea',
    'Belgium-':             'Belgium-Luxembourg',
    'Belgium- Luxembourg':  'Belgium-Luxembourg',
    'Taiwan (China)':   'Taiwan',
    'Taipei, China':    'Taiwan',
    'Congo DR':         'Congo, D.R.',
    'Congo Rep.':       'Congo',
    'Serbia & Montenegro': 'Serbia',
    'Macedonia':        'North Macedonia',
    # the first word of a two-word name that a cell break cut: no region
    'South':            None,
    'United':           None,
}

# The combined flows and stocks.
COMBINED_LABELS = {
    'U.S.':                'United States',
    'United':              'United States',
    'Korean':              'South Korea',
    'Korean Rep.':         'South Korea',
    'Korean rep.':         'South Korea',
    'North Korea':         'North Korea',
    # the 2005 yearbook's "Congo" is DR Congo: VINTAGE_LABELS relabels it (#85)
    'Congo':               'Congo Rep.',
    'Congo Rep.':          'Congo Rep.',
    'Congo DR':            'Congo, D.R.',
    'Congo, D.R.':         'Congo, D.R.',
    'Czech Rep.':          'Czech Rep.',
    'Czech Republic':      'Czech Rep.',
    'Dominican Rep.':      'Dominican Rep.',
    'Dominican Republic':  'Dominican Rep.',
    'Russian Fed.':        'Russia',
    'Serbia & Montenegro': 'Serbia and Montenegro',
    'Macedonia':           'North Macedonia',
    'Belgium- Luxembourg': 'Belgium-Luxembourg',
    'Belgium-Luxembourg':  'Belgium-Luxembourg',
    'kyrgyzstan':          'Kyrgyzstan',
    'Scandinavia':         'Scandinavia',
    # a truncated name and a bucket that is no country
    'South':               None,
    'Others':              None,
}

# A label one vintage uses for another territory -> that territory's own label (#85).
# The 2005 yearbook's "Congo" is DR Congo: its mining footnote 3/ says the ore "is
# exported to Zambia for treatment". The combined table maps it to "Congo Rep.", which
# every later vintage uses for Brazzaville.
VINTAGE_LABELS = {('Congo Rep.', 2005): 'Congo, D.R.'}

# The stock sheets: a cell the text extraction doubled or left with a footnote marker.
STOCK_REGION_LABELS = {'Others  2/': 'Others', 'UU.SS.': 'U.S.'}
# The producer stock type of one 2005/2014 cell the extraction doubled.
STOCK_TYPE_LABELS = {'P(Prorodduucceersrs': 'Producers'}
# Stocks held at an exchange count in the region of the exchange; the LME is no region.
EXCHANGE_REGIONS = {'COMEX': 'United States', 'SHFE': 'China',
                    'LONDON METAL EXCHANGE': 'Multiple', 'TOTAL EXCHANGES': 'Multiple'}
