"""copper_labels.py
=================
Copper's labels: the sector names, registered-input ids and valuation the feed-side
algorithms of ``feedprep`` and the feed specs are bound to. A leaf of the application:
it imports no pandas and no application module (only ``feedprep.labels`` and
``feedprep.ore_grade``), so the builders, ``icsg_clean`` and the feed specs all read
their labels from here.

The trade labels travel to ``feedprep`` as one :class:`feedprep.labels.TradeLabels`
(``LABELS``); the ore-grade triangle's as one :class:`feedprep.ore_grade.OreGradeLabels`
(``ORE_GRADE_LABELS``).

Public API
----------
LABELS                      The trade labels of the copper acc
ORE_GRADE_LABELS            The ore-grade triangle's labels
ACC_ID, ROW_REGION, GROSS_VALUATION, WITHHOLD_CHAIN_INCONSISTENT
BACI_ID, ICSG_ID, TRADE_SHARES_ID, AGGREGATES_ID, CRUDE_ORE_ID, ORE_GRADE_ID
"""

from __future__ import annotations

from feedprep.labels import TradeLabels
from feedprep.ore_grade import OreGradeLabels

# The acc id the copper feeds are built on (the case's, scripts/copper.py).
ACC_ID = "copper"

# The case's ROW region, for the ROW pedigree penalty.
ROW_REGION = "ROW"

# =============================================================================
# Labels of the feed-side algorithms
# =============================================================================

# The copper acc's gross-mass valuation: the conc rows' a_valuation.
GROSS_VALUATION = "Mass"
# ADR 0020's withhold, retained but disabled by ADR 0021 (the ADR-0019 pattern: keep the
# detector, drop the remedy).
WITHHOLD_CHAIN_INCONSISTENT = False

LABELS = TradeLabels(
    # Traded supplier sectors whose ICSG producer fan is BACI-weighted. Scrap is NOT
    # traded and must never appear here. All are uniform producer fans (verified):
    # Cathode→FU/USC, Concentrate→Smelting, Anode→ER, Matte→CFR.
    traded_sectors = ("Cathode", "Concentrate", "Anode", "Matte"),
    # Destinations of the signed stock-change legs (GLOSSARY "Stock-change leg"; CP→PSC is
    # not fanned).
    signed_sectors_to = ("MESC", "USC"),
    # The sector BACI books cathode trade on (sector-pair fan 100/0/0): a stock fan
    # reads its import pattern on that leg.
    cathode_carrier_sector_to = "FU",
    # ADR 0024: sectors whose fan's domestic leg is bounded by the consumer region's own
    # ICSG production of the product. ADR 0027 amends it to all three: Cathode and Anode
    # production cannot be read off the ICSG F_root, so `icsg_raw_production` derives all
    # three from the raw ICSG rows.
    bound_domestic_sectors = ("Concentrate", "Cathode", "Anode"),
    # The traded products the ADR 0027 netting handles, and the HS6 code stamped on a
    # *new* raw row (any code mapping to the root sector would do; this is the dominant
    # one per product).
    netted_sectors = ("Concentrate", "Matte", "Anode", "Cathode"),
    hs_of          = {"Concentrate": 260300, "Matte": 740110, "Anode": 740200,
                      "Cathode": 740311},
    # An aggregate region has no warehouse.
    hub_exclude = frozenset({ROW_REGION}),
)

if "Scrap" in LABELS.traded_sectors or "Scrap" in LABELS.netted_sectors:
    raise ValueError("Scrap is not traded: it belongs in neither traded_sectors nor "
                     "netted_sectors")

# Registered inputs.
BACI_ID           = "baci"
ICSG_ID           = "icsg"
TRADE_SHARES_ID   = "trade_shares"     # params id of the BACI-trade-share weights
AGGREGATES_ID     = "icsg_aggregates"  # root regions an ICSG aggregate row holds
CRUDE_ORE_ID      = "crude_ore"
ORE_GRADE_ID      = "ore_grade"

# The ore-grade triangle (ADR 0015): three conc-family roles, region/time-resolved, each
# filling the a-side selectors; the b-side is "same" except b_valuation (a = the gross
# edge, b = its content twin).
ORE_GRADE_LABELS = OreGradeLabels(
    roles = (
        ("cosupply", {"a_sector_from": "CO", "a_entity_from": "SB",
                      "region_col": "a_region_from"},
         "Cu in-situ grade of CO (SB) — supply edges (from-node=CO/SB)"),
        ("oreuse", {"a_sector_to": "Ore", "a_entity_to": "Flow",
                    "region_col": "a_region_to"},
         "Cu in-situ grade of Ore (Flow) — use edges (to-node=Ore/Flow)"),
        ("oresupply", {"a_sector_from": "Ore", "a_entity_from": "Flow",
                       "region_col": "a_region_from"},
         "Cu in-situ grade of Ore (Flow) — supply edges (from-node=Ore/Flow)"),
    ),
    route_sector   = {"mf": "MF", "sxew": "SXEW"},
    process_entity = "Process",
    tail_sector    = "Tailings",
    tail_entity    = "SB",
    conc_edge      = ("MF", "Concentrate"),
    sxew_edge      = ("SXEW", "CSXEW"),
    ore_edge       = ("CO", "Mining"),
)
