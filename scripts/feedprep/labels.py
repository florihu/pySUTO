"""labels.py
===========
The labels of the trade-share and re-export algorithms, as one record.

``TradeLabels``  the sector names, the carrier sector and the HS codes the feed-side
                 algorithms of this package read; the case binds them once and passes
                 the record, so no function carries them as loose arguments
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TradeLabels:
    """The labels ``trade_shares`` and ``reexport`` read.

    ``traded_sectors``            the supplier sectors whose producer fan is BACI-weighted
    ``netted_sectors``            the traded products the re-export netting handles
    ``bound_domestic_sectors``    the sectors whose domestic leg ADR 0024 bounds
    ``signed_sectors_to``         the destinations of the signed stock-change legs
    ``cathode_carrier_sector_to`` the destination sector BACI books cathode trade on
    ``hs_of``                     the HS6 code stamped on a new raw row, per product
    ``hub_exclude``               the regions that are no re-export hub
    """

    traded_sectors:            tuple[str, ...]
    netted_sectors:            tuple[str, ...]
    bound_domestic_sectors:    tuple[str, ...]
    signed_sectors_to:         tuple[str, ...]
    cathode_carrier_sector_to: str
    hs_of:                     dict[str, int]
    hub_exclude:               frozenset[str]
