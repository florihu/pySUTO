"""
test_network_sigma.py
=====================
The σ rules of the process-recipe imputer, pinned bit for bit (ADR 0004, 0028).

Part 1 runs :class:`~pysuto.impute.NetworkImputer` end to end on the synthetic chain of
``test_network_imputer`` and compares every logged write — edge, method, sources,
coefficients, value and σ, in write order — with literals captured before the rules
moved into :mod:`pysuto.impute.network_sigma`. The long ``float.hex`` tuples of ``GOLDEN``
are those pinned literals, captured once in the reference environment and never edited by
hand. The log's structure must match exactly and its floats to ``rtol=1e-12``, the
tolerance of an exact algebraic identity: other numpy builds round the last bit of a sum
or a power differently, and bit-identity is claimed in the reference environment only,
where the copper check chain proves it. Each scenario drives
one branch of the recipe's source total, the flow balance or the Mass twin. Part 2 calls
the rules of :class:`~pysuto.impute.network_sigma.NetworkSigma` on hand-made arrays, with
no graph, and checks them against the closed forms. Part 3 checks the typed σ unit of ``Relation``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from pysuto.impute.base import _reg_sensitivity  # noqa: E402
from pysuto.impute.network_sigma import NetworkSigma, RecipeLegs, SourceKind  # noqa: E402
from pysuto.lp import lp_combine  # noqa: E402
from pysuto.relation.ratio_relation import (  # noqa: E402
    conc_twin_relation, ratio_relation, recipe_relation)
from test_network_imputer import (  # noqa: E402
    MockAcc, NetworkImputer, _coproduct_imputer, _write, _conc_pair, run_imputer,
    write_conc_csv, write_eff_csv, write_ore_grade_csv,
)

import pandas as pd  # noqa: E402

# scenario -> (seeds (from, to, valuation) -> value, imputer kwargs, signed PSC)
SCENARIOS = {
    "inputs":      ({("Ore", "MF", "CC"): 100.0}, {}, False),
    "inputs_cap":  ({("Ore", "MF", "CC"): 100.0}, {"cv_cap": 0.005}, False),
    "product":     ({("Smelting", "Matte", "CC"): 96.5, ("Scrap", "Smelting", "CC"): 10.0},
                    {}, False),
    "waste":       ({("Smelting", "Slag", "CC"): 3.5}, {}, False),
    "secondary":   ({("Scrap", "Smelting", "CC"): 50.0}, {}, False),
    "relaxed":     ({("CER", "CP", "CC"): 70.0}, {}, False),
    "ore_split":   ({("Mining", "Ore", "CC"): 100.0, ("SXEW", "CSXEW", "CC"): 36.25},
                    {}, False),
    "clipped":     ({("Mining", "Ore", "CC"): 100.0, ("Ore", "MF", "CC"): 120.0,
                     ("CER", "CP", "CC"): 70.0}, {}, False),
    "effless_psc": ({("CSXEW", "CP", "CC"): 30.0, ("CER", "CP", "CC"): 70.0,
                     ("CO", "Mining", "CC"): 100.0},
                    {"effless_stock_sigma": 0.3}, True),
    "coproduct_remainder": ({("Concentrate", "Smelting", "CC"): 100.0,
                             ("Scrap", "Smelting", "CC"): 10.0,
                             ("Smelting", "Matte", "CC"): 60.0}, {}, "co"),
    "coproduct_backward":  ({("Scrap", "Smelting", "CC"): 10.0,
                             ("Smelting", "Matte", "CC"): 60.0,
                             ("Smelting", "Dust", "CC"): 46.15}, {}, "co"),
}


def _label(acc, e) -> str:
    m = acc.edge_meta.set_index("edge_id").loc[e]
    return f"{m['from_sector']}>{m['to_sector']} {m['valuation']}"


def capture(name, tmp_path) -> list:
    """Run one scenario; return its log as ``(edge, method, sources, coeffs, f, σ)`` tuples,
    the floats as ``float.hex`` strings."""
    seeds, kw, mode = SCENARIOS[name]
    if mode == "co":
        imp, acc = _coproduct_imputer(tmp_path)
    else:
        acc = MockAcc()
        if mode:
            for val in ("CC", "Mass"):
                acc.bounds.l[acc.eid("CP", "PSC", val)] = -1.0e6
        eff, conc, og = tmp_path / "eff.csv", tmp_path / "conc.csv", tmp_path / "og.csv"
        write_eff_csv(eff); write_ore_grade_csv(og); write_conc_csv(conc)
        if mode:
            rows = pd.read_csv(conc, sep=";", dtype=str, keep_default_na=False
                               ).to_dict("records")
            _write(conc, rows + [_conc_pair("psc_use", "PSC", "SB", "use", 0.9975)])
        args = dict(p=1.3, cv_cap=float("inf"), q=3.0, alpha_min=0.05)
        args.update(kw)
        imp = NetworkImputer(str(eff), str(conc), str(og), **args)
        imp.prepare(acc)
    f = np.full(acc.n_edges, np.nan)
    sigma = np.full(acc.n_edges, np.nan)
    for (fs, ts, v), val in seeds.items():
        e = acc.eid(fs, ts, v)
        f[e], sigma[e] = val, 0.01 * abs(val)
    log = run_imputer(imp, f, sigma, 0, acc)
    return [(_label(acc, en["edge_id"]), en["method"],
             tuple(_label(acc, s) for s in en["source_edges"]),
             tuple(float(c).hex() for c in en["coefficients"]),
             float(en["f_after"]).hex(), float(en["sigma_after"]).hex()) for en in log]


# Captured from the pre-refactor NetworkImputer (main 56126f2).
GOLDEN: dict = {
    'clipped': [
        ('CO>Mining CC', 'network_backward', ('Mining>Ore CC',), ('0x1.0000000000000p+0',), '0x1.9000000000000p+6', '0x1.fffa8a03e1c62p-1'),
        ('Mining>WR CC', 'network_backward', ('Mining>Ore CC',), ('0x0.0p+0',), '0x0.0p+0', '0x0.0p+0'),
        ('CO>Mining Mass', 'network_mass_twin', ('CO>Mining CC',), ('0x1.9000000000000p+7',), '0x1.3880000000000p+14', '0x1.fbcf5ca5d4355p+11'),
        ('Mining>Ore Mass', 'network_mass_twin', ('Mining>Ore CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+13', '0x1.3ef76c3cb29e8p+10'),
        ('MF>Concentrate CC', 'network_forward', ('Ore>MF CC',), ('0x1.999999999999ap-1',), '0x1.8000000000000p+6', '0x1.02540073ac99fp+0'),
        ('MF>Tailings CC', 'network_forward', ('Ore>MF CC',), ('0x1.9999999999998p-3',), '0x1.7fffffffffffep+4', '0x1.3f6e250266d9ap-2'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.a0aaaaaaaaaabp+13', '0x1.7ec281e26ff18p+10'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.5d1745d1745d1p+8', '0x1.171859d52ce04p+2'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.10ba2e8ba2e8ap+12', '0x1.968b20791a523p+9'),
        ('Ore>SXEW CC', 'network_balance_clipped', ('Mining>Ore CC', 'Ore>MF CC'), ('0x1.0000000000000p+0', '0x1.0000000000000p+0'), '0x0.0p+0', '0x1.4b4d281dc9920p+4'),
        ('Ore>SXEW Mass', 'network_mass_twin', ('Ore>SXEW CC',), ('0x1.bc71c71c71c72p+6',), '0x0.0p+0', '0x1.1f968828144eap+11'),
        ('Concentrate>Smelting CC', 'network_balance', ('MF>Concentrate CC',), ('0x1.0000000000000p+0',), '0x1.8000000000000p+6', '0x1.02540073ac99fp+0'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.5d1745d1745d1p+8', '0x1.171859d52ce04p+2'),
        ('Smelting>Matte CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.ee147ae147ae1p-1',), '0x1.728f5c28f5c29p+6', '0x1.02ab21a580ee4p+0'),
        ('Smelting>Slag CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.1eb851eb851f0p-5',), '0x1.ae147ae147ae8p+1', '0x1.d950b1122553bp-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.60ea0ea0ea0eap+7', '0x1.09bb719faff19p+1'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.e8ba2e8ba2e93p+6', '0x1.d78c846a47b64p+2'),
        ('SXEW>CSXEW CC', 'network_forward', ('Ore>SXEW CC',), ('0x1.7333333333333p-1',), '0x0.0p+0', '0x1.e06313c4caad1p+3'),
        ('SXEW>Tailings CC', 'network_forward', ('Ore>SXEW CC',), ('0x1.199999999999ap-2',), '0x0.0p+0', '0x1.6c6e78ed90ed5p+2'),
        ('SXEW>CSXEW Mass', 'network_mass_twin', ('SXEW>CSXEW CC',), ('0x1.00a44029100a4p+0',), '0x0.0p+0', '0x1.e1974ba347a7ap+3'),
        ('SXEW>Tailings Mass', 'network_mass_twin', ('SXEW>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x0.0p+0', '0x1.02d447574579ep+10'),
        ('CSXEW>CP CC', 'network_balance', ('SXEW>CSXEW CC',), ('0x1.0000000000000p+0',), '0x0.0p+0', '0x1.e06313c4caacfp+3'),
        ('CSXEW>CP Mass', 'network_mass_twin', ('CSXEW>CP CC',), ('0x1.00a44029100a4p+0',), '0x0.0p+0', '0x1.e1974ba347a77p+3'),
        ('CP>Cathode CC', 'network_forward', ('CSXEW>CP CC', 'CER>CP CC'), ('0x1.0000000000000p+0',), '0x1.1800000000000p+6', '0x1.e73dd4bf1f124p+3'),
        ('CP>PSC CC', 'network_forward', ('CSXEW>CP CC', 'CER>CP CC'), ('0x0.0p+0',), '0x0.0p+0', '0x0.0p+0'),
        ('CER>CP Mass', 'network_mass_twin', ('CER>CP CC',), ('0x1.00a44029100a4p+0',), '0x1.18b3a62ce98b3p+6', '0x1.751dc9d21c3ebp-1'),
        ('CP>Cathode Mass', 'network_mass_twin', ('CP>Cathode CC',), ('0x1.00a44029100a4p+0',), '0x1.18b3a62ce98b3p+6', '0x1.e8ceb45046ab3p+3'),
    ],
    'coproduct_backward': [
        ('Concentrate>Smelting CC', 'network_backward', ('Smelting>Matte CC', 'Smelting>Dust CC'), ('0x1.0948f40feac70p+0',), '0x1.9000000000001p+6', '0x1.fc226df832420p-1'),
        ('Smelting>Slag CC', 'network_backward', ('Smelting>Matte CC', 'Smelting>Dust CC'), ('0x1.1eb851eb851f0p-5',), '0x1.eccccccccccd6p+1', '0x1.11690247b3a8dp-5'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.6ba2e8ba2e8bbp+8', '0x1.15c7064c4f801p+2'),
        ('Scrap>Smelting Mass', 'network_mass_twin', ('Scrap>Smelting CC',), ('0x1.10572620ae4c4p+0',), '0x1.546cefa8d9df5p+3', '0x1.c5d6e190c537ep-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.c924924924924p+6', '0x1.3e4e181f40543p+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.1800000000005p+7', '0x1.6c0666398c98ap+2'),
        ('MF>Concentrate CC', 'network_balance', ('Concentrate>Smelting CC',), ('0x1.0000000000000p+0',), '0x1.9000000000001p+6', '0x1.fc226df832420p-1'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.6ba2e8ba2e8bbp+8', '0x1.15c7064c4f801p+2'),
        ('Ore>MF CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.4000000000000p+0',), '0x1.f400000000001p+6', '0x1.0f8dfd2193a3ap+0'),
        ('MF>Tailings CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.9999999999998p-3',), '0x1.8ffffffffffffp+4', '0x1.b27cc835b905bp-3'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.b2071c71c71c9p+13', '0x1.8c3ce48703292p+10'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.1c1745d1745d1p+12', '0x1.a32067fcb4726p+9'),
    ],
    'coproduct_remainder': [
        ('Smelting>Dust CC', 'network_forward', ('Concentrate>Smelting CC', 'Smelting>Matte CC'), ('0x1.ee147ae147ae1p-1',), '0x1.7133333333332p+5', '0x1.6ae8962bbc4d2p+0'),
        ('Smelting>Slag CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.1eb851eb851f0p-5',), '0x1.eccccccccccd4p+1', '0x1.095229a17f19fp-3'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.6ba2e8ba2e8bap+8', '0x1.1770b54b74082p+2'),
        ('Scrap>Smelting Mass', 'network_mass_twin', ('Scrap>Smelting CC',), ('0x1.10572620ae4c4p+0',), '0x1.546cefa8d9df5p+3', '0x1.c5d6e190c537ep-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.c924924924924p+6', '0x1.3e4e181f40543p+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.1800000000004p+7', '0x1.0b5ad6cf18ac5p+3'),
        ('MF>Concentrate CC', 'network_balance', ('Concentrate>Smelting CC',), ('0x1.0000000000000p+0',), '0x1.9000000000000p+6', '0x1.0000000000000p+0'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.6ba2e8ba2e8bap+8', '0x1.1770b54b74082p+2'),
        ('Ore>MF CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.4000000000000p+0',), '0x1.f400000000000p+6', '0x1.1173060f6ec32p+0'),
        ('MF>Tailings CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.9999999999998p-3',), '0x1.8fffffffffffep+4', '0x1.b584d67f179e8p-3'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.b2071c71c71c8p+13', '0x1.8c550d3118e64p+10'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.1c1745d1745d0p+12', '0x1.a32e194ff8614p+9'),
    ],
    'effless_psc': [
        ('Mining>Ore CC', 'network_forward', ('CO>Mining CC',), ('0x1.0000000000000p+0',), '0x1.9000000000000p+6', '0x1.0000000000000p+0'),
        ('Mining>WR CC', 'network_forward', ('CO>Mining CC',), ('0x0.0p+0',), '0x0.0p+0', '0x0.0p+0'),
        ('CO>Mining Mass', 'network_mass_twin', ('CO>Mining CC',), ('0x1.9000000000000p+7',), '0x1.3880000000000p+14', '0x1.fbcf784e9cd99p+11'),
        ('Mining>Ore Mass', 'network_mass_twin', ('Mining>Ore CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+13', '0x1.3ef76c3cb29e8p+10'),
        ('CP>Cathode CC', 'network_forward', ('CSXEW>CP CC', 'CER>CP CC'), ('0x1.0000000000000p+0',), '0x1.9000000000000p+6', '0x1.beecdbce50054p-1'),
        ('CP>PSC CC', 'network_forward', ('CSXEW>CP CC', 'CER>CP CC'), ('0x0.0p+0',), '0x0.0p+0', '0x1.3333333333333p-2'),
        ('CSXEW>CP Mass', 'network_mass_twin', ('CSXEW>CP CC',), ('0x1.00a44029100a4p+0',), '0x1.e133f84cfe134p+4', '0x1.3fd063d8aa7edp-2'),
        ('CER>CP Mass', 'network_mass_twin', ('CER>CP CC',), ('0x1.00a44029100a4p+0',), '0x1.18b3a62ce98b3p+6', '0x1.751dc9d21c3ebp-1'),
        ('CP>Cathode Mass', 'network_mass_twin', ('CP>Cathode CC',), ('0x1.00a44029100a4p+0',), '0x1.9100a44029100p+6', '0x1.d495c01ed68a0p-1'),
        ('CP>PSC Mass', 'network_mass_twin', ('CP>PSC CC',), ('0x1.00a44029100a4p+0',), '0x0.0p+0', '0x1.33f84cfe133f8p-2'),
        ('SXEW>CSXEW CC', 'network_balance', ('CSXEW>CP CC',), ('0x1.0000000000000p+0',), '0x1.e000000000000p+4', '0x1.3333333333333p-2'),
        ('SXEW>CSXEW Mass', 'network_mass_twin', ('SXEW>CSXEW CC',), ('0x1.00a44029100a4p+0',), '0x1.e133f84cfe134p+4', '0x1.3fd063d8aa7edp-2'),
        ('Ore>SXEW CC', 'network_backward', ('SXEW>CSXEW CC',), ('0x1.611a7b9611a7cp+0',), '0x1.4b08d3dcb08d4p+5', '0x1.4e2c9f71b4191p-2'),
        ('SXEW>Tailings CC', 'network_backward', ('SXEW>CSXEW CC',), ('0x1.199999999999ap-2',), '0x1.6c234f72c2350p+3', '0x1.6f977c30461bap-4'),
        ('Ore>SXEW Mass', 'network_mass_twin', ('Ore>SXEW CC',), ('0x1.bc71c71c71c72p+6',), '0x1.1f5b37e875b38p+12', '0x1.05b61f080a4f6p+9'),
        ('SXEW>Tailings Mass', 'network_mass_twin', ('SXEW>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.029ee58469ee6p+11', '0x1.7d0ffc003e4c6p+8'),
        ('Ore>MF CC', 'network_balance', ('Mining>Ore CC', 'Ore>SXEW CC'), ('0x1.0000000000000p+0', '0x1.0000000000000p+0'), '0x1.d4f72c234f72cp+5', '0x1.2ccbdb2fa8e2ep+0'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.97168f33fc13ap+12', '0x1.87895db1ea72ap+9'),
        ('MF>Concentrate CC', 'network_forward', ('Ore>MF CC',), ('0x1.999999999999ap-1',), '0x1.772c234f72c24p+5', '0x1.eb492cc95912bp-1'),
        ('MF>Tailings CC', 'network_forward', ('Ore>MF CC',), ('0x1.9999999999998p-3',), '0x1.772c234f72c22p+3', '0x1.0e8a0a143ba3ep-2'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.5510da4839c7dp+7', '0x1.e28fa2e6f66c2p+1'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.0a752a886d241p+11', '0x1.972dc15bf3593p+8'),
        ('Concentrate>Smelting CC', 'network_balance', ('MF>Concentrate CC',), ('0x1.0000000000000p+0',), '0x1.772c234f72c24p+5', '0x1.eb492cc95912ap-1'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.5510da4839c7dp+7', '0x1.e28fa2e6f66c1p+1'),
        ('Smelting>Matte CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.ee147ae147ae1p-1',), '0x1.6a0a97d5a0a98p+5', '0x1.e19ef7c3df52fp-1'),
        ('Smelting>Slag CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.1eb851eb851f0p-5',), '0x1.a4316f3a43177p+0', '0x1.1a13429e23801p-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.58cd22e3d5f6cp+6', '0x1.da64789ef67cfp+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.dd7dfe651db1ep+5', '0x1.fe4b9fd6d613cp+1'),
    ],
    'inputs': [
        ('MF>Concentrate CC', 'network_forward', ('Ore>MF CC',), ('0x1.999999999999ap-1',), '0x1.4000000000000p+6', '0x1.ae8c00c0ca560p-1'),
        ('MF>Tailings CC', 'network_forward', ('Ore>MF CC',), ('0x1.9999999999998p-3',), '0x1.3ffffffffffffp+4', '0x1.0a311ed755b56p-2'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+13', '0x1.3ef76c3cb29e8p+10'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.22e8ba2e8ba2ep+8', '0x1.d12895b8a0207p+1'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.c68ba2e8ba2e8p+11', '0x1.52c945ba4099ep+9'),
        ('Concentrate>Smelting CC', 'network_balance', ('MF>Concentrate CC',), ('0x1.0000000000000p+0',), '0x1.4000000000000p+6', '0x1.ae8c00c0ca560p-1'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.22e8ba2e8ba2ep+8', '0x1.d12895b8a0207p+1'),
        ('Smelting>Matte CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.ee147ae147ae1p-1',), '0x1.34ccccccccccdp+6', '0x1.af1d3813d6e28p-1'),
        ('Smelting>Slag CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.1eb851eb851f0p-5',), '0x1.666666666666cp+1', '0x1.8a6de8e474706p-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.2618618618618p+7', '0x1.bae312b4cfe80p+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.9745d1745d17bp+6', '0x1.88f519033bc28p+2'),
    ],
    'inputs_cap': [
        ('MF>Concentrate CC', 'network_forward_capped', ('Ore>MF CC',), ('0x1.999999999999ap-1',), '0x1.4000000000000p+6', '0x1.999999999999ap-2'),
        ('MF>Tailings CC', 'network_forward_capped', ('Ore>MF CC',), ('0x1.9999999999998p-3',), '0x1.3ffffffffffffp+4', '0x1.9999999999998p-4'),
        ('Ore>MF Mass', 'network_mass_twin_capped', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+13', '0x1.bc71c71c71c72p+5'),
        ('MF>Concentrate Mass', 'network_mass_twin_capped', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.22e8ba2e8ba2ep+8', '0x1.745d1745d1745p+0'),
        ('MF>Tailings Mass', 'network_mass_twin_capped', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.c68ba2e8ba2e8p+11', '0x1.22e8ba2e8ba2ep+4'),
        ('Concentrate>Smelting CC', 'network_balance', ('MF>Concentrate CC',), ('0x1.0000000000000p+0',), '0x1.4000000000000p+6', '0x1.999999999999ap-2'),
        ('Concentrate>Smelting Mass', 'network_mass_twin_capped', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.22e8ba2e8ba2ep+8', '0x1.745d1745d1745p+0'),
        ('Smelting>Matte CC', 'network_forward_capped', ('Concentrate>Smelting CC',), ('0x1.ee147ae147ae1p-1',), '0x1.34ccccccccccdp+6', '0x1.8b4395810624ep-2'),
        ('Smelting>Slag CC', 'network_forward_capped', ('Concentrate>Smelting CC',), ('0x1.1eb851eb851f0p-5',), '0x1.666666666666cp+1', '0x1.cac083126e980p-7'),
        ('Smelting>Matte Mass', 'network_mass_twin_capped', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.2618618618618p+7', '0x1.787120aba453ep-1'),
        ('Smelting>Slag Mass', 'network_mass_twin_capped', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.9745d1745d17bp+6', '0x1.04a7904a7904fp-1'),
    ],
    'ore_split': [
        ('CO>Mining CC', 'network_backward', ('Mining>Ore CC',), ('0x1.0000000000000p+0',), '0x1.9000000000000p+6', '0x1.fffa8a03e1c62p-1'),
        ('Mining>WR CC', 'network_backward', ('Mining>Ore CC',), ('0x0.0p+0',), '0x0.0p+0', '0x0.0p+0'),
        ('CO>Mining Mass', 'network_mass_twin', ('CO>Mining CC',), ('0x1.9000000000000p+7',), '0x1.3880000000000p+14', '0x1.fbcf5ca5d4355p+11'),
        ('Mining>Ore Mass', 'network_mass_twin', ('Mining>Ore CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+13', '0x1.3ef76c3cb29e8p+10'),
        ('Ore>SXEW CC', 'network_backward', ('SXEW>CSXEW CC',), ('0x1.611a7b9611a7cp+0',), '0x1.9000000000000p+5', '0x1.93cb40a96448fp-2'),
        ('SXEW>Tailings CC', 'network_backward', ('SXEW>CSXEW CC',), ('0x1.199999999999ap-2',), '0x1.b800000000001p+3', '0x1.bc2c60ba54b6cp-4'),
        ('Ore>SXEW Mass', 'network_mass_twin', ('Ore>SXEW CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+12', '0x1.3c3c1029b71fep+9'),
        ('SXEW>CSXEW Mass', 'network_mass_twin', ('SXEW>CSXEW CC',), ('0x1.00a44029100a4p+0',), '0x1.22ba10ae842bap+5', '0x1.8271235078ae9p-2'),
        ('SXEW>Tailings Mass', 'network_mass_twin', ('SXEW>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.3880000000001p+11', '0x1.cc7350804b470p+8'),
        ('Ore>MF CC', 'network_balance', ('Mining>Ore CC', 'Ore>SXEW CC'), ('0x1.0000000000000p+0', '0x1.0000000000000p+0'), '0x1.9000000000000p+5', '0x1.38edba0330f61p+0'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.5b38e38e38e39p+12', '0x1.554e059ef146bp+9'),
        ('CSXEW>CP CC', 'network_balance', ('SXEW>CSXEW CC',), ('0x1.0000000000000p+0',), '0x1.2200000000000p+5', '0x1.7333333333333p-2'),
        ('CSXEW>CP Mass', 'network_mass_twin', ('CSXEW>CP CC',), ('0x1.00a44029100a4p+0',), '0x1.22ba10ae842bap+5', '0x1.8271235078ae9p-2'),
        ('MF>Concentrate CC', 'network_forward', ('Ore>MF CC',), ('0x1.999999999999ap-1',), '0x1.4000000000000p+5', '0x1.fcbca6a4673efp-1'),
        ('MF>Tailings CC', 'network_forward', ('Ore>MF CC',), ('0x1.9999999999998p-3',), '0x1.3ffffffffffffp+3', '0x1.127782475749bp-2'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.22e8ba2e8ba2ep+7', '0x1.eb7b5e9b486dep+1'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.c68ba2e8ba2e8p+10', '0x1.5f7db56e42723p+8'),
        ('Concentrate>Smelting CC', 'network_balance', ('MF>Concentrate CC',), ('0x1.0000000000000p+0',), '0x1.4000000000000p+5', '0x1.fcbca6a4673efp-1'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.22e8ba2e8ba2ep+7', '0x1.eb7b5e9b486dep+1'),
        ('Smelting>Matte CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.ee147ae147ae1p-1',), '0x1.34ccccccccccdp+5', '0x1.f0fe76377dd15p-1'),
        ('Smelting>Slag CC', 'network_forward', ('Concentrate>Smelting CC',), ('0x1.1eb851eb851f0p-5',), '0x1.666666666666cp+0', '0x1.0533c9c960289p-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.2618618618618p+6', '0x1.e5fe5ee9ce90ap+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.9745d1745d17bp+5', '0x1.c7bc4243d1202p+1'),
        ('CP>Cathode CC', 'network_forward', ('CSXEW>CP CC',), ('0x1.0000000000000p+0',), '0x1.2200000000000p+5', '0x1.7333333333333p-2'),
        ('CP>PSC CC', 'network_forward', ('CSXEW>CP CC',), ('0x0.0p+0',), '0x0.0p+0', '0x0.0p+0'),
        ('CP>Cathode Mass', 'network_mass_twin', ('CP>Cathode CC',), ('0x1.00a44029100a4p+0',), '0x1.22ba10ae842bap+5', '0x1.8271235078ae9p-2'),
    ],
    'product': [
        ('Concentrate>Smelting CC', 'network_backward', ('Smelting>Matte CC',), ('0x1.0948f40feac70p+0',), '0x1.6800000000000p+6', '0x1.0b36584f118e3p+0'),
        ('Smelting>Slag CC', 'network_backward', ('Smelting>Matte CC',), ('0x1.1eb851eb851f0p-5',), '0x1.c000000000007p+1', '0x1.204de2e78743dp-5'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.4745d1745d174p+8', '0x1.1b520e04931e4p+2'),
        ('Scrap>Smelting Mass', 'network_mass_twin', ('Scrap>Smelting CC',), ('0x1.10572620ae4c4p+0',), '0x1.546cefa8d9df5p+3', '0x1.c5d6e190c537ep-4'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.6f9e79e79e79ep+7', '0x1.fff0cd3243321p+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.fd1745d1745d9p+6', '0x1.522d54af874b1p+2'),
        ('MF>Concentrate CC', 'network_balance', ('Concentrate>Smelting CC',), ('0x1.0000000000000p+0',), '0x1.6800000000000p+6', '0x1.0b36584f118e3p+0'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.4745d1745d174p+8', '0x1.1b520e04931e4p+2'),
        ('Ore>MF CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.4000000000000p+0',), '0x1.c200000000000p+6', '0x1.1a422531810d7p+0'),
        ('MF>Tailings CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.9999999999998p-3',), '0x1.67fffffffffffp+4', '0x1.c39d084f34e24p-3'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.86a0000000001p+13', '0x1.6689e29dee78cp+10'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.ff5d1745d1745p+11', '0x1.7a4e1b34e74dep+9'),
    ],
    'relaxed': [
        ('CP>Cathode CC', 'network_forward', ('CER>CP CC',), ('0x1.0000000000000p+0',), '0x1.1800000000000p+6', '0x1.6666666666667p-1'),
        ('CP>PSC CC', 'network_forward', ('CER>CP CC',), ('0x0.0p+0',), '0x0.0p+0', '0x0.0p+0'),
        ('CER>CP Mass', 'network_mass_twin', ('CER>CP CC',), ('0x1.00a44029100a4p+0',), '0x1.18b3a62ce98b3p+6', '0x1.751dc9d21c3ebp-1'),
        ('CP>Cathode Mass', 'network_mass_twin', ('CP>Cathode CC',), ('0x1.00a44029100a4p+0',), '0x1.18b3a62ce98b3p+6', '0x1.751dc9d21c3ebp-1'),
    ],
    'secondary': [
        ('Smelting>Matte CC', 'network_forward', (), ('0x1.ee147ae147ae1p-1',), '0x1.8200000000000p+5', '0x1.00f4d871c103ep-1'),
        ('Smelting>Slag CC', 'network_forward', (), ('0x1.1eb851eb851f0p-5',), '0x1.c000000000007p+0', '0x1.e7eddd4805c44p-5'),
        ('Scrap>Smelting Mass', 'network_mass_twin', ('Scrap>Smelting CC',), ('0x1.10572620ae4c4p+0',), '0x1.a9882b9310573p+5', '0x1.1ba64cfa7b42dp-1'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.6f9e79e79e79ep+6', '0x1.092f2ca4143afp+0'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.fd1745d1745d9p+5', '0x1.e8bf2785a645ap+1'),
    ],
    'waste': [
        ('Smelting>Matte CC', 'network_forward', ('Smelting>Matte CC',), ('0x1.ee147ae147ae1p-1',), '0x1.81ffffffffffap+6', '0x1.61cd3de971edcp+1'),
        ('Concentrate>Smelting CC', 'network_backward', ('Smelting>Slag CC',), ('0x1.0000000000000p+0',), '0x1.8fffffffffffap+6', '0x1.6ea2481daf18ep+1'),
        ('Concentrate>Smelting Mass', 'network_mass_twin', ('Concentrate>Smelting CC',), ('0x1.d1745d1745d17p+1',), '0x1.6ba2e8ba2e8b4p+8', '0x1.5eb171d2295ddp+3'),
        ('Smelting>Matte Mass', 'network_mass_twin', ('Smelting>Matte CC',), ('0x1.e79e79e79e79ep+0',), '0x1.6f9e79e79e798p+7', '0x1.5892617594408p+2'),
        ('Smelting>Slag Mass', 'network_mass_twin', ('Smelting>Slag CC',), ('0x1.22e8ba2e8ba2fp+5',), '0x1.fd1745d1745d1p+6', '0x1.51e216750a41bp+2'),
        ('MF>Concentrate CC', 'network_balance', ('Concentrate>Smelting CC',), ('0x1.0000000000000p+0',), '0x1.8fffffffffffap+6', '0x1.6ea2481daf18ep+1'),
        ('MF>Concentrate Mass', 'network_mass_twin', ('MF>Concentrate CC',), ('0x1.d1745d1745d17p+1',), '0x1.6ba2e8ba2e8b4p+8', '0x1.5eb171d2295ddp+3'),
        ('Ore>MF CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.4000000000000p+0',), '0x1.f3ffffffffff8p+6', '0x1.7509c2347480dp+1'),
        ('MF>Tailings CC', 'network_backward', ('MF>Concentrate CC',), ('0x1.9999999999998p-3',), '0x1.8fffffffffff8p+4', '0x1.2a6e34f6c39a4p-1'),
        ('Ore>MF Mass', 'network_mass_twin', ('Ore>MF CC',), ('0x1.bc71c71c71c72p+6',), '0x1.b2071c71c71c1p+13', '0x1.a83915c01d6f3p+10'),
        ('MF>Tailings Mass', 'network_mass_twin', ('MF>Tailings CC',), ('0x1.6ba2e8ba2e8bbp+7',), '0x1.1c1745d1745ccp+12', '0x1.b31019dfdb672p+9'),
    ],
}


def _floats(log) -> np.ndarray:
    """Every coefficient, value and σ of a captured log, in order."""
    return np.array([float.fromhex(x) for _, _, _, coeffs, f, s in log
                     for x in (*coeffs, f, s)])


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_write_matches_the_pinned_log(name, tmp_path):
    got, want = capture(name, tmp_path), GOLDEN[name]
    assert ([(e, m, src, len(c)) for e, m, src, c, _, _ in got]
            == [(e, m, src, len(c)) for e, m, src, c, _, _ in want])
    np.testing.assert_allclose(_floats(got), _floats(want), rtol=1e-12, atol=0)


# =============================================================================
# Part 2: the rules on hand-made arrays
# =============================================================================

NAN = float("nan")
P, Q, AMIN = 1.3, 3.0, 0.05
RULES = NetworkSigma(P, Q, AMIN)
EFF, EFF_SIG, EPS = 0.8, 0.02, 0.1


def _legs(*, primary=(0,), secondary=(), imports=(), products=(3,), wastes=(4,),
          eff=EFF, eff_sig=EFF_SIG, eps=EPS) -> RecipeLegs:
    return RecipeLegs(tuple(primary), tuple(secondary), tuple(imports), tuple(products),
                      tuple(wastes), eff, eff_sig, eps)


def _arrays(*vals):
    """``f`` and ``sigma = 0.1·|f|`` (σ 0.1 where f = 0) of the listed values."""
    f = np.array(vals, dtype=float)
    return f, np.where(f == 0.0, 0.1, 0.1 * np.abs(f))


def test_source_total_from_inputs_pools_the_known_secondary_and_import():
    # edges: 0, 1 primary; 2 secondary; 5 import; 3 product, 4 waste unknown
    f, sg = _arrays(60.0, 40.0, 10.0, NAN, NAN, 5.0)
    t = RULES.source_total(f, sg, _legs(primary=(0, 1), secondary=(2,), imports=(5,)))
    assert (t.source, t.value) == (SourceKind.INPUTS, 115.0)
    assert t.sigma == lp_combine([sg[0], sg[1], sg[2], sg[5]], P)
    assert t.eff_term == EFF_SIG * 115.0
    assert t.missing_primary == [] and t.known_primary == [0, 1]
    assert t.missing_products == [3]


def test_source_total_waits_for_a_missing_primary_until_relaxed():
    f, sg = _arrays(60.0, NAN, 10.0, NAN, NAN)
    legs = _legs(primary=(0, 1), secondary=(2,))
    assert RULES.source_total(f, sg, legs) is None
    t = RULES.source_total(f, sg, legs, relax=True)
    assert (t.source, t.value, t.missing_primary) == (SourceKind.INPUTS, 70.0, [1])
    assert t.sigma == lp_combine([sg[0], sg[2]], P)


def test_source_total_of_a_scrap_fed_process_is_the_secondary_alone_when_relaxed():
    f, sg = _arrays(NAN, 50.0, NAN, NAN)
    legs = _legs(primary=(0,), secondary=(1,), products=(2,), wastes=(3,))
    assert RULES.source_total(f, sg, legs) is None
    t = RULES.source_total(f, sg, legs, relax=True)
    assert (t.source, t.value, t.sigma) == (SourceKind.INPUTS, 50.0, lp_combine([sg[1]], P))


def test_source_total_from_the_product_inverts_the_efficiency():
    f, sg = _arrays(NAN, NAN, 48.0, NAN)
    legs = _legs(primary=(0,), products=(2,), wastes=(3,))
    t = RULES.source_total(f, sg, legs)
    S = 48.0 / EFF
    assert (t.source, t.value) == (SourceKind.PRODUCT, S)
    assert t.sigma == lp_combine(
        [_reg_sensitivity(1.0 / EFF, Q, AMIN) * sg[2], S / EFF * EFF_SIG], P)
    assert t.eff_term == 0.0


def test_source_total_from_several_products_uses_their_sum_and_lp_sigma():
    f, sg = _arrays(NAN, 30.0, 18.0, NAN)
    legs = _legs(primary=(0,), products=(1, 2), wastes=(3,))
    t = RULES.source_total(f, sg, legs)
    S = 48.0 / EFF
    assert (t.source, t.value) == (SourceKind.PRODUCT, S)
    assert t.sigma == lp_combine(
        [_reg_sensitivity(1.0 / EFF, Q, AMIN) * lp_combine([sg[1], sg[2]], P),
         S / EFF * EFF_SIG], P)


def test_source_total_from_the_lone_waste_inverts_one_minus_efficiency():
    f, sg = _arrays(NAN, NAN, NAN, 7.0)
    legs = _legs(primary=(0,), products=(2,), wastes=(3,))
    t = RULES.source_total(f, sg, legs)
    S = 7.0 / (1.0 - EFF)
    assert (t.source, t.value) == (SourceKind.WASTE, S)
    assert t.sigma == lp_combine(
        [_reg_sensitivity(1.0 / (1.0 - EFF), Q, AMIN) * sg[3],
         S / (1.0 - EFF) * EFF_SIG], P)


def test_the_source_kind_names_the_backward_origin_and_weight():
    f, sg = _arrays(NAN, 48.0, NAN)
    legs = _legs(primary=(0,), products=(1,), wastes=(2,))
    t = RULES.source_total(f, sg, legs)
    assert not t.from_inputs
    assert t.backward_origin(legs) == [1] and t.backward_coefficient(EFF) == 1.0 / EFF
    f, sg = _arrays(NAN, NAN, 7.0)
    t = RULES.source_total(f, sg, legs)
    assert t.source is SourceKind.WASTE
    assert t.backward_origin(legs) == [2] and t.backward_coefficient(EFF) == 1.0


def test_source_total_is_none_while_nothing_pins_it():
    f, sg = _arrays(NAN, NAN, NAN, NAN)
    assert RULES.source_total(f, sg, _legs(primary=(0,), products=(2,), wastes=(3,)),
                              relax=True) is None
    # eff = 1: a lone waste cannot be inverted
    f, sg = _arrays(NAN, NAN, NAN, 7.0)
    legs = _legs(primary=(0,), products=(2,), wastes=(3,), eff=1.0)
    assert RULES.source_total(f, sg, legs) is None


def test_product_is_eff_times_s_less_the_known_products():
    f, sg = _arrays(100.0, NAN, 20.0, NAN)
    legs = _legs(primary=(0,), products=(1, 2), wastes=(3,))
    t = RULES.source_total(f, sg, legs)
    v, s = RULES.product(f, sg, legs, t)
    assert v == EFF * 100.0 - 20.0
    assert s == lp_combine([EFF * t.sigma, t.eff_term, sg[2], EPS * abs(v)], P)


def test_primary_is_s_less_every_known_input():
    # product 96 -> S = 120; known primary 1 (30), secondary 2 (10), import 3 (5)
    f, sg = _arrays(NAN, 30.0, 10.0, 5.0, 96.0, NAN)
    legs = _legs(primary=(0, 1), secondary=(2,), imports=(3,), products=(4,), wastes=(5,))
    t = RULES.source_total(f, sg, legs)
    v, s = RULES.primary(f, sg, legs, t)
    assert v == t.value - 30.0 - 10.0 - 5.0
    assert s == lp_combine([t.sigma, sg[1], sg[2], sg[3], EPS * abs(v)], P)


def test_waste_is_one_minus_eff_times_s_and_takes_the_sigma_floor():
    f, sg = _arrays(100.0, NAN, NAN, 1.0)
    legs = _legs(primary=(0,), products=(1,), wastes=(2, 3))
    t = RULES.source_total(f, sg, legs)
    v, s = RULES.waste(f, sg, legs, t, 2)
    assert v == (1.0 - EFF) * 100.0 - 1.0
    assert s == lp_combine([(1.0 - EFF) * t.sigma, t.eff_term, EPS * abs(v)], P)
    assert RULES.waste(f, sg, legs, t, 2, sigma_floor=s + 1.0)[1] == s + 1.0
    assert RULES.waste(f, sg, legs, t, 2, sigma_floor=0.0)[1] == s


def test_balance_sigma_is_the_lp_combination_of_the_sources():
    sg = np.array([0.5, 1.5, 2.5])
    assert RULES.balance(sg, [0, 2]) == lp_combine([0.5, 2.5], P)


def test_mass_twin_sigma_prices_the_cc_and_the_concentration():
    assert RULES.mass_twin(2.0, 400.0, 0.5, 0.05) == lp_combine(
        [2.0 / 0.5, 400.0 * 0.05 / 0.5], P)


# =============================================================================
# Part 3: Relation's typed σ unit
# =============================================================================

def test_a_ratio_relation_derives_its_relative_sigma_from_sigma_param():
    rel = ratio_relation([1], [0], 0.94, variant="pair", specs=(), time="2020",
                         valuation="CC", sigma_param=0.001, epsilon=0.02,
                         description="d")
    assert rel.sigma_param == 0.001 and rel.sigma == 0.001 / 0.94
    assert (rel.epsilon, rel.description) == (0.02, "d")
    assert rel.meta == {}
    zero = ratio_relation([1], [0], 0.0, variant="pair", specs=(), time="2020",
                          valuation="CC", sigma_param=0.001)
    assert zero.sigma == 0.0 and zero.sigma_param == 0.001


def test_a_ratio_relation_without_sigma_param_keeps_the_relative_sigma_it_is_given():
    rel = ratio_relation([1], [0], 0.94, variant="ratioeq", specs=(), time="2020",
                         valuation="CC", sigma=0.07)
    assert rel.sigma == 0.07 and rel.sigma_param is None


def test_the_conc_twin_and_the_recipe_carry_their_row_sigma_in_ratio_units():
    twin = conc_twin_relation(3, 4, 0.275, 0.0375, time="2020", valuation="CC")
    assert twin.sigma_param == 0.0375 and twin.sigma == 0.0375 / 0.275
    acc = MockAcc()
    from pysuto.relation.structure import process_recipes
    rec = next(r for r in process_recipes(acc) if r.process == "MF")
    rel = recipe_relation(rec, 0.8, valuation="CC", sigma_param=0.04)
    assert rel.sigma_param == 0.04 and rel.sigma == 0.04 / 0.8
    assert rel.meta == {"region": rec.region}
