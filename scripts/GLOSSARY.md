# GLOSSARY — the copper application

The glossary of the copper application in this folder: the terms that only its sources, feeds, labels,
regions and products use. Glossary only — no implementation details.

The method's terms are in [GLOSSARY.md](../GLOSSARY.md), the glossary of the library; this file links back
to it. A bold term that an entry below uses and does not define is defined there. The file has the same
name as the method's glossary, in the application folder like [README.md](README.md): the two are two
contexts of one project, one for the method and one for the application.

## Valuation, grade & scrap vocabulary

**Valuation — `CC` vs `Mass`.** Every edge exists in two valuations. **`Mass`** is the gross product
mass (tonnes of the commodity as traded/handled). **`CC`** (*copper content*) is the contained-copper
mass (tonnes Cu). They are linked per sector by the **concentration coefficient**.

**Concentrate grade.** The Cu mass fraction of copper concentrate — the `Concentrate` case of the
concentration coefficient, one **global** row. Unlike an **in-situ ore grade** it is a *direct assay*: no
allocation basis, no `eff` division, so it may be read against industry figures as it stands. It is
deliberately **not** region-resolved the way ore grades are ([ADR
0029](../docs/adr/0029-the-concentrate-grade-stays-global.md)). _Avoid_: reading a region's implied
`(P−U)/X` as its grade.

**Allocated ore mass.** The `crude_ore` feed's ore Mass is S&P **price-allocated**: a
poly-metallic mine's physical ore is split across its metals by price share, so the copper-
attributed mass is *smaller than the physical ore mined*. `Ore`/`CO` Mass edges carry this
allocated mass, and everything derived per unit of it (grade, waste rock) inherits the basis.
_Avoid_: comparing it to physically mined/milled tonnages.

**Recovered vs in-situ grade.** Two grade notions per region-year: **recovered grade** = metal produced ÷
allocated ore; **in-situ grade** = copper contained in the mill feed ÷ allocated ore = recovered ÷
recovery-`eff`. The model's `CO`/`Ore` **CC edges are in-situ**, so their grade rows use the **in-situ**
value ([ADR 0015](../docs/adr/0015-in-situ-ore-grades-on-allocated-ore-basis.md)). _Avoid_: applying a
recovered-basis grade to an in-situ edge.

**Grade carried past the ore feed.** The `crude_ore` feed ends before ICSG production does. For a
region-year with production but no ore mass the `ore_grade` generator carries the region's **last
observed in-situ grade** forward. **The assumption is on the grade, never on the mass**: ore mass tracks
production ([ADR 0023](../docs/adr/0023-ore-grade-carried-past-the-crude-ore-feed.md)). _Avoid_: carrying
the ore Mass itself (holds tonnage flat whatever was produced, and disagrees with the grade).

**⚠ The grades in use are internal, not external.** Every `ore_grade` row the model consumes is *derived*
from ICSG production and crude_ore allocated mass (ADR 0015). The **external** S&P factor series enters
only as a fallback where ICSG production is absent; using its level would reintroduce the basis jump ADR
0015 removed. _Avoid_: describing the ore-grade series as external data.

**Smelter scrap · direct-to-refinery scrap.** The model's two `Scrap` inflows, named by where the scrap
enters: **smelter scrap** feeds `Smelting` with the primary concentrate and leaves as matte;
**direct-to-refinery scrap** feeds `CFR` with the matte and leaves as anode. ICSG reports two *output*
classifications — **secondary smelter production** and **secondary refined production** — and the second
contains the first. Direct-to-refinery scrap is therefore secondary refined *minus* the smelter route.
_Avoid_: booking secondary refined production as a second inflow beside smelter scrap.

**Scrap level anchor** — the third **scale total** family (`smelterscrap`, `directrefscrap`): a soft-sum
stating the **level** of *one input class* of a node — the scrap ICSG reports entering `Smelting` and
entering `CFR` — per region-year, **CC only**, and **only where a feed observed it**. It is the one `sum`
family whose *row existence is data-gated*. _Avoid_: calling it a **total input** (that is *all* incoming
edges — this is one class of them); reading the **absence** of a scrap-level row as a prohibition.

## Feed & trade vocabulary

**Feed semantics — ICSG vs BACI.** **ICSG** publishes production/usage statistics in **copper content
(`CC`)**; its `Use` rows are **single-endpoint** (consumer known, producer open) ⇒ producer **fan-out**.
**BACI** publishes **bilateral gross trade** in **`Mass`**. On a trade edge the ICSG-CC value is
therefore a *fan artifact* and the BACI-Mass value is the real observation — for a leg the **re-export**
netting did not change. _Avoid_: treating a per-edge ICSG-CC trade value as a measurement.

**Trade-share fan weighting** ([ADR 0002](../docs/adr/0002-single-endpoint-rows-fan-out-not-replicate.md)
option D) — weighting ICSG's producer fan by BACI bilateral import shares instead of uniformly, so
ICSG-CC inherits BACI's geography. Since [ADR
0027](../docs/adr/0027-re-exports-are-re-attributed-at-feed-time.md) those shares are read from the
**netted** BACI version. The domestic leg (X==Y) carries the residual `usage − Σ imports` (in CC units).
_Avoid_: including **Scrap** — it is an ICSG `Use` type but is **not traded**.

**ICSG aggregate row** — an ICSG source row that reports several countries together. Its members and
their years are declared in the `icsg_aggregates` params input, never inferred from names; the ICSG clean
step splits it to its member ([ADR 0032](../docs/adr/0032-one-territory-one-label.md)). _Distinct from_:
`excluded-aggregate`, the ledger label for ROW, a *root* region; and from `agg=true` pooling and Stage-2
aggregation, which are unrelated. _Avoid_: "aggregate" alone.

**Handover year** — the first year ICSG publishes both an aggregate row and the members it contains, the
year after the declared member years. It states each member's share of the aggregate's series, and the
aggregate row in it is a republication of its members. _Avoid_: summing the two forms in that year.

**BACI-observed region** — a consumer region for which the BACI feed records at least one cross-region
import (any traded sector, any year). The flag is what makes `Σ imports = 0` *informative*: for an
observed region it means "sourced domestically", for a trade-blind one it means "we cannot see". Derived
in `feedprep.trade_shares.baci_observed_regions()` from the BACI `F_root`. _Avoid_: treating a zero import
sum as evidence without checking observability — that is how a 100 %-domestic pattern gets fabricated at
the observation's confidence.

**Value-implied Cu fraction** — `unit_value(product) / unit_value(cathode)` within one trade feed, one
year. It is a **consistency check between a feed's two fields**, not a property of the material: where it
leaves the physical band the *quantity* is the field in doubt ([ADR
0033](../docs/adr/0033-baci-quantity-contradicts-its-own-value.md)). _Avoid_: reading it as a grade.

**Mirror duplicate** — a BACI flow under one code that repeats copper another code already declares, so
mapping both to one region counts it twice. The test is the balance, not the customs record: in the years
the true exporter's own declarations already reach about its production, so that the second code would
push them past it, the two codes' flows are duplicates and only one declaration survives; in the years
they fall clearly short, the second code fills the gap and is kept. _Avoid_: "mis-coded flow" for every
year of such a code — it is a duplicate only where the balance says so.

**Transit declaration** — a BACI flow of refined copper (HS 7403.1x) into a country it only passes
through, whose final buyer declares the true exporter as origin too, so the same copper is exported
twice ([ADR 0014](../docs/adr/0014-bilateral-feeds-scoped-to-cross-region-edges.md)). _Distinct from_: a
**re-export**, which the record shows leaving the hub again. _Avoid_: "transit" alone, which the
**transit residual ledger** uses for what the re-export netting leaves behind.

## Re-export vocabulary

**Re-export (re-attributed leg)** — tonnage a region imported and shipped on unchanged. BACI records it
as **two** gross border crossings (`A→h`, `h→Z`). ADR 0027 moves it at feed time: the volume is split by
the hub's own observed origin and destination shares onto direct `A→Z` legs. The two caps `T ≤ X` and
`T ≤ I` are the safety property. _Avoid_: calling every hub leg a re-export — only the part the caps
admit is one, and the rest stays in the **transit residual ledger**.

**Re-import** — the `A→h→A` branch of a re-attribution: goods that left `A`, reached the hub and came
back. It is dropped rather than booked, for the same reason **mapped self-trade** is: its root address is
the domestic edge, which it is not a measurement of. Where `A` is `ROW` the same branch is third-country
trade folded onto one aggregate, and is dropped identically.

**Merchanting** — a title trade in a third country while the cargo sails elsewhere (BPM6 §10.41). Two
shapes, and only one is netted: **both legs recorded** is an ordinary re-export and re-attributes in
full; **inbound only** cannot be, because nothing leaves the hub to carry it. _Avoid_: reading a small
`T` at a merchanting hub as a failure of the rule — it is the rule declining to invent a destination.

**Transit residual ledger** — what the netting deliberately leaves behind, written per (product, region,
year) beside the feed with a label. Before ADR 0027 this tonnage was the fan's silent **clip**; it is the
same material, now named. _Distinct from_: the **Bounds-clip** of the [method glossary](../GLOSSARY.md), which is an imputer's saturated
fill. _Avoid_: reading the residual as an error.

## Stock & region vocabulary

**Non-producer** — a region-year ICSG covers whose own ICSG production of a product is 0: ICSG
lists the region in some table, in some year, but reports none of that product for it that
year. Never ROW (a sum of members), a region ICSG never lists (Luxembourg) or a region-year ICSG
reports inside one of its own aggregates: their zero is a gap, not a report. _Avoid_: "non-miner"
for a region that only lacks SX-EW; "unreported region".

**Non-processing region** — a model region with no ICSG smelter, refinery or SX-EW production
row in any year: the set on which ledger row A3 scores the edge objective of cross-region legs.
It is read from the ICSG feed, not from the posterior, which books some processing output
everywhere. It mixes trading economies (Switzerland, Singapore), fabricators (France, Portugal)
and mine-only exporters (Papua New Guinea, Panama). _Avoid_: "merchant hub" or "hub" for this
set (a hub is a region whose trade the re-export netting re-attributes); "transit region".

**Exchange location** — a region in which ICSG reports exchange stocks: the LME warehouse countries by
location, COMEX as the United States, SHFE as China. It is the destination of a `Cathode(i)→MESC(j)` leg,
not a property of the origin. _Avoid_: "hub" (reserved for the merchant / re-export hubs of [ADR
0027](../docs/adr/0027-re-exports-are-re-attributed-at-feed-time.md)), "warehouse region".

**Stock level** — the end-of-period quantity ICSG reports for a region and one stock type
(producers, consumers, merchants, government, or an exchange). It never enters the account
directly. _Avoid_: "stock" when the account's `PSC` / `USC` / `MESC` entities are meant, "stock
change" for a level.

**Net addition to stock (NAS)** — the change of one stock series between two consecutive years of
one **vintage**: the reported value a **stock-change leg** carries. `PSC` is the producers' NAS
(a region that prints only a total counts as producers), `MESC` the exchanges' NAS at one
**exchange location**, `USC` the summed consumer, merchant and government NAS. _Avoid_: "stock
change" for the quantity (ambiguous with the leg), a difference across vintages or a reporting gap.

## Demand vocabulary

**End-use category (IWCC)**:
A demand segment, one of 16 in six groups, to which IWCC assigns the copper content of
semi-finished products, e.g. Power utility or Automotive electrical; it includes direct-melt
scrap and lies outside the model, which does not reconcile it. A different quantity from the
`FU` (Final Use) **Final-demand category**, the cathode leaving the modelled system.
_Avoid_: "final use" when the IWCC categories are meant.

## Copper's labels for the method's terms

The method's terms are defined in [GLOSSARY.md](../GLOSSARY.md) without a metal's name. This section
gives what each one is in the copper case. It defines no term of its own.

- _Sector_: `Ore`, `Matte`, `Cathode`, `SR`, `FU`, `Mining`, `Smelting`, `CFR` and the other sectors of
  the copper chain.
- _Valuation_: `Mass` (gross tonnage, valuation role `gross`) and `CC` (copper content, role `content`),
  both in kt. `CC` is the **primary valuation** of its PSUT. The **concentration coefficient** `conc`
  bridges them: `CC = conc × Mass`.
- _System-boundary category_: `Nature` (primary extraction entering the system, crude ore `CO`), `FD`
  (final demand leaving the system) and `SEM` (secondary and residual material: the `Scrap` recycling
  inputs, the `Slag`, `Tailings` and `WR` residual outputs and `PSC`, the producer stock-change leg).
- _Final-demand category_: `FU` (Final Use), `MESC` (Metal Exchange Stock Change) and `USC` (User Stock
  Change).
- _Block_: `Y` is `Flow→SB·FD`, `E` is `SB·Nature→Process`, `O` is `SB·SEM→Process`, `P` is
  `Process→SB·SEM` and `W` is `Process→SB·Nature`.
- _Tradable_: the four ICSG-fanned sectors `Cathode`, `Concentrate`, `Anode` and `Matte`.
- _Stock-change leg_: `Cathode→USC`, `Cathode→MESC` and `CP→PSC`. For `USC` and `MESC` the prior is a
  reported value or the **net-stock seed**. For `PSC` an unreported year is the recipe's eff-less `0`.
  The **supply-mix fan** splits a region's stock change over the origins of its cathode supply.
- _Scale total_ and _Anchor_: the third scale-total family is the **scrap level anchor** above, with the
  variants `smelterscrap` and `directrefscrap`.
- _Process recipe_ and _Recovery efficiency_: the secondary input is `Scrap`; the residual output is the
  `SEM` output of the process.
- _Stripping ratio_: `WR_Mass = stripping_ratio · Ore_Mass` at `Mining`; the raw material is `CO`.
- _Forced vs discretionary deletion_: a mine node leaves only as domestic smelter intake `U` or as export
  mass `X` times the concentrate grade cap `g`, so `cap = g·X + U`.
- _Category_ and _Pooled retention_: `Scrap→CFR CC`, and `Scrap→CFR CC, 1995–2024` with its window.
- _Fill_: the cascade entries of the copper case are `trade`, `conc` and `ore_grade`.
- _Trade-seed_: the gross twin is the BACI **Mass** value of the route.
- _Ground truth_: a copper edge has none.
- _Facility_: a mine, a smelter or a refinery.
