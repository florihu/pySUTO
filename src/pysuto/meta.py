"""meta.py
=======
``DataFeedMetadata``: a feed's identification, pedigree scores and provenance, read
from the ``meta.xlsx`` sidecar of its registered input.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional, Any, Union

import numpy as np
import pandas as pd

from pysuto.unc import PedigreeScores, SENSITIVITY_PARAMS


@dataclass
class DataFeedMetadata:
    """All metadata of one ``DataFeed``, in the layout of its Excel sidecar.

    The fields map to the sidecar's columns as follows::

        Grouping               Field                     Excel column
        ──────────────────────────────────────────────────────────────
        Identification         feed_name                 Feed_name
                               iedc_type                 IEDC_type
        Unc (pedigree)         reliability               Reliability
                               completeness              Completeness
                               temporal_correlation      Temporal_correlation
                               geographical_correlation  Geographical_correlation
                               other_correlation         Other_correlation
                               <indicator>_sensitivity   <Indicator>_sensitivity (opt.)
        Submission / review    version                   Version
                               date_of_assessment        Date_of_assessment
                               person                    Person
                               dataset_link              Dataset_link
        Computed outputs       cv_total                  (derived)
                               F_root_sum                (derived)
                               sigma_root_mean           (derived)
                               computation_timestamp     (derived)

    Parameters
    ----------
    feed_name : str
        Name of the feed.
    iedc_type : str
        Type label of the feed.
    reliability : int
        Pedigree score of reliability (1 best, 4 worst).
    completeness : int
        Pedigree score of completeness.
    temporal_correlation : int
        Pedigree score of temporal correlation.
    geographical_correlation : int
        Pedigree score of geographical correlation.
    other_correlation : int
        Pedigree score of other correlation.
    completeness_sensitivity : str
        Sensitivity level of completeness, a key of ``unc.SENSITIVITY_PARAMS``.
    temporal_sensitivity : str
        Sensitivity level of temporal correlation.
    geographical_sensitivity : str
        Sensitivity level of geographical correlation.
    other_sensitivity : str
        Sensitivity level of other correlation.
    version : Any
        Version of the submission.
    date_of_assessment : str
        Date of the pedigree assessment.
    person : str
        Person who assessed the feed.
    dataset_link : str
        Link to the dataset.
    edge_scope_mask : str
        Name of a mask in the accounting structure. The feed build drops concordance
        rows whose resolved root edge lies outside it; "" disables the filter.
    row_penalty : bool
        If True, edges that touch ROW propagate with the geographical-correlation
        score at its worst (4), which inflates their σ.
    cv_total : float, optional
        Total CV of the pedigree; set by ``fill_computed``.
    F_root_sum : float, optional
        Sum of the root flows; set by ``fill_computed``.
    sigma_root_mean : float, optional
        Mean σ across the root edges; set by ``fill_computed``.
    computation_timestamp : str
        UTC time of ``fill_computed``; "" before.
    """

    # --- Identification -----------------------------------------------
    feed_name:  str = ""
    iedc_type:  str = ""

    # --- Pedigree (Laner et al. 2016) ---------------------------------
    reliability:              int = 1
    completeness:             int = 1
    temporal_correlation:     int = 1
    geographical_correlation: int = 1
    other_correlation:        int = 1

    # Sensitivity per non-reliability indicator
    completeness_sensitivity:     str = "medium_sensitive"
    temporal_sensitivity:         str = "medium_sensitive"
    geographical_sensitivity:     str = "medium_sensitive"
    other_sensitivity:            str = "medium_sensitive"

    # --- Submission / review ------------------------------------------
    version:            Any = 0
    date_of_assessment: str = ""
    person:             str = ""
    dataset_link:       str = ""

    # --- Scope ---------------------------------------------------------
    # Optional name of a mask in acc_struct.masks. When set, the feed
    # build drops concordance rows whose resolved root edge is outside
    # this mask. Empty string ("") disables the filter.
    edge_scope_mask:    str = ""

    # When True, ROW-touching edges (region_from/region_to == "ROW") are
    # propagated with geographical_correlation pushed to its worst score (4),
    # inflating their σ. Default False = no penalty / no behaviour change.
    row_penalty:        bool = False

    # --- Computed (filled in by registry.register()) ------------------
    cv_total:             Optional[float] = None
    F_root_sum:           Optional[float] = None   # sum of root flows
    sigma_root_mean:      Optional[float] = None   # mean sigma across edges
    computation_timestamp: str            = ""

    # ------------------------------------------------------------------
    # Factory: read from the Excel sidecar
    # ------------------------------------------------------------------

    @classmethod
    def from_excel(
        cls,
        path: str,
        sheet_name: Union[int, str] = 0,
        name_col:      str = "Meta_name",
        value_col:     str = "Value",
    ) -> "DataFeedMetadata":
        """Parse the Excel metadata table of a feed's sidecar.

        The table has the columns ``Grouping``, ``Meta_name``, ``Value`` and
        ``Required``, one row per field. A ``<Indicator>_sensitivity`` row sets that
        indicator's sensitivity level (default ``medium_sensitive``).

        Parameters
        ----------
        path : str
            Path to the Excel file.
        sheet_name : int or str, default 0
            The sheet to read.
        name_col, value_col : str
            The columns that hold the field names and the values; the defaults match
            the registered sidecars.

        Returns
        -------
        DataFeedMetadata
            The parsed metadata.

        Raises
        ------
        ValueError
            If one of the five pedigree scores is absent or not an integer, or a
            sensitivity is not one of ``unc.SENSITIVITY_PARAMS``.
        """
        df = pd.read_excel(path, sheet_name=sheet_name)
        df.columns = [c.strip() for c in df.columns]
        lookup: Dict[str, Any] = {
            str(row[name_col]).strip(): row[value_col]
            for _, row in df.iterrows()
            if pd.notna(row[name_col])
        }

        # Helper: case-insensitive get with fallback
        def get(key: str, default=None):
            for k, v in lookup.items():
                if k.lower() == key.lower():
                    return v
            return default

        def get_score(key: str) -> int:
            v = get(key)
            try:
                score = int(v)
                if score != float(v):
                    raise ValueError(v)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path}: pedigree score {key!r} must be an integer, got {v!r}"
                ) from None
            return score

        def get_sensitivity(key: str) -> str:
            v = str(get(key, "medium_sensitive")).strip()
            if v not in SENSITIVITY_PARAMS:
                raise ValueError(
                    f"{path}: {key!r} must be one of {sorted(SENSITIVITY_PARAMS)}, "
                    f"got {v!r}"
                )
            return v

        def get_bool(key: str, default: bool = False) -> bool:
            v = get(key, default)
            if isinstance(v, bool):
                return v
            if v is None:
                return default
            return str(v).strip().lower() in {"true", "1", "yes", "y", "t"}

        return cls(
            feed_name  = str(get("Feed_name", "")),
            iedc_type  = str(get("IEDC_type",  "")),
            reliability              = get_score("Reliability"),
            completeness             = get_score("Completeness"),
            temporal_correlation     = get_score("Temporal_correlation"),
            geographical_correlation = get_score("Geographical_correlation"),
            other_correlation        = get_score("Other_correlation"),
            completeness_sensitivity = get_sensitivity("Completeness_sensitivity"),
            temporal_sensitivity     = get_sensitivity("Temporal_sensitivity"),
            geographical_sensitivity = get_sensitivity("Geographical_sensitivity"),
            other_sensitivity        = get_sensitivity("Other_sensitivity"),
            version            = get("Version",            0),
            date_of_assessment = str(get("Date_of_assessment", "")),
            person             = str(get("Person",             "")),
            dataset_link       = str(get("Dataset_link",       "")),
            edge_scope_mask    = str(get("Edge_scope_mask",    "") or "").strip(),
            row_penalty        = get_bool("Row_penalty",       False),
        )

    @classmethod
    def from_dict(cls, d: dict) -> "DataFeedMetadata":
        """Build the metadata from a flat dict; unknown keys are ignored.

        Parameters
        ----------
        d : dict
            A sidecar's ``to_dict`` output.

        Returns
        -------
        DataFeedMetadata
            The metadata with the fields of *d*.
        """
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_dict(self) -> dict:
        """Return the fields as a flat dict.

        Returns
        -------
        dict
            The field names and values, as ``dataclasses.asdict`` gives them.
        """
        return dataclasses.asdict(self)

    def to_pedigree_scores(self):
        """
        Build the pedigree scores of this feed.

        Returns
        -------
        PedigreeScores
            Scores and sensitivities taken from the pedigree fields.
        """
        return PedigreeScores(
            reliability              = self.reliability,
            completeness             = self.completeness,
            temporal_correlation     = self.temporal_correlation,
            geographical_correlation = self.geographical_correlation,
            other_correlation        = self.other_correlation,
            completeness_sensitivity     = self.completeness_sensitivity,
            temporal_sensitivity         = self.temporal_sensitivity,
            geographical_sensitivity     = self.geographical_sensitivity,
            other_sensitivity            = self.other_sensitivity,
        )

    def fill_computed(self, result) -> None:
        """
        Populate the derived fields from a propagation result.

        Parameters
        ----------
        result : PropagationResult
            Result of ``UncertaintyMixin.apply_with_uncertainty``.
        """
        self.cv_total            = float(result.cv_src)
        self.F_root_sum          = float(np.nansum(result.F_root))
        self.sigma_root_mean     = float(np.nanmean(result.sigma_root))
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        self.computation_timestamp = now.isoformat(timespec="seconds") + "Z"
