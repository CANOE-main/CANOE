"""
Groups of technologies, and the limits that apply to them as a whole.

Examples in this module run against `db`, an in-memory CANOE database prepared in
`canoe_objects/conftest.py` (data sets `COMDOC*`, regions ON and QC, future periods
2025-2035).
"""

from dataclasses import dataclass
from sqlite3 import Connection

from canoe_schema.v4_0 import (
    LimitActivityShare,
    LimitNewCapacityShare,
    OperatorCode,
    TechGroup,
    TechGroupLabel,
    TechGroupMember,
)

from canoe.canoe_objects.array_types import RegionPeriodArray, RegionVintageArray
from canoe.canoe_objects.parameter import Parameter, ParameterMetadata, RowOptions
from canoe.common import CANOEProvince, DataQualityProfile
from canoe.common.naming import DatasetIdentifier


@dataclass(frozen=True)
class NewCapacityShare:
    """
    Share of the group's new capacity built by one of its members (a technology or a
    sub-group), by region and vintage.

    Parameters
    ----------
    parameter : Parameter[RegionVintageArray]
        Shares (0-1) and their metadata.
    operator : OperatorCode
        Whether the share is an upper bound (`le`), lower bound (`ge`) or exact (`e`).
    """

    parameter: Parameter[RegionVintageArray]
    operator: OperatorCode


@dataclass(frozen=True)
class ActivityShare:
    """
    Share of the group's activity (output) produced by one of its members (a
    technology or a sub-group), by region and period.

    Parameters
    ----------
    parameter : Parameter[RegionPeriodArray]
        Shares (0-1) and their metadata.
    operator : OperatorCode
        Whether the share is an upper bound (`le`), lower bound (`ge`) or exact (`e`).
    """

    parameter: Parameter[RegionPeriodArray]
    operator: OperatorCode


class TechnologyGroupEntity:
    """
    A named group of technologies: one row in `tech_group` (and `tech_group_label`)
    and one `tech_group_member` row per technology.

    Temoa groups are global (the same in every region), and its limit tables accept a
    group wherever they accept a technology. Here the group holds the limits that
    compare its members with the whole group (see `with_limit_new_capacity_share` and
    `with_limit_activity_share`).
    The member technologies must be built before the group.

    `validate` (called by `build`) checks that:

    - the group has members, with no duplicates
    - every share limit is on a member technology or on a sub-group of members, is
      within [0, 1], and has values
    - the lower bounds and exact shares of the members add up to at most 1 in every
      region and vintage (new capacity) or period (activity); otherwise the model is
      infeasible

    Parameters
    ----------
    name : str
        Group name (`group_name` column).
    members : list[str]
        Names of the member technologies.
    data_id : DatasetIdentifier
        Data set of the rows: the group and its members take the sector-wide one, the
        limits the per-region one (unless `include_region_in_data_id` is False).
    notes : str, optional
        Notes of the group (`tech_group` and `tech_group_label`).
    include_region_in_data_id, notes_only_on_first, reference_only_on_first : bool
        How metadata is spread over rows, see `RowOptions`.

    Examples
    --------
    Battery electric vehicles of every range, as a group:

    >>> from canoe.canoe_objects.array_types import RegionVintageArray
    >>> from canoe.canoe_objects.technology import TechnologyEntity
    >>> from canoe.common import CANOESector
    >>> data_id = DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
    >>> regions = [CANOEProvince.ONTARIO]
    >>> for name in ("C_BEV150", "C_BEV300"):
    ...     TechnologyEntity(name, "C_D_DOC", data_id).with_efficiency(
    ...         "C_elc", RegionVintageArray(regions, [2025, 2030], fill=1.0)
    ...     ).build(db)
    >>> bevs = TechnologyGroupEntity(
    ...     "C_BEV", ["C_BEV150", "C_BEV300"], data_id, notes="BEVs of every range"
    ... )
    >>> bevs.build(db)
    >>> db.execute("SELECT group_name, notes, data_id FROM tech_group").fetchall()
    [('C_BEV', 'BEVs of every range', 'COMDOC001')]
    >>> db.execute("SELECT group_name, tech FROM tech_group_member").fetchall()
    [('C_BEV', 'C_BEV150'), ('C_BEV', 'C_BEV300')]
    """

    def __init__(
        self,
        name: str,
        members: list[str],
        data_id: DatasetIdentifier,
        notes: str | None = None,
        include_region_in_data_id: bool = True,
        notes_only_on_first: bool = True,
        reference_only_on_first: bool = True,
    ) -> None:
        self.name: str = name
        self.members: list[str] = members
        self.notes: str | None = notes
        self.row_options: RowOptions = RowOptions(
            data_id=data_id,
            include_region_in_data_id=include_region_in_data_id,
            notes_only_on_first=notes_only_on_first,
            reference_only_on_first=reference_only_on_first,
        )

        # (member technology or sub-group name, operator) -> share of new capacity
        self.new_capacity_shares: dict[tuple[str, OperatorCode], NewCapacityShare] = {}
        # (member technology or sub-group name, operator) -> share of activity
        self.activity_shares: dict[tuple[str, OperatorCode], ActivityShare] = {}
        # sub-group name -> its member technologies (to check they are members here)
        self._sub_groups: dict[str, list[str]] = {}

    def with_limit_new_capacity_share(
        self,
        member: "str | TechnologyGroupEntity",
        shares: RegionVintageArray,
        operator: OperatorCode = OperatorCode.LE,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Limit the share of the group's new capacity of each vintage that `member`
        builds.

        Writes `limit_new_capacity_share`: one row per (region, vintage) with a value,
        with `member` as `sub_group` and this group as `super_group`. Vintages must be
        model periods (new capacity is only built there). Calling it again with the
        same member and operator replaces the shares.

        Parameters
        ----------
        member : str or TechnologyGroupEntity
            A member technology, or a group whose technologies are all members.
        shares : RegionVintageArray
            Share (0-1) of the group's new capacity, by region and vintage.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact share (`e`).

        Examples
        --------
        At least 30% of new BEVs with 150 miles of range, and at least 70% with 300:

        >>> from canoe.canoe_objects.technology import TechnologyEntity
        >>> from canoe.common import CANOESector
        >>> data_id = DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        >>> regions = [CANOEProvince.ONTARIO]
        >>> vintages = [2025, 2030]
        >>> for name in ("C_BEV150", "C_BEV300"):
        ...     TechnologyEntity(name, "C_D_DOC", data_id).with_efficiency(
        ...         "C_elc", RegionVintageArray(regions, vintages, fill=1.0)
        ...     ).build(db)
        >>> bevs = (
        ...     TechnologyGroupEntity("C_BEV", ["C_BEV150", "C_BEV300"], data_id)
        ...     .with_limit_new_capacity_share(
        ...         "C_BEV150", RegionVintageArray(regions, vintages, fill=0.3), OperatorCode.GE
        ...     )
        ...     .with_limit_new_capacity_share(
        ...         "C_BEV300", RegionVintageArray(regions, vintages, fill=0.7), OperatorCode.GE
        ...     )
        ... )
        >>> bevs.build(db)
        >>> for row in db.execute(
        ...     "SELECT region, sub_group, super_group, vintage, operator, share, data_id"
        ...     " FROM limit_new_capacity_share ORDER BY sub_group, vintage"
        ... ):
        ...     print(row)
        ('ON', 'C_BEV150', 'C_BEV', 2025, 'ge', 0.3, 'COMDOCON001')
        ('ON', 'C_BEV150', 'C_BEV', 2030, 'ge', 0.3, 'COMDOCON001')
        ('ON', 'C_BEV300', 'C_BEV', 2025, 'ge', 0.7, 'COMDOCON001')
        ('ON', 'C_BEV300', 'C_BEV', 2030, 'ge', 0.7, 'COMDOCON001')

        Lower bounds that add up to more than 1 can't all be met:

        >>> bevs.with_limit_new_capacity_share(
        ...     "C_BEV300", RegionVintageArray(regions, vintages, fill=0.8), OperatorCode.GE
        ... ).validate()
        Traceback (most recent call last):
        ...
        ValueError: Technology group C_BEV: lower bounds and exact new capacity shares add up to 1.1 (> 1) at Ontario, 2025
        """
        if isinstance(member, TechnologyGroupEntity):
            self._sub_groups[member.name] = member.members
            member = member.name
        self.new_capacity_shares[(member, operator)] = NewCapacityShare(
            Parameter(shares, ParameterMetadata(notes, reference_code, data_quality)),
            operator,
        )
        return self

    def with_limit_activity_share(
        self,
        member: "str | TechnologyGroupEntity",
        shares: RegionPeriodArray,
        operator: OperatorCode = OperatorCode.LE,
        notes: str | None = None,
        data_quality: DataQualityProfile | None = None,
        reference_code: str | None = None,
    ):
        """
        Limit the share of the group's activity (output, all vintages together) in
        each period that `member` produces.

        Writes `limit_activity_share`: one row per (region, period) with a value, with
        `member` as `sub_group` and this group as `super_group`. Calling it again with
        the same member and operator replaces the shares.

        Parameters
        ----------
        member : str or TechnologyGroupEntity
            A member technology, or a group whose technologies are all members.
        shares : RegionPeriodArray
            Share (0-1) of the group's activity, by region and period.
        operator : OperatorCode
            Upper bound (`le`, default), lower bound (`ge`) or exact share (`e`).

        Examples
        --------
        Natural gas heating produces at most 60% of the heat of the group:

        >>> from canoe.canoe_objects.technology import TechnologyEntity
        >>> from canoe.common import CANOESector
        >>> data_id = DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        >>> regions = [CANOEProvince.ONTARIO]
        >>> periods = [2025, 2030]
        >>> for name, fuel in (("C_HEAT_NG", "C_ng"), ("C_HEAT_ELC", "C_elc")):
        ...     TechnologyEntity(name, "C_D_DOC", data_id).with_efficiency(
        ...         fuel, RegionVintageArray(regions, periods, fill=1.0)
        ...     ).build(db)
        >>> heat = TechnologyGroupEntity(
        ...     "C_HEAT", ["C_HEAT_NG", "C_HEAT_ELC"], data_id
        ... ).with_limit_activity_share(
        ...     "C_HEAT_NG", RegionPeriodArray(regions, periods, fill=0.6)
        ... )
        >>> heat.build(db)
        >>> for row in db.execute(
        ...     "SELECT region, period, sub_group, super_group, operator, share, data_id"
        ...     " FROM limit_activity_share ORDER BY period"
        ... ):
        ...     print(row)
        ('ON', 2025, 'C_HEAT_NG', 'C_HEAT', 'le', 0.6, 'COMDOCON001')
        ('ON', 2030, 'C_HEAT_NG', 'C_HEAT', 'le', 0.6, 'COMDOCON001')

        Exact shares that add up to more than 1 can't all be met:

        >>> heat.with_limit_activity_share(
        ...     "C_HEAT_NG", RegionPeriodArray(regions, periods, fill=0.6), OperatorCode.E
        ... ).with_limit_activity_share(
        ...     "C_HEAT_ELC", RegionPeriodArray(regions, periods, fill=0.5), OperatorCode.E
        ... ).validate()
        Traceback (most recent call last):
        ...
        ValueError: Technology group C_HEAT: lower bounds and exact activity shares add up to 1.1 (> 1) at Ontario, 2025
        """
        if isinstance(member, TechnologyGroupEntity):
            self._sub_groups[member.name] = member.members
            member = member.name
        self.activity_shares[(member, operator)] = ActivityShare(
            Parameter(shares, ParameterMetadata(notes, reference_code, data_quality)),
            operator,
        )
        return self

    def validate(self) -> None:
        """
        Check the group and its limits before writing them (called by `build`).

        Raises
        ------
        ValueError
            On the first inconsistency found; see the class docstring for the list.

        Examples
        --------
        >>> from canoe.common import CANOESector
        >>> data_id = DatasetIdentifier(CANOESector.Commercial, "DOC", "001")
        >>> regions = [CANOEProvince.ONTARIO]
        >>> TechnologyGroupEntity("C_BEV", ["C_BEV150"], data_id).with_limit_new_capacity_share(
        ...     "C_FCEV", RegionVintageArray(regions, [2025], fill=0.1)
        ... ).validate()
        Traceback (most recent call last):
        ...
        ValueError: Technology group C_BEV: new capacity share of C_FCEV, which is not a member
        """
        if not self.members:
            raise ValueError(f"Technology group {self.name} has no members")
        duplicates = sorted({m for m in self.members if self.members.count(m) > 1})
        if duplicates:
            raise ValueError(
                f"Technology group {self.name}: members listed more than once: {duplicates}"
            )

        self._check_shares(
            "new capacity",
            {k: (s.parameter, s.operator) for k, s in self.new_capacity_shares.items()},
            "vintage",
        )
        self._check_shares(
            "activity",
            {k: (s.parameter, s.operator) for k, s in self.activity_shares.items()},
            "period",
        )

    def _check_shares(
        self,
        kind: str,
        shares: dict[
            tuple[str, OperatorCode],
            tuple[
                Parameter[RegionVintageArray] | Parameter[RegionPeriodArray],
                OperatorCode,
            ],
        ],
        time_dim: str,
    ) -> None:
        """
        Check the share limits of one kind (`kind`, e.g. "activity", in messages):
        on members, with values within [0, 1], and lower bounds and exact shares
        adding up to at most 1 by region and `time_dim` (`vintage` or `period`).
        """
        totals: dict[tuple[CANOEProvince, int], float] = {}
        for (member, _), (parameter, operator) in shares.items():
            technologies = self._sub_groups.get(member, [member])
            outside = [t for t in technologies if t not in self.members]
            if outside:
                raise ValueError(
                    f"Technology group {self.name}: {kind} share of {member}, "
                    + (
                        "which is not a member"
                        if member not in self._sub_groups
                        else f"whose technologies {outside} are not members"
                    )
                )
            records = parameter.values.to_records()
            if not records:
                raise ValueError(
                    f"Technology group {self.name}: {kind} share of {member} "
                    + "was set but has no values"
                )
            for record in records:
                value = record["value"]
                if value < 0 or value > 1:
                    raise ValueError(
                        f"Technology group {self.name}: {kind} share {value} of "
                        + f"{member} outside [0, 1] at {record['region']}, "
                        + f"{record[time_dim]}"
                    )
                if operator in (OperatorCode.GE, OperatorCode.E):
                    key = (record["region"], record[time_dim])
                    totals[key] = totals.get(key, 0.0) + value
        for (region, time), total in totals.items():
            if total > 1 + 1e-9:
                raise ValueError(
                    f"Technology group {self.name}: lower bounds and exact {kind} "
                    + f"shares add up to {total:g} (> 1) at {region}, {time}"
                )

    def build(self, db_conn: Connection):
        """
        Validate the group and write it to the database.

        Writes `tech_group_label`, `tech_group`, one `tech_group_member` row per
        member, then the rows of every limit that was set. Rows that already exist
        are left untouched (insert or ignore).

        Parameters
        ----------
        db_conn : Connection
            Open connection; the caller manages the transaction.

        Raises
        ------
        ValueError
            If `validate` fails. Nothing is written in that case.
        """
        self.validate()
        options = self.row_options

        # Group
        label = TechGroupLabel(group_name=self.name, notes=self.notes)
        sql, params = TechGroupLabel.to_insert_or_ignore_sql(label)
        db_conn.execute(sql, params)
        group = TechGroup(
            group_name=self.name, notes=self.notes, data_id=options.dataset_code()
        )
        sql, params = TechGroup.to_insert_or_ignore_sql(group)
        db_conn.execute(sql, params)

        # Members
        members = [
            TechGroupMember(
                group_name=self.name, tech=tech, data_id=options.dataset_code()
            )
            for tech in self.members
        ]
        sql, params = TechGroupMember.bulk_insert_or_ignore_sql(members)
        db_conn.executemany(sql, params)

        # Shares of new capacity
        for (member, operator), share in self.new_capacity_shares.items():
            meta = share.parameter.metadata
            limits = [
                LimitNewCapacityShare(
                    region=row["region"].short(),
                    sub_group=member,
                    super_group=self.name,
                    vintage=row["vintage"],
                    operator=operator,
                    share=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(share.parameter.values.to_records())
            ]
            sql, params = LimitNewCapacityShare.bulk_insert_or_ignore_sql(
                limits, include_nulls=True
            )
            db_conn.executemany(sql, params)

        # Shares of activity
        for (member, operator), share in self.activity_shares.items():
            meta = share.parameter.metadata
            activity_limits = [
                LimitActivityShare(
                    region=row["region"].short(),
                    period=row["period"],
                    sub_group=member,
                    super_group=self.name,
                    operator=operator,
                    share=row["value"],
                    notes=options.notes(meta, i),
                    data_source=options.reference(meta, i),
                    data_id=options.dataset_code(row["region"]),
                    **options.data_quality(meta, i),
                )
                for i, row in enumerate(share.parameter.values.to_records())
            ]
            sql, params = LimitActivityShare.bulk_insert_or_ignore_sql(
                activity_limits, include_nulls=True
            )
            db_conn.executemany(sql, params)
