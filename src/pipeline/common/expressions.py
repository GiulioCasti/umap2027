# Copied from tail-unica/the-future-is-not-a-feature, src/panel/expressions.py
# Adapted for this pipeline: only nullify and parse_date kept (the other expressions were not used).
"""Reading the raw values: the tokens that mean "missing", and the dates in the formats of the CSVs."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

#: Tokens that mean "missing" in the raw CSVs. Applied on read, before anything
#: else: without this pass a textual placeholder becomes a category of its own.
MISSING_TOKENS: tuple[str, ...] = ("", "NA", "N/A", "NULL", "NaN")


def nullify(df: pl.DataFrame, tokens: Sequence[str]) -> pl.DataFrame:
    """Turn every occurrence of ``tokens`` into null, over every column.

    On String columns this is a membership test. On Float columns the numeric
    values are matched against their textual form, so ``NaN``, ``Inf`` and
    ``-Inf`` match the corresponding tokens. Integer and Boolean columns can
    never match a token and are left alone.

    :param df: Frame to clean.
    :param tokens: Token set, :data:`MISSING_TOKENS` on read.
    :return: The frame with those values replaced by null.
    """
    tok = set(tokens)
    exprs: list[pl.Expr] = []
    for name, dtype in df.schema.items():
        col = pl.col(name)
        if dtype == pl.String:
            exprs.append(pl.when(col.is_in(list(tok))).then(None).otherwise(col).alias(name))
        elif dtype in (pl.Float32, pl.Float64):
            bad: pl.Expr | None = None
            if "NaN" in tok:
                bad = col.is_nan()
            if "Inf" in tok:
                pos = col.is_infinite() & (col > 0)
                bad = pos if bad is None else (bad | pos)
            if "-Inf" in tok:
                neg = col.is_infinite() & (col < 0)
                bad = neg if bad is None else (bad | neg)
            if bad is not None:
                exprs.append(pl.when(bad.fill_null(False)).then(None).otherwise(col).alias(name))
    return df.with_columns(exprs) if exprs else df


_DMY = r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$"


def parse_date(col: pl.Expr) -> pl.Expr:
    """Parse a date, choosing the format by the length of the string.

    Ten characters are ``%m/%d/%Y``; eight are month/day/year with a two-digit
    year resolved at a cutoff of 24 (00-24 in the 2000s, 25-99 in the 1900s);
    any other length is null, including a six-character date such as ``1/5/24``.
    On the current extraction every date has ten characters, so the second
    branch is latent rather than active.

    :param col: String expression holding the date.
    :return: Date expression, null where the string is unparseable.
    """
    n = col.str.len_chars()
    month = col.str.extract(_DMY, 1).cast(pl.Int32, strict=False)
    day = col.str.extract(_DMY, 2).cast(pl.Int32, strict=False)
    year_txt = col.str.extract(_DMY, 3)
    year_num = year_txt.cast(pl.Int32, strict=False)
    year = (
        pl.when(year_txt.str.len_chars() == 4)
        .then(year_num)
        .when(year_num <= 24)
        .then(year_num + 2000)
        .otherwise(year_num + 1900)
    )
    return (
        pl.when(n == 10)
        .then(col.str.to_date("%m/%d/%Y", strict=False))
        .when(n == 8)
        .then(pl.date(year, month, day))
        .otherwise(None)
    )
