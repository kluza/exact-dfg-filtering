"""Number formatting for the tables and macros of the article, in one place.

Conventions (change them here only):

* rounding: halves away from zero (``ROUND_HALF_UP``) applied to the exact value; a float
  is taken at its exact binary value, a :class:`~fractions.Fraction` exactly;
* digit groups: integer parts with at least :data:`GROUP_FROM` get a thin space
  :data:`THOUSANDS` every three digits (``525\\,510``);
* signs: :func:`signed` writes math mode with an explicit sign (``$+3.2$``, ``$-5.8$``); a
  value that rounds to zero is written without a sign; unsigned negative numbers use
  ``$-$`` too, never a text hyphen;
* percentages: :func:`percent` takes a fraction: 0.0349 with two places is ``3.49\\%``;
* p-values: two significant digits, below 0.001 as ``$2.4 \\times 10^{-4}$``;
* :func:`significant`: a number with a given count of significant digits (solve times:
  0.21, 69).

Every formatter has a parser (:func:`parse`), used by the round-trip check to confirm that a
written number is the rounded value it came from.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

THOUSANDS = r"\,"
GROUP_FROM = 1000
MISSING = "---"


def to_decimal(x) -> Decimal:
    """Exact decimal of an int, a Fraction (to 60 significant digits) or a float."""
    if isinstance(x, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(x, int):
        return Decimal(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            raise ValueError(f"cannot format {x!r}")
        return Decimal(x)
    if isinstance(x, Fraction):
        with localcontext() as ctx:
            ctx.prec = 60
            return Decimal(x.numerator) / Decimal(x.denominator)
    if isinstance(x, Decimal):
        return x
    raise TypeError(f"not a number: {x!r}")


def rounded(x, places: int) -> Decimal:
    q = Decimal(1).scaleb(-places)
    with localcontext() as ctx:
        ctx.prec = 80
        return to_decimal(x).quantize(q, rounding=ROUND_HALF_UP)


def _group(digits: str) -> str:
    if len(digits) < 4 or int(digits) < GROUP_FROM:
        return digits
    head = len(digits) % 3 or 3
    parts = [digits[:head]] + [digits[i:i + 3] for i in range(head, len(digits), 3)]
    return THOUSANDS.join(parts)


def _body(d: Decimal) -> str:
    """Unsigned text of a quantised decimal."""
    s = format(abs(d), "f")
    whole, _, frac = s.partition(".")
    return _group(whole) + ("." + frac if frac else "")


def _signed_text(d: Decimal, explicit: bool) -> str:
    if d.is_zero():
        return _body(d)
    if d < 0:
        return f"$-{_body(d)}$"
    return f"$+{_body(d)}$" if explicit else _body(d)


def integer(x) -> str:
    """An integer (exact; a non-integral value is refused)."""
    d = to_decimal(x)
    if d != d.to_integral_value():
        raise ValueError(f"not an integer: {x!r}")
    return _signed_text(d.quantize(Decimal(1)), explicit=False)


def decimal(x, places: int) -> str:
    return _signed_text(rounded(x, places), explicit=False)


def signed(x, places: int = 0) -> str:
    """With an explicit sign, in math mode."""
    return _signed_text(rounded(x, places), explicit=True)


def percent(x, places: int = 1, sign: bool = False) -> str:
    """``x`` is a fraction: 0.0349 with ``places=2`` -> ``3.49\\%`` (``sign``: ``$+3.49$\\%``)."""
    d = rounded(to_decimal(x) * 100, places)
    return _signed_text(d, explicit=sign) + r"\%"


P_DIGITS = 2


def significant(x, digits: int = 2) -> str:
    """``digits`` significant digits, never fewer whole digits than the number has (68.9 -> 69,
    0.2104 -> 0.21, 1234.5 -> 1\\,235); 0 is ``0``."""
    d = to_decimal(x)
    if d == 0:
        return "0"
    if d.adjusted() >= digits - 1:
        return decimal(d, 0)
    q = rounded(d, digits - 1 - d.adjusted())
    return decimal(q, max(digits - 1 - q.adjusted(), 0))


def pvalue(p) -> str:
    """Two significant digits; below 0.001 in scientific notation. The form is chosen on the
    rounded value: 0.000996 and 0.001 are both ``0.0010``, 0.0996 is ``0.10``."""
    d = to_decimal(p)
    if not 0 <= d <= 1:
        raise ValueError(f"not a p-value: {p!r}")
    if d == 0:
        return "0"
    q = rounded(d, P_DIGITS - 1 - d.adjusted())          # 9.96e-5 -> 1.0e-4
    exp = q.adjusted()                                   # position of the leading digit
    if q >= Decimal("0.001"):
        return decimal(q, max(P_DIGITS - 1 - exp, 0))
    return f"${_body(rounded(q.scaleb(-exp), P_DIGITS - 1))} \\times 10^{{{exp}}}$"


def pp(x, places: int = 1) -> str:
    """A difference of two fractions in percentage points, signed: 0.143 -> ``$+14.3$``."""
    return signed(to_decimal(x) * 100, places)


FORMATS = {"integer": integer, "decimal": decimal, "signed": signed, "percent": percent, "pvalue": pvalue, "pp": pp,
           "sig": significant}
SCALE = {"pp": 100}         # the written number is the value times this factor

_NUM = re.compile(r"^(?P<sign>[+-])?(?P<body>[0-9]+(?:\.[0-9]+)?)(?:\\times10\^\{(?P<exp>-?[0-9]+)\})?(?P<pct>\\%)?$")


def parse(text: str) -> Decimal:
    """The number written by any formatter above (without the ``\\geq`` or other prefixes)."""
    s = text.replace(THOUSANDS, "").replace("$", "").replace(" ", "")
    m = _NUM.match(s)
    if not m:
        raise ValueError(f"not a formatted number: {text!r}")
    d = Decimal(m["body"])
    if m["exp"]:
        d = d.scaleb(int(m["exp"]))
    if m["pct"]:
        d = d / 100
    return -d if m["sign"] == "-" else d


def places_of(text: str) -> int:
    """Decimal places written in ``text`` (of the mantissa for scientific notation)."""
    s = text.replace(THOUSANDS, "").replace("$", "")
    m = re.search(r"[0-9]+(?:\.([0-9]+))?", s)
    return len(m.group(1) or "") if m else 0
