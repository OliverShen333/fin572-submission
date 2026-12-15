"""Apply the tolerance definitions of config/comparison_tolerances.toml without an overall verdict."""
from decimal import Decimal, ROUND_HALF_EVEN
import math
import struct


def float_bits(value):
    bits = struct.unpack("!I", struct.pack("!f", value))[0]
    return 0x80000000 - (bits & 0x7fffffff) if bits & 0x80000000 else 0x80000000 + bits


def measure(reference, computed, category, rules, precision=None, standard_error=None):
    if category not in rules:
        raise ValueError(f"Unknown comparison class: {category}")
    if category in ("T", "V"):
        return dict(identical=reference == computed, evaluated=False, within_rule=None,
                    absolute_difference=None, relative_difference=None)
    if category == "E":
        numeric = isinstance(reference, (int, float)) and isinstance(computed, (int, float))
        absolute = abs(computed-reference) if numeric else None
        return dict(identical=reference == computed, evaluated=True, within_rule=reference == computed,
                    absolute_difference=absolute, relative_difference=absolute/abs(reference) if numeric and reference else None)
    a, b = float(reference), float(computed)
    if not math.isfinite(a) or not math.isfinite(b):
        return dict(identical=False, evaluated=False, within_rule=None,
                    absolute_difference=None, relative_difference=None)
    absolute = abs(b-a)
    result = dict(identical=a == b, evaluated=True, absolute_difference=absolute,
                  relative_difference=absolute/abs(a) if a else None)
    rule = rules[category]
    if category == "A":
        within = absolute <= rule["atol"] + rule["rtol"]*abs(a)
    elif category == "P":
        if precision is None:
            raise ValueError("Printed comparison needs decimal precision")
        unit = Decimal(1).scaleb(-int(precision))
        within = Decimal(str(a)).quantize(unit, rounding=ROUND_HALF_EVEN) == Decimal(str(b)).quantize(unit, rounding=ROUND_HALF_EVEN)
    elif category == "F":
        distance = abs(float_bits(a)-float_bits(b))
        result["ulp_distance"] = distance
        within = distance <= rule["ulp"] or absolute <= rule["rtol"]*abs(a)
    elif category in ("S", "U"):
        if standard_error is None or not math.isfinite(float(standard_error)) or standard_error < 0:
            return dict(result, evaluated=False, within_rule=None)
        within = absolute <= rule["standard_errors"]*standard_error
        if category == "S":
            within = within or absolute <= rule["rtol"]*abs(a)
    else:
        raise ValueError(f"No numeric rule for {category}")
    return dict(result, within_rule=bool(within))


def summarize(rows):
    summaries = []
    for category in sorted({row["category"] for row in rows}):
        group = [row for row in rows if row["category"] == category]
        numeric = [row for row in group if row.get("absolute_difference") is not None]
        relative = [row["relative_difference"] for row in group if row.get("relative_difference") is not None]
        summaries.append(dict(category=category, total_cells=len(group), identical=sum(row.get("identical", False) for row in group),
                              different=sum(not row.get("identical", False) for row in group),
                              evaluated=sum(row.get("evaluated", False) for row in group),
                              within_rule=sum(row.get("within_rule") is True for row in group),
                              outside_rule=sum(row.get("within_rule") is False for row in group),
                              max_absolute_difference=max((row["absolute_difference"] for row in numeric), default=None),
                              max_relative_difference=max(relative, default=None),
                              difference_ids=[row["id"] for row in group if not row.get("identical", False)]))
    return summaries
