"""Formula tokenizer/parser, terms, design matrices, and model-frame builders."""

from __future__ import annotations

import math
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations, product, repeat
from operator import add, mul, sub
from typing import Any

import numpy as np

from .. import _survival as _core
from ._coerce import (
    _DEFAULT_NA_ACTION,
    _MASKED_FLOAT_WARNING,
    _NA_REAL,
    _as_character,
    _coerce_array_like,
    _finite_float,
    _float_or_nan,
    _floats_or_nan,
    _hashable_group_value,
    _is_missing_value,
    _keep_rows_after_na_action,
    _materialize_1d,
    _materialize_labels,
    _missing_row_indices,
    _mstate_categories,
    _normalize_na_action,
    _numeric_ndarray,
    _present_values,
    _r_factor,
    _r_sorted_levels,
    _RFactorVector,
    _rows_of,
    _strata_value_label,
    _subset_indices,
    _subset_optional_sequence,
    _subset_sequence,
    _warn_outside_package,
)
from ._expression import (
    _all_logical,
    _evaluate_expression,
    _expression_label,
    _expression_source,
    _ExpressionVector,
    _match_call,
    _parse_expression,
)
from ._names import _make_unique
from ._penalties import PENALTY_FUNCTIONS, fit_penalty, penalty_columns
from ._splines import BASIS_FUNCTIONS, basis_arguments, call_function, fit_basis
from ._surv import (
    Surv,
    Surv2,
    _formula_response_argument_name,
    _match_response_arguments,
    _missing_rows,
    _normalize_surv_type,
    _repeated_option,
    _strata,
    _strata_factor_from_arrays,
    _subset_surv,
)
from ._types import (
    _MISSING,
    ModelFrame,
    NaAction,
    StrataFactor,
    _CachedFormulaTerms,
    _call_label,
    _CategoricalDesignTerm,
    _CovariateSpec,
    _CovariateTerm,
    _DesignTerm,
    _FormulaDesign,
    _FormulaModelTerm,
    _FormulaTerms,
    _InteractionDesignTerm,
    _InteractionTerm,
    _MatrixDesignTerm,
    _ModelClusterTerm,
    _ModelCovariateTerm,
    _ModelOffsetTerm,
    _ModelStrataTerm,
    _NumericDesignTerm,
    _PenaltyDesignTerm,
    _SingleDesignTerm,
    _StrataSpec,
    _SurvResponseSpec,
)


def _column_source(data: Any, name: str) -> Any:
    if data is None:
        raise ValueError("data is required when using a formula")
    if isinstance(data, Mapping):
        try:
            return data[name]
        except KeyError as exc:
            raise KeyError(f"column {name!r} not found in data") from exc
    try:
        return data[name]
    except Exception as exc:
        raise KeyError(f"column {name!r} not found in data") from exc


def _column(data: Any, name: str) -> list[Any]:
    return _materialize_1d(_column_source(data, name), name)


def _column_length(
    source: Any, name: str, materialize: Callable[[Any, str], list[Any]] = _materialize_1d
) -> int:
    """``len(materialize(source, name))``, without the copy for a one-dimensional numeric
    array or column, whose values are scalars that neither reader would reject."""

    if isinstance(source, Surv | Surv2):
        return len(source)
    dtype = getattr(source, "dtype", None)
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf" and getattr(source, "ndim", None) == 1:
        return len(source)
    return len(materialize(source, name))


def _formula_name(name: str) -> tuple[str, bool]:
    name = name.strip()
    if name.startswith("`") and name.endswith("`") and len(name) >= 2:
        inner = _parse_expression(name).value
        if not inner:
            raise ValueError("backtick formula names must not be empty")
        return inner, True
    return name, False


def _column_expression(name: str) -> str:
    """Spell a data-column symbol for the restricted expression parser."""
    if name.replace(".", "_").isidentifier() and name not in {
        "pi",
        "TRUE",
        "FALSE",
        "NA",
        "NA_real_",
        "NA_integer_",
        "NA_character_",
        "NaN",
        "Inf",
    }:
        return name
    return "`" + name.replace("\\", "\\\\").replace("`", "\\`") + "`"


def _scan(text: str, *, quotes: bool = True) -> list[tuple[int, str, int]]:
    """Every character of *text* outside backtick names (and string literals) with its depth.

    Parentheses are reported with the depth outside them, so an item with depth 0
    is a top-level character; the scanner raises R's unterminated-backtick and
    unterminated-quote errors.
    """

    items: list[tuple[int, str, int]] = []
    depth = 0
    in_backtick = False
    quote: str | None = None
    escaped = False
    namespace_colons = 0
    for idx, char in enumerate(text):
        if namespace_colons:
            namespace_colons -= 1
            continue
        if (quote is not None or in_backtick) and escaped:
            escaped = False
            continue
        if (quote is not None or in_backtick) and char == "\\":
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char == "`":
            in_backtick = not in_backtick
            continue
        if in_backtick:
            continue
        if quotes and char in {"'", '"'}:
            quote = char
            continue
        if char == ":" and text.startswith("::", idx):
            # pkg::name (or pkg:::name) is a name, never an interaction.
            namespace_colons = 2 if text.startswith(":::", idx) else 1
            continue
        if char == "(":
            items.append((idx, char, depth))
            depth += 1
            continue
        if char == ")":
            depth = max(0, depth - 1)
            items.append((idx, char, depth))
            continue
        items.append((idx, char, depth))
    if in_backtick:
        raise ValueError("unterminated backtick in formula")
    if quote is not None:
        raise ValueError("unterminated quote in formula")
    return items


def _top_level(text: str, *, quotes: bool = True) -> list[tuple[int, str]]:
    """The top-level characters of *text* (depth 0, outside names and literals)."""

    return [(idx, char) for idx, char, depth in _scan(text, quotes=quotes) if depth == 0]


def _split_at(text: str, positions: Sequence[tuple[int, int]], *, keep_empty: bool) -> list[str]:
    """Split *text* around the ``(start, end)`` character spans in *positions*."""

    parts: list[str] = []
    cursor = 0
    for start, end in positions:
        parts.append(text[cursor:start].strip())
        cursor = end
    parts.append(text[cursor:].strip())
    return parts if keep_empty else [part for part in parts if part]


def _split_top_level(segment: str, separator: str) -> list[str]:
    """Split at every top-level *separator* character (empty pieces kept, as R's terms)."""

    positions = [(idx, idx + 1) for idx, char in _top_level(segment) if char == separator]
    return _split_at(segment, positions, keep_empty=True)


def _split_top_level_token(segment: str, token: str) -> list[str]:
    """Split at every top-level occurrence of the multi-character *token* (``%in%``)."""

    positions: list[tuple[int, int]] = []
    for idx, char in _top_level(segment):
        if char == token[0] and segment.startswith(token, idx):
            if positions and idx < positions[-1][1]:
                continue
            positions.append((idx, idx + len(token)))
    return _split_at(segment, positions, keep_empty=True)


def _formula_name_items(segment: str) -> list[tuple[str, bool]]:
    """The comma-separated names of a ``strata(a, b)``-style argument list."""

    positions = [(idx, idx + 1) for idx, char in _top_level(segment) if char == ","]
    return [_formula_name(name) for name in _split_at(segment, positions, keep_empty=False)]


def _formula_response_parts(segment: str) -> list[str]:
    """The top-level comma-separated arguments of a ``Surv(...)`` call."""

    positions = [(idx, idx + 1) for idx, char in _top_level(segment) if char == ","]
    return _split_at(segment, positions, keep_empty=False)


def _formula_named_option(part: str) -> tuple[str, str] | None:
    """``name = value`` at the top level of *part*, ignoring ``==``, ``!=``, ``<=`` and ``>=``."""

    for idx, char in _top_level(part):
        if char != "=":
            continue
        previous = part[idx - 1] if idx > 0 else ""
        following = part[idx + 1] if idx + 1 < len(part) else ""
        if previous in {"=", "!", "<", ">"} or following == "=":
            continue
        return part[:idx].strip(), part[idx + 1 :].strip()
    return None


def _top_level_comparison(part: str) -> tuple[str, str, str] | None:
    """The first top-level comparison ``left <op> right`` of a response argument."""

    for idx, _char in _top_level(part):
        for operator in ("==", "!=", "<=", ">=", "<", ">"):
            if part.startswith(operator, idx):
                left = part[:idx].strip()
                right = part[idx + len(operator) :].strip()
                if not left or not right:
                    raise ValueError("formula response comparisons require both operands")
                return left, operator, right
    return None


def _formula_tokens(rhs: str) -> list[tuple[str, str]]:
    """The ``+``/``-`` separated terms of a right-hand side with their sign."""

    positions = [(idx, idx + 1) for idx, char in _top_level(rhs) if char in "+-"]
    parts = _split_at(rhs, positions, keep_empty=True)
    operators = ["+", *(rhs[idx] for idx, _end in positions)]
    return [(op, term) for op, term in zip(operators, parts, strict=True) if term]


def _find_top_level_arithmetic_operator(
    expression: str,
    operators: set[str],
    *,
    quotes: bool = True,
) -> tuple[str, str, str] | None:
    """The right-most top-level binary operator of *operators* (unary signs and the
    sign of a number's exponent skipped)."""

    for idx, char in reversed(_top_level(expression, quotes=quotes)):
        if char not in operators:
            continue
        previous = _previous_non_space(expression, idx)
        if previous is None or previous in "+-*/(^:<>=!&|" or _is_exponent_sign(expression, idx):
            continue
        left = expression[:idx].strip()
        right = expression[idx + 1 :].strip()
        if not left or not right:
            raise ValueError("formula arithmetic terms require both operands")
        return left, char, right
    return None


def _find_top_level_power_operator(
    expression: str, *, quotes: bool = True
) -> tuple[str, str, str] | None:
    """The left-most top-level ``^``."""

    for idx, char in _top_level(expression, quotes=quotes):
        if char != "^":
            continue
        left = expression[:idx].strip()
        right = expression[idx + 1 :].strip()
        if not left or not right:
            raise ValueError("formula arithmetic terms require both operands")
        return left, char, right
    return None


def _is_exponent_sign(text: str, idx: int) -> bool:
    """Whether the sign at *idx* belongs to a number's exponent (``1e-3``)."""

    if idx < 2 or text[idx - 1] not in "eE":
        return False
    start = idx - 1
    while start > 0 and (text[start - 1].isdigit() or text[start - 1] == "."):
        start -= 1
    mantissa = text[start : idx - 1]
    if not any(char.isdigit() for char in mantissa):
        return False
    return start == 0 or not (text[start - 1].isalnum() or text[start - 1] in "._")


def _previous_non_space(text: str, idx: int) -> str | None:
    cursor = idx - 1
    while cursor >= 0:
        if not text[cursor].isspace():
            return text[cursor]
        cursor -= 1
    return None


def _strip_outer_formula_parentheses(term: str) -> str:
    """Remove every pair of parentheses that encloses the whole term."""

    value = term.strip()
    while value.startswith("(") and value.endswith(")"):
        items = _scan(value)
        if any(depth == 0 for idx, _char, depth in items if 0 < idx < len(value) - 1):
            break
        value = value[1:-1].strip()
    return value


def _parse_formula_literal(value: str) -> Any:
    """A constant of a ``Surv()`` response comparison, ``rep()`` or a penalty option,
    typed for Python: a whole number written without a point or exponent is an ``int``
    (``rep()``'s count must be one) and ``T``/``F`` are logical.  Unlike
    :func:`_r_literal`, which formula arithmetic and vectors read constants with, a
    value that is not a finite constant is an error."""

    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]

    lowered = value.lower()
    if lowered in {"true", "t"}:
        return True
    if lowered in {"false", "f"}:
        return False
    if lowered.endswith("l") and len(value) > 1:
        value = value[:-1]
        lowered = value.lower()

    try:
        if "_" in value:
            raise ValueError(value)
        numeric = float(value)
    except ValueError as exc:
        raise ValueError(
            "formula response comparisons require a numeric, boolean, or quoted string literal"
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError("formula response comparison literals must be finite")
    if numeric.is_integer() and not any(char in value.lower() for char in {".", "e"}):
        return int(numeric)
    return numeric


def _unwrap_response_identity(expression: str) -> str:
    expression = expression.strip()
    for wrapper in ("I", "identity", "factor", "as.factor"):
        prefix = f"{wrapper}("
        if expression.startswith(prefix) and expression.endswith(")"):
            return expression[len(prefix) : -1].strip()
    return expression


def _response_rep_call(expression: str) -> tuple[Any, str] | None:
    expression = _unwrap_response_identity(expression)
    if not expression.startswith("rep(") or not expression.endswith(")"):
        return None

    arguments = _formula_response_parts(expression[4:-1])
    repeated_value: Any = _MISSING
    count_expression: str | None = None
    positional: list[str] = []
    for argument in arguments:
        option_spec = _formula_named_option(argument)
        if option_spec is None:
            positional.append(argument)
            continue
        option, value = option_spec
        option = option.strip().lower()
        if option in {"x", "value"}:
            if repeated_value is not _MISSING:
                raise ValueError("rep(...) formula response contains multiple value arguments")
            repeated_value = _parse_formula_literal(value)
        elif option in {"times", "length.out"}:
            if count_expression is not None:
                raise ValueError("rep(...) formula response contains multiple length arguments")
            count_expression = value
        else:
            raise ValueError("rep(...) formula response supports only value and times arguments")

    if positional:
        if repeated_value is _MISSING:
            repeated_value = _parse_formula_literal(positional.pop(0))
        if positional and count_expression is None:
            count_expression = positional.pop(0)
        if positional:
            raise ValueError("rep(...) formula response supports only value and length arguments")
    if repeated_value is _MISSING or count_expression is None:
        raise ValueError("rep(...) formula response requires value and length arguments")
    return repeated_value, count_expression


def _response_bind_arguments(part: str) -> list[str] | None:
    """Numeric matrix response columns, with optional cbind column labels."""
    part = _unwrap_response_identity(part)
    if not part.startswith("cbind(") or not part.endswith(")"):
        return None
    arguments = []
    for item in _formula_response_parts(part[6:-1]):
        named = _formula_named_option(item)
        if named is not None and named[0] == "deparse.level":
            continue
        arguments.append(item if named is None else named[1])
    if not arguments:
        raise ValueError("formula response cbind() requires at least one column")
    return arguments


def _response_arg_columns(part: str) -> list[str]:
    part = _unwrap_response_identity(part)
    bound = _response_bind_arguments(part)
    if bound is not None:
        bound_columns: list[str] = []
        for argument in bound:
            try:
                _parse_formula_literal(argument)
            except ValueError:
                _append_unique(bound_columns, _response_arg_columns(argument))
        return bound_columns
    if _response_rep_call(part) is not None:
        return []
    return list(_parse_expression(part).columns)


def _compare_response_values(left: Any, operator: str, right: Any) -> bool | None:
    """R's relational *operator* on one pair of values (``NA`` is ``None``).  As in R's
    ``relop``, a string operand makes both strings (``as.character``: ``2`` is ``"2"``,
    ``TRUE`` is ``"TRUE"``); other operands compare as numbers."""

    if _is_missing_value(left) or _is_missing_value(right):
        return None
    if isinstance(left, str) or isinstance(right, str):
        if operator not in {"==", "!="}:
            raise ValueError(
                f"formula comparison {operator!r} of character or factor values is not supported"
            )
        equal = _as_character(left) == _as_character(right)
        return equal if operator == "==" else not equal
    if operator == "==":
        return left == right
    if operator == "!=":
        return left != right

    try:
        left_numeric = float(left)
        right_numeric = float(right)
    except (TypeError, ValueError) as exc:
        raise ValueError("ordered formula comparisons require numeric values") from exc

    if operator == "<=":
        return left_numeric <= right_numeric
    if operator == ">=":
        return left_numeric >= right_numeric
    if operator == "<":
        return left_numeric < right_numeric
    if operator == ">":
        return left_numeric > right_numeric
    raise ValueError(f"unsupported formula response comparison {operator!r}")


def _response_rep_count(count_expression: str, inferred_length: int | None) -> int:
    count_expression = count_expression.strip()
    try:
        count = _parse_formula_literal(count_expression)
    except ValueError:
        if inferred_length is None:
            raise ValueError(
                f"unsupported formula response rep(...) length expression: {count_expression}"
            ) from None
        return inferred_length
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("rep(...) formula response length must be a non-negative integer")
    return count


def _response_arg_values(data: Any, part: str, inferred_length: int | None = None) -> Any:
    part = part.strip()
    for wrapper in ("I", "identity"):
        prefix = f"{wrapper}("
        if part.startswith(prefix) and part.endswith(")"):
            return _response_arg_values(data, part[len(prefix) : -1], inferred_length)
    part = _bind_pi(part, data)
    if part.startswith(("factor(", "as.factor(")) and part.endswith(")"):
        term = _parse_covariate_atom(part)
        factor_n = (
            inferred_length if inferred_length is not None else len(_column(data, term.column))
        )
        return _strata_argument_values(data, term, factor_n)
    part = _unwrap_response_identity(part)
    bound = _response_bind_arguments(part)
    if bound is not None:
        columns = []
        literal = []
        for argument in bound:
            try:
                value = _parse_formula_literal(argument)
            except ValueError:
                value = _response_arg_values(data, argument, inferred_length)
                literal.append(False)
            else:
                literal.append(True)
            columns.append(value)
        nrows = max(
            (len(value) for value, scalar in zip(columns, literal, strict=True) if not scalar),
            default=1,
        )
        columns = [
            [value] * nrows if scalar else value
            for value, scalar in zip(columns, literal, strict=True)
        ]
        try:
            return np.column_stack(columns)
        except ValueError as exc:
            raise ValueError("formula response columns must have the same length") from exc
    rep_call = _response_rep_call(part)
    if rep_call is not None:
        repeated_value, count_expression = rep_call
        return [repeated_value] * _response_rep_count(count_expression, inferred_length)

    tree = _parse_expression(part)
    if tree.kind == "column":
        return _column_source(data, tree.value)
    n = len(_column(data, tree.columns[0])) if tree.columns else inferred_length
    if n is None:
        raise ValueError("formula response expressions require a data column")
    return _expression_values(data, part, n)


def _formula_response_values(data: Any, spec: _SurvResponseSpec) -> list[Any]:
    inferred_length: int | None = None
    if spec.columns:
        inferred_length = _column_length(_column_source(data, spec.columns[0]), spec.columns[0])
    return [_response_arg_values(data, argument, inferred_length) for argument in spec.arguments]


def _parse_formula_type_option(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    if value.strip().lower() == "mstate":
        return "mstate"
    return _normalize_surv_type(value)


def _parse_formula_origin_option(value: str) -> float:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return _finite_float(value, "origin")


_SURV2_CALLS = ("Surv2(", "survival::Surv2(")
_SURV_CALLS = ("Surv(", "survival::Surv(", *_SURV2_CALLS)

# R's removeDoubleColonSurv() names; survival::Surv stays, as it does there.
_SURVIVAL_NAMESPACE_CALL = re.compile(
    r"(?<![\w.])survival\s*::\s*"
    r"(frailty\.gaussian|frailty\.gamma|frailty\.t|frailty|strata|cluster|pspline|ridge|tt)"
    r"(?=\s*\()"
)
_QUOTED = re.compile(r"""'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|`(?:[^`\\]|\\.)*`""")


def _without_survival_namespace(formula: Any) -> Any:
    """*formula* with ``survival::`` removed from its survival specials, as R's
    ``removeDoubleColonSurv`` does in ``coxph``, ``survreg``, ``survfit``, ``survdiff``,
    ``concordance``, ``aareg`` and ``survcheck``, so that ``survival::strata(sex)`` is the
    special ``strata(sex)`` and the fit names it so. Strings and backquoted names are left
    as written; a list of formulas is rewritten formula by formula; other values pass
    through."""

    if isinstance(formula, list | tuple) and all(isinstance(item, str) for item in formula):
        return type(formula)(_without_survival_namespace(item) for item in formula)
    if not isinstance(formula, str) or "::" not in formula:
        return formula
    return _sub_unquoted(_SURVIVAL_NAMESPACE_CALL, r"\1", formula)


def _sub_unquoted(pattern: re.Pattern[str], replacement: str, text: str) -> str:
    """``pattern.sub(replacement, text)`` outside strings and backquoted names."""

    pieces = []
    last = 0
    for quoted in _QUOTED.finditer(text):
        pieces.append(pattern.sub(replacement, text[last : quoted.start()]))
        pieces.append(quoted.group())
        last = quoted.end()
    pieces.append(pattern.sub(replacement, text[last:]))
    return "".join(pieces)


# The name pi: not part of a longer name, a call, a namespace or an argument's name.
_PI_NAME = re.compile(r"(?<![\w.])(?<!::)pi(?![\w.])(?!\s*(?:\(|::|=(?!=)))")


def _quote_pi(text: str) -> str:
    """*text* with the name ``pi`` backquoted, which makes it a column."""

    return _sub_unquoted(_PI_NAME, "`pi`", text) if "pi" in text else text


def _bind_pi(text: str, data: Any) -> str:
    """*text* as R's model frame reads ``pi``: a column when *data* has one of that name,
    otherwise the constant. Expressions are parsed without the data, as the constant, so
    the column is backquoted."""

    if "pi" not in text:
        return text
    names = _data_column_names(data)
    return _quote_pi(text) if names is None or "pi" in names else text


def _formula_response_spec(formula: str, data: Any = None) -> _SurvResponseSpec:
    """The ``Surv(...)`` or ``Surv2(...)`` response of *formula*. Without *data* the name
    ``pi`` is read as a column (see :func:`_bind_pi`)."""

    return _parse_formula_response(_bind_pi(formula, data))


@lru_cache(maxsize=512)
def _parse_formula_response(formula: str) -> _SurvResponseSpec:
    lhs, sep, _rhs = formula.partition("~")
    if not sep:
        raise ValueError("formula must contain '~'")

    lhs = lhs.strip()
    if not (lhs.startswith(_SURV_CALLS) and lhs.endswith(")")):
        if _stored_response_name(formula) is not None:
            return _stored_response_spec(formula)
        raise ValueError("formula response must be Surv(...)")
    response_inner = lhs.partition("(")[2][:-1]
    if lhs.startswith(_SURV2_CALLS):
        return _timeline_response_spec(response_inner)

    columns: list[str] = []
    surv_type: str | None = None
    origin = 0.0
    has_origin = False
    arguments: list[str] = []
    named_arguments: dict[str, str] = {}
    for part in _formula_response_parts(response_inner):
        option_spec = _formula_named_option(part)
        if option_spec is not None:
            option, value = option_spec
            if option == "type":
                if surv_type is not None:
                    raise ValueError("formula Surv(...) contains multiple type= arguments")
                surv_type = _parse_formula_type_option(value)
            elif option == "origin":
                if has_origin:
                    raise ValueError("formula Surv(...) contains multiple origin= arguments")
                origin = _parse_formula_origin_option(value)
                has_origin = True
            elif (argument_name := _formula_response_argument_name(option)) is not None:
                if argument_name in named_arguments:
                    raise ValueError(
                        f"formula Surv(...) contains multiple {argument_name}= arguments"
                    )
                named_arguments[argument_name] = value
                _append_unique(columns, _response_arg_columns(value))
            else:
                raise ValueError(
                    "formula Surv(...) supports only named time=, time2=, event=, type=, "
                    "and origin= arguments"
                )
            continue
        arguments.append(part)
        _append_unique(columns, _response_arg_columns(part))

    if named_arguments:
        arguments = _match_response_arguments(arguments, named_arguments)
    if len(arguments) not in {1, 2, 3}:
        raise ValueError("Surv(...) formula response must have 1, 2, or 3 column arguments")
    return _SurvResponseSpec(
        arguments=tuple(arguments),
        columns=tuple(columns),
        type=surv_type,
        origin=origin,
    )


@lru_cache(maxsize=512)
def _stored_response_name(formula: str) -> str | None:
    """The variable a left-hand side that is a bare (or backquoted, or parenthesized)
    name reads, the only left-hand side whose kind the data decides; else ``None``."""

    lhs = formula.partition("~")[0].strip()
    if not lhs or lhs.startswith(_SURV_CALLS):
        return None
    try:
        tree = _parse_expression(lhs)
    except ValueError:
        return None
    return str(tree.value) if tree.kind == "column" else None


@lru_cache(maxsize=512)
def _stored_response_spec(formula: str, timeline: bool = False) -> _SurvResponseSpec:
    """The response spec of a bare-name left-hand side that holds a ``Surv`` (or, with
    *timeline*, a ``Surv2``) object."""

    name = _stored_response_name(formula)
    if name is None:
        raise ValueError("formula response must be Surv(...)")
    lhs = formula.partition("~")[0].strip()
    return _SurvResponseSpec(
        arguments=(lhs,), columns=(name,), type=None, timeline=timeline, stored=True
    )


def _data_response_spec(formula: str, data: Any) -> _SurvResponseSpec | None:
    """:func:`_response_spec`, except that a bare-name left-hand side whose value in
    *data* is a ``Surv`` or ``Surv2`` object gives the stored response spec.

    Only the callers that choose between a survival and a numeric response (model
    frames, timeline data, concordance, survSplit) need it; the formula alone decides
    every other left-hand side.
    """

    formula = _bind_pi(formula, data)
    spec = _parse_response(formula)
    name = _stored_response_name(formula)
    if name is None or data is None:
        return spec
    try:
        value = _column_source(data, name)
    except (KeyError, TypeError, ValueError):
        return spec
    if isinstance(value, Surv2):
        return _stored_response_spec(formula, True)
    if isinstance(value, Surv):
        return _stored_response_spec(formula)
    return spec


def _timeline_response_spec(inner: str) -> _SurvResponseSpec:
    """A ``Surv2(time, event, repeated = FALSE)`` response (R/Surv2.R), its arguments
    matched as R matches them: by name, then the rest by position."""

    formals = ("time", "event", "repeated")
    named: dict[str, str] = {}
    positional: list[str] = []
    for part in _formula_response_parts(inner):
        option = _formula_named_option(part)
        if option is None:
            positional.append(part)
            continue
        name, value = option
        if name not in formals:
            raise ValueError(f"unused argument ({name} = {value}) in Surv2(...)")
        if name in named:
            raise ValueError(f"formula Surv2(...) contains multiple {name}= arguments")
        named[name] = value
    unmatched = [name for name in formals if name not in named]
    if len(positional) > len(unmatched):
        raise ValueError("unused argument in Surv2(...)")
    named.update(zip(unmatched, positional, strict=False))
    if "time" not in named:
        raise ValueError("must have a time argument")
    if "event" not in named:
        raise ValueError("must have an event argument")
    repeated: Any = False
    if "repeated" in named:
        repeated = _parse_formula_literal(named["repeated"])
        if not (isinstance(repeated, bool) or repeated == "first"):
            raise ValueError("invalid value for repeated option")
    arguments = (named["time"], named["event"])
    columns: list[str] = []
    for argument in arguments:
        _append_unique(columns, _response_arg_columns(argument))
    return _SurvResponseSpec(
        arguments=arguments,
        columns=tuple(columns),
        type=None,
        timeline=True,
        repeated=repeated,
    )


def _response_spec(formula: str, data: Any = None) -> _SurvResponseSpec | None:
    """The left-hand side of any survival formula.

    ``Surv(...)`` and ``Surv2(...)`` responses are those of :func:`_formula_response_spec`; an
    empty left-hand side (``~ sex``) gives ``None`` and a plain expression (``time ~ 1``,
    ``stop / 365.25 ~ surgery``) a numeric response spec with ``surv=False``.
    """

    return _parse_response(_bind_pi(formula, data))


@lru_cache(maxsize=512)
def _parse_response(formula: str) -> _SurvResponseSpec | None:
    lhs, sep, _rhs = formula.partition("~")
    if not sep:
        raise ValueError("formula must contain '~'")
    lhs = lhs.strip()
    if not lhs:
        return None
    if lhs.startswith(_SURV_CALLS) and lhs.endswith(")"):
        return _parse_formula_response(formula)
    return _SurvResponseSpec(
        arguments=(lhs,),
        columns=tuple(_response_arg_columns(lhs)),
        type=None,
        origin=0.0,
        surv=False,
    )


class _FormulaRows(dict[str, Any]):
    """``data[rows, ]`` restricted to a formula's variables (see :func:`_formula_data_rows`).

    Like R's data frame it keeps its row count without any column, as for ``~ 1``.
    """

    __slots__ = ("nrow", "strata_cache", "response_cache", "variable_cache", "row_names")

    def __init__(
        self, columns: dict[str, Any], nrow: int, row_names: Sequence[str] | None = None
    ) -> None:
        super().__init__(columns)
        self.nrow = nrow
        self.strata_cache: dict[_StrataSpec, StrataFactor] = {}
        self.response_cache: tuple[_SurvResponseSpec, Surv] | None = None
        self.variable_cache: dict[_CovariateTerm, list[Any]] = {}
        self.row_names: tuple[str, ...] | None = None if row_names is None else tuple(row_names)


def _prepare_formula_inputs(data: Any, **row_aligned: Any) -> tuple[Any, dict[str, Any]]:
    """Read one-shot iterator columns and arguments into lists, once per call.

    An iterator passed as both a column and an argument is read once and shared.
    Reusable inputs keep their storage, row rules and metadata.
    """

    read: dict[int, Any] = {}

    def owned(value: Any, name: str) -> Any:
        if not isinstance(value, Iterator):
            return value
        key = id(value)
        if key not in read:
            read[key] = _rows_of(value, _coerce_array_like(value, name))
        return read[key]

    sources = data if isinstance(data, Mapping) else {}
    replacements = {
        name: owned(value, str(name))
        for name, value in sources.items()
        if isinstance(value, Iterator)
    }
    if replacements:
        columns = dict(sources)
        columns.update(replacements)
        prepared: Any
        if isinstance(data, _FormulaRows):
            prepared = _FormulaRows(columns, data.nrow, data.row_names)
        else:
            prepared = columns
        if isinstance(prepared, _FormulaRows):
            prepared.response_cache = getattr(data, "response_cache", None)
            prepared.strata_cache = dict(getattr(data, "strata_cache", {}))
            prepared.variable_cache = dict(getattr(data, "variable_cache", {}))
        data = prepared
    return data, {name: owned(value, name) for name, value in row_aligned.items()}


def _data_row_labels(data: Any, n: int) -> tuple[str, ...] | None:
    """Explicit R row names or a valid data-frame index; None means automatic names."""
    labels = getattr(data, "row_names", None)
    if labels is not None:
        return tuple(labels)
    index = None if isinstance(data, Mapping) else getattr(data, "index", None)
    if (
        index is None
        or callable(index)
        or (type(index).__name__ == "RangeIndex" and index.start == 0 and index.step == 1)
    ):
        return None
    kind = type(index).__name__
    if kind in {"Index", "RangeIndex"}:
        dtype = getattr(index, "dtype", None)
        if isinstance(dtype, np.dtype) and dtype.kind in "iu":
            # An integer label is never missing, and str() is its as.character, one to one,
            # so the index's own uniqueness check stands for the labels'.
            if len(index) != n or not index.is_unique:
                return None
            return tuple(map(str, index.tolist()))
        if kind == "Index":
            values = index.tolist()
            if values and set(map(type, values)) == {str}:
                # Plain strings are their own as.character and are never missing.
                return tuple(values) if len(values) == n and len(set(values)) == n else None
    labels = tuple(_as_character(value) for value in index)
    if len(labels) == n and len(set(labels)) == n and not any(map(_is_missing_value, index)):
        return labels
    return None


def _data_row_count(
    data: Any, formula: str | None = None, terms: _FormulaTerms | None = None
) -> int:
    """Rows from the response/formula variables, or the data's explicit rows."""

    if isinstance(data, _FormulaRows):
        return data.nrow
    spec = None if formula is None else _response_spec(formula, data)
    names = (
        spec.columns
        if spec is not None and spec.columns
        else _formula_columns(formula, data, terms)
        if formula is not None
        else _data_column_names(data)
    )
    if names:
        name = str(names[0])
        source = _column_source(data, name)
        if isinstance(source, np.ndarray) and source.ndim >= 1:
            return len(source)
        return _column_length(source, name, _coerce_array_like)
    if formula is not None and isinstance(data, Mapping):
        return 0
    try:
        return len(data)
    except TypeError as exc:
        raise ValueError("data must have at least one column") from exc


def _formula_input_row_count(
    data: Any, formula: str, row_aligned: Mapping[str, Any], terms: _FormulaTerms | None = None
) -> int:
    """Evaluated variables/extras supply rows before a variable-free frame's count."""

    spec = _response_spec(formula, data)
    if (spec is not None and spec.columns) or _formula_columns(formula, data, terms):
        return _data_row_count(data, formula, terms)
    for name, values in row_aligned.items():
        if values is not None:
            source = _column_source(data, values) if isinstance(values, str) else values
            return _column_length(source, name, _coerce_array_like)
    return _data_row_count(data, formula, terms)


def _covariate_factors(term: _CovariateSpec) -> tuple[_CovariateTerm, ...]:
    if isinstance(term, _InteractionTerm):
        return term.factors
    return (term,)


def _covariate_columns(terms: Iterable[_CovariateSpec]) -> list[str]:
    columns: list[str] = []
    for term in terms:
        for factor in _covariate_factors(term):
            _append_unique(columns, _covariate_term_columns(factor))
    return columns


def _raw_columns(terms: Iterable[_CovariateSpec]) -> list[str]:
    """The data columns that the missing-value scan reads as stored: those of
    :func:`_covariate_columns`, except a penalty call's expression arguments, which the
    scan reads as the evaluated variables they are (R's model frame holds the penalty
    matrix, not its sources)."""

    columns: list[str] = []
    for term in terms:
        for factor in _covariate_factors(term):
            if factor.call is not None and factor.call.split("(", 1)[0] in PENALTY_FUNCTIONS:
                expressions = _penalty_expressions(factor.call)
                _append_unique(
                    columns,
                    [
                        name
                        for name in _penalty_arguments(factor.call)[0]
                        if name not in expressions
                    ],
                )
            else:
                _append_unique(columns, _covariate_term_columns(factor))
    return columns


def _offset_columns(terms: Sequence[_CovariateTerm]) -> list[str]:
    columns: list[str] = []
    for term in terms:
        _append_unique(columns, _covariate_term_columns(term))
    return columns


def _is_formula_arithmetic_expression(expression: str) -> bool:
    stripped_expression = _strip_outer_formula_parentheses(expression)
    return (
        stripped_expression.startswith(("+", "-"))
        or _find_top_level_arithmetic_operator(expression, {"+", "-"}) is not None
        or _find_top_level_arithmetic_operator(expression, {"*", "/"}) is not None
        or _find_top_level_power_operator(expression) is not None
    )


def _arithmetic_expression_columns(expression: str) -> list[str]:
    return list(_parse_expression(expression).columns)


def _expression_columns(expression: str) -> list[str]:
    """The data dependencies of the same cached tree used during evaluation."""
    return list(_parse_expression(expression).columns)


_NUMERIC_CALLS = ("log", "sqrt", "exp", "I", "identity", "as.numeric")


def _r_literal(text: str) -> Any:
    """R's constant *text* (a quoted string, ``TRUE``/``FALSE``, ``Inf`` or a number, as
    a double), or ``None`` when *text* is not one."""

    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    if text in {"TRUE", "FALSE"}:
        return text == "TRUE"
    if text == "Inf":
        return math.inf
    number = text.removesuffix("L")
    if not number or not (number[0].isdigit() or number[0] == ".") or "_" in number:
        return None
    try:
        return float(number)
    except ValueError:
        return None


def _r_divide(numerator: float, denominator: float) -> float:
    """R's ``numerator / denominator`` (IEEE): ``±Inf`` over zero, NaN for ``0/0``."""

    try:
        return numerator / denominator
    except ZeroDivisionError:
        if math.isnan(numerator):
            return numerator
        if numerator == 0.0:
            return math.nan
        return math.copysign(math.inf, numerator) * math.copysign(1.0, denominator)


def _r_pow(base: float, exponent: float) -> float:
    """R's ``base ^ exponent`` (``R_pow``): NaN for a negative base with a fractional
    exponent, ``Inf`` for zero to a negative power, ``±Inf`` on overflow."""

    try:
        return math.pow(base, exponent)
    except OverflowError:
        return -math.inf if base < 0.0 and exponent % 2.0 == 1.0 else math.inf
    except ValueError:
        return math.inf if base == 0.0 else math.nan


def _arithmetic_expression_values(data: Any, expression: str, n: int) -> list[float]:
    values = _expression_values(data, expression, n)
    return _numeric_column(expression, values, n)


def _numeric_column(expression: str, values: list[Any], n: int) -> list[float]:
    """The column *values* an arithmetic *expression* reads, as numbers."""
    if len(values) != n:
        raise ValueError("formula columns must have the same length as the Surv response")
    try:
        return _floats_or_nan(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"I() formula term {expression!r} requires numeric values") from exc


def _expression_values(data: Any, expression: str, n: int) -> _ExpressionVector:
    """R vector values and their declared type, evaluated without arbitrary code."""
    return _evaluate_expression(
        _parse_expression(expression),
        n,
        lambda name: _column_source(data, name),
        _apply_numeric_transform,
        _compare_response_values,
        _r_divide,
        _r_pow,
    )


def _literal_vector(expression: str) -> list[Any]:
    """The R vector *expression* writes with literals only.

    Constants (numbers, strings, ``TRUE``/``FALSE``/``T``/``F``, ``Inf``, ``pi``; ``NULL``
    is empty), ``c(...)``, ``from:to``, ``seq(...)``, ``seq_len(n)`` and ``+ - * / ^`` of
    those, the shorter operand recycled as R does.  Computed numbers are doubles.
    """

    text = _strip_outer_formula_parentheses(expression)
    literal = _r_literal(text)
    if literal is not None:
        return [literal]
    if text in {"T", "F"}:
        return [text == "T"]
    if text == "pi":
        return [math.pi]
    if text == "NULL":
        return []
    for operators in ({"+", "-"}, {"*", "/"}):
        split = _find_top_level_arithmetic_operator(text, operators, quotes=True)
        if split is not None:
            left, operator, right = split
            return _vector_arithmetic(_literal_vector(left), operator, _literal_vector(right))
    colons = [idx for idx, char in _top_level(text) if char == ":"]
    if colons:
        return _r_colon(
            _literal_vector(text[: colons[-1]]), _literal_vector(text[colons[-1] + 1 :])
        )
    if text.startswith(("-", "+")):
        sign = -1.0 if text[0] == "-" else 1.0
        return _vector_arithmetic([sign], "*", _literal_vector(text[1:]))
    split = _find_top_level_power_operator(text, quotes=True)
    if split is not None:
        return _vector_arithmetic(_literal_vector(split[0]), "^", _literal_vector(split[2]))
    function, opening, inner = text.partition("(")
    if opening and text.endswith(")"):
        arguments = _formula_response_parts(inner[:-1])
        if function == "c":
            values: list[Any] = []
            for argument in arguments:
                named = _formula_named_option(argument)
                values.extend(_literal_vector(argument if named is None else named[1]))
            return values
        if function == "seq":
            return _r_seq(arguments)
        if function == "seq_len" and len(arguments) == 1:
            return _seq_len(_numeric_scalar(_literal_vector(arguments[0]), "length.out"))
    raise ValueError(f"unsupported formula vector expression: {expression.strip()}")


def _numeric_vector(values: Sequence[Any]) -> list[float]:
    """``as.numeric`` of literal values: ``TRUE`` counts one; strings are an error."""

    if any(isinstance(value, str) for value in values):
        raise ValueError("non-numeric argument to a formula vector expression")
    return [float(value) for value in values]


def _numeric_scalar(values: Sequence[Any], name: str) -> float:
    if len(values) != 1:
        raise ValueError(f"'{name}' must be of length 1")
    return _numeric_vector(values)[0]


_VECTOR_OPERATORS = {"+": add, "-": sub, "*": mul, "/": _r_divide, "^": _r_pow}


def _vector_arithmetic(left: Sequence[Any], operator: str, right: Sequence[Any]) -> list[float]:
    """R's elementwise arithmetic, the shorter operand recycled."""

    x, y = _numeric_vector(left), _numeric_vector(right)
    if not x or not y:
        return []
    function = _VECTOR_OPERATORS[operator]
    return [function(x[i % len(x)], y[i % len(y)]) for i in range(max(len(x), len(y)))]


_FLT_EPSILON = 2.0**-23


def _r_colon(start: Sequence[Any], end: Sequence[Any]) -> list[float]:
    """R's ``from:to`` (seq.c's ``seq_colon``): steps of one from the first element of
    ``from`` towards ``to``, ``|to - from| + 1 + FLT_EPSILON`` of them truncated."""

    if not start or not end:
        raise ValueError("argument of length 0")
    first, last = _numeric_vector(start[:1])[0], _numeric_vector(end[:1])[0]
    if not (math.isfinite(first) and math.isfinite(last)):
        raise ValueError("NA/NaN argument")
    step = 1.0 if first <= last else -1.0
    return [first + step * k for k in range(int(abs(last - first) + 1 + _FLT_EPSILON))]


def _seq_len(count: float) -> list[float]:
    """R's ``seq_len(count)``."""

    return [float(k) for k in range(1, int(count) + 1)]


def _seq_length(start: float, stop: float, count: int) -> list[float]:
    """R's ``seq(from, to, length.out = count)``: ``from + i * by`` inside, ``to`` last."""

    if count <= 2:
        return [start, stop][:count]
    by = (stop - start) / (count - 1)
    return [start, *(start + i * by for i in range(1, count - 1)), stop]


_SEQ_FORMALS = ("from", "to", "by", "length.out", "along.with")


def _r_seq(arguments: Sequence[str]) -> list[float]:
    """R's ``seq.default`` of literal arguments."""

    extra: list[str] = []
    matched = _match_arguments("seq", arguments, _SEQ_FORMALS, dots=extra)
    given = {name: _literal_vector(value) for name, value in matched.items()}
    if extra:
        names = ", ".join(f"'{name}'" for name in extra)
        plural = "s" if len(extra) > 1 else ""
        _warn_outside_package(f"extra argument{plural} {names} will be disregarded")
    elif set(given) == {"from"}:
        only = given["from"]
        if len(only) != 1:
            return _seq_len(len(only))
        if not math.isfinite(_numeric_scalar(only, "from")):
            raise ValueError("'from' must be a finite number")
        return _r_colon([1.0], only)
    length: float | None = None
    if "along.with" in given:
        length = float(len(given["along.with"]))
    elif "length.out" in given:
        length = float(math.ceil(_numeric_vector(given["length.out"][:1])[0]))
    ends: dict[str, float] = {}
    for name in ("from", "to"):
        if name in given:
            value = _numeric_scalar(given[name], name)
            if not math.isfinite(value):
                raise ValueError(f"'{name}' must be a finite number")
            ends[name] = value
    by = _numeric_scalar(given["by"], "by") if "by" in given else None
    if length is None:
        start, stop = ends.get("from", 1.0), ends.get("to", 1.0)
        if by is None:
            return _r_colon([start], [stop])
        delta = stop - start
        if delta == 0.0 and stop == 0.0:
            return [stop]
        steps = _r_divide(delta, by)
        if not math.isfinite(steps):
            if by == 0.0 and delta == 0.0:
                return [start]
            raise ValueError("invalid '(to - from)/by'")
        if steps < 0.0:
            raise ValueError("wrong sign in 'by' argument")
        if abs(delta) / max(abs(stop), abs(start)) < 100 * sys.float_info.epsilon:
            return [start]
        values = [start + k * by for k in range(int(steps + 1e-10) + 1)]
        return [min(value, stop) if by > 0 else max(value, stop) for value in values]
    if not math.isfinite(length) or length < 0:
        raise ValueError("'length.out' must be a non-negative number")
    count = int(length)
    if count == 0:
        return []
    if not ends and by is None:
        return _seq_len(count)
    if by is None:
        start = ends.get("from", ends.get("to", 1.0) - (count - 1))
        stop = ends.get("to", start + (count - 1))
        return [start] * count if start == stop else _seq_length(start, stop, count)
    if "to" not in ends:
        start = ends.get("from", 1.0)
        return [start + k * by for k in range(count)]
    if "from" not in ends:
        return [ends["to"] - k * by for k in range(count - 1, -1, -1)]
    raise ValueError("too many arguments")


def _match_arguments(
    function: str,
    arguments: Sequence[str],
    formals: Sequence[str],
    *,
    dots: list[str] | None = None,
) -> dict[str, str]:
    """R's matching of the *arguments* of a call to *function*'s *formals*.

    Names match exactly, then as the unique prefix of a formal; the unnamed arguments
    fill the remaining formals in order.  An argument that matches no formal goes to
    *dots* when the function has R's ``...`` (its name, empty when unnamed), and is an
    error (R's ``unused argument``) otherwise.
    """

    matched: dict[str, str] = {}
    partial: list[tuple[str, str]] = []
    positional: list[str] = []
    for argument in arguments:
        named = _formula_named_option(argument)
        if named is None:
            positional.append(argument)
        elif named[0] in formals:
            if named[0] in matched:
                raise ValueError(
                    f'{function}(): formal argument "{named[0]}" matched by multiple actual '
                    "arguments"
                )
            matched[named[0]] = named[1]
        else:
            partial.append(named)
    exact = set(matched)
    for name, value in partial:
        candidates = [
            formal for formal in formals if formal.startswith(name) and formal not in exact
        ]
        if not candidates:
            if dots is None:
                raise ValueError(f"{function}(): unused argument ({name} = {value})")
            dots.append(name)
            continue
        if len(candidates) > 1:
            raise ValueError(f"{function}(): argument {name} matches multiple formal arguments")
        if candidates[0] in matched:
            raise ValueError(
                f'{function}(): formal argument "{candidates[0]}" matched by multiple actual '
                "arguments"
            )
        matched[candidates[0]] = value
    remaining = [formal for formal in formals if formal not in matched]
    if len(positional) > len(remaining):
        if dots is None:
            raise ValueError(f"{function}(): unused argument ({positional[len(remaining)]})")
        dots.extend("" for _ in positional[len(remaining) :])
    matched.update(zip(remaining, positional, strict=False))
    return matched


def _covariate_term_columns(term: _CovariateTerm) -> list[str]:
    if term.strata:
        return list(term.strata.columns)
    if term.call is not None and term.call.split("(", 1)[0] in PENALTY_FUNCTIONS:
        expressions = _penalty_expressions(term.call)
        return list(
            dict.fromkeys(
                column
                for name in _penalty_arguments(term.call)[0]
                for column in (
                    _expression_columns(expressions[name].arithmetic or "")
                    if name in expressions
                    else [name]
                )
            )
        )
    if term.call is not None and call_function(term.call) in BASIS_FUNCTIONS:
        return _expression_columns(basis_arguments(term.call)[0])
    if term.arithmetic is not None:
        return _expression_columns(term.arithmetic)
    return [term.column]


def _formula_rhs_terms(formula: str, data: Any, *, special_cluster: bool = True) -> _FormulaTerms:
    """The terms of *formula*'s right-hand side, a ``.`` standing for the other columns
    of *data*."""

    spec = _response_spec(formula, data)
    _lhs, _sep, rhs = formula.partition("~")
    return _split_terms(
        _bind_pi(rhs, data),
        _dot_terms(data, [] if spec is None else list(spec.columns)),
        special_cluster=special_cluster,
    )


def _formula_columns(formula: str, data: Any, terms: _FormulaTerms | None = None) -> list[str]:
    spec = _response_spec(formula, data)
    if terms is None:
        terms = _formula_rhs_terms(formula, data)
    columns = (
        ([] if spec is None else list(spec.columns))
        + _covariate_columns(terms.variables)
        + _covariate_columns(terms.covariates)
        + terms.strata
        + _offset_columns(terms.offsets)
        + terms.clusters
    )
    return list(dict.fromkeys(columns))


def _selected_row_names(
    labels: tuple[str, ...] | None, rows: Sequence[int], index: np.ndarray
) -> tuple[str, ...]:
    """The row names of ``data[rows, ]`` (*index* is *rows* as an array): R's
    ``make.unique`` of the selected names, with ``"NA"`` for a missing row."""

    if index.size == 0 or (index[0] >= 0 and bool((np.diff(index) > 0).all())):
        # Increasing rows are distinct, and so are their automatic names.
        if labels is None:
            return tuple(map(str, (index + 1).tolist()))
        return tuple(_make_unique(list(map(labels.__getitem__, rows))))
    return tuple(
        _make_unique(
            ["NA" if row < 0 else str(row + 1) if labels is None else labels[row] for row in rows]
        )
    )


def _data_rows(
    data: Any,
    columns: Sequence[str],
    rows: Sequence[int],
    n: int,
    *,
    row_names: bool = True,
    response: bool = True,
) -> _FormulaRows:
    """``data[rows, columns]``, the columns in *data*'s order; factor and ``tcut`` columns
    keep their attributes, and numeric columns stay numpy arrays.

    ``row_names=False`` leaves the rows unnamed and ``response=False`` drops the cached
    response, for a caller that reads neither (the ``tt()`` expansion, whose rows
    outnumber the data's many times over)."""

    index = np.asarray(rows, dtype=np.intp)
    frame = {
        name: _column_rows(_column_source(data, name), name, rows, index, n)
        for name in _data_order(data, columns)
    }
    selected = _FormulaRows(
        frame,
        len(rows),
        _selected_row_names(_data_row_labels(data, n), rows, index) if row_names else None,
    )
    if isinstance(data, _FormulaRows):
        selected.strata_cache = {
            spec: _strata_rows(factor, rows)
            for spec, factor in data.strata_cache.items()
            if set(spec.columns) <= frame.keys()
        }
        cached = getattr(data, "response_cache", None) if response else None
        if cached is not None and set(cached[0].columns) <= frame.keys():
            selected.response_cache = (cached[0], _subset_surv(cached[1], list(rows)))
        missing_rows = bool(np.any(index < 0))
        selected.variable_cache = {
            term: values.take(rows)
            if isinstance(values, _ExpressionVector)
            else (
                [_NA_REAL if row < 0 else values[row] for row in rows]
                if missing_rows
                else list(map(values.__getitem__, rows))
            )
            for term, values in getattr(data, "variable_cache", {}).items()
            if set(_covariate_term_columns(term)) <= frame.keys()
        }
    return selected


def _data_order(data: Any, columns: Sequence[str]) -> list[str]:
    """*columns* in *data*'s column order."""

    names = _data_column_names(data)
    if names is None:
        return list(columns)
    used = set(columns)
    return [name for name in names if name in used]


def _column_rows(source: Any, name: str, rows: Sequence[int], index: np.ndarray, n: int) -> Any:
    """``source[rows]`` of the data column *name* (*index* is *rows* as an array)."""

    if isinstance(source, Surv | Surv2):
        if len(source) != n:
            raise ValueError(f"variable lengths differ (found for '{name}')")
        return _subset_surv(source, list(rows))
    array = _numeric_ndarray(source)
    if array is None:
        array = _numeric_ndarray(source, ndim=2)
    if array is not None:
        if len(array) != n:
            raise ValueError(f"variable lengths differ (found for '{name}')")
        missing = index < 0
        if missing.any():
            if array.dtype.kind == "b":
                return _expression_source(source, name).take(rows)
            selected = np.full((len(index), *array.shape[1:]), np.nan)
            selected[~missing] = array[index[~missing]]
            return selected
        return array[index]
    values = _coerce_array_like(source, name)
    if len(values) != n:
        raise ValueError(f"variable lengths differ (found for '{name}')")
    if isinstance(source, _core.TcutResult) or (values and isinstance(values[0], list | tuple)):
        return _rows_of(source, [None if row < 0 else values[row] for row in rows])
    vector = _expression_source(source, name)
    if vector.kind in {"logical", "factor"} or isinstance(source, _ExpressionVector):
        return vector.take(rows)
    return _rows_of(source, [None if row < 0 else values[row] for row in rows])


def _formula_data_rows(
    formula: str,
    data: Any,
    rows: list[int],
    n: int,
    *,
    row_names: bool = True,
    response: bool = True,
    terms: _FormulaTerms | None = None,
) -> _FormulaRows:
    """``data[rows, ]`` restricted to the variables *formula* uses.

    R's ``model.frame`` evaluates only the formula's variables, so ``subset`` and
    ``na.action`` never copy the other columns of *data* (nor require them to be
    row-aligned).  The columns keep *data*'s order, so a ``.`` expands to the same
    terms afterwards.  ``row_names`` and ``response`` are :func:`_data_rows`'s.
    """

    return _data_rows(
        data,
        _formula_columns(formula, data, terms),
        rows,
        n,
        row_names=row_names,
        response=response,
    )


def _subset_formula_inputs(
    formula: str,
    data: Any,
    subset: Any,
    terms: _FormulaTerms | None = None,
    /,
    **row_aligned: Any,
) -> tuple[_FormulaRows, dict[str, Any]]:
    data, row_aligned = _prepare_formula_inputs(data, subset=subset, **row_aligned)
    subset = row_aligned.pop("subset")
    if terms is None:
        terms = _formula_rhs_terms(formula, data)
    n = _formula_input_row_count(data, formula, row_aligned, terms)
    data = _with_response_cache(data, _response_spec(formula, data), n)
    data = _with_strata_cache(data, _strata_specs(terms), n)
    data = _with_evaluated_variables(data, _frame_variables(terms), n)
    indices = _subset_indices(subset, n)
    filtered = {
        name: _subset_optional_sequence(values, indices, name)
        for name, values in row_aligned.items()
    }
    return _formula_data_rows(formula, data, indices, n, terms=terms), filtered


def _with_response_cache(data: Any, spec: _SurvResponseSpec | None, n: int) -> Any:
    """Evaluate Surv before subset/na.action, then carry its normalized rows forward."""

    if spec is None or not spec.surv or spec.timeline or spec.stored:
        return data
    response = _surv_from_spec(data, spec)
    if not isinstance(data, _FormulaRows):
        data = _FormulaRows(
            {name: _column_source(data, name) for name in _data_column_names(data) or ()},
            n,
            _data_row_labels(data, n),
        )
    data.response_cache = (spec, response)
    return data


def _response_variables(spec: _SurvResponseSpec | None) -> list[_CovariateTerm]:
    """The arithmetic arguments of the response, as the variables ``na.action`` evaluates.

    ``is.na(Surv(...))`` is true where one of them is NaN (``Surv((time * z) / z,
    status)`` at ``z = 0``).  An interval-censored response is left to ``is.na(Surv)``,
    which reads a missing endpoint as a censoring code.
    """

    if spec is None or spec.type in {"interval", "interval2"}:
        return []
    arguments = []
    pending = list(spec.arguments)
    while pending:
        argument = _unwrap_response_identity(pending.pop())
        bound = _response_bind_arguments(argument)
        if bound is None:
            arguments.append(argument)
        else:
            pending.extend(bound)
    return [
        _CovariateTerm(argument, arithmetic=argument)
        for argument in arguments
        if _is_formula_arithmetic_expression(argument)
    ]


def _frame_variables(terms: _FormulaTerms) -> list[_CovariateTerm]:
    return [
        *terms.variables,
        *(item.term for item in terms.model_terms if isinstance(item, _ModelClusterTerm)),
        *(factor for term in terms.covariates for factor in _covariate_factors(term)),
        *terms.offsets,
    ]


def _evaluated_variable(term: _CovariateTerm) -> _CovariateTerm:
    if term.special in {"offset", "cluster"}:
        term = replace(term, special=None)
    if term.arithmetic is not None and term.call is not None:
        # Cache the argument, not the basis or penalty matrix. Its rows must survive
        # subset and omission, including expressions such as scale(x) and NA^0.
        function = call_function(term.call)
        if function in BASIS_FUNCTIONS:
            return replace(term, call=None, categorical=False)
        if function in PENALTY_FUNCTIONS:
            names = _penalty_arguments(term.call)[0]
            expressions = _penalty_expressions(term.call)
            if len(names) == 1 and names[0] in expressions:
                return expressions[names[0]]
    return term


def _with_penalty_expressions(variables: Iterable[_CovariateTerm]) -> Iterator[_CovariateTerm]:
    """*variables*, each penalty call preceded by its expression arguments, which the
    model frame evaluates like any transformed variable."""

    for term in variables:
        if term.call is not None and term.call.split("(", 1)[0] in PENALTY_FUNCTIONS:
            yield from _penalty_expressions(term.call).values()
        yield term


def _evaluated_variables(variables: Iterable[_CovariateTerm]) -> list[_CovariateTerm]:
    return list(
        dict.fromkeys(
            term
            for term in map(_evaluated_variable, _with_penalty_expressions(variables))
            if term.strata is None
            and (
                _is_cut_call(term.call)
                or term.call is None
                and (
                    term.arithmetic is not None
                    or term.transform not in {None, "tt"}
                    or term.categorical_wrapper is not None
                )
            )
        )
    )


def _with_evaluated_variables(data: Any, variables: Iterable[_CovariateTerm], n: int) -> Any:
    """Evaluate transforms once before subset/NA removal, then carry their rows."""
    variables = _evaluated_variables(variables)
    if not variables:
        return data
    if not isinstance(data, _FormulaRows):
        data = _FormulaRows(
            {name: _column_source(data, name) for name in _data_column_names(data) or ()},
            n,
            _data_row_labels(data, n),
        )
    cache = getattr(data, "variable_cache", None)
    if cache is None:
        cache = data.variable_cache = {}
    for term in variables:
        if term not in cache:
            cache[term] = _term_values(data, term, n)
    return data


def _apply_formula_na_action(
    formula: str,
    data: Any,
    na_action: str | None,
    terms: _FormulaTerms | None = None,
    /,
    **row_aligned: Any,
) -> tuple[Any, dict[str, Any], list[int]]:
    """``na.action`` on the formula's variables and the row-aligned arguments together:
    the data and arguments at the kept rows, and the 0-based rows it removed.

    A survival response is evaluated once before omission. Its normalized columns
    determine missingness, including invalid statuses and unused interval endpoints.
    """

    data, row_aligned = _prepare_formula_inputs(data, **row_aligned)
    action = _normalize_na_action(na_action)
    if terms is None:
        terms = _formula_rhs_terms(formula, data)
    n = _formula_input_row_count(data, formula, row_aligned, terms)
    response_spec = _response_spec(formula, data)
    data = _with_response_cache(data, response_spec, n)
    data = _with_strata_cache(data, _strata_specs(terms), n)
    data = _with_evaluated_variables(data, _frame_variables(terms), n)
    if action == "pass":
        return data, row_aligned, []

    normalized = response_spec is not None and response_spec.surv and not response_spec.timeline
    variables = [
        *([] if normalized else _response_variables(response_spec)),
        *_frame_variables(terms),
    ]
    columns = (
        list(dict.fromkeys(_covariate_columns(variables) + terms.clusters))
        if normalized
        else _formula_columns(formula, data, terms)
    )
    required: set[str] = set()
    if response_spec is not None and not normalized:
        required.update(
            set(response_spec.columns) - set(_covariate_columns(_response_variables(response_spec)))
        )
    missing = _formula_missing_rows(data, columns, variables, n, required=required)
    if normalized and response_spec is not None:
        flags = _missing_rows(_surv_from_spec(data, response_spec))[:n]
        missing.update(np.flatnonzero(flags).tolist())
    missing.update(
        _missing_row_indices(
            [(name, values) for name, values in row_aligned.items() if values is not None],
            n,
        )
    )
    keep = _keep_rows_after_na_action(missing, n, action, "formula data")
    if keep is None:
        return data, row_aligned, []
    filtered = {
        name: _subset_optional_sequence(values, keep, name) for name, values in row_aligned.items()
    }
    return _formula_data_rows(formula, data, keep, n, terms=terms), filtered, sorted(missing)


def _formula_missing_rows(
    data: Any,
    columns: Sequence[str],
    variables: Iterable[_CovariateTerm],
    n: int,
    *,
    required: Iterable[str] = (),
) -> set[int]:
    """Scan evaluated formula variables for model-frame missingness.

    ``strata(x, na.group=TRUE)`` keeps a missing x as a level, unless another
    formula variable or response also reads x. Transformations and cutpoints can
    instead make a stratum missing even when all source columns are present.
    Arithmetic can recover an observed value from a missing source (NA^0), so
    transformed variables replace their raw sources unless another term reads them.
    """

    variables = tuple(variables)
    strata = dict.fromkeys(
        term.strata
        for term in variables
        if term.strata is not None
        and (
            term.strata.na_group
            or any(
                arg.transform is not None or arg.arithmetic is not None or arg.call is not None
                for _name, arg in term.strata.arguments
            )
        )
    )
    raw = set(columns)
    if strata:
        raw.difference_update(column for spec in strata for column in spec.columns)
        raw.update(
            set(_raw_columns([term for term in variables if term.strata not in strata]))
            & set(columns)
        )
        raw.update(required)
    computed = _evaluated_variables(variables)
    if computed:
        raw.difference_update(_covariate_columns(computed))
        keys = set(computed)
        # The strata above are scanned through their values, so only the other
        # variables that are not evaluated read their columns as stored.
        ordinary = [
            term
            for term in variables
            if term.strata not in strata and _evaluated_variable(term) not in keys
        ]
        raw.update(set(_raw_columns(ordinary)) & set(columns))
        raw.update(required)
    sources = [(name, _column_source(data, name)) for name in columns if name in raw]
    sources.extend((_covariate_term_name(term), _term_values(data, term, n)) for term in computed)
    sources.extend((spec.call, _strata_term_values(data, spec)) for spec in strata)
    return _missing_row_indices(sources, n)


def _na_action_record(na_action: str | None, removed: Sequence[int]) -> NaAction | None:
    """R's ``attr(mf, "na.action")`` for the 0-based rows an ``na.action`` removed
    (none, ``NULL`` in R, when it removed nothing)."""

    if not removed:
        return None
    return NaAction(tuple(row + 1 for row in removed), _normalize_na_action(na_action))


def _data_column_names(data: Any) -> list[Any] | None:
    if isinstance(data, Mapping):
        return list(data)
    columns = getattr(data, "columns", None)
    if columns is None:
        return None
    return list(columns)


def _dot_terms(data: Any, response_terms: Sequence[str]) -> list[str] | None:
    names = _data_column_names(data)
    if names is None:
        return None

    excluded = set(response_terms)
    terms: list[str] = []
    unsupported: list[Any] = []
    for name in names:
        if name in excluded:
            continue
        if not isinstance(name, str) or not name:
            unsupported.append(name)
            continue
        terms.append(name)

    if unsupported:
        joined = ", ".join(repr(name) for name in unsupported)
        raise ValueError(f"unsupported formula column name(s): {joined}")
    return terms


def _append_unique(target: list[Any], values: Iterable[Any]) -> None:
    for value in values:
        if value not in target:
            target.append(value)


def _remove_values(target: list[Any], values: list[Any]) -> None:
    remove = set(values)
    target[:] = [value for value in target if value not in remove]


def _unsupported_formula_name(name: str, quoted: bool) -> bool:
    return not quoted and (
        any(token in name for token in "():*/+-^%=<>!&|[]${};")
        or any(char.isspace() for char in name)
    )


def _factor_column_items(term: str) -> tuple[str, list[tuple[str, bool]]] | None:
    for wrapper in ("factor", "as.factor"):
        prefix = f"{wrapper}("
        if term.startswith(prefix) and term.endswith(")"):
            return wrapper, _formula_name_items(term[len(prefix) : -1])
    return None


def _transform_argument(term: str) -> tuple[str, str] | None:
    """``(transform, argument)`` of a ``log``/``sqrt``/``exp``/``I``/``identity``/
    ``as.numeric``/``tt`` term."""

    for wrapper in (*_NUMERIC_CALLS, "tt"):
        prefix = f"{wrapper}("
        if term.startswith(prefix) and term.endswith(")"):
            arguments = _formula_response_parts(term[len(prefix) : -1])
            if len(arguments) != 1:
                if wrapper == "log":
                    return None
                raise ValueError(f"{wrapper}() requires exactly one column")
            return wrapper, arguments[0]
    return None


def _interaction_from_factors(factors: list[_CovariateTerm]) -> _CovariateSpec:
    unique: list[_CovariateTerm] = []
    for factor in factors:
        if factor not in unique:
            unique.append(factor)
    if len(unique) == 1:
        return unique[0]
    return _InteractionTerm(tuple(unique))


def _interaction_from_terms(terms: tuple[_CovariateSpec, ...]) -> _CovariateSpec:
    factors = [factor for term in terms for factor in _covariate_factors(term)]
    return _interaction_from_factors(factors)


def _dot_covariate_terms(dot_terms: Sequence[str] | None) -> list[_CovariateTerm]:
    if dot_terms is None:
        raise ValueError("formula '.' requires named tabular data")
    return [_CovariateTerm(column) for column in dot_terms]


def _parse_covariate_atom(term: str) -> _CovariateTerm:
    if not term:
        raise ValueError("formula interaction terms must not be empty")

    if term.startswith("offset(") and term.endswith(")"):
        return replace(_parse_offset_term(term[7:-1]), special="offset")

    if term.startswith("cluster(") and term.endswith(")"):
        items = _formula_response_parts(term[8:-1])
        if not items:
            raise ValueError("cluster() requires at least one column")
        if len(items) != 1:
            raise ValueError("cluster() requires exactly one column")
        expression = _strip_outer_formula_parentheses(items[0])
        if _is_formula_arithmetic_expression(expression):
            _expression_columns(expression)
            variable = _CovariateTerm(expression, arithmetic=expression)
        else:
            variable = _parse_covariate_atom(expression)
        if variable.special or variable.strata or variable.call or variable.transform == "tt":
            raise ValueError(f"unsupported formula term(s): {term}")
        if not _covariate_term_columns(variable):
            raise ValueError("cluster() requires a data column")
        return replace(variable, special="cluster")

    if term.startswith("strata(") and term.endswith(")"):
        return _strata_covariate(_parse_strata(term))

    factor_items = _factor_column_items(term)
    if factor_items is not None:
        wrapper, column_items = factor_items
        columns = [column for column, _quoted in column_items]
        if len(columns) > 1:
            tree = _parse_expression(term)
            arguments, _dots = _match_call(tree)
            if any(child.columns for name, child in arguments.items() if name != "x"):
                raise ValueError(f"{wrapper}() requires exactly one column")
            return _CovariateTerm(term, arithmetic=term)
        if len(columns) != 1:
            raise ValueError(f"{wrapper}() requires exactly one column")
        if any(_unsupported_formula_name(column, quoted) for column, quoted in column_items):
            _expression_columns(term)
            return _CovariateTerm(term, arithmetic=term)
        return _CovariateTerm(
            columns[0],
            categorical=True,
            categorical_wrapper=wrapper,
        )

    transform_argument = _transform_argument(term)
    if transform_argument is not None:
        transform, argument = transform_argument
        tree = _parse_expression(argument)
        if tree.kind == "column":
            return _CovariateTerm(tree.value, transform=transform)
        if transform == "tt":
            raise ValueError(f"unsupported formula term(s): {argument}")
        return _CovariateTerm(argument, transform=transform, arithmetic=argument)

    call_term = _parse_call_term(term)
    if call_term is not None:
        return call_term

    term_name, quoted = _formula_name(term)
    if _unsupported_formula_name(term_name, quoted):
        try:
            tree = _parse_expression(term)
        except ValueError as exc:
            raise ValueError(f"unsupported formula term(s): {term_name}") from exc
        if (
            (tree.kind == "binary" and tree.value in {"&", "|", "==", "!=", "<", "<=", ">", ">="})
            or (tree.kind == "unary" and tree.value == "!")
            or (tree.kind == "call" and not tree.parens)
        ):
            return _CovariateTerm(term, arithmetic=term)
        raise ValueError(f"unsupported formula term(s): {term_name}")
    return _CovariateTerm(term_name)


_CALL_TERMS = ("tcut", "cut", *PENALTY_FUNCTIONS, *BASIS_FUNCTIONS)


def _penalty_arguments(call: str) -> tuple[list[str], dict[str, Any]]:
    """The variable arguments and literal options of a penalty call, parsed without eval.

    A bare data column keeps its name. Any other argument is an expression that R's
    model frame evaluates, such as ``log(age)`` or ``factor(inst)``; it is named by its R
    deparse, the name R's coefficients carry, and :func:`_penalty_expressions` holds the
    formula variable that evaluates it."""

    columns, options, _expressions = _parse_penalty_call(call)
    return list(columns), {
        name: list(value) if isinstance(value, list) else value for name, value in options.items()
    }


def _penalty_expressions(call: str) -> dict[str, _CovariateTerm]:
    """The expression arguments of a penalty call, by deparsed name, as the formula
    variables that evaluate their source text (the form a basis term's argument is
    cached in)."""

    return dict(_parse_penalty_call(call)[2])


def _penalty_values(data: Any, call: str, names: Sequence[str], n: int) -> dict[str, Any]:
    """The values of penalty arguments *names* at the rows of *data*: a data column as it
    is stored, an expression as the formula evaluates it before subset and omission.

    A factor argument follows R: ``ridge``'s ``cbind(...)`` reads its integer codes, and
    ``pspline``'s ``range(x)`` stops. Frailty terms group by the factor's levels."""

    expressions = _parse_penalty_call(call)[2]
    kind = call.split("(", 1)[0]
    values = {}
    for name in names:
        if name in expressions:
            value = source = _term_values(data, expressions[name], n)
        else:
            value, source = _column(data, name), _column_source(data, name)
        levels = _mstate_categories(source) if kind in {"ridge", "pspline"} else None
        if levels is not None:
            if kind == "pspline":
                raise ValueError("'range' not meaningful for factors")
            codes = {level: float(code) for code, level in enumerate(levels, start=1)}
            value = [codes.get(level, _NA_REAL) for level in value]
        values[name] = value
    return values


def _expression_key(node: Any) -> tuple[Any, ...]:
    """An expression tree without its source text and parentheses: equal for spellings
    of one expression, distinct for constants that differ past R's 15-digit deparse."""

    return (
        node.kind,
        node.value,
        node.names,
        node.declared_kind,
        node.declared_storage,
        tuple(_expression_key(child) for child in node.children),
    )


@lru_cache(maxsize=512)
def _parse_penalty_call(
    call: str,
) -> tuple[tuple[str, ...], dict[str, Any], dict[str, _CovariateTerm]]:
    columns = []
    options: dict[str, Any] = {}
    expressions: dict[str, _CovariateTerm] = {}
    # What each name reads: a column, or an expression's source. R's cbind() keeps two
    # arguments that share a name apart (a column named `log(age)` beside log(age)),
    # which arguments keyed by name cannot, so those are refused.
    sources: dict[str, object] = {}

    def claim(name: str, source: object, argument: str) -> None:
        if sources.setdefault(name, source) != source:
            raise ValueError(
                f"penalty argument {argument!r} has the same name, {name!r}, as an earlier "
                "argument that reads different values; rename the column or rewrite one "
                "expression"
            )

    for argument in _formula_response_parts(call.split("(", 1)[1][:-1]):
        named = _formula_named_option(argument)
        if named is None:
            name, quoted = _formula_name(argument)
            if _unsupported_formula_name(name, quoted):
                # R evaluates the expression as written; only its name is deparsed.
                source = argument.strip()
                try:
                    label = _expression_label(source, keep_integer=True)
                    dependencies = _expression_columns(source)
                    if not dependencies:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"unsupported penalty variable {argument!r}") from None
                claim(label, _expression_key(_parse_expression(source)), argument)
                expressions[label] = _CovariateTerm(dependencies[0], arithmetic=source)
                columns.append(label)
                continue
            claim(name, "column", argument)
            columns.append(name)
            continue
        name, value = named
        if name in options:
            raise ValueError(f"duplicate penalty option {name!r}")
        if value == "NULL":
            options[name] = None
            continue
        try:
            options[name] = _parse_formula_literal(value)
        except ValueError:
            values = _literal_vector(value)
            options[name] = values[0] if len(values) == 1 else values
    if not columns:
        raise ValueError("penalty terms require a data column")
    return tuple(columns), options, expressions


_CALL_FORMALS = {
    "tcut": ("x", "breaks", "labels", "scale"),
    "cut": ("x", "breaks", "labels", "include.lowest", "right", "dig.lab", "ordered_result"),
}


def _call_arguments(call: str) -> dict[str, str]:
    """The arguments of a ``tcut()``/``cut()`` term by formal name, matched as R does."""

    function, _sep, inner = call.partition("(")
    return _match_arguments(function, _formula_response_parts(inner[:-1]), _CALL_FORMALS[function])


def _parse_call_term(term: str) -> _CovariateTerm | None:
    """A ``tcut(x, ...)``/``cut(x, ...)`` or penalty term: categorical, reading the
    column of its variable ``x``."""

    for function in _CALL_TERMS:
        prefix = f"{function}("
        if not (
            (term.startswith(prefix) or "::" in term and call_function(term) == function)
            and term.endswith(")")
        ):
            continue
        if function in _CALL_FORMALS:
            x = _call_arguments(term).get("x")
            if x is None:
                raise ValueError(f"{function}() requires a variable")
        elif function in BASIS_FUNCTIONS:
            x = basis_arguments(term)[0]
        else:
            first = _penalty_arguments(term)[0][0]
            expression = _penalty_expressions(term).get(first)
            if expression is None:
                return _CovariateTerm(first, categorical=True, call=term)
            return replace(expression, categorical=True, call=term)
        column, quoted = _formula_name(x)
        if not _unsupported_formula_name(column, quoted):
            return _CovariateTerm(column, categorical=True, call=term)
        columns = _expression_columns(x)
        if not columns:
            raise ValueError(f"{function}() requires a data column")
        return _CovariateTerm(columns[0], categorical=True, arithmetic=x, call=term)
    return None


def _parse_offset_term(expression: str) -> _CovariateTerm:
    expression = expression.strip()
    if _is_formula_arithmetic_expression(expression):
        _arithmetic_expression_columns(expression)
        return _CovariateTerm(expression, arithmetic=expression)
    return _parse_covariate_atom(expression)


def _parse_formula_power_degree(value: str) -> int:
    number = _r_literal(value.strip())
    if (
        not isinstance(number, (int, float))
        or isinstance(number, bool)
        or not math.isfinite(number)
    ):
        raise ValueError("invalid power in formula")
    degree = int(number)
    if degree <= 1:
        raise ValueError("invalid power in formula")
    return degree


@dataclass
class _FormulaExpansion:
    """R terms algebra, with model-frame variables and intercept state kept separately.

    Operations combine sets of factors but preserve their first occurrence for
    model-matrix column order. Subtraction removes fitted terms, never variables.
    Constants inside nested expressions change the intercept in the enclosing
    sign context, including double negatives such as ``x - (y - 1)``.
    """

    dot_terms: Sequence[str] | None
    variables: list[_CovariateTerm] = field(default_factory=list)
    intercept: bool = True

    def atom(self, term: str) -> list[_CovariateSpec]:
        atoms = (
            _dot_covariate_terms(self.dot_terms) if term == "." else [_parse_covariate_atom(term)]
        )
        _append_unique(self.variables, atoms)
        return list(atoms)

    def expand(self, expression: str, *, negative: bool = False) -> list[_CovariateSpec]:
        term = _strip_outer_formula_parentheses(expression)
        if term.replace(".", "_").isidentifier() and _r_literal(term) is None:
            return self.atom(term)
        tokens = _formula_tokens(term)
        if not tokens:
            return []
        if len(tokens) > 1 or tokens[0][0] == "-":
            result: list[_CovariateSpec] = []
            for op, part in tokens:
                expanded = self.expand(part, negative=negative != (op == "-"))
                if op == "-":
                    _remove_values(result, expanded)
                else:
                    _append_unique(result, expanded)
            return result
        term = tokens[0][1]
        literal = _r_literal(term)
        if isinstance(literal, (int, float)) and not isinstance(literal, bool):
            if literal not in (0, 1):
                raise ValueError("invalid model formula in ExtractVars")
            self.intercept = negative if literal == 0 else not negative
            return []

        binary = _find_top_level_arithmetic_operator(term, {"*", "/"})
        if binary is not None:
            left, op, right = binary
            lhs = self.expand(left, negative=negative)
            rhs = self.expand(right, negative=negative)
            result = list(lhs)
            if op == "*":
                _append_unique(result, rhs)
                combined = [_interaction_from_terms((a, b)) for a, b in product(lhs, rhs)]
            else:
                combined = [_interaction_from_terms((*lhs, b)) for b in rhs]
            _append_unique(result, combined)
            return result

        nested = _split_top_level_token(term, "%in%")
        if len(nested) > 1:
            result = self.expand(nested[0], negative=negative)
            for part in nested[1:]:
                rhs = self.expand(part, negative=negative)
                result = list(dict.fromkeys(_interaction_from_terms((a, *rhs)) for a in result))
            return result

        crossed = _split_top_level(term, ":")
        if len(crossed) > 1:
            groups = [self.expand(part, negative=negative) for part in crossed]
            return list(dict.fromkeys(_interaction_from_terms(combo) for combo in product(*groups)))

        power = _find_top_level_power_operator(term)
        if power is not None:
            base, _op, exponent = power
            degree = _parse_formula_power_degree(exponent)
            terms = self.expand(base, negative=negative)
            result = []
            for size in range(1, min(degree, len(terms)) + 1):
                _append_unique(
                    result, [_interaction_from_terms(combo) for combo in combinations(terms, size)]
                )
            return result

        return self.atom(term)


def _materialize_formula_terms(terms: _CachedFormulaTerms) -> _FormulaTerms:
    return _FormulaTerms(
        covariates=list(terms.covariates),
        strata=list(terms.strata),
        offsets=list(terms.offsets),
        clusters=list(terms.clusters),
        model_terms=list(terms.model_terms),
        intercept=terms.intercept,
        variables=terms.variables,
    )


@lru_cache(maxsize=512)
def _split_terms_cached(
    rhs: str,
    dot_terms: tuple[str, ...] | None = None,
    special_cluster: bool = True,
) -> _CachedFormulaTerms:
    expansion = _FormulaExpansion(dot_terms)
    parsed_terms = [
        item
        for item in expansion.expand(rhs)
        if not any(factor.special == "offset" for factor in _covariate_factors(item))
    ]
    variables = expansion.variables
    cluster_terms = (
        [term for term in variables if term.special == "cluster"] if special_cluster else []
    )
    if len(cluster_terms) > 1:
        raise ValueError("a formula cannot have multiple cluster terms")
    covariates = [
        item
        for item in parsed_terms
        if isinstance(item, _InteractionTerm) or (not item.strata and item not in cluster_terms)
    ]
    model_terms: list[_FormulaModelTerm] = [
        _ModelStrataTerm(item.strata)
        if isinstance(item, _CovariateTerm) and item.strata
        else _ModelClusterTerm(item)
        if isinstance(item, _CovariateTerm) and item in cluster_terms
        else _ModelCovariateTerm(item)
        for item in parsed_terms
    ]

    offsets = [replace(term, special=None) for term in variables if term.special == "offset"]
    _append_unique(model_terms, [_ModelOffsetTerm(term) for term in offsets])
    clusters = _covariate_columns(cluster_terms)
    if cluster_terms:
        cluster_term = cluster_terms[0]
        covered: set[frozenset[_CovariateTerm]] = {frozenset()}
        for term in sorted(parsed_terms, key=lambda item: len(_covariate_factors(item))):
            factors = frozenset(_covariate_factors(term))
            if cluster_term in factors and not any(
                factors - {cluster_term} <= earlier for earlier in covered
            ):
                raise ValueError("cluster() cannot be in an interaction")
            covered.add(factors)
        if _ModelClusterTerm(cluster_term) not in model_terms:
            raise ValueError("invalid model formula in ExtractVars")
        variables = []
        for item in sorted(model_terms, key=_formula_model_term_degree):
            if isinstance(item, _ModelCovariateTerm):
                _append_unique(variables, _covariate_factors(item.term))
            elif isinstance(item, _ModelStrataTerm):
                _append_unique(variables, [_strata_covariate(item.spec)])
        _append_unique(variables, [replace(term, special="offset") for term in offsets])
    return _CachedFormulaTerms(
        covariates=tuple(covariates),
        strata=tuple(
            dict.fromkeys(
                column for term in variables if term.strata for column in term.strata.columns
            )
        ),
        offsets=tuple(offsets),
        clusters=tuple(clusters),
        model_terms=tuple(model_terms),
        intercept=expansion.intercept,
        variables=tuple(variables),
    )


def _split_terms(
    rhs: str, dot_terms: list[str] | None = None, *, special_cluster: bool = True
) -> _FormulaTerms:
    if len(_formula_tokens(rhs)) > 1 and any(
        rhs.startswith(op, idx) for idx, _char in _top_level(rhs) for op in ("==", "!=", "<", ">")
    ):
        raise ValueError(
            "a comparison in a formula with other terms must be wrapped in I(), "
            "e.g. ~ I(age > 60) + sex"
        )
    dot_key = None if dot_terms is None else tuple(dot_terms)
    return _materialize_formula_terms(_split_terms_cached(rhs, dot_key, special_cluster))


def _formula_cluster_values(data: Any, terms: _FormulaTerms, n: int) -> Sequence[Any] | None:
    """Evaluate the cluster argument after the model frame's row selection."""

    for item in terms.model_terms:
        if isinstance(item, _ModelClusterTerm):
            term = replace(item.term, special=None)
            values = _term_values(data, term, n)
            if term.transform is None and term.arithmetic is None and term.strata is None:
                return _rows_of(_column_source(data, term.column), values)
            return values
    return None


def _parse_formula(formula: str, data: Any) -> tuple[Surv, _FormulaTerms]:
    _lhs, sep, rhs = formula.partition("~")
    if not sep:
        raise ValueError("formula must contain '~'")

    response_spec = _formula_response_spec(formula, data)
    surv = _surv_from_spec(data, response_spec)
    terms = _split_terms(_bind_pi(rhs, data), _dot_terms(data, response_spec.columns))
    return surv, terms


def _r_log(value: float) -> float:
    """R's ``log``: ``-Inf`` at zero and NaN below it."""

    if math.isnan(value):
        return value
    if value > 0.0:
        return math.log(value)
    return -math.inf if value == 0.0 else math.nan


def _r_sqrt(value: float) -> float:
    """R's ``sqrt``: NaN below zero."""

    return math.sqrt(value) if math.isnan(value) or value >= 0.0 else math.nan


def _r_exp(value: float) -> float:
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _apply_numeric_transform(values: list[float], transform: str | None, term: str) -> list[float]:
    if transform is None:
        return values
    if transform in {"log", "sqrt"}:
        try:
            return list(map(math.log if transform == "log" else math.sqrt, values))
        except ValueError:
            if any(value < 0.0 for value in values):
                _warn_outside_package(f"NaNs produced in {transform}({term})")
            return list(map(_r_log if transform == "log" else _r_sqrt, values))
    if transform == "exp":
        try:
            return list(map(math.exp, values))
        except OverflowError:
            return list(map(_r_exp, values))
    if transform in {"I", "identity", "as.numeric", "tt"}:
        return values
    raise ValueError(f"unsupported formula transform {transform!r}")


def _numeric_term_values(values: list[Any], term: _CovariateTerm) -> list[float]:
    try:
        numeric = _floats_or_nan(values)
    except (TypeError, ValueError) as exc:
        if term.transform is not None:
            raise ValueError(
                f"{term.transform}() formula term {term.column!r} requires numeric values"
            ) from exc
        raise
    return _apply_numeric_transform(numeric, term.transform, term.column)


def _numeric_variable(
    data: Any,
    term: _CovariateTerm,
    n: int,
    evaluated: Mapping[_CovariateTerm, Any] | None = None,
) -> list[float]:
    """The numeric formula variable ``term`` at the rows of *data*, taken from
    ``evaluated`` (variables already evaluated at those rows) when it is there."""

    if evaluated and term in evaluated:
        return evaluated[term]
    cache = getattr(data, "variable_cache", {})
    key = replace(term, special=None) if term.special in {"offset", "cluster"} else term
    if key in cache:
        values = cache[key]
        if not term.categorical and term.transform not in {None, "I", "identity"}:
            return values
        return _floats_or_nan(values)
    return _floats_or_nan(_term_values(data, term, n))


def _term_raw_values(data: Any, term: _CovariateTerm, n: int) -> list[Any]:
    cache = getattr(data, "variable_cache", {})
    key = replace(term, special=None) if term.special in {"offset", "cluster"} else term
    if key in cache:
        return cache[key]
    if term.strata:
        values = _expression_source(_strata_term_values(data, term.strata), term.strata.call)
        if len(values) != n:
            raise ValueError("formula columns must have the same length as the Surv response")
        return values
    if term.call is not None:
        if _is_cut_call(term.call):
            return _cut_term_values(data, term.call, n)
        raise ValueError(f"unsupported formula term(s): {term.call}")
    if term.arithmetic is not None:
        return _expression_values(data, term.arithmetic, n)
    if term.categorical_wrapper is not None:
        column = _column_expression(term.column)
        return _expression_values(data, f"{term.categorical_wrapper}({column})", n)
    values = _expression_source(_column_source(data, term.column), term.column)
    if len(values) != n:
        raise ValueError("formula columns must have the same length as the Surv response")
    return values


def _term_values(data: Any, term: _CovariateSpec, n: int) -> list[Any]:
    if isinstance(term, _InteractionTerm):
        factor_values = [_term_values(data, factor, n) for factor in term.factors]
        if any(factor.categorical for factor in term.factors):
            return [tuple(values[idx] for values in factor_values) for idx in range(n)]
        try:
            numeric_values = [[float(value) for value in values] for values in factor_values]
        except (TypeError, ValueError):
            return [tuple(values[idx] for values in factor_values) for idx in range(n)]
        return [math.prod(values[idx] for values in numeric_values) for idx in range(n)]

    cache = getattr(data, "variable_cache", {})
    key = replace(term, special=None) if term.special in {"offset", "cluster"} else term
    if key in cache:
        return cache[key]
    if term.transform not in {None, "tt"}:
        argument = (
            term.arithmetic if term.arithmetic is not None else _column_expression(term.column)
        )
        return _expression_values(data, f"{term.transform}({argument})", n)
    values = _term_raw_values(data, term, n)
    if term.transform in {None, "I", "identity"} or term.categorical:
        return values
    return _numeric_term_values(values, term)


def _categorical_levels(values: list[Any], column: str) -> tuple[Any, ...]:
    """The distinct values of a categorical term in order of appearance; a missing
    value is not a level (R's ``factor()``)."""

    try:
        labels = dict.fromkeys(values)
    except TypeError as exc:
        message = f"categorical formula term {column!r} contains unhashable values"
        raise TypeError(message) from exc
    levels = tuple(value for value in labels if not _is_missing_value(value))
    if len(levels) < 2:
        raise ValueError(f"categorical formula term {column!r} must have at least two levels")
    return levels


def _fit_single_design_term(
    data: Any,
    term: _CovariateTerm,
    n: int,
    full_data: Any,
) -> _SingleDesignTerm:
    if term.transform == "tt":
        return _NumericDesignTerm(term)
    if term.call is not None and term.call.split("(", 1)[0] in PENALTY_FUNCTIONS:
        columns, options = _penalty_arguments(term.call)
        full_n = len(_column(full_data, _covariate_term_columns(term)[0]))
        penalty_values = _penalty_values(full_data, term.call, columns, full_n)
        first = columns[0]
        levels = _mstate_categories(
            penalty_values[first]
            if first in _penalty_expressions(term.call)
            else _column_source(full_data, first)
        )
        return fit_penalty(
            term, columns, penalty_values, options, levels, _penalty_expressions(term.call)
        )
    if term.call is not None and call_function(term.call) in BASIS_FUNCTIONS:
        _expression, options = basis_arguments(term.call)
        columns = _covariate_term_columns(term)
        full_n = len(_column(full_data, columns[0]))
        values = (
            _numeric_variable(full_data, _evaluated_variable(term), full_n)
            if term.arithmetic
            else _column(full_data, columns[0])
        )
        return fit_basis(term, columns, values, options)
    if not (
        term.categorical
        or term.transform
        or term.arithmetic
        or term.call
        or term.strata
        or term.categorical_wrapper
    ):
        source = _column_source(data, term.column)
        array = _numeric_ndarray(source)
        if array is not None and array.dtype.kind in "iuf" and _mstate_categories(source) is None:
            if len(array) != n:
                raise ValueError("formula columns must have the same length as the Surv response")
            return _NumericDesignTerm(term)
    values = _term_values(data, term, n)
    kind = getattr(values, "kind", None)
    if (
        term.transform in {None, "I", "identity"}
        and term.categorical_wrapper is None
        and term.strata is None
        and (kind == "logical" or _all_logical(values))
        and (
            term.arithmetic is not None
            or _mstate_categories(_column_source(data, term.column)) is None
        )
    ):
        return _CategoricalDesignTerm(term, (False, True))
    if kind == "factor":
        levels = tuple(getattr(values, "categories", None) or ())
        if len(levels) < 2:
            raise ValueError(
                f"categorical formula term {term.column!r} must have at least two levels"
            )
        return _CategoricalDesignTerm(term, levels)
    if not term.categorical and (
        term.transform is not None
        or term.arithmetic is not None
        or _mstate_categories(_column_source(data, term.column)) is None
    ):
        if term.transform is not None and term.transform != "tt":
            _numeric_variable(data, term, n)
            return _NumericDesignTerm(term)
        if not any(issubclass(kind, str | bytes) for kind in set(map(type, values))):
            try:
                _numeric_variable(data, term, n)
            except (TypeError, ValueError):
                pass
            else:
                return _NumericDesignTerm(term)
    return _CategoricalDesignTerm(term, _categorical_levels(values, term.column))


def _formula_factor_order(terms: Sequence[_CovariateSpec]) -> dict[_CovariateTerm, int]:
    order: dict[_CovariateTerm, int] = {}
    for term in terms:
        for factor in _covariate_factors(term):
            order.setdefault(factor, len(order))
    return order


def _formula_model_term_degree(term: _FormulaModelTerm) -> int:
    if isinstance(term, _ModelCovariateTerm):
        return len(_covariate_factors(term.term))
    if isinstance(term, _ModelStrataTerm):
        return 1
    return 0


def _categorical_design_factors(spec: _DesignTerm) -> list[_CategoricalDesignTerm]:
    if isinstance(spec, _CategoricalDesignTerm):
        return [spec]
    if isinstance(spec, _InteractionDesignTerm):
        return [factor for factor in spec.factors if isinstance(factor, _CategoricalDesignTerm)]
    return []


def _set_full_categorical_factors(
    spec: _DesignTerm,
    full_factors: set[_CovariateTerm],
) -> _DesignTerm:
    if isinstance(spec, _CategoricalDesignTerm):
        return replace(spec, full=spec.term in full_factors)
    if isinstance(spec, _InteractionDesignTerm):
        return _InteractionDesignTerm(
            tuple(
                replace(factor, full=factor.term in full_factors)
                if isinstance(factor, _CategoricalDesignTerm)
                else factor
                for factor in spec.factors
            )
        )
    return spec


def _fit_formula_design(
    data: Any,
    response_spec: _SurvResponseSpec | None,
    terms: _FormulaTerms,
    n: int,
    *,
    include_intercept: bool = False,
    full_data: Any | None = None,
    strata_margins: bool = False,
) -> _FormulaDesign:
    """The design of *terms* on the *n* rows of *data*.

    *full_data* is the data before ``subset`` and ``na.action`` (by default *data*): R's
    ``model.frame`` evaluates the ``pspline``, ``ridge`` and ``frailty`` terms on it.
    Cox's ``strata_margins`` retains strata main effects while choosing interaction
    contrasts, then omits their columns. AFT drops those terms before choosing contrasts.
    """

    if full_data is None:
        full_data = data
    drops_strata = not strata_margins and any(
        isinstance(term, _ModelStrataTerm) for term in terms.model_terms
    )
    factor_order = (
        _formula_factor_order(terms.variables)
        if terms.variables and not drops_strata
        else _formula_factor_order(
            [
                item.term if isinstance(item, _ModelCovariateTerm) else _strata_covariate(item.spec)
                for item in terms.model_terms
                if isinstance(item, _ModelCovariateTerm)
                or (strata_margins and isinstance(item, _ModelStrataTerm))
            ]
            or terms.covariates
        )
    )
    ordered_terms = sorted(terms.covariates, key=lambda term: len(_covariate_factors(term)))
    ordered_model_terms = sorted(
        (
            term
            for term in terms.model_terms
            if isinstance(term, _ModelCovariateTerm | _ModelStrataTerm)
        ),
        key=_formula_model_term_degree,
    )
    term_assignments: dict[_CovariateSpec, int] = {}
    for term_index, model_term in enumerate(ordered_model_terms, start=1):
        if isinstance(model_term, _ModelCovariateTerm):
            term_assignments[model_term.term] = term_index
    covered_strata = (
        _strata_covariate(item.spec)
        for item in terms.model_terms
        if strata_margins and isinstance(item, _ModelStrataTerm)
    )
    factors: dict[_CovariateTerm, _SingleDesignTerm] = {}

    def fit_factor(term: _CovariateTerm) -> _SingleDesignTerm:
        if term not in factors:
            factors[term] = _fit_single_design_term(data, term, n, full_data)
        return factors[term]

    fitted: list[_DesignTerm] = []
    for term in ordered_terms:
        if isinstance(term, _InteractionTerm):
            ordered = sorted(term.factors, key=factor_order.__getitem__)
            parts = tuple(fit_factor(factor) for factor in ordered)
            if any(isinstance(factor, _PenaltyDesignTerm) and factor.penalized for factor in parts):
                raise ValueError("Penalty terms cannot be in an interaction")
            fitted.append(_InteractionDesignTerm(parts))
        else:
            fitted.append(fit_factor(term))
    design_terms = _design_contrasts(
        fitted, terms.intercept if include_intercept else True, covered_strata
    )
    return _FormulaDesign(
        response=response_spec,
        covariates=tuple(design_terms),
        offsets=tuple(terms.offsets),
        term_assignments=tuple(term_assignments[term] for term in ordered_terms),
        strata=tuple(terms.strata),
        intercept=include_intercept and terms.intercept,
        variables=tuple(
            replace(term, special=None) if term.special == "offset" else term
            for term in terms.variables
        ),
        variable_labels=tuple(
            _covariate_term_name(term, frame=True)
            for term in terms.variables
            if term.special != "cluster"
        ),
        logical_offsets=tuple(
            f"offset({_covariate_term_name(term, frame=True)})"
            for term in terms.offsets
            if getattr(_term_values(data, term, n), "kind", None) == "logical"
        ),
    )


def _design_contrasts(
    fitted: Sequence[_DesignTerm],
    intercept: bool,
    covered_strata: Iterable[_CovariateTerm] = (),
) -> list[_DesignTerm]:
    """R's categorical margin coding, also after a time transform changes type."""
    covered_terms: set[frozenset[_CovariateTerm]] = {frozenset()} if intercept else set()
    covered_terms.update(frozenset([term]) for term in covered_strata)
    promoted_no_intercept_factor = intercept
    design_terms: list[_DesignTerm] = []
    for fitted_term in fitted:
        factors = (
            fitted_term.factors
            if isinstance(fitted_term, _InteractionDesignTerm)
            else (fitted_term,)
        )
        raw_factors = frozenset(factor.term for factor in factors)
        categorical_factors = _categorical_design_factors(fitted_term)
        full_factors = {
            factor.term
            for factor in categorical_factors
            if not any(raw_factors - {factor.term} <= earlier for earlier in covered_terms)
        }
        if not promoted_no_intercept_factor and categorical_factors:
            full_factors.add(categorical_factors[0].term)
            promoted_no_intercept_factor = True
        fitted_term = _set_full_categorical_factors(fitted_term, full_factors)
        design_terms.append(fitted_term)
        if (
            len(raw_factors) == 1
            and isinstance(fitted_term, _CategoricalDesignTerm)
            and fitted_term.full
        ):
            covered_terms.add(frozenset())
        covered_terms.add(raw_factors)
    return design_terms


def _single_design_columns(
    data: Any,
    spec: _SingleDesignTerm,
    n: int,
    evaluated: Mapping[_CovariateTerm, Any] | None = None,
    factor_values: Mapping[_CovariateTerm, list[Any]] | None = None,
    allow_missing: bool = False,
    *,
    as_arrays: bool = False,
) -> list[Any]:
    if isinstance(spec, _MatrixDesignTerm) or (
        isinstance(spec, _PenaltyDesignTerm) and evaluated is not None and spec.term in evaluated
    ):
        if evaluated is None or spec.term not in evaluated:
            raise ValueError("an evaluated matrix is required for a matrix time transform")
        rows = evaluated[spec.term]
        if as_arrays:
            matrix = np.asarray(rows, dtype=float).reshape(n, len(spec.names))
            return list(matrix.T)
        return [list(column) for column in zip(*rows, strict=True)]
    if isinstance(spec, _PenaltyDesignTerm):
        if spec.basis is not None and spec.term.arithmetic is not None:
            penalty_values = {
                spec.columns[0]: _numeric_variable(data, _evaluated_variable(spec.term), n)
            }
        elif spec.basis is None and spec.term.call is not None:
            penalty_values = _penalty_values(data, spec.term.call, spec.columns, n)
        else:
            penalty_values = {column: _column(data, column) for column in spec.columns}
        if any(len(penalty_value) != n for penalty_value in penalty_values.values()):
            raise ValueError("formula columns must have the same length as the Surv response")
        if allow_missing and spec.kind == "ridge":
            return [_floats_or_nan(values) for values in penalty_values.values()]
        if allow_missing:
            missing_penalty_rows = _missing_row_indices(list(penalty_values.items()), n)
            if missing_penalty_rows:
                kept = [row for row in range(n) if row not in missing_penalty_rows]
                if not kept:
                    return [[_NA_REAL] * n for _ in spec.names]
                complete = penalty_columns(
                    spec,
                    {
                        name: [column[row] for row in kept]
                        for name, column in penalty_values.items()
                    },
                )
                result = [[_NA_REAL] * n for _ in complete]
                for source, target in zip(complete, result, strict=True):
                    for row, penalty_value in zip(kept, source, strict=True):
                        target[row] = penalty_value
                return result
        return penalty_columns(spec, penalty_values, as_arrays=as_arrays)
    if isinstance(spec, _NumericDesignTerm):
        term = spec.term
        if as_arrays and not (
            term.transform
            or term.arithmetic
            or term.call
            or term.strata
            or term.categorical_wrapper
        ):
            values = (
                evaluated[term]
                if evaluated is not None and term in evaluated
                else _column_source(data, term.column)
            )
            array = _numeric_ndarray(values, preserve_na=True)
            if array is not None:
                if len(array) != n:
                    raise ValueError(
                        "formula columns must have the same length as the Surv response"
                    )
                return [array]
        return [_numeric_variable(data, spec.term, n, evaluated)]

    values = (
        factor_values[spec.term]
        if factor_values is not None and spec.term in factor_values
        else _term_raw_values(data, spec.term, n)
    )
    levels = spec.levels
    codes = _level_codes(values, levels, spec.term.column)
    encoded = np.arange(0 if spec.full else 1, len(levels))
    if spec.contrasts and not spec.full:
        contrasts = np.asarray(spec.contrasts, dtype=float).reshape(len(levels), -1)
        matrix = np.vstack([contrasts, np.full(contrasts.shape[1], _NA_REAL)])[codes]
    else:
        matrix = (codes[:, None] == encoded[None, :]).astype(float)
        matrix[codes < 0] = _NA_REAL
    if as_arrays:
        return list(matrix.T)
    return matrix.T.tolist()


def _level_codes(values: Sequence[Any], levels: Sequence[Any], column: str) -> np.ndarray:
    """0-based codes of *values* in *levels*, -1 for a missing value. A value that is
    not a level matches through R's ``as.character`` when the levels are strings."""

    position: dict[Any, int] = {}
    for index, level in enumerate(levels):
        position.setdefault(level, index)
    try:
        codes = np.fromiter(map(position.get, values, repeat(-1)), dtype=np.intp, count=len(values))
    except TypeError:
        codes = np.full(len(values), -1, dtype=np.intp)
    string_levels = any(isinstance(level, str) for level in levels)
    for row in np.flatnonzero(codes < 0).tolist():
        value = values[row]
        if _is_missing_value(value):
            continue
        code = None
        if string_levels and not isinstance(value, str):
            code = position.get(_as_character(value))
        if code is None:
            code = next((index for index, level in enumerate(levels) if value == level), None)
        if code is None:
            raise ValueError(f"newdata column {column!r} contains unknown level {value!r}")
        codes[row] = code
    return codes


def _design_columns(
    data: Any,
    design: _FormulaDesign,
    n: int,
    evaluated: Mapping[_CovariateTerm, Any] | None = None,
    factor_values: Mapping[_CovariateTerm, list[Any]] | None = None,
    allow_missing: bool = False,
    *,
    as_arrays: bool = False,
) -> list[Any]:
    def single(spec: _SingleDesignTerm) -> list[Any]:
        return _single_design_columns(
            data, spec, n, evaluated, factor_values, allow_missing, as_arrays=as_arrays
        )

    def coding(spec: _SingleDesignTerm) -> object:
        if isinstance(spec, _NumericDesignTerm):
            return spec
        if isinstance(spec, _CategoricalDesignTerm):
            # Explicit contrast matrices can be wide and contain signed zeros.
            return (spec.term, spec.levels, spec.full, id(spec.contrasts))
        # Matrix and spline terms can have separately fitted bases or callbacks.
        return id(spec)

    # A main effect already owns its columns in the result. Reuse them when
    # an interaction uses the same coding (full indicators can differ).
    interacting = {
        factor.term
        for term in design.covariates
        if isinstance(term, _InteractionDesignTerm)
        for factor in term.factors
    }
    main_effects: dict[object, list[Any]] = {}
    columns: list[Any] = []
    for spec in design.covariates:
        if not isinstance(spec, _InteractionDesignTerm):
            main_columns = single(spec)
            columns.extend(main_columns)
            if interacting and spec.term in interacting:
                main_effects[coding(spec)] = main_columns
            continue
        factor_columns = []
        for factor in spec.factors:
            main = main_effects.get(coding(factor))
            factor_columns.append(main if main is not None else single(factor))
        if as_arrays:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                factor_columns = [
                    [np.asarray(column, dtype=float) for column in columns]
                    for columns in factor_columns
                ]
        for reversed_combo in product(*reversed(factor_columns)):
            column_combo = tuple(reversed(reversed_combo))
            if as_arrays:
                values = np.ones(n, dtype=float)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    for column in column_combo:
                        np.multiply(values, column, out=values)
                columns.append(values)
            else:
                columns.append(
                    [math.prod(column[idx] for column in column_combo) for idx in range(n)]
                )
    return columns


def _design_array_from_spec(
    data: Any,
    design: _FormulaDesign,
    n: int,
    *,
    evaluated: Mapping[_CovariateTerm, Any] | None = None,
    factor_values: Mapping[_CovariateTerm, list[Any]] | None = None,
    allow_missing: bool = False,
) -> np.ndarray:
    """An owned, contiguous float64 prediction design. Plain numeric columns stay
    arrays until copied into the matrix; other terms keep their formula evaluators.
    Interactions retain the fitted column order and scalar multiplication order."""

    columns = _design_columns(
        data, design, n, evaluated, factor_values, allow_missing, as_arrays=True
    )
    intercept = int(design.intercept)
    matrix = np.empty((n, len(columns) + intercept), dtype=float)
    if intercept:
        matrix[:, 0] = 1.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for index, column in enumerate(columns, start=intercept):
            matrix[:, index] = column
    return matrix


def _design_rows_from_spec(
    data: Any,
    design: _FormulaDesign,
    n: int,
    *,
    evaluated: Mapping[_CovariateTerm, Any] | None = None,
    factor_values: Mapping[_CovariateTerm, list[Any]] | None = None,
    allow_missing: bool = False,
) -> list[list[float]]:
    """The rows of the design matrix of *data*.  ``evaluated`` holds numeric variables
    already evaluated at its rows (the ``tt()`` terms' values, the variables the
    ``na.action`` scan evaluated), which are not evaluated again. ``factor_values``
    supplies evaluated categorical variables for constructed populations, including
    compound strata whose labels cannot be reconstructed from one source column."""

    columns = _design_columns(data, design, n, evaluated, factor_values, allow_missing)
    if design.intercept:
        columns.insert(0, [1.0] * n)
    if not columns:
        return [[] for _row in range(n)]
    return list(map(list, zip(*columns, strict=True)))


def _covariate_term_name(term: _CovariateTerm, *, frame: bool = False) -> str:
    if term.special is not None:
        return f"{term.special}({_covariate_term_name(replace(term, special=None), frame=frame)})"
    if term.call is not None:
        return _call_label(term.call)
    if term.transform is not None:
        argument = (
            _expression_label(term.arithmetic, keep_integer=frame)
            if term.arithmetic is not None
            else _call_label(_column_expression(term.column))
        )
        return f"{term.transform}({argument})"
    if term.categorical_wrapper is not None:
        return f"{term.categorical_wrapper}({_call_label(_column_expression(term.column))})"
    return (
        _expression_label(term.column, keep_integer=frame)
        if term.arithmetic is not None
        else term.column
    )


def _display_single_design_term(spec: _SingleDesignTerm) -> str:
    return _covariate_term_name(spec.term)


def _design_term_name(spec: _DesignTerm) -> str:
    if isinstance(spec, _InteractionDesignTerm):
        return ":".join(_display_single_design_term(factor) for factor in spec.factors)
    return _display_single_design_term(spec)


def _single_design_term_output_names(spec: _SingleDesignTerm) -> list[str]:
    if isinstance(spec, _PenaltyDesignTerm | _MatrixDesignTerm):
        return list(spec.names)
    term = spec.term
    if isinstance(spec, _CategoricalDesignTerm):
        prefix = _covariate_term_name(term)
        if spec.contrasts and not spec.full:
            return [f"{prefix}{name}" for name in spec.contrast_names]
        levels = spec.levels if spec.full else spec.levels[1:]
        return [f"{prefix}{_strata_value_label(level)}" for level in levels]
    return [_covariate_term_name(term)]


def _design_term_output_names(spec: _DesignTerm) -> list[str]:
    if isinstance(spec, _InteractionDesignTerm):
        factor_names = [_single_design_term_output_names(factor) for factor in spec.factors]
        return [":".join(reversed(combo)) for combo in product(*reversed(factor_names))]
    return _single_design_term_output_names(spec)


def _design_term_columns_used(spec: _DesignTerm) -> list[str]:
    if isinstance(spec, _InteractionDesignTerm):
        columns: list[str] = []
        for factor in spec.factors:
            _append_unique(columns, _covariate_term_columns(factor.term))
        return columns
    return _covariate_term_columns(spec.term)


def _formula_design_columns(design: _FormulaDesign, *, include_unused: bool = False) -> list[str]:
    columns = [column for term in design.covariates for column in _design_term_columns_used(term)]
    columns.extend(_offset_columns(design.offsets))
    if include_unused:
        columns.extend(_covariate_columns([term for term in design.variables if not term.strata]))
    return list(dict.fromkeys(columns))


def _formula_model_frame(
    data: Any,
    response: Surv,
    design: _FormulaDesign,
    *,
    extra_columns: Sequence[str] = (),
    weights: Any | None = None,
    offset: Any | None = None,
    offsets: Any | None = None,
    strata: Any | None = None,
    cluster: Any | None = None,
    id: Any | None = None,
    istate: Any | None = None,
) -> dict[str, Any]:
    if design.response is None:
        raise ValueError("survival model frame requires a response specification")
    frame: dict[str, Any] = {design.response.name: response}
    columns: list[str] = []
    if not design.response.stored:
        _append_unique(columns, design.response.columns)
    _append_unique(columns, _formula_design_columns(design, include_unused=True))
    _append_unique(columns, list(design.strata))
    _append_unique(columns, list(extra_columns))
    for column in columns:
        frame[column] = _expression_source(_column_source(data, column), column)
    for name, values in (
        ("(weights)", weights),
        ("(offset)", offsets if offsets is not None else offset),
        ("(strata)", strata),
        ("(cluster)", cluster),
        ("(id)", id),
        ("(istate)", istate),
    ):
        if values is not None:
            frame[name] = _materialize_1d(values, name)
    return frame


def _formula_design_row_count(data: Any, design: _FormulaDesign) -> int:
    columns = _formula_design_columns(design, include_unused=True)
    if columns:
        return _column_length(_column_source(data, columns[0]), columns[0])
    if isinstance(data, _FormulaRows) or hasattr(data, "columns"):
        return _data_row_count(data)
    if isinstance(data, Mapping):
        return 0
    raise ValueError("newdata must include at least one column")


def _offset_vector(
    data: Any,
    terms: Sequence[_CovariateTerm],
    n: int,
    evaluated: Mapping[_CovariateTerm, list[float]] | None = None,
) -> list[float] | None:
    if not terms:
        return None
    for term in terms:
        values = _term_values(data, term, n)
        if getattr(values, "kind", None) in {"factor", "character"}:
            raise ValueError("offset() requires a numeric or logical variable")
    columns = [_numeric_variable(data, term, n, evaluated) for term in terms]
    return [sum(column[i] for column in columns) for i in range(n)]


def _column_or_values(data: Any, values: Any, name: str) -> Any:
    if isinstance(values, str):
        if data is None:
            raise ValueError(f"{name} column lookup requires data")
        return (
            _column_source(data, values)
            if name in {"cluster", "stratum"}
            else _column(data, values)
        )
    return values


_MODEL_FRAME_ARGUMENTS = ("weights", "offset", "id", "cluster", "istate")


def _surv_from_spec(data: Any, spec: _SurvResponseSpec) -> Surv:
    """Evaluate a ``Surv(...)`` response spec against *data*."""

    cached = getattr(data, "response_cache", None) if isinstance(data, _FormulaRows) else None
    if cached is not None and cached[0] == spec:
        return cached[1]
    if spec.stored and not spec.timeline:
        value = _column_source(data, spec.columns[0])
        if isinstance(value, Surv):
            return value
        raise ValueError("response must be a survival object")
    if spec.timeline:
        raise ValueError("response must be a survival object")
    args = _formula_response_values(data, spec)
    if len(args) not in {1, 2, 3}:
        raise ValueError("Surv(...) formula response must have 1, 2, or 3 column arguments")
    return Surv(*args, type=spec.type, origin=spec.origin)


def _surv2_from_spec(data: Any, spec: _SurvResponseSpec) -> Surv2:
    """Evaluate a ``Surv2(...)`` response spec against *data*."""

    if spec.stored:
        value = _column_source(data, spec.columns[0])
        if isinstance(value, Surv2):
            return value
        raise ValueError("response must be a survival object")
    time, event = _formula_response_values(data, spec)
    return Surv2(time, event, spec.repeated)


_TSTART, _TSTOP, _STATUS = "(tstart)", "(tstop)", "(status)"


def _timeline_counting(
    formula: str,
    data: Any,
    subset: Any | None,
    arguments: Mapping[str, Any],
    *,
    repeated: Any | None = None,
    lvcf: bool = True,
    require_repeats: bool = False,
    carry_clusters: bool = True,
) -> tuple[str, _FormulaRows, dict[str, Any]]:
    """R's ``surv2counting(mf)`` for the ``Surv2`` formula *formula* (or a ``Surv(time,
    status)`` one) on *data* after ``subset``, with the row-aligned *arguments* (vectors or
    column names of *data*).

    Each subject's rows pair up: row ``j + 1`` gives the end time and outcome of the
    interval that row ``j`` starts, and supplies everything else.  With *lvcf* a missing
    formula variable takes the subject's last value (the ``(...)`` arguments are left
    alone), and when every subject starts in a state the ``istate`` argument becomes that
    current state, which an ``istate`` given must agree with.  The result is a formula with
    the counting-process response ``Surv([(tstart), ](tstop), (status))`` (one interval per
    subject gives the right-censored form), the data it reads and the arguments at its
    rows, for the caller's ``na.action``.  *repeated* overrides the response's own;
    *require_repeats* refuses data in which no subject has two rows (fromtimeline's check).
    Without *carry_clusters* a ``cluster()`` term's variable is not carried forward either:
    coxph.R turns that term into its ``cluster`` argument before the model frame.
    """

    data, arguments = _prepare_formula_inputs(data, **arguments)
    arguments = {
        name: None if value is None else _column_or_values(data, value, name)
        for name, value in arguments.items()
    }
    if subset is not None:
        data, arguments = _subset_formula_inputs(formula, data, subset, **arguments)
    spec = _data_response_spec(formula, data)
    if spec is None or not spec.surv:
        raise ValueError("response must be a survival object")
    response: Surv | Surv2
    if spec.timeline:
        response = _surv2_from_spec(data, spec)
        time, status = response.time, response.status
        if repeated is None:
            repeated = response.repeated
    else:
        response = _surv_from_spec(data, spec)
        if response.type in {"counting", "mcounting"}:
            raise ValueError("response cannot be of counting process type")
        if response.type not in {"right", "mright"}:
            raise ValueError(f"not valid for {response.type} censored data")
        time, status = response.time, response.event
    n = len(time)
    ids = arguments.get("id")
    if ids is None or len(ids := _materialize_labels(ids, "id")) != n:
        raise ValueError("id statement is required")
    if require_repeats and len(set(map(_hashable_group_value, ids))) == n:
        raise ValueError("data does not appear to be timeline data")
    if any(map(_is_missing_value, ids)) or any(map(math.isnan, time)):
        raise ValueError("id and time cannot be missing")
    _lhs, _sep, rhs = formula.partition("~")
    terms = _formula_rhs_terms(formula, data)
    model_columns = (
        _covariate_columns(terms.variables)
        + _covariate_columns(terms.covariates)
        + terms.strata
        + _offset_columns(terms.offsets)
    )
    variables = _data_order(data, model_columns + terms.clusters)
    sources = {name: _column_source(data, name) for name in variables}
    carried = set(variables if carry_clusters else model_columns)
    masks: dict[str, list[bool]] = {}
    if lvcf:
        for name, source in sources.items():
            if name not in carried:
                continue
            missing = _missing_row_indices([(name, source)], n)
            if missing:
                masks[name] = [row in missing for row in range(n)]
    result = _core.surv2counting(
        ids,
        list(time),
        list(status),
        bool(response.states),
        _repeated_option(repeated),
        list(masks.values()),
    )
    rows = list(result.row)
    carry_from = dict(zip(masks, result.carry_from, strict=True))
    columns: dict[str, Any] = {}
    for name, source in sources.items():
        take = carry_from.get(name, rows)
        columns[name] = _column_rows(source, name, take, np.asarray(take, dtype=np.intp), n)
    outcome: Any = list(result.status)
    if response.states:
        labels = ("censor", *response.states)
        outcome = _r_factor([labels[code] for code in outcome], labels)
    if result.counting:
        columns[_TSTART] = list(result.tstart)
    columns[_TSTOP] = list(result.tstop)
    columns[_STATUS] = outcome
    converted = {
        name: None if values is None else _subset_sequence(values, rows, name)
        for name, values in arguments.items()
    }
    if result.istate is not None:
        current = [response.states[code - 1] for code in result.istate]
        given = converted.get("istate")
        if given is not None and not _istate_agrees(given, result.istate, current):
            raise ValueError("istate argument does not agree with initial Surv2 values")
        converted["istate"] = _r_factor(current, response.states)
    response_columns = [_TSTART, _TSTOP, _STATUS] if result.counting else [_TSTOP, _STATUS]
    counting_formula = f"Surv({', '.join(f'`{name}`' for name in response_columns)}) ~{rhs}"
    return counting_formula, _FormulaRows(columns, len(rows)), converted


_TIMELINE_RESPONSE_NAMES = frozenset(
    _formula_response_spec(f"Surv({', '.join(f'`{name}`' for name in names)}) ~ 1").name
    for names in ((_TSTART, _TSTOP, _STATUS), (_TSTOP, _STATUS))
)


def _timeline_response(formula: Any, data: Any = None) -> bool:
    """Whether *formula* is a formula string with a ``Surv2`` response: a ``Surv2(...)``
    call, or a bare name whose value in *data* is a ``Surv2`` object."""

    if not isinstance(formula, str):
        return False
    spec = _data_response_spec(formula, data)
    return spec is not None and spec.timeline


def _timeline_model_frame(columns: dict[str, Any], formula: str) -> dict[str, Any]:
    """The model frame of a fit to the :func:`_timeline_counting` form of *formula*, as
    R's: the counting-process response (the first column) under the ``Surv2`` name,
    without the columns it was built from.  Other formulas' frames are returned as is."""

    # The frame, not the formula, says whether it was fitted on timeline data (a stored
    # Surv2 response is a bare name): its response is _timeline_counting's.
    if next(iter(columns), None) not in _TIMELINE_RESPONSE_NAMES:
        return columns
    (_name, response), *rest = columns.items()
    reserved = {_TSTART, _TSTOP, _STATUS}
    return {
        _formula_response_spec(formula).name: response,
        **{name: values for name, values in rest if name not in reserved},
    }


def _istate_agrees(given: Any, codes: Sequence[int], current: Sequence[str]) -> bool:
    """Whether an ``istate`` argument names the current states of a timeline: as the
    state codes when it is numeric, else as the state names."""

    values = _materialize_labels(given, "istate")
    if all(isinstance(value, int | float) and not isinstance(value, bool) for value in values):
        return all(value == code for value, code in zip(values, codes, strict=True))
    return all(_as_character(value) == state for value, state in zip(values, current, strict=True))


def _numeric_response(data: Any, spec: _SurvResponseSpec, n: int) -> list[float] | np.ndarray:
    values = _response_arg_values(data, spec.arguments[0], n)
    try:
        vector = _numeric_ndarray(values)
        if vector is not None:
            return vector.astype(np.float64, copy=False).tolist()
        matrix = _numeric_ndarray(values, ndim=2)
        if matrix is not None:
            return matrix.astype(np.float64, copy=True)
        values = _coerce_array_like(values, spec.name)
        if values and (
            isinstance(values[0], list | tuple)
            or isinstance(values[0], np.ndarray)
            and values[0].ndim == 1
        ):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "error",
                    message=r"^Warning: converting a masked element to nan\.$",
                    category=UserWarning,
                )
                try:
                    matrix = np.asarray(
                        [_floats_or_nan(row, _masked_warning_guard=False) for row in values],
                        dtype=float,
                    )
                except UserWarning as warning:
                    if str(warning) != _MASKED_FLOAT_WARNING:
                        raise
                    matrix = np.asarray(
                        [list(map(_float_or_nan, row)) for row in values], dtype=float
                    )
            if matrix.ndim != 2:
                raise ValueError("response must be a vector or matrix")
            return matrix
        return _floats_or_nan(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"formula response {spec.name!r} must be numeric") from exc


def model_frame(
    formula: str,
    data: Any,
    *,
    subset: Any | None = None,
    na_action: str | None = _DEFAULT_NA_ACTION,
    weights: Any | None = None,
    offset: Any | None = None,
    id: Any | None = None,
    cluster: Any | None = None,
    istate: Any | None = None,
    extra: Mapping[str, Any] | None = None,
    timeline: bool = False,
) -> ModelFrame:
    """R's ``model.frame`` call every survival fitter starts with.

    The extra arguments may be column names of *data* or row-aligned vectors, as
    R evaluates ``weights = wt`` in the data; ``extra`` names further such
    columns (``pyears``' ``rmap`` variables and ``tcut``/``cut`` values), which a
    missing value removes like a formula variable.  ``subset`` (a mask or row indices)
    and then ``na_action`` (``"na.omit"``, R's default, ``"na.exclude"``,
    ``"na.pass"``, ``"na.fail"``, or ``None`` for none) are applied to the formula's
    variables and the arguments together. A ``Surv`` response is constructed before
    either selection so its status coding and missingness are retained. A ``Surv2``
    response is refused unless *timeline* says the caller
    takes one.
    """

    if not isinstance(formula, str):
        raise TypeError("a formula argument is required")
    if data is None:
        raise ValueError("a data argument is required")
    _lhs, sep, rhs = formula.partition("~")
    if not sep:
        raise ValueError("formula must contain '~'")
    extra_names = [] if extra is None else [str(name) for name in extra]
    if set(extra_names) & set(_MODEL_FRAME_ARGUMENTS):
        raise ValueError("extra columns must not be named like a model.frame argument")
    data, supplied = _prepare_formula_inputs(
        data,
        subset=subset,
        weights=weights,
        offset=offset,
        id=id,
        cluster=cluster,
        istate=istate,
        **dict(extra or {}),
    )
    subset = supplied.pop("subset")
    if extra is not None:
        extra = {str(name): supplied[str(name)] for name in extra}
    action = _normalize_na_action(na_action)
    arguments: dict[str, Any] = {
        name: None if value is None else _column_or_values(data, value, name)
        for name, value in supplied.items()
        if name in _MODEL_FRAME_ARGUMENTS
    }
    if extra is not None:
        for name in extra_names:
            value = extra[name]
            arguments[name] = _column_source(data, value) if isinstance(value, str) else value
    if subset is not None:
        data, arguments = _subset_formula_inputs(formula, data, subset, **arguments)
    data, arguments, removed = _apply_formula_na_action(formula, data, action, **arguments)

    spec = _data_response_spec(formula, data)
    n = _formula_input_row_count(data, formula, arguments)
    response: Surv | Surv2 | None = None
    y: list[float] | np.ndarray | None = None
    if spec is not None and spec.timeline and timeline:
        response = _surv2_from_spec(data, spec)
        n = len(response)
    elif spec is not None and spec.surv:
        response = _surv_from_spec(data, spec)
        n = len(response)
    elif spec is not None:
        y = _numeric_response(data, spec, n)
        n = len(y)
    terms = _split_terms(_bind_pi(rhs, data), _dot_terms(data, list(spec.columns) if spec else []))

    aligned: dict[str, Any] = {}
    for name, values in arguments.items():
        if values is None:
            aligned[name] = None
            continue
        if isinstance(values, Surv | Surv2):
            # An extra column holding a survival object (survexp's individual methods
            # carry a rate table's stored response) stays whole.
            if len(values) != n:
                raise ValueError(f"{name} must have the same length as the response")
            aligned[name] = values
            continue
        materialized = _materialize_labels(values, name)
        if len(materialized) == 1 and n != 1 and name in extra_names:
            materialized = materialized * n
        if len(materialized) != n:
            raise ValueError(f"{name} must have the same length as the response")
        aligned[name] = materialized
    formula_offset = _offset_vector(data, terms.offsets, n)
    offset_values = aligned["offset"]
    if offset_values is not None:
        offset_values = [float(value) for value in offset_values]
        if formula_offset is not None:
            offset_values = [a + b for a, b in zip(offset_values, formula_offset, strict=True)]
    else:
        offset_values = formula_offset
    return ModelFrame(
        formula=formula,
        data=data,
        n=n,
        spec=spec,
        response=response,
        y=y,
        terms=terms,
        weights=aligned["weights"],
        offset=offset_values,
        id=aligned["id"],
        cluster=aligned["cluster"],
        istate=aligned["istate"],
        na_action=_na_action_record(action, removed),
        extra={
            name: aligned[name]
            if isinstance(aligned[name], Surv | Surv2)
            else _rows_of(arguments[name], aligned[name] or [])
            for name in extra_names
        },
    )


def _parse_strata(call: str) -> _StrataSpec:
    """Parse strata's expressions and options without evaluating arbitrary code.

    Its formals follow ``...`` in R, so options require exact names; other named
    arguments name grouping variables rather than partially matching an option.
    """

    arguments = []
    options: dict[str, Any] = {}
    named_group = False
    for part in _formula_response_parts(call[7:-1]):
        named = _formula_named_option(part)
        if named is not None and named[0] in {"shortlabel", "na.group", "sep"}:
            name, value = named
            if name in options:
                raise ValueError(
                    f'strata(): formal argument "{name}" matched by multiple actual arguments'
                )
            parsed = _parse_formula_literal(value)
            if name == "sep":
                if not isinstance(parsed, str):
                    raise ValueError("strata(): sep must be a string")
            elif not isinstance(parsed, bool | int | float):
                raise ValueError(f"strata(): {name} must be TRUE or FALSE")
            else:
                parsed = bool(parsed)
            options[name] = parsed
            continue
        label, expression = named if named is not None else (part, part)
        named_group |= named is not None
        argument = _strip_outer_formula_parentheses(expression)
        if _is_formula_arithmetic_expression(argument):
            columns = _expression_columns(argument)
            variable = _CovariateTerm(argument, arithmetic=argument)
        else:
            variable = _parse_covariate_atom(argument)
            columns = _covariate_term_columns(variable)
        if (
            variable.special is not None
            or variable.transform == "tt"
            or (variable.call and variable.strata is None and not variable.call.startswith("cut("))
        ):
            raise ValueError(f"unsupported strata variable {expression!r}")
        if not columns:
            raise ValueError("strata() requires a data column")
        arguments.append((_formula_name(label)[0], variable))
    if not arguments:
        raise ValueError("strata() requires at least one column")
    label = f"strata({', '.join(_formula_response_parts(call[7:-1]))})"
    return _StrataSpec(
        call=_call_label(label),
        arguments=tuple(arguments),
        columns=tuple(
            dict.fromkeys(c for _name, term in arguments for c in _covariate_term_columns(term))
        ),
        shortlabel=options.get("shortlabel", False if named_group else None),
        na_group=options.get("na.group", False),
        sep=options.get("sep", ", "),
    )


def _is_cut_call(call: str | None) -> bool:
    return call is not None and call.startswith("cut(")


def _cut_term_values(data: Any, call: str, n: int) -> Any:
    """R's ``cut(x, breaks, ...)`` as a model-frame factor with its interval levels."""

    from ._pyears import _cut_call

    cut = _cut_call(call, data, n)
    if cut.levels is None:
        return cut.values
    return _r_factor(
        [None if math.isnan(value) else cut.levels[int(value) - 1] for value in cut.values],
        cut.levels,
    )


def _strata_argument_values(data: Any, term: _CovariateTerm, n: int) -> Any:
    if term.strata is not None:
        return _strata_term_values(data, term.strata)
    if term.call is not None:
        return _cut_term_values(data, term.call, n)
    if term.transform is None and term.arithmetic is None:
        values = _column_source(data, term.column)
    else:
        values = _term_values(data, term, n)
        created = {
            i for i, value in enumerate(values) if isinstance(value, float) and math.isnan(value)
        }
        if created:
            created.difference_update(
                _missing_row_indices(
                    [
                        (column, _column_source(data, column))
                        for column in _covariate_term_columns(term)
                    ],
                    n,
                )
            )
            if created:
                values = ["NaN" if i in created else value for i, value in enumerate(values)]
    if term.categorical_wrapper is not None:
        materialized = _materialize_1d(values, term.column)
        present = _present_values(values, materialized)
        declared = _mstate_categories(values)
        if term.categorical_wrapper == "as.factor" and declared is not None:
            return values
        levels = (
            [level for level in declared if level in present]
            if declared is not None
            else _r_sorted_levels(present)
        )
        return _r_factor(materialized, levels)
    return values


def _strata_term(data: Any, spec: _StrataSpec, *, drop_unused: bool = True) -> StrataFactor:
    """Evaluate strata, optionally retaining levels emptied by row selection."""

    if isinstance(data, _FormulaRows) and spec in data.strata_cache:
        factor = data.strata_cache[spec]
        return _drop_empty_strata(factor) if drop_unused else factor
    n = _column_length(_column_source(data, spec.columns[0]), spec.columns[0])
    shortlabel = spec.shortlabel
    if shortlabel is None and any(
        (term.transform is not None or term.arithmetic is not None)
        and term.categorical_wrapper is None
        and term.call is None
        for _name, term in spec.arguments
    ):
        shortlabel = False
    factor = _strata(
        [(name, _strata_argument_values(data, term, n)) for name, term in spec.arguments],
        shortlabel=shortlabel,
        na_group=spec.na_group,
        sep=spec.sep,
    )
    if isinstance(data, _FormulaRows):
        data.strata_cache[spec] = factor
    return factor


def _with_strata_cache(data: Any, specs: Sequence[_StrataSpec], n: int) -> Any:
    """Evaluate strata once before subset/NA removal, including data-dependent cuts."""

    if not specs:
        return data
    if not isinstance(data, _FormulaRows):
        data = _FormulaRows(
            {name: _column_source(data, name) for name in _data_column_names(data) or ()},
            n,
            _data_row_labels(data, n),
        )
    for spec in specs:
        _strata_term(data, spec)
    return data


def _strata_rows(factor: StrataFactor, rows: Sequence[int]) -> StrataFactor:
    """Subset evaluated strata, retaining the model frame's original factor levels."""

    arr = factor._codes_array
    if arr is not None:
        idx = np.asarray(rows, dtype=np.intp)
        if idx.size == 0:
            sub = np.empty(0, dtype=np.int32)
            has_na = False
            counts = [0] * len(factor.levels)
        elif int(idx.min()) < 0:
            bad = idx < 0
            safe = np.where(bad, 0, idx)
            sub = np.where(bad, -1, arr[safe]).astype(np.int32, copy=False)
            has_na = True
            present = sub[sub >= 0]
            counts = (
                np.bincount(present, minlength=len(factor.levels))
                .astype(np.int64, copy=False)
                .tolist()
                if factor.levels
                else []
            )
        else:
            sub = arr[idx]
            prev_has_na = factor.__dict__.get("_has_na")
            has_na = False if prev_has_na is False else bool((sub < 0).any())
            present = sub[sub >= 0] if has_na else sub
            counts = (
                np.bincount(present, minlength=len(factor.levels))
                .astype(np.int64, copy=False)
                .tolist()
                if factor.levels
                else []
            )
        return _strata_factor_from_arrays(sub, factor.levels, counts, has_na)
    factor_codes = factor.codes
    codes = [None if row < 0 else factor_codes[row] for row in rows]
    counts = [0] * len(factor.levels)
    for code in codes:
        if code is not None:
            counts[code] += 1
    return StrataFactor(
        codes=codes,
        levels=factor.levels,
        labels=None,
        counts=counts,
    )


def _drop_empty_strata(factor: StrataFactor) -> StrataFactor:
    """Contiguous observed codes for methods that omit unused model-frame strata."""

    counts = factor.counts
    if all(counts):
        return factor
    kept = [code for code, count in enumerate(counts) if count]
    existing_labels = factor.__dict__.get("labels")
    arr = factor._codes_array
    if arr is not None:
        prev_has_na = factor.__dict__.get("_has_na")
        has_na = prev_has_na if prev_has_na is not None else bool((arr < 0).any())
        lut = np.full(len(counts), -1, dtype=np.int32)
        for new_code, old_code in enumerate(kept):
            lut[old_code] = new_code
        remapped = (
            np.where(arr < 0, -1, lut[np.maximum(arr, 0)]).astype(np.int32, copy=False)
            if has_na
            else lut[arr]
        )
        result = _strata_factor_from_arrays(
            remapped,
            [factor.levels[code] for code in kept],
            [counts[code] for code in kept],
            has_na,
        )
        if existing_labels is not None:
            object.__setattr__(result, "labels", existing_labels)
        return result
    remap = {code: i for i, code in enumerate(kept)}
    return StrataFactor(
        codes=[None if code is None else remap[code] for code in factor.codes],
        levels=[factor.levels[code] for code in kept],
        labels=existing_labels,
        counts=[counts[code] for code in kept],
    )


def _strata_term_values(
    data: Any, spec: _StrataSpec, *, drop_unused: bool = True
) -> _RFactorVector:
    """The model-frame column of a ``strata(a, b)`` term: the factor ``strata()`` returns."""

    factor = _strata_term(data, spec, drop_unused=drop_unused)
    return _r_factor(factor.labels, factor.levels)


def _strata_keep(
    data: Any, terms: Sequence[_StrataSpec], *, drop_unused: bool = True
) -> StrataFactor:
    """``strata.keep`` of coxph.R, survreg.R and survdiff.R for the ``strata()`` terms
    (each given by its columns): the one term's factor, else ``strata(m[, vars],
    shortlabel = TRUE)`` of the terms' factors."""

    if len(terms) == 1:
        return _strata_term(data, terms[0], drop_unused=drop_unused)
    return _strata(
        [(term.call, _strata_term_values(data, term)) for term in terms],
        shortlabel=True,
    )


def _strata_specs(terms: _FormulaTerms) -> tuple[_StrataSpec, ...]:
    """The parsed ``strata()`` calls of *terms*, in formula order."""

    return tuple(
        dict.fromkeys(term.strata for term in terms.variables if term.strata)
    ) or _model_strata_specs(terms.model_terms)


def _strata_covariate(spec: _StrataSpec) -> _CovariateTerm:
    return _CovariateTerm(spec.columns[0], categorical=True, call=spec.call, strata=spec)


def _model_strata_specs(terms: Sequence[_FormulaModelTerm]) -> tuple[_StrataSpec, ...]:
    groups: dict[_StrataSpec, None] = {}
    for term in terms:
        if isinstance(term, _ModelStrataTerm):
            groups.setdefault(term.spec, None)
        elif isinstance(term, _ModelCovariateTerm):
            for factor in _covariate_factors(term.term):
                if factor.strata:
                    groups.setdefault(factor.strata, None)
    return tuple(groups)


def _model_variables(
    mf: ModelFrame, overrides: Mapping[str, Any] | None = None, *, include_unused: bool = True
) -> list[tuple[str, Any]]:
    """R's ``mf[-1]``: one evaluated column per formula term, in formula order.

    Interactions contribute their factors; ``strata()`` becomes the strata factor,
    ``offset()`` the numeric offset; ``cluster()`` terms are left out.
    ``overrides`` supplies already evaluated columns, such as population
    cut terms evaluated before subsetting and missing-value removal.
    ``include_unused=False`` selects only the fitted terms for curve grouping.
    """

    columns: list[tuple[str, Any]] = []
    seen: set[str] = set()

    def add(name: str, values: Any) -> None:
        if name not in seen:
            seen.add(name)
            columns.append((name, values))

    terms = mf.terms
    if include_unused and terms.variables:
        for factor in terms.variables:
            name = _covariate_term_name(factor, frame=True)
            values = (
                overrides[name]
                if overrides is not None and name in overrides
                else _strata_term_values(mf.data, factor.strata)
                if factor.strata
                else _term_values(mf.data, factor, mf.n)
            )
            add(name, values)
        return columns
    model_terms: Sequence[_FormulaModelTerm]
    model_terms = terms.model_terms or [_ModelCovariateTerm(term) for term in terms.covariates]
    for model_term in model_terms:
        if isinstance(model_term, _ModelCovariateTerm):
            for factor in _covariate_factors(model_term.term):
                name = _covariate_term_name(factor, frame=True)
                values = (
                    overrides[name]
                    if overrides is not None and name in overrides
                    else _term_values(mf.data, factor, mf.n)
                )
                add(name, values)
        elif isinstance(model_term, _ModelStrataTerm):
            add(model_term.spec.call, _strata_term_values(mf.data, model_term.spec))
        elif isinstance(model_term, _ModelOffsetTerm):
            term = model_term.term
            values = _term_values(mf.data, term, mf.n)
            add(f"offset({_covariate_term_name(term, frame=True)})", values)
    return columns


def _model_strata(
    mf: ModelFrame, overrides: Mapping[str, Any] | None = None
) -> StrataFactor | None:
    """R's ``strata(mf[ll])`` over the term labels: the grouping factor, or ``None``.

    Used where a right-hand side only groups the observations (``rttright``,
    ``survexp``): every term variable, ``strata()`` included, is a component of
    the grouping factor, whose ``codes`` are zero based.
    """

    terms = mf.terms
    if any(isinstance(term, _InteractionTerm) for term in terms.covariates):
        raise ValueError("Interaction terms are not valid for this function")
    variables = [
        (name, values)
        for name, values in _model_variables(mf, overrides, include_unused=False)
        if not name.startswith("offset(")
    ]
    if not variables:
        return None
    return _strata(variables, shortlabel=False)
