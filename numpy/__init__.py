"""A minimal stub of the NumPy API required for the sample neural network code."""
from __future__ import annotations

import math
from typing import Any, Union

Number = Union[int, float]


def _to_nested_list(value: Any) -> Any:
    if isinstance(value, Array):
        return value._data
    if isinstance(value, (list, tuple)):
        return [_to_nested_list(item) for item in value]
    return float(value)


def _is_sequence(value: Any) -> bool:
    return isinstance(value, list)


def _elementwise(a: Any, b: Any, op) -> Any:
    if _is_sequence(a) and _is_sequence(b):
        return [_elementwise(x, y, op) for x, y in zip(a, b)]
    if _is_sequence(a):
        return [_elementwise(x, b, op) for x in a]
    if _is_sequence(b):
        return [_elementwise(a, y, op) for y in b]
    return op(a, b)


def _unary(a: Any, op) -> Any:
    if _is_sequence(a):
        return [_unary(x, op) for x in a]
    return op(a)


def _shape(value: Any) -> tuple[int, ...]:
    if not _is_sequence(value):
        return ()
    if not value:
        return (0,)
    first = value[0]
    return (len(value),) + _shape(first)


class Array:
    """A very small array implementation that mimics NumPy arrays for this sample."""

    def __init__(self, data: Any):
        self._data = _to_nested_list(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return _shape(self._data)

    def tolist(self) -> Any:
        return _to_nested_list(self._data)

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int) -> Any:
        value = self._data[index]
        if _is_sequence(value):
            return Array(value)
        return value

    def __repr__(self) -> str:
        return f"array({self._data})"

    def _binary_op(self, other: Any, op) -> "Array":
        other_data = _to_nested_list(other)
        return Array(_elementwise(self._data, other_data, op))

    def __add__(self, other: Any) -> "Array":
        return self._binary_op(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "Array":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Array":
        return self._binary_op(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "Array":
        return Array(_elementwise(other, self._data, lambda a, b: a - b))

    def __mul__(self, other: Any) -> "Array":
        return self._binary_op(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "Array":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Array":
        return self._binary_op(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> "Array":
        return Array(_elementwise(other, self._data, lambda a, b: a / b))

    def __neg__(self) -> "Array":
        return Array(_unary(self._data, lambda a: -a))


def array(data: Any) -> Array:
    return Array(data)


def dot(a: Any, b: Any) -> Array | Number:
    a_data = _to_nested_list(a)
    b_data = _to_nested_list(b)
    a_shape = _shape(a_data)
    b_shape = _shape(b_data)

    if len(a_shape) == 1 and len(b_shape) == 2:
        if a_shape[0] != b_shape[0]:
            raise ValueError("shapes are not aligned for dot product")
        result = []
        for column in zip(*b_data):
            result.append(sum(ai * bi for ai, bi in zip(a_data, column)))
        return Array(result)

    if len(a_shape) == 2 and len(b_shape) == 1:
        if a_shape[1] != b_shape[0]:
            raise ValueError("shapes are not aligned for dot product")
        result = []
        for row in a_data:
            result.append(sum(ai * bi for ai, bi in zip(row, b_data)))
        return Array(result)

    if len(a_shape) == 1 and len(b_shape) == 1:
        if a_shape[0] != b_shape[0]:
            raise ValueError("shapes are not aligned for dot product")
        return sum(ai * bi for ai, bi in zip(a_data, b_data))

    raise NotImplementedError("dot product only supports 1D and 2D arrays in this stub")


def exp(x: Any) -> Array | Number:
    if isinstance(x, Array):
        return Array(_unary(x._data, math.exp))
    if _is_sequence(x):
        return Array(_unary(x, math.exp))
    return math.exp(x)
