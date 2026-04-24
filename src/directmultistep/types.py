"""central definitions for custom type aliases and data structures."""

from typing import NewType, TypedDict

SmilesStr = NewType("SmilesStr", str)

# --- route data structure types ---


class RouteTreeDict(TypedDict, total=False):
    """
    a recursive dictionary representation of a multistep route.
    """

    smiles: str
    children: list["RouteTreeDict"]


class RouteDict(TypedDict, total=True):
    """
    a typed dictionary representing raw route input loaded before conversion to a RouteNode.
    """

    smiles: str
    children: list["RouteDict"]
