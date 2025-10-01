"""central definitions for custom type aliases and data structures."""

from typing import TYPE_CHECKING, Any, NewType, TypedDict

# --- tensor types ---
if TYPE_CHECKING:
    import torch

    type Tensor = torch.Tensor
else:
    type Tensor = Any

type TensorDict = dict[str, Tensor]
SmilesStr = NewType("SmilesStr", str)

# --- route data structure types ---


class LegacyRouteDict(TypedDict, total=False):
    """
    a recursive dictionary representing multistep route. Representation used to train v1 of DMS.
    """

    smiles: str
    children: list["LegacyRouteDict"]


class RouteDict(TypedDict, total=True):
    """
    a typed dictionary representing the raw structure of a synthesis route. Primarily used for typing when loading from raw data before converting to a RouteNode object. Using LegacyRouteDict (w/ total=False) would lead to unnecessary code complexity.
    """

    smiles: str
    children: list["RouteDict"]
