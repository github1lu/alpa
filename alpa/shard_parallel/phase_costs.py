"""Cost accounting for sharded training stages. No changes to the objective."""
from typing import NamedTuple, Union

import numpy as np


class PhaseCosts(NamedTuple):
    """F, upstream gradient B and local gradient W, all in the same units."""
    forward: Union[float, np.ndarray]
    backward: Union[float, np.ndarray]
    weight: Union[float, np.ndarray]

    @property
    def total(self):
        return self.forward + self.backward + self.weight


def selected_node_costs(c, d, r, edges, s_val, e_val):
    """Account for each selected ILP term once, in solver objective units.

    Charge a resharding to the second endpoint of the serialized edge.
    Simplified XLA edges need not preserve the original dataflow direction.
    """
    costs = np.array([float(c[i][k]) + float(d[i][k])
                      for i, k in enumerate(s_val)], dtype=np.float64)
    for i, (_, dst) in enumerate(edges):
        costs[dst] += r[i][e_val[i]]
    return costs


def group_node_costs(costs, node_phases):
    """Group a labeled solver graph. Labels must follow the solver's node IDs."""
    totals = dict.fromkeys(("F", "B", "W"), 0.)
    if len(node_phases) != len(costs):
        raise ValueError("Expected one phase per ILP node")
    for phase, cost in zip(node_phases, costs):
        if phase not in totals:
            raise ValueError("Expected F, B or W for each ILP node")
        totals[phase] += float(cost)
    return PhaseCosts(*totals.values())
