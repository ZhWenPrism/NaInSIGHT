import numpy as np
import pytest

from nainsight.graph.gnn import pretrain_graph_prior
from test_empty_graph import empty_graph
from test_gnn_settings import configuration


@pytest.mark.parametrize("fault", [
    "fractional_index", "negative_index", "out_of_range", "fractional_type",
    "unknown_type", "fractional_label", "unknown_label", "nan_node",
    "infinite_attribute", "unrepresentable_node", "attribute_rows", "empty_attributes",
])
def test_invalid_graph_arrays_fail_before_tensor_conversion(fault):
    graph = empty_graph(True)
    if fault == "fractional_index": graph["edge_index"] = graph["edge_index"] + .25
    if fault == "negative_index": graph["edge_index"][0, 0] = -1
    if fault == "out_of_range": graph["edge_index"][0, 0] = len(graph["x"])
    if fault == "fractional_type": graph["edge_type"] = graph["edge_type"] + .25
    if fault == "unknown_type": graph["edge_type"][0] = 3
    if fault == "fractional_label": graph["sign_label"] = graph["sign_label"] + .25
    if fault == "unknown_label": graph["sign_label"][0] = 3
    if fault == "nan_node": graph["x"][0, 0] = np.nan
    if fault == "infinite_attribute": graph["edge_attr"][0, 0] = np.inf
    if fault == "unrepresentable_node":
        graph["x"] = graph["x"].astype(float)
        graph["x"][0, 0] = 1e40
    if fault == "attribute_rows": graph["edge_attr"] = graph["edge_attr"][:1]
    if fault == "empty_attributes": graph["edge_attr"] = graph["edge_attr"][:, :0]
    with pytest.raises(ValueError, match="graph"):
        pretrain_graph_prior(graph, configuration(), seed=7)


def test_array_like_graph_inputs_preserve_the_same_seeded_vectors():
    graph = empty_graph(True)
    expected = pretrain_graph_prior(graph, configuration(), seed=7)
    converted = {key: value.tolist() if isinstance(value, np.ndarray) else value
                 for key, value in graph.items()}
    actual = pretrain_graph_prior(converted, configuration(), seed=7)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1] == expected[1]
