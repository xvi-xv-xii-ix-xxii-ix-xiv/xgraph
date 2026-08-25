//! Round-trip tests for the optional `serde` feature.
//!
//! Serialising a graph has to preserve more than its shape: the identifiers a caller is
//! holding must still address the same nodes afterwards, which means the generation
//! counters have to survive the trip too.

#![cfg(all(feature = "serde", feature = "graph"))]

use xgraph::core::{GraphView, NodeId, ShortestPath};
use xgraph::graph::Graph;

fn sample() -> (Graph<u32, String, String>, Vec<NodeId>) {
    let mut graph = Graph::<u32, String, String>::new(false);
    let ids: Vec<_> = ["Oslo", "Bergen", "Trondheim"]
        .iter()
        .map(|name| graph.add_node((*name).into()))
        .collect();
    graph.add_edge(ids[0], ids[1], 500, "rail".into()).unwrap();
    graph.add_edge(ids[1], ids[2], 700, "road".into()).unwrap();
    graph
        .set_node_attribute(ids[0], "country".into(), "NO".into())
        .unwrap();
    (graph, ids)
}

#[test]
fn a_graph_round_trips_through_json() {
    let (graph, ids) = sample();

    let json = serde_json::to_string(&graph).unwrap();
    let restored: Graph<u32, String, String> = serde_json::from_str(&json).unwrap();

    assert_eq!(restored.node_count(), graph.node_count());
    assert_eq!(restored.edge_count(), graph.edge_count());
    assert!(restored.validate_graph());

    for &id in &ids {
        assert_eq!(
            restored.node(id).map(|n| n.data.clone()),
            graph.node(id).map(|n| n.data.clone())
        );
    }
    assert_eq!(
        restored.get_node_attribute(ids[0], "country"),
        Some(&"NO".to_string())
    );
}

#[test]
fn algorithms_agree_before_and_after_a_round_trip() {
    let (graph, ids) = sample();
    let restored: Graph<u32, String, String> =
        serde_json::from_str(&serde_json::to_string(&graph).unwrap()).unwrap();

    assert_eq!(
        restored.dijkstra(ids[0]).unwrap(),
        graph.dijkstra(ids[0]).unwrap()
    );
}

/// A stale identifier must stay stale across serialisation: if the generation counters were
/// dropped, an ID that no longer resolves would start resolving again after a round trip.
#[test]
fn generations_survive_serialisation() {
    let mut graph = Graph::<u32, String, ()>::new(false);
    let doomed = graph.add_node("first".into());
    graph.remove_node(doomed).unwrap();
    let replacement = graph.add_node("second".into());

    let restored: Graph<u32, String, ()> =
        serde_json::from_str(&serde_json::to_string(&graph).unwrap()).unwrap();

    assert!(!restored.contains_node(doomed));
    assert_eq!(restored.node(replacement).unwrap().data, "second");
}

#[test]
fn parallel_edges_survive_a_round_trip() {
    let mut graph = Graph::<u32, String, String>::new(false);
    let a = graph.add_node("A".into());
    let b = graph.add_node("B".into());
    graph.add_edge(a, b, 1, "rail".into()).unwrap();
    graph.add_edge(a, b, 2, "road".into()).unwrap();

    let restored: Graph<u32, String, String> =
        serde_json::from_str(&serde_json::to_string(&graph).unwrap()).unwrap();

    assert_eq!(restored.edges_between(a, b).len(), 2);
    assert!(restored.validate_graph());
}
