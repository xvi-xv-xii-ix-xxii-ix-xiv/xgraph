//! Property-based tests for the invariants a graph is supposed to maintain.
//!
//! These drive the public API with randomly generated operation sequences and assert what
//! must hold afterwards, whatever the sequence was. Example-based tests check the cases an
//! author thought of; these check the ones nobody did — the Leiden connectivity failure
//! that this refactor uncovered depended on hash iteration order, which no fixed example
//! would have exercised.

#![cfg(feature = "graph")]

use proptest::prelude::*;
use std::collections::HashSet;
use xgraph::core::{
    Bridges, Connectivity, DominatingSet, EdgeId, GraphView, NodeId, ShortestPath, Traversal,
};
use xgraph::graph::Graph;

/// One mutation of a graph under test.
#[derive(Debug, Clone)]
enum Operation {
    AddNode,
    /// Endpoints are given as fractions of the live node list, so they stay in range as the
    /// graph grows and shrinks.
    AddEdge {
        from: usize,
        to: usize,
        weight: u32,
    },
    RemoveNode(usize),
    RemoveEdge(usize),
}

fn operation_strategy() -> impl Strategy<Value = Operation> {
    prop_oneof![
        3 => Just(Operation::AddNode),
        6 => (any::<usize>(), any::<usize>(), 1u32..100).prop_map(|(from, to, weight)| {
            Operation::AddEdge { from, to, weight }
        }),
        1 => any::<usize>().prop_map(Operation::RemoveNode),
        2 => any::<usize>().prop_map(Operation::RemoveEdge),
    ]
}

/// Applies a sequence of operations, indexing into whatever nodes and edges exist.
fn build(directed: bool, operations: &[Operation]) -> Graph<u32, usize, ()> {
    let mut graph = Graph::<u32, usize, ()>::new(directed);
    let mut counter = 0;

    for operation in operations {
        let nodes = graph.node_id_vec();
        match operation {
            Operation::AddNode => {
                graph.add_node(counter);
                counter += 1;
            }
            Operation::AddEdge { from, to, weight } => {
                if nodes.is_empty() {
                    continue;
                }
                let from = nodes[from % nodes.len()];
                let to = nodes[to % nodes.len()];
                graph.add_edge(from, to, *weight, ()).unwrap();
            }
            Operation::RemoveNode(which) => {
                if nodes.is_empty() {
                    continue;
                }
                graph.remove_node(nodes[which % nodes.len()]).unwrap();
            }
            Operation::RemoveEdge(which) => {
                let edges: Vec<_> = graph.all_edges().map(|(id, _)| id).collect();
                if edges.is_empty() {
                    continue;
                }
                graph.remove_edge_by_id(edges[which % edges.len()]).unwrap();
            }
        }
    }
    graph
}

proptest! {
    /// The structure stays self-consistent no matter what sequence of edits it went through.
    /// This is the invariant that removals used to break by leaving stale neighbour entries
    /// and orphaned edge-index buckets behind.
    #[test]
    fn graph_stays_consistent_under_arbitrary_edits(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..60),
    ) {
        let graph = build(directed, &operations);
        prop_assert!(graph.validate_graph());
    }

    /// Every edge reported between a pair really joins that pair, and every edge in the
    /// graph is findable from its own endpoints.
    #[test]
    fn the_edge_index_agrees_with_the_edges(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..60),
    ) {
        let graph = build(directed, &operations);

        for (id, edge) in graph.all_edges() {
            prop_assert!(graph.edges_between(edge.from, edge.to).contains(&id));
            prop_assert!(graph.edges_between(edge.to, edge.from).contains(&id) || directed);
        }
    }

    /// Adjacency and edge storage describe the same graph: the links out of every node,
    /// counted together, come to twice the edge count undirected and once directed.
    #[test]
    fn degrees_sum_to_the_edge_count(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..60),
    ) {
        let graph = build(directed, &operations);
        let total: usize = graph.node_id_vec().into_iter().map(|n| graph.degree(n)).sum();

        if directed {
            prop_assert_eq!(total, graph.edge_count());
        } else {
            prop_assert_eq!(total, graph.edge_count() * 2);
        }
    }

    /// Components partition the nodes: every node appears in exactly one.
    #[test]
    fn components_partition_the_nodes(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..60),
    ) {
        let graph = build(directed, &operations);
        let components = graph.connected_components().unwrap();

        let mut seen: Vec<NodeId> = components.iter().flatten().copied().collect();
        seen.sort_unstable();
        let mut expected = graph.node_id_vec();
        expected.sort_unstable();
        prop_assert_eq!(seen, expected);
    }

    /// Each weakly connected component really is connected, and nodes in different
    /// components really are unreachable from one another.
    #[test]
    fn weak_components_are_exactly_the_reachable_sets(
        operations in prop::collection::vec(operation_strategy(), 0..40),
    ) {
        let graph = build(false, &operations);

        for component in graph.weakly_connected_components().unwrap() {
            let reachable = graph.reachable_from(component[0]).unwrap();
            let component: HashSet<NodeId> = component.into_iter().collect();
            prop_assert_eq!(reachable, component);
        }
    }

    /// A bridge is by definition an edge whose removal splits a component, so removing one
    /// must raise the component count — and removing a non-bridge must not.
    #[test]
    fn bridges_are_exactly_the_edges_whose_removal_disconnects(
        operations in prop::collection::vec(operation_strategy(), 0..30),
    ) {
        let graph = build(false, &operations);
        let bridges: HashSet<EdgeId> = graph.bridge_edges().unwrap().into_iter().collect();
        let before = graph.weakly_connected_components().unwrap().len();

        for (id, _) in graph.all_edges() {
            let mut without = graph.clone();
            without.remove_edge_by_id(id).unwrap();
            let after = without.weakly_connected_components().unwrap().len();

            prop_assert_eq!(
                bridges.contains(&id),
                after > before,
                "edge {} : reported as bridge = {}, components {} -> {}",
                id, bridges.contains(&id), before, after
            );
        }
    }

    /// Dijkstra's distances obey the triangle inequality along every edge, which is what it
    /// means for them to be shortest.
    #[test]
    fn shortest_distances_cannot_be_improved(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..40),
    ) {
        let graph = build(directed, &operations);
        let Some(start) = graph.node_ids().next() else { return Ok(()); };
        let distances = graph.dijkstra(start).unwrap();

        for node in graph.node_id_vec() {
            let Some(&here) = distances.get(&node) else { continue };
            for link in graph.links(node) {
                let there = *distances.get(&link.target)
                    .expect("a node reachable from a reachable node has a distance");
                prop_assert!(there <= here + link.weight);
            }
        }
    }

    /// A node is reachable from the start exactly when Dijkstra assigned it a distance.
    #[test]
    fn dijkstra_reaches_what_traversal_reaches(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..40),
    ) {
        let graph = build(directed, &operations);
        let Some(start) = graph.node_ids().next() else { return Ok(()); };

        let by_distance: HashSet<NodeId> = graph.dijkstra(start).unwrap().into_keys().collect();
        prop_assert_eq!(by_distance, graph.reachable_from(start).unwrap());
    }

    /// The greedy dominating set really dominates: every node is in it or next to it.
    #[test]
    fn the_dominating_set_dominates(
        directed in any::<bool>(),
        operations in prop::collection::vec(operation_strategy(), 0..40),
    ) {
        let graph = build(directed, &operations);
        let dominating = graph.dominating_set().unwrap();
        prop_assert!(graph.is_dominating_set(&dominating));
    }

    /// An undirected graph has a cycle exactly when it has more edges than a spanning
    /// forest would.
    #[test]
    fn cycles_appear_exactly_when_edges_exceed_a_spanning_forest(
        operations in prop::collection::vec(operation_strategy(), 0..40),
    ) {
        let graph = build(false, &operations);
        let components = graph.weakly_connected_components().unwrap().len();
        let forest_size = graph.node_count().saturating_sub(components);

        prop_assert_eq!(graph.has_cycle().unwrap(), graph.edge_count() > forest_size);
    }
}
