//! Round-trip tests for CSV import and export.
//!
//! Everything here writes to a temporary directory. The doctests used to write their
//! sample files into the working directory, which is why a dozen stray `*.csv` files sat
//! in the repository root.

#![cfg(feature = "graph")]

use std::collections::HashMap;
use tempfile::TempDir;
use xgraph::core::GraphView;
use xgraph::graph::io::csv_io::CsvIO;
use xgraph::graph::Graph;

/// Paths for a nodes/edges pair inside a fresh temporary directory.
fn paths(dir: &TempDir) -> (String, String) {
    (
        dir.path().join("nodes.csv").to_string_lossy().into_owned(),
        dir.path().join("edges.csv").to_string_lossy().into_owned(),
    )
}

/// Compares two graphs by structure and payload, ignoring the particular IDs assigned.
fn same_shape(left: &Graph<u32, String, String>, right: &Graph<u32, String, String>) {
    assert_eq!(left.node_count(), right.node_count());
    assert_eq!(left.edge_count(), right.edge_count());

    let payload = |graph: &Graph<u32, String, String>| {
        let mut edges: Vec<(String, String, u32, String)> = graph
            .all_edges()
            .map(|(_, edge)| {
                (
                    graph.node(edge.from).unwrap().data.clone(),
                    graph.node(edge.to).unwrap().data.clone(),
                    edge.weight,
                    edge.data.clone(),
                )
            })
            .collect();
        edges.sort();
        edges
    };
    assert_eq!(payload(left), payload(right));
}

#[test]
fn a_graph_survives_a_save_and_load() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let mut graph = Graph::<u32, String, String>::new(false);
    let a = graph.add_node("Oslo".into());
    let b = graph.add_node("Bergen".into());
    let c = graph.add_node("Trondheim".into());
    graph.add_edge(a, b, 500, "rail".into()).unwrap();
    graph.add_edge(b, c, 700, "road".into()).unwrap();

    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false).unwrap();

    same_shape(&graph, &loaded);
}

#[test]
fn attributes_survive_a_round_trip() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let mut graph = Graph::<u32, String, String>::new(false);
    let a = graph.add_node("A".into());
    let b = graph.add_node("B".into());
    graph.add_edge(a, b, 1, "link".into()).unwrap();
    graph
        .set_node_attribute(a, "colour".into(), "red".into())
        .unwrap();
    graph
        .set_edge_attribute(a, b, "mode".into(), "rail".into())
        .unwrap();

    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false).unwrap();

    assert_eq!(loaded.get_node_attribute(a, "colour"), Some(&"red".into()));
    assert_eq!(
        loaded.get_edge_attribute(a, b, "mode"),
        Some(&"rail".into())
    );
}

/// Fields containing the separator, quotes or newlines must come back unchanged.
#[test]
fn awkward_field_contents_survive_a_round_trip() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let awkward = [
        "plain",
        "with,comma",
        "with\"quote",
        "with\nnewline",
        "  padded  ",
        "",
    ];

    let mut graph = Graph::<u32, String, String>::new(false);
    let ids: Vec<_> = awkward
        .iter()
        .map(|name| graph.add_node((*name).into()))
        .collect();
    for pair in ids.windows(2) {
        graph
            .add_edge(pair[0], pair[1], 1, "a,b\"c".into())
            .unwrap();
    }

    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false).unwrap();

    same_shape(&graph, &loaded);
}

/// A graph saved after removals has non-contiguous node IDs; the loader has to translate
/// the IDs the file names into the ones it assigns, or the edges point at the wrong nodes.
#[test]
fn sparse_node_ids_are_remapped_on_load() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let mut graph = Graph::<u32, String, String>::new(false);
    let a = graph.add_node("A".into());
    let doomed = graph.add_node("gone".into());
    let b = graph.add_node("B".into());
    graph.remove_node(doomed).unwrap();
    graph.add_edge(a, b, 9, "link".into()).unwrap();

    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false).unwrap();

    same_shape(&graph, &loaded);
    assert!(loaded.validate_graph());
}

#[test]
fn parallel_edges_survive_a_round_trip() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let mut graph = Graph::<u32, String, String>::new(false);
    let a = graph.add_node("A".into());
    let b = graph.add_node("B".into());
    graph.add_edge(a, b, 1, "rail".into()).unwrap();
    graph.add_edge(a, b, 2, "road".into()).unwrap();

    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false).unwrap();

    assert_eq!(loaded.edges_between(a, b).len(), 2);
    same_shape(&graph, &loaded);
}

#[test]
fn a_missing_file_is_an_error_not_a_panic() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let result = Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false);
    assert!(result.is_err());
}

/// Malformed input must be rejected rather than silently producing a broken graph.
#[test]
fn malformed_rows_are_rejected() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    std::fs::write(&nodes_file, "node_id,data\n0,A\n1,B\n").unwrap();
    std::fs::write(&edges_file, "from,to,weight,data\n0,1,not-a-number,link\n").unwrap();

    let result = Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false);
    assert!(result.is_err(), "a non-numeric weight must not be accepted");
}

#[test]
fn an_empty_graph_round_trips() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let graph = Graph::<u32, String, String>::new(true);
    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, true).unwrap();

    assert_eq!(loaded.node_count(), 0);
    assert_eq!(loaded.edge_count(), 0);
}

/// Attribute columns are discovered from the header, so a graph where only some nodes
/// carry a given attribute must still round-trip.
#[test]
fn sparse_attributes_round_trip() {
    let dir = TempDir::new().unwrap();
    let (nodes_file, edges_file) = paths(&dir);

    let mut graph = Graph::<u32, String, String>::new(false);
    let a = graph.add_node("A".into());
    let b = graph.add_node("B".into());
    let c = graph.add_node("C".into());
    graph.add_edge(a, b, 1, "x".into()).unwrap();
    graph.add_edge(b, c, 1, "y".into()).unwrap();
    graph
        .set_node_attribute(b, "only-on-b".into(), "yes".into())
        .unwrap();

    graph.save_to_csv(&nodes_file, &edges_file).unwrap();
    let loaded =
        Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false).unwrap();

    let attributes: HashMap<&str, Option<&String>> = HashMap::from([
        ("a", loaded.get_node_attribute(a, "only-on-b")),
        ("b", loaded.get_node_attribute(b, "only-on-b")),
        ("c", loaded.get_node_attribute(c, "only-on-b")),
    ]);
    assert_eq!(attributes["b"], Some(&"yes".to_string()));
    assert_eq!(attributes["a"], None);
    assert_eq!(attributes["c"], None);
}

mod properties {
    use super::*;
    use proptest::prelude::*;

    /// Any text at all must survive a round-trip through a CSV field. The writer already
    /// quoted awkward values; the reader used to split the input on newlines first, so a
    /// value containing one came back as a parse failure.
    fn field_text() -> impl Strategy<Value = String> {
        prop_oneof![
            2 => "[a-zA-Z0-9 ]{0,12}",
            1 => Just(String::new()),
            3 => prop::collection::vec(
                prop_oneof![
                    Just(','), Just('"'), Just('\n'), Just('\r'),
                    Just(' '), Just('a'), Just('Z'), Just('7'), Just('\t'),
                ],
                0..8,
            ).prop_map(|chars| chars.into_iter().collect()),
        ]
    }

    proptest! {
        #[test]
        fn arbitrary_field_text_round_trips(
            names in prop::collection::vec(field_text(), 1..6),
            edge_label in field_text(),
            attribute in field_text(),
        ) {
            let dir = TempDir::new().unwrap();
            let (nodes_file, edges_file) = paths(&dir);

            let mut graph = Graph::<u32, String, String>::new(false);
            let ids: Vec<_> = names.iter().map(|n| graph.add_node(n.clone())).collect();
            for pair in ids.windows(2) {
                graph.add_edge(pair[0], pair[1], 3, edge_label.clone()).unwrap();
            }
            if !attribute.is_empty() {
                graph.set_node_attribute(ids[0], "note".into(), attribute.clone()).unwrap();
            }

            graph.save_to_csv(&nodes_file, &edges_file).unwrap();
            let loaded =
                Graph::<u32, String, String>::load_from_csv(&nodes_file, &edges_file, false)
                    .unwrap();

            prop_assert_eq!(loaded.node_count(), graph.node_count());
            prop_assert_eq!(loaded.edge_count(), graph.edge_count());

            let mut loaded_names: Vec<String> =
                loaded.all_nodes().map(|(_, data)| data.clone()).collect();
            let mut expected = names.clone();
            loaded_names.sort();
            expected.sort();
            prop_assert_eq!(loaded_names, expected);

            if !attribute.is_empty() {
                prop_assert_eq!(
                    loaded.get_node_attribute(ids[0], "note"),
                    Some(&attribute)
                );
            }
        }
    }
}
