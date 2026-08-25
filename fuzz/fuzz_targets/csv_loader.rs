//! Fuzz target for the CSV loader, which is the only part of the library that consumes
//! input it did not produce.
//!
//! The contract is that malformed input is reported as an error. Any panic, and any graph
//! that comes back failing its own consistency check, is a bug.
//!
//! Run with `cargo +nightly fuzz run csv_loader` from the repository root.

#![no_main]

use libfuzzer_sys::fuzz_target;
use xgraph::graph::io::csv_io::CsvIO;
use xgraph::graph::Graph;

fuzz_target!(|input: (&str, &str)| {
    let (nodes_text, edges_text) = input;

    let Ok(dir) = tempfile::tempdir() else { return };
    let nodes_path = dir.path().join("nodes.csv");
    let edges_path = dir.path().join("edges.csv");
    if std::fs::write(&nodes_path, nodes_text).is_err()
        || std::fs::write(&edges_path, edges_text).is_err()
    {
        return;
    }

    let loaded = Graph::<u32, String, String>::load_from_csv(
        &nodes_path.to_string_lossy(),
        &edges_path.to_string_lossy(),
        false,
    );

    // Whatever the input was, a graph that loads must be internally consistent.
    if let Ok(graph) = loaded {
        assert!(graph.validate_graph(), "loaded an inconsistent graph");
    }
});
