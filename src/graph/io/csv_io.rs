//! Module for CSV input/output operations on graphs
//!
//! This module provides functionality to save and load graphs to/from CSV files, preserving node
//! and edge data along with their attributes. It is designed for interoperability with external
//! tools and data storage, ensuring robust error handling for file operations and data parsing.
//!
//! # Features
//! - Save graphs to CSV files with dynamic attribute support
//! - Load graphs from CSV files with flexible parsing
//! - Preservation of graph structure, weights, and attributes
//!
//! # Examples
//!
//! Saving a graph to CSV:
//! ```rust
//! use xgraph::graph::graph::Graph;
//! use xgraph::graph::io::csv_io::CsvIO;
//! # let dir = std::env::temp_dir().join("xgraph-doc-1-2214");
//! # std::fs::create_dir_all(&dir).unwrap();
//! # let nodes_path = dir.join("nodes.csv").to_string_lossy().into_owned();
//! # let edges_path = dir.join("edges.csv").to_string_lossy().into_owned();
//!
//! let mut graph: Graph<u32, String, String> = Graph::new(false);
//! let n1 = graph.add_node("A".to_string());
//! let n2 = graph.add_node("B".to_string());
//! graph.add_edge(n1, n2, 1, "edge".to_string()).unwrap();
//! graph.save_to_csv(&nodes_path, &edges_path).unwrap();
//! ```
//!
//! Loading a graph from CSV:
//! ```rust
//! use xgraph::graph::graph::Graph;
//! use xgraph::graph::io::csv_io::CsvIO;
//! # let dir = std::env::temp_dir().join("xgraph-doc-2-2214");
//! # std::fs::create_dir_all(&dir).unwrap();
//! # let nodes_path = dir.join("nodes.csv").to_string_lossy().into_owned();
//! # let edges_path = dir.join("edges.csv").to_string_lossy().into_owned();
//! # {
//! #     std::fs::write(&nodes_path, "node_id,data\n0,A\n1,B\n").unwrap();
//! #     std::fs::write(&edges_path, "from,to,weight,data\n0,1,1,edge\n").unwrap();
//! # }
//!
//! let graph = Graph::<u32, String, String>::load_from_csv(&nodes_path, &edges_path, false).unwrap();
//! assert_eq!(graph.nodes.len(), 2);
//! ```

use crate::core::view::NodeId;
use crate::graph::graph::Graph;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::hash::Hash;
use std::io::{self, BufReader, Read, Write};

/// Trait for CSV input/output operations on graphs.
///
/// Defines methods to save a graph to CSV files and load a graph from CSV files. Supports saving
/// and loading node and edge data along with their attributes in a structured format.
///
/// # Type Parameters
/// - `W`: The weight type of the graph edges (e.g., `u32`, `f64`).
/// - `N`: The node data type.
/// - `E`: The edge data type.
///
/// # Requirements
/// - For `save_to_csv`: `W`, `N`, and `E` must implement `Display`.
/// - For `load_from_csv`: `W`, `N`, and `E` must implement `FromStr` and `Default`, with debuggable parse errors.
pub trait CsvIO<W, N, E> {
    /// Saves the graph to CSV files.
    ///
    /// Writes the graph's nodes and edges to two separate CSV files:
    /// - `nodes_file`: Contains `node_id`, `data`, and one column per attribute key.
    /// - `edges_file`: Contains `from`, `to`, `weight`, `data`, and one column per attribute key.
    ///
    /// Attributes are dynamically determined from the graph and written as additional columns.
    /// Missing attributes for a node or edge are represented as empty strings. Fields containing
    /// commas, quotes, or line breaks are quoted following the usual CSV conventions, so the
    /// output round-trips through [`load_from_csv`](CsvIO::load_from_csv).
    ///
    /// # Arguments
    /// - `nodes_file`: The path to the file where nodes will be saved.
    /// - `edges_file`: The path to the file where edges will be saved.
    ///
    /// # Returns
    /// - `Ok(())`: On successful save.
    /// - `Err(io::Error)`: If file creation or writing fails.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::graph::Graph;
    /// use xgraph::graph::io::csv_io::CsvIO;
    /// # let dir = std::env::temp_dir().join("xgraph-doc-3-2214");
    /// # std::fs::create_dir_all(&dir).unwrap();
    /// # let nodes_path = dir.join("nodes.csv").to_string_lossy().into_owned();
    /// # let edges_path = dir.join("edges.csv").to_string_lossy().into_owned();
    ///
    /// let mut graph: Graph<u32, String, String> = Graph::new(false);
    /// let n1 = graph.add_node("A".to_string());
    /// let n2 = graph.add_node("B".to_string());
    /// graph.add_edge(n1, n2, 1, "edge".to_string()).unwrap();
    /// graph.set_node_attribute(n1, "color".to_string(), "red".to_string()).unwrap();
    /// graph.save_to_csv(&nodes_path, &edges_path).unwrap();
    /// ```
    fn save_to_csv(&self, nodes_file: &str, edges_file: &str) -> io::Result<()>
    where
        W: Copy + PartialEq + std::fmt::Display,
        N: Clone + Eq + Hash + std::fmt::Debug + std::fmt::Display,
        E: Clone + std::fmt::Debug + std::fmt::Display;

    /// Loads a graph from CSV files.
    ///
    /// Reads a graph from two CSV files:
    /// - `nodes_file`: Contains `node_id`, `data`, and attribute columns.
    /// - `edges_file`: Contains `from`, `to`, `weight`, `data`, and attribute columns.
    ///
    /// Node and edge data are parsed from the CSV using `FromStr`. The node IDs stored in the file
    /// are remapped to fresh IDs on load, and edge endpoints are translated through that mapping, so
    /// graphs with non-contiguous IDs (for example after node removals) are restored correctly.
    /// Attributes are loaded dynamically based on CSV headers. Malformed lines produce an error
    /// rather than a panic.
    ///
    /// # Arguments
    /// - `nodes_file`: The path to the file containing nodes.
    /// - `edges_file`: The path to the file containing edges.
    /// - `directed`: A boolean indicating whether the loaded graph should be directed.
    ///
    /// # Returns
    /// - `Ok(Self)`: The loaded graph on success.
    /// - `Err(io::Error)`: If file reading, parsing, or graph construction fails.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::graph::Graph;
    /// use xgraph::graph::io::csv_io::CsvIO;
    /// # let dir = std::env::temp_dir().join("xgraph-doc-4-2214");
    /// # std::fs::create_dir_all(&dir).unwrap();
    /// # let nodes_path = dir.join("nodes.csv").to_string_lossy().into_owned();
    /// # let edges_path = dir.join("edges.csv").to_string_lossy().into_owned();
    /// # {
    /// #     std::fs::write(&nodes_path, "node_id,data\n0,A\n1,B\n").unwrap();
    /// #     std::fs::write(&edges_path, "from,to,weight,data\n0,1,1,edge\n").unwrap();
    /// # }
    ///
    /// let graph = Graph::<u32, String, String>::load_from_csv(&nodes_path, &edges_path, false).unwrap();
    /// assert_eq!(graph.nodes.len(), 2);
    /// assert_eq!(graph.edges.len(), 1);
    /// ```
    fn load_from_csv(nodes_file: &str, edges_file: &str, directed: bool) -> io::Result<Self>
    where
        Self: Sized,
        W: Copy + PartialEq + Default + std::str::FromStr,
        N: Clone + Eq + Hash + std::fmt::Debug + std::str::FromStr,
        E: Clone + std::fmt::Debug + Default + std::str::FromStr,
        <W as std::str::FromStr>::Err: std::fmt::Debug,
        <N as std::str::FromStr>::Err: std::fmt::Debug,
        <E as std::str::FromStr>::Err: std::fmt::Debug;
}

/// Quotes a CSV field if it contains a delimiter, quote, or line break.
///
/// Quotes inside the value are doubled, matching the convention used by spreadsheet
/// tools, so the field can be recovered exactly by [`split_csv_line`].
fn escape_csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

/// Splits CSV text into records of fields, honoring quoted sections.
///
/// Parsing whole records rather than lines is what lets a field contain a line break: the
/// writer already quotes such a field, but a reader that splits the input on newlines
/// first tears the record in half and then fails to parse the pieces.
///
/// A comma or newline inside a quoted field is data; a doubled quote inside a quoted field
/// collapses to a single quote; and a blank line separates nothing and is skipped.
fn parse_csv(input: &str) -> Vec<Vec<String>> {
    let mut records = Vec::new();
    let mut fields: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    let mut finish_record = |fields: &mut Vec<String>, current: &mut String| {
        fields.push(std::mem::take(current));
        let record = std::mem::take(fields);
        // A line holding nothing at all is not a record.
        if record.len() > 1 || !record[0].is_empty() {
            records.push(record);
        }
    };

    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    current.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(c);
            }
        } else {
            match c {
                '"' => in_quotes = true,
                ',' => fields.push(std::mem::take(&mut current)),
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    finish_record(&mut fields, &mut current);
                }
                '\n' => finish_record(&mut fields, &mut current),
                _ => current.push(c),
            }
        }
    }
    if !current.is_empty() || !fields.is_empty() {
        finish_record(&mut fields, &mut current);
    }
    records
}

/// Reads a CSV file into records.
fn read_csv_file(path: &str) -> io::Result<Vec<Vec<String>>> {
    let mut text = String::new();
    BufReader::new(File::open(path)?).read_to_string(&mut text)?;
    Ok(parse_csv(&text))
}

impl<W, N, E> CsvIO<W, N, E> for Graph<W, N, E>
where
    W: Copy + PartialEq,
    N: Clone + Eq + Hash + std::fmt::Debug,
    E: Clone + std::fmt::Debug + Default,
{
    fn save_to_csv(&self, nodes_file: &str, edges_file: &str) -> io::Result<()>
    where
        W: std::fmt::Display,
        N: std::fmt::Display,
        E: std::fmt::Display,
    {
        // Save nodes. The attribute keys form the trailing columns, sorted for a stable layout.
        let mut nodes_writer = File::create(nodes_file)?;
        let mut node_attrs: Vec<String> = self
            .nodes
            .iter()
            .flat_map(|(_, node)| node.attributes.keys())
            .collect::<HashSet<_>>()
            .into_iter()
            .cloned()
            .collect();
        node_attrs.sort();

        let mut header = vec!["node_id".to_string(), "data".to_string()];
        header.extend(node_attrs.iter().map(|k| escape_csv_field(k)));
        writeln!(nodes_writer, "{}", header.join(","))?;

        for (id, node) in self.nodes.iter() {
            let mut row = vec![id.to_string(), escape_csv_field(&node.data.to_string())];
            row.extend(node_attrs.iter().map(|key| {
                node.attributes
                    .get(key)
                    .map_or(String::new(), |v| escape_csv_field(&v.to_string()))
            }));
            writeln!(nodes_writer, "{}", row.join(","))?;
        }

        // Save edges using the same scheme, prefixed by the endpoints and weight.
        let mut edges_writer = File::create(edges_file)?;
        let mut edge_attrs: Vec<String> = self
            .edges
            .iter()
            .flat_map(|(_, edge)| edge.attributes.keys())
            .collect::<HashSet<_>>()
            .into_iter()
            .cloned()
            .collect();
        edge_attrs.sort();

        let mut header = vec![
            "from".to_string(),
            "to".to_string(),
            "weight".to_string(),
            "data".to_string(),
        ];
        header.extend(edge_attrs.iter().map(|k| escape_csv_field(k)));
        writeln!(edges_writer, "{}", header.join(","))?;

        for (_, edge) in self.edges.iter() {
            let mut row = vec![
                edge.from.to_string(),
                edge.to.to_string(),
                edge.weight.to_string(),
                escape_csv_field(&edge.data.to_string()),
            ];
            row.extend(edge_attrs.iter().map(|key| {
                edge.attributes
                    .get(key)
                    .map_or(String::new(), |v| escape_csv_field(&v.to_string()))
            }));
            writeln!(edges_writer, "{}", row.join(","))?;
        }

        Ok(())
    }

    fn load_from_csv(nodes_file: &str, edges_file: &str, directed: bool) -> io::Result<Self>
    where
        W: Default + std::str::FromStr,
        N: std::str::FromStr,
        E: std::str::FromStr,
        <W as std::str::FromStr>::Err: std::fmt::Debug,
        <N as std::str::FromStr>::Err: std::fmt::Debug,
        <E as std::str::FromStr>::Err: std::fmt::Debug,
    {
        let mut graph = Graph::new(directed);

        // Load nodes. The original IDs are remapped to freshly allocated ones, and the
        // mapping is reused below to translate edge endpoints.
        let node_records = read_csv_file(nodes_file)?;
        let (header, rows) = node_records
            .split_first()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty nodes file"))?;
        let attr_keys: Vec<String> = header.iter().skip(2).cloned().collect();

        // File IDs are plain integers; the graph issues identifiers of its own.
        let mut id_map: HashMap<usize, NodeId> = HashMap::new();
        for parts in rows {
            let original_id: usize = parts
                .first()
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "Node line is missing an ID")
                })?
                .parse()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Node ID parse error: {:?}", e),
                    )
                })?;
            let data = parts
                .get(1)
                .map(String::as_str)
                .unwrap_or("")
                .parse()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Node data parse error: {:?}", e),
                    )
                })?;
            let node = graph.add_node(data);
            id_map.insert(original_id, node);

            for (key, value) in attr_keys.iter().zip(parts.iter().skip(2)) {
                if !value.is_empty() {
                    graph.set_node_attribute(node, key.clone(), value.clone())?;
                }
            }
        }

        // Load edges, translating endpoints through the ID map built above.
        let edge_records = read_csv_file(edges_file)?;
        let (header, rows) = edge_records
            .split_first()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty edges file"))?;
        let attr_keys: Vec<String> = header.iter().skip(4).cloned().collect();

        for parts in rows {
            if parts.len() < 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Edge record has too few fields: {:?}", parts),
                ));
            }
            let from_raw: usize = parts[0].parse().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Edge 'from' parse error: {:?}", e),
                )
            })?;
            let to_raw: usize = parts[1].parse().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Edge 'to' parse error: {:?}", e),
                )
            })?;
            let weight = parts[2].parse().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Weight parse error: {:?}", e),
                )
            })?;
            let data = parts[3].parse().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Edge data parse error: {:?}", e),
                )
            })?;

            let from = id_map
                .get(&from_raw)
                .copied()
                .unwrap_or_else(|| NodeId::from_index(from_raw));
            let to = id_map
                .get(&to_raw)
                .copied()
                .unwrap_or_else(|| NodeId::from_index(to_raw));

            graph.add_edge(from, to, weight, data).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Add edge error: {:?}", e),
                )
            })?;

            for (key, value) in attr_keys.iter().zip(parts.iter().skip(4)) {
                if !value.is_empty() {
                    graph.set_edge_attribute(from, to, key.clone(), value.clone())?;
                }
            }
        }

        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests that node/edge data and attributes survive a save/load round-trip.
    #[test]
    fn test_csv_io() {
        let mut graph = Graph::<u32, String, String>::new(false);
        let n1 = graph.add_node("A".to_string());
        let n2 = graph.add_node("B".to_string());
        graph.add_edge(n1, n2, 1, "edge".to_string()).unwrap();
        graph
            .set_node_attribute(n1, "color".to_string(), "red".to_string())
            .unwrap();
        graph
            .set_edge_attribute(n1, n2, "type".to_string(), "road".to_string())
            .unwrap();

        graph
            .save_to_csv("test_io_nodes.csv", "test_io_edges.csv")
            .unwrap();
        let loaded_graph = Graph::<u32, String, String>::load_from_csv(
            "test_io_nodes.csv",
            "test_io_edges.csv",
            false,
        )
        .unwrap();

        assert_eq!(graph.nodes.len(), loaded_graph.nodes.len());
        assert_eq!(graph.edges.len(), loaded_graph.edges.len());
        assert_eq!(
            loaded_graph.get_node_attribute(n1, "color"),
            Some(&"red".to_string())
        );
        assert_eq!(
            loaded_graph.get_edge_attribute(n1, n2, "type"),
            Some(&"road".to_string())
        );
        let edges = loaded_graph.get_all_edges();
        assert_eq!(edges[0].3, "edge".to_string());
    }

    /// Values containing the field delimiter must be quoted and recovered intact.
    #[test]
    fn test_csv_io_quoted_values() {
        let mut graph = Graph::<u32, String, String>::new(true);
        let n1 = graph.add_node("Paris, France".to_string());
        let n2 = graph.add_node("Berlin".to_string());
        graph
            .add_edge(n1, n2, 5, "rail, high-speed".to_string())
            .unwrap();

        graph
            .save_to_csv("test_quote_nodes.csv", "test_quote_edges.csv")
            .unwrap();
        let loaded = Graph::<u32, String, String>::load_from_csv(
            "test_quote_nodes.csv",
            "test_quote_edges.csv",
            true,
        )
        .unwrap();

        assert_eq!(
            loaded.get_node_attribute(n1, "missing"),
            None,
            "no spurious attributes should appear"
        );
        let nodes: Vec<_> = loaded.all_nodes().map(|(_, d)| d.clone()).collect();
        assert!(nodes.contains(&"Paris, France".to_string()));
        assert_eq!(loaded.get_all_edges()[0].3, "rail, high-speed".to_string());
    }

    /// Edges must still connect the right nodes when the saved IDs are non-contiguous.
    #[test]
    fn test_csv_io_remaps_sparse_ids() {
        let mut graph = Graph::<u32, String, String>::new(true);
        let a = graph.add_node("A".to_string());
        let b = graph.add_node("B".to_string());
        let c = graph.add_node("C".to_string());
        graph.add_edge(a, c, 7, "ac".to_string()).unwrap();
        // Remove the middle node so the surviving IDs (0 and 2) are sparse.
        graph.remove_node(b).unwrap();

        graph
            .save_to_csv("test_sparse_nodes.csv", "test_sparse_edges.csv")
            .unwrap();
        let loaded = Graph::<u32, String, String>::load_from_csv(
            "test_sparse_nodes.csv",
            "test_sparse_edges.csv",
            true,
        )
        .unwrap();

        assert_eq!(loaded.nodes.len(), 2);
        assert_eq!(loaded.edges.len(), 1);
        let (from, to, weight, data) = loaded.get_all_edges()[0].clone();
        assert_eq!(weight, 7);
        assert_eq!(data, "ac".to_string());
        assert_eq!(
            loaded.all_nodes().find(|(id, _)| *id == from).unwrap().1,
            "A"
        );
        assert_eq!(loaded.all_nodes().find(|(id, _)| *id == to).unwrap().1, "C");
    }
}
