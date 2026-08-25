use crate::core::view::Generations;
use crate::hgraph::{h_edge::HEdge, h_node::HNode};
use slab::Slab;
use std::collections::HashMap;
use std::fmt::Debug;

/// Error type for heterogeneous graph operations.
///
/// Replaces the `String` errors and bare `bool` returns the graph used to report failures
/// with, so that callers can match on the cause instead of parsing a message or guessing
/// why an operation returned `false`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HGraphError {
    /// Indicates that no node with the given ID exists.
    #[error("Invalid node ID: {0}")]
    InvalidNodeId(NodeId),
    /// Indicates that no edge with the given ID exists.
    #[error("Invalid edge ID: {0}")]
    InvalidEdgeId(EdgeId),
}

pub use crate::core::view::{EdgeId, NodeId};

/// A heterogeneous multigraph implementation based on traits.
///
/// This structure represents a graph where nodes and edges can have custom data types,
/// supporting multiple edges between the same pair of nodes (multigraph behavior).
/// It uses `Slab` for efficient storage and retrieval of nodes and edges.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeterogeneousGraph<W, N, E>
where
    W: Copy + PartialEq + Debug,
    N: crate::hgraph::h_node::NodeType,
    E: crate::hgraph::h_edge::EdgeType,
{
    /// Storage for the graph's nodes.
    pub nodes: Slab<HNode<W, N>>,
    /// Storage for the graph's edges.
    pub edges: Slab<HEdge<W, E>>,
    /// Indicates whether the graph is directed.
    pub directed: bool,
    /// Maps a normalized `(from, to)` pair to the IDs of the edges connecting them.
    ///
    /// Without it, every lookup of the edges between two nodes had to scan the whole edge
    /// store — the worst place for a linear scan in a type whose reason for existing is
    /// holding many parallel edges.
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::core::serde_util::map_as_pairs")
    )]
    edge_index: HashMap<(NodeId, NodeId), Vec<EdgeId>>,
    /// Reuse counters for node slots, so an identifier held across a removal stops
    /// resolving rather than silently addressing whatever node took the slot.
    node_generations: Generations,
    /// Reuse counters for edge slots.
    edge_generations: Generations,
}

/// Identifier-level access, available under the struct's own bounds so that the
/// [`GraphView`](crate::core::GraphView) adapter can rely on it.
impl<W, N, E> HeterogeneousGraph<W, N, E>
where
    W: Copy + PartialEq + Debug,
    N: crate::hgraph::h_node::NodeType,
    E: crate::hgraph::h_edge::EdgeType,
{
    /// Returns a node, provided the identifier still names its current occupant.
    pub fn node(&self, node: NodeId) -> Option<&HNode<W, N>> {
        self.node_generations
            .is_current(node.index(), node.generation())
            .then(|| self.nodes.get(node.index()))
            .flatten()
    }

    /// Returns a node mutably, provided the identifier is still current.
    pub fn node_mut(&mut self, node: NodeId) -> Option<&mut HNode<W, N>> {
        if self
            .node_generations
            .is_current(node.index(), node.generation())
        {
            self.nodes.get_mut(node.index())
        } else {
            None
        }
    }

    /// Whether a node with this identifier exists.
    ///
    /// Mirrors [`GraphView::contains_node`](crate::core::GraphView::contains_node); named
    /// to match it so that neither shadows the other confusingly.
    pub fn contains_node(&self, node: NodeId) -> bool {
        self.node(node).is_some()
    }

    /// Returns an edge, provided the identifier is still current.
    pub fn edge(&self, edge: EdgeId) -> Option<&HEdge<W, E>> {
        self.edge_generations
            .is_current(edge.index(), edge.generation())
            .then(|| self.edges.get(edge.index()))
            .flatten()
    }

    /// Returns an edge mutably, provided the identifier is still current.
    pub fn edge_mut(&mut self, edge: EdgeId) -> Option<&mut HEdge<W, E>> {
        if self
            .edge_generations
            .is_current(edge.index(), edge.generation())
        {
            self.edges.get_mut(edge.index())
        } else {
            None
        }
    }

    /// The reuse counters for node slots.
    pub(crate) fn node_generations(&self) -> &Generations {
        &self.node_generations
    }

    /// Every node identifier in the graph, in ascending slot order.
    pub fn node_ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.nodes
            .iter()
            .map(|(index, _)| NodeId::new(index as u32, self.node_generations.generation(index)))
    }

    /// Every edge identifier in the graph, in ascending slot order.
    pub fn edge_ids(&self) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges
            .iter()
            .map(|(index, _)| EdgeId::new(index as u32, self.edge_generations.generation(index)))
    }
}

impl<W, N, E> HeterogeneousGraph<W, N, E>
where
    W: Copy + Default + PartialEq + Debug,
    N: crate::hgraph::h_node::NodeType,
    E: crate::hgraph::h_edge::EdgeType + Default,
{
    /// Creates a new heterogeneous multigraph.
    ///
    /// # Arguments
    /// * `directed` - A boolean indicating whether the graph is directed.
    ///
    /// # Returns
    /// A new instance of `HeterogeneousGraph`.
    pub fn new(directed: bool) -> Self {
        Self {
            nodes: Slab::new(),
            edges: Slab::new(),
            directed,
            edge_index: HashMap::new(),
            node_generations: Generations::new(),
            edge_generations: Generations::new(),
        }
    }

    /// Adds a node with the specified data.
    ///
    /// # Arguments
    /// * `data` - The data associated with the node.
    ///
    /// # Returns
    /// The `NodeId` of the newly added node.
    pub fn add_node(&mut self, data: N) -> NodeId {
        let index = self.nodes.insert(HNode::new(data));
        NodeId::new(index as u32, self.node_generations.issue(index))
    }

    /// Adds an edge with the specified data and returns its `EdgeId`.
    ///
    /// # Arguments
    /// * `from` - The `NodeId` of the source node.
    /// * `to` - The `NodeId` of the target node.
    /// * `weight` - The weight associated with the edge.
    /// * `edge_data` - The data associated with the edge.
    ///
    /// # Returns
    /// - `Ok(EdgeId)` identifying the newly created edge.
    /// - `Err(HGraphError::InvalidNodeId)` if either endpoint does not exist.
    pub fn add_edge(
        &mut self,
        from: NodeId,
        to: NodeId,
        weight: W,
        edge_data: E,
    ) -> Result<EdgeId, HGraphError> {
        let (from, to) = self.normalize_edge(from, to);

        if !self.contains_node(from) {
            return Err(HGraphError::InvalidNodeId(from));
        }
        if !self.contains_node(to) {
            return Err(HGraphError::InvalidNodeId(to));
        }

        // The key reserved by `vacant_key` is the one `insert` will use, so the
        // edge can be constructed with its final ID before insertion.
        // The slot `vacant_key` reserves is the one `insert` will use, so the edge can
        // carry its own identifier before it is stored.
        let index = self.edges.vacant_key();
        let edge_id = EdgeId::new(index as u32, self.edge_generations.issue(index));
        let edge = HEdge::new(edge_id, from, to, weight, edge_data);
        self.edges.insert(edge);
        self.edge_index.entry((from, to)).or_default().push(edge_id);

        self.nodes[from.index()].add_neighbor(to, edge_id, weight);
        if !self.directed {
            self.nodes[to.index()].add_neighbor(from, edge_id, weight);
        }

        Ok(edge_id)
    }

    /// Removes an edge by its `EdgeId`.
    ///
    /// # Arguments
    /// * `edge_id` - The `EdgeId` of the edge to remove.
    ///
    /// # Returns
    /// - `Ok(())` if the edge existed and was removed.
    /// - `Err(HGraphError::InvalidEdgeId)` if no edge with that ID exists.
    pub fn remove_edge(&mut self, edge_id: EdgeId) -> Result<(), HGraphError> {
        if !self
            .edge_generations
            .is_current(edge_id.index(), edge_id.generation())
        {
            return Err(HGraphError::InvalidEdgeId(edge_id));
        }
        let edge = self
            .edges
            .try_remove(edge_id.index())
            .ok_or(HGraphError::InvalidEdgeId(edge_id))?;
        self.edge_generations.retire(edge_id.index());

        self.unindex_edge(edge.from, edge.to, edge_id);

        if let Some(node) = self.nodes.get_mut(edge.from.index()) {
            node.remove_edge(edge.to, edge_id);
        }
        if !self.directed {
            if let Some(node) = self.nodes.get_mut(edge.to.index()) {
                node.remove_edge(edge.from, edge_id);
            }
        }
        Ok(())
    }

    /// Removes a node and every edge incident to it.
    ///
    /// # Arguments
    /// * `node` - The `NodeId` of the node to remove.
    ///
    /// # Returns
    /// - `Ok(true)` if the node existed and was removed.
    /// - `Ok(false)` if no such node exists.
    pub fn remove_node(&mut self, node: NodeId) -> Result<bool, HGraphError> {
        if !self.contains_node(node) {
            return Ok(false);
        }

        let incident: Vec<EdgeId> = self
            .edges
            .iter()
            .filter(|(_, e)| e.from == node || e.to == node)
            .map(|(index, _)| EdgeId::new(index as u32, self.edge_generations.generation(index)))
            .collect();

        for edge_id in incident {
            self.remove_edge(edge_id)?;
        }

        // Any adjacency entry still pointing at the node would outlive it, so drop those too.
        for (_, other) in self.nodes.iter_mut() {
            other.remove_neighbor(node);
        }

        self.nodes.remove(node.index());
        self.node_generations.retire(node.index());
        Ok(true)
    }

    /// Drops one edge ID from the `(from, to)` bucket of the edge index.
    fn unindex_edge(&mut self, from: NodeId, to: NodeId, edge_id: EdgeId) {
        if let Some(ids) = self.edge_index.get_mut(&(from, to)) {
            ids.retain(|&id| id != edge_id);
            if ids.is_empty() {
                self.edge_index.remove(&(from, to));
            }
        }
    }

    /// Returns the IDs of every edge connecting two nodes, in insertion order.
    pub fn edges_between(&self, from: NodeId, to: NodeId) -> Vec<EdgeId> {
        let (a, b) = self.normalize_edge(from, to);
        self.edge_index.get(&(a, b)).cloned().unwrap_or_default()
    }

    /// Retrieves the data of a node.
    ///
    /// # Arguments
    /// * `node` - The `NodeId` of the node.
    ///
    /// # Returns
    /// An `Option` containing a reference to the node's data if the node exists, or `None` otherwise.
    pub fn get_node_data(&self, node: NodeId) -> Option<&N> {
        self.node(node).map(|n| &n.data)
    }

    /// Retrieves the data of an edge by its `EdgeId`.
    ///
    /// # Arguments
    /// * `edge_id` - The `EdgeId` of the edge.
    ///
    /// # Returns
    /// An `Option` containing a reference to the edge's data if the edge exists, or `None` otherwise.
    pub fn get_edge_data_by_id(&self, edge_id: EdgeId) -> Option<&E> {
        self.edge(edge_id).map(|e| &e.data)
    }

    /// Retrieves all edges between two nodes.
    ///
    /// # Arguments
    /// * `from` - The `NodeId` of the source node.
    /// * `to` - The `NodeId` of the target node.
    ///
    /// # Returns
    /// A vector of tuples containing the `EdgeId`, a reference to the edge's data, and the edge's weight.
    pub fn get_edges_between(&self, from: NodeId, to: NodeId) -> Vec<(EdgeId, &E, W)> {
        self.edges_between(from, to)
            .into_iter()
            .filter_map(|id| self.edge(id).map(|e| (id, &e.data, e.weight)))
            .collect()
    }

    /// Sets an attribute for a node.
    ///
    /// # Arguments
    /// * `node` - The `NodeId` of the node.
    /// * `key` - The key of the attribute.
    /// * `value` - The value of the attribute.
    ///
    /// # Returns
    /// - `Ok(())` if the attribute was set.
    /// - `Err(HGraphError::InvalidNodeId)` if no such node exists.
    pub fn set_node_attribute(
        &mut self,
        node: NodeId,
        key: String,
        value: String,
    ) -> Result<(), HGraphError> {
        self.node_mut(node)
            .ok_or(HGraphError::InvalidNodeId(node))?
            .attributes
            .insert(key, value);
        Ok(())
    }

    /// Sets an attribute for an edge by its `EdgeId`.
    ///
    /// # Arguments
    /// * `edge_id` - The `EdgeId` of the edge.
    /// * `key` - The key of the attribute.
    /// * `value` - The value of the attribute.
    ///
    /// # Returns
    /// - `Ok(())` if the attribute was set.
    /// - `Err(HGraphError::InvalidEdgeId)` if no such edge exists.
    pub fn set_edge_attribute(
        &mut self,
        edge_id: EdgeId,
        key: String,
        value: String,
    ) -> Result<(), HGraphError> {
        self.edge_mut(edge_id)
            .ok_or(HGraphError::InvalidEdgeId(edge_id))?
            .attributes
            .insert(key, value);
        Ok(())
    }

    /// Retrieves all neighboring nodes with their edges.
    ///
    /// # Arguments
    /// * `node` - The `NodeId` of the node.
    ///
    /// # Returns
    /// A vector of tuples containing the `NodeId` of the neighbor and a vector of tuples containing the `EdgeId` and weight of the edges connecting the nodes.
    pub fn get_neighbors(&self, node: NodeId) -> Vec<(NodeId, Vec<(EdgeId, W)>)> {
        self.node(node)
            .map(|n| n.neighbors.clone())
            .unwrap_or_default()
    }

    /// Validates the integrity of the graph.
    ///
    /// # Returns
    /// A boolean indicating whether the graph is valid.
    pub fn validate_graph(&self) -> bool {
        let edges_valid = self
            .edges
            .iter()
            .all(|(_, e)| self.contains_node(e.from) && self.contains_node(e.to));

        let neighbors_valid = self.nodes.iter().all(|(_, n)| {
            n.neighbors.iter().all(|&(id, ref edges)| {
                self.contains_node(id) && edges.iter().all(|&(eid, _)| self.edge(eid).is_some())
            })
        });

        let index_valid = self.edge_index.iter().all(|(&(a, b), ids)| {
            ids.iter()
                .all(|&id| self.edge(id).is_some_and(|e| (e.from, e.to) == (a, b)))
        }) && self.edge_ids().all(|id| {
            let Some(edge) = self.edge(id) else {
                return false;
            };
            self.edge_index
                .get(&(edge.from, edge.to))
                .is_some_and(|ids| ids.contains(&id))
        });

        edges_valid && neighbors_valid && index_valid
    }

    /// Normalizes edge direction for undirected graphs.
    fn normalize_edge(&self, mut from: NodeId, mut to: NodeId) -> (NodeId, NodeId) {
        if !self.directed && from > to {
            std::mem::swap(&mut from, &mut to);
        }
        (from, to)
    }

    /// Returns all edges in the graph as a vector of (from, to, weight, edge_data).
    ///
    /// # Returns
    /// A vector of tuples containing the `NodeId` of the source node, the `NodeId` of the target node, the weight of the edge, and a reference to the edge's data.
    pub fn get_all_edges(&self) -> Vec<(NodeId, NodeId, W, &E)> {
        self.edges
            .iter()
            .map(|(_, edge)| (edge.from, edge.to, edge.weight, &edge.data))
            .collect()
    }

    /// Returns all attributes for edges between two nodes.
    ///
    /// # Arguments
    /// * `from` - The `NodeId` of the source node.
    /// * `to` - The `NodeId` of the target node.
    ///
    /// # Returns
    /// An `Option` containing a reference to the attributes of the edges between the nodes if any exist, or `None` otherwise.
    pub fn get_all_edge_attributes(
        &self,
        from: NodeId,
        to: NodeId,
    ) -> Option<&HashMap<String, String>> {
        self.edges_between(from, to)
            .first()
            .and_then(|&id| self.edge(id))
            .map(|edge| &edge.attributes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::view::{EdgeId, NodeId};
    use crate::hgraph::h_edge::EdgeType;
    use crate::hgraph::h_node::NodeType;

    #[derive(Clone, Eq, PartialEq, Hash, Debug)]
    struct City {
        name: String,
        population: u32,
    }

    impl NodeType for City {
        fn as_string(&self) -> String {
            format!("{} ({})", self.name, self.population)
        }
    }

    #[derive(Clone, Debug, Default)]
    struct Road {
        length: f64,
        road_type: String,
    }

    impl EdgeType for Road {
        fn as_string(&self) -> String {
            format!("{} km, {}", self.length, self.road_type)
        }
    }

    #[test]
    fn test_basic_graph() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let n1 = graph.add_node(City {
            name: "London".to_string(),
            population: 8_982_000,
        });
        let n2 = graph.add_node(City {
            name: "Paris".to_string(),
            population: 2_165_000,
        });

        let edge_id = graph
            .add_edge(
                n1,
                n2,
                343.0,
                Road {
                    length: 343.0,
                    road_type: "Eurostar".to_string(),
                },
            )
            .unwrap();

        assert_eq!(graph.nodes.len(), 2);
        assert_eq!(graph.edges.len(), 1);
        assert_eq!(graph.get_node_data(n1).unwrap().name, "London");
        assert_eq!(
            graph.get_edge_data_by_id(edge_id).unwrap().road_type,
            "Eurostar"
        );
        assert!(graph.validate_graph());
    }

    #[test]
    fn test_multigraph() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let london = graph.add_node(City {
            name: "London".to_string(),
            population: 8_982_000,
        });
        let paris = graph.add_node(City {
            name: "Paris".to_string(),
            population: 2_165_000,
        });

        let edge1 = graph
            .add_edge(
                london,
                paris,
                343.0,
                Road {
                    length: 343.0,
                    road_type: "Eurostar".to_string(),
                },
            )
            .unwrap();
        let _edge2 = graph
            .add_edge(
                london,
                paris,
                450.0,
                Road {
                    length: 450.0,
                    road_type: "Flight".to_string(),
                },
            )
            .unwrap();

        let edges = graph.get_edges_between(london, paris);
        assert_eq!(edges.len(), 2);
        assert_eq!(edges[0].1.road_type, "Eurostar");
        assert_eq!(edges[1].1.road_type, "Flight");

        graph.remove_edge(edge1).unwrap();
        assert_eq!(graph.get_edges_between(london, paris).len(), 1);
        assert!(graph.validate_graph());
    }

    #[test]
    fn test_directed_graph() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(true);
        let n1 = graph.add_node(City {
            name: "A".to_string(),
            population: 1000,
        });
        let n2 = graph.add_node(City {
            name: "B".to_string(),
            population: 2000,
        });

        let edge_id = graph
            .add_edge(
                n1,
                n2,
                10.0,
                Road {
                    length: 10.0,
                    road_type: "Highway".to_string(),
                },
            )
            .unwrap();

        let edges_forward = graph.get_edges_between(n1, n2);
        let edges_backward = graph.get_edges_between(n2, n1);
        assert_eq!(edges_forward.len(), 1);
        assert_eq!(edges_backward.len(), 0);
        assert_eq!(graph.get_neighbors(n1)[0].0, n2);
        assert!(graph.get_neighbors(n2).is_empty());
        assert_eq!(
            graph.get_edge_data_by_id(edge_id).unwrap().road_type,
            "Highway"
        );
    }

    #[test]
    fn test_attributes() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let n1 = graph.add_node(City {
            name: "X".to_string(),
            population: 500,
        });
        let n2 = graph.add_node(City {
            name: "Y".to_string(),
            population: 600,
        });
        let edge_id = graph
            .add_edge(
                n1,
                n2,
                5.0,
                Road {
                    length: 5.0,
                    road_type: "Path".to_string(),
                },
            )
            .unwrap();

        graph
            .set_node_attribute(n1, "type".to_string(), "city".to_string())
            .unwrap();
        graph
            .set_edge_attribute(edge_id, "condition".to_string(), "good".to_string())
            .unwrap();
        assert_eq!(
            graph.set_node_attribute(
                NodeId::from_index(999),
                "key".to_string(),
                "value".to_string()
            ),
            Err(HGraphError::InvalidNodeId(NodeId::from_index(999)))
        );
        assert_eq!(
            graph.set_edge_attribute(
                EdgeId::from_index(999),
                "key".to_string(),
                "value".to_string()
            ),
            Err(HGraphError::InvalidEdgeId(EdgeId::from_index(999)))
        );

        assert_eq!(
            graph.node(n1).unwrap().attributes.get("type"),
            Some(&"city".to_string())
        );
        assert_eq!(
            graph.edge(edge_id).unwrap().attributes.get("condition"),
            Some(&"good".to_string())
        );
    }

    #[test]
    fn test_invalid_edge_addition() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let n1 = graph.add_node(City {
            name: "A".to_string(),
            population: 100,
        });

        let result = graph.add_edge(
            n1,
            NodeId::from_index(999),
            1.0,
            Road {
                length: 1.0,
                road_type: "Test".to_string(),
            },
        );
        assert!(result.is_err());
        assert_eq!(graph.edges.len(), 0);
    }

    #[test]
    fn test_remove_node_drops_incident_edges() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let a = graph.add_node(City {
            name: "A".into(),
            population: 1,
        });
        let b = graph.add_node(City {
            name: "B".into(),
            population: 2,
        });
        let c = graph.add_node(City {
            name: "C".into(),
            population: 3,
        });
        graph
            .add_edge(
                a,
                b,
                1.0,
                Road {
                    length: 1.0,
                    road_type: "r".into(),
                },
            )
            .unwrap();
        graph
            .add_edge(
                a,
                b,
                2.0,
                Road {
                    length: 2.0,
                    road_type: "s".into(),
                },
            )
            .unwrap();
        graph
            .add_edge(
                b,
                c,
                3.0,
                Road {
                    length: 3.0,
                    road_type: "t".into(),
                },
            )
            .unwrap();

        assert!(graph.remove_node(b).unwrap());

        assert_eq!(graph.edges.len(), 0);
        assert!(graph.get_neighbors(a).is_empty());
        assert!(graph.get_neighbors(c).is_empty());
        assert!(graph.edges_between(a, b).is_empty());
        assert!(graph.validate_graph());
        // Removing a node that is not there is not an error, just no work.
        assert!(!graph.remove_node(b).unwrap());
    }

    #[test]
    fn test_removing_one_parallel_edge_keeps_the_other() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let a = graph.add_node(City {
            name: "A".into(),
            population: 1,
        });
        let b = graph.add_node(City {
            name: "B".into(),
            population: 2,
        });
        let rail = graph
            .add_edge(
                a,
                b,
                1.0,
                Road {
                    length: 1.0,
                    road_type: "rail".into(),
                },
            )
            .unwrap();
        let road = graph
            .add_edge(
                a,
                b,
                2.0,
                Road {
                    length: 2.0,
                    road_type: "road".into(),
                },
            )
            .unwrap();

        graph.remove_edge(rail).unwrap();

        assert_eq!(graph.edges_between(a, b), vec![road]);
        assert_eq!(graph.get_neighbors(a).len(), 1);
        assert!(graph.validate_graph());
        assert_eq!(
            graph.remove_edge(rail),
            Err(HGraphError::InvalidEdgeId(rail))
        );
    }

    #[test]
    fn test_graph_is_cloneable_and_independent() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let a = graph.add_node(City {
            name: "A".into(),
            population: 1,
        });
        let b = graph.add_node(City {
            name: "B".into(),
            population: 2,
        });
        let edge = graph
            .add_edge(
                a,
                b,
                1.0,
                Road {
                    length: 1.0,
                    road_type: "rail".into(),
                },
            )
            .unwrap();

        let mut copy = graph.clone();
        copy.remove_edge(edge).unwrap();

        assert_eq!(graph.edges.len(), 1);
        assert_eq!(copy.edges.len(), 0);
        assert!(graph.validate_graph() && copy.validate_graph());
    }

    #[test]
    fn test_invalid_node_id_is_reported_precisely() {
        let mut graph = HeterogeneousGraph::<f64, City, Road>::new(false);
        let a = graph.add_node(City {
            name: "A".into(),
            population: 1,
        });

        assert_eq!(
            graph.add_edge(a, NodeId::from_index(999), 1.0, Road::default()),
            Err(HGraphError::InvalidNodeId(NodeId::from_index(999)))
        );
    }
}
