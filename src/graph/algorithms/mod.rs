pub mod bridges;
pub mod centrality;
pub mod connectivity;
#[cfg(feature = "community")]
pub mod leiden_clustering;
pub mod search;
pub mod shortest_path;
pub mod wiedemann_ford;

#[allow(deprecated)]
pub use bridges::Bridges;
#[allow(deprecated)]
pub use centrality::Centrality;
#[allow(deprecated)]
pub use connectivity::Connectivity;
#[cfg(feature = "community")]
#[allow(deprecated)]
pub use leiden_clustering::CommunityDetection;
#[allow(deprecated)]
pub use search::Search;
#[allow(deprecated)]
pub use shortest_path::ShortestPath;
#[allow(deprecated)]
pub use wiedemann_ford::DominatingSetFinder;
