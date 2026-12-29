pub mod ephemeris;
pub mod ledger;
mod table;

pub use spacetimestamp;

/// Batch-level schemas live in `spacetimestamp` so they can be used without a ledger.
/// Re-exported here so `soloc_ledger::schemas::entity::…` keeps resolving.
pub use spacetimestamp::schemas;
