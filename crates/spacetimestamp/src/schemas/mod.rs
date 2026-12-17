pub mod entity;

use arrow::datatypes::SchemaRef;

/// Marker trait for batched Arrow schemas that embed `spacetimestamp` schema.
///
/// Implementors define the full Arrow schema, which must carry an
/// [`ID_COLUMN`](crate::identity::ID_COLUMN) and embed a `spacetimestamp` struct column.
///
/// # Example
///
/// ```
/// use spacetimestamp::schemas::{SpaceTimestampSchema, entity::EntitySchema};
///
/// let schema = EntitySchema::schema();
/// assert!(schema.field_with_name("id").is_ok());
/// ```
///
/// A `soloc_ledger::ledger::Ledger` can be constructed directly from an implementor via
/// `Ledger::for_schema::<EntitySchema>()`. (Plain text, not a doc link: `soloc` depends on
/// this crate, not the other way around.)
pub trait SpaceTimestampSchema {
    /// Returns the full Arrow schema, which must embed a `"spacetimestamp"` struct column.
    fn schema() -> SchemaRef;
}
