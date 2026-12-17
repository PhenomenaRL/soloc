//! The pose schema: an entity's id and spacetimestamp, nothing else.

use crate::identity::id_field;
use crate::schema::sts_field;
use arrow::datatypes::{Schema, SchemaRef};
use std::sync::Arc;

/// An entity's pose and nothing else: `id` and `spacetimestamp`.
pub fn pose_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![id_field("id"), sts_field()]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::{validate_id_schema, validate_sts_schema};

    #[test]
    fn test_pose_schema_definition() {
        let schema = pose_schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, ["id", "spacetimestamp"]);
        validate_id_schema(&schema).unwrap();
        validate_sts_schema(&schema).unwrap();
    }
}
