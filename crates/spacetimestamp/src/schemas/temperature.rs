//! The temperature schema: a sensor's pose and one reading.

use crate::identity::id_field;
use crate::schema::sts_field;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use std::sync::Arc;

/// A temperature sensor's reading: `id`, `spacetimestamp` and `temperature_k` in kelvin.
pub fn temperature_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        id_field("id"),
        sts_field(),
        Field::new("temperature_k", DataType::Float64, false),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::{validate_id_schema, validate_sts_schema};

    #[test]
    fn test_temperature_schema_definition() {
        let schema = temperature_schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, ["id", "spacetimestamp", "temperature_k"]);
        validate_id_schema(&schema).unwrap();
        validate_sts_schema(&schema).unwrap();
    }
}
