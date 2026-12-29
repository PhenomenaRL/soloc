//! End-to-end integration tests proving the public multi-schema `Ledger` API.

use std::path::PathBuf;
use std::sync::Arc;

use anise::prelude::Almanac;
use arrow::array::{Array, FixedSizeBinaryArray, Float64Array};
use arrow::record_batch::RecordBatch;
use hifitime::Duration;

use soloc_ledger::ledger::{Ledger, MANIFEST_FILE, NAMES_FILE};
use soloc_ledger::schemas::entity::{EntityBuilder, entity_schema};
use soloc_ledger::schemas::pose::pose_schema;
use soloc_ledger::schemas::temperature::temperature_schema;
use soloc_ledger::spacetimestamp::ephemeris::j2000_tai;
use soloc_ledger::spacetimestamp::identity::{ID_COLUMN, PrescribedId, as_id_column, id_at};
use soloc_ledger::spacetimestamp::query::SpatiotemporalFilter;
use soloc_ledger::spacetimestamp::schema::{SpaceTimestampBuilder, StsColumns};
use soloc_ledger::spacetimestamp::vocabulary::{EstimateType, LengthUnit, TimeScaleCode};

fn demo(name: &str) -> PrescribedId {
    PrescribedId::new("demo", name).unwrap()
}

fn earth() -> PrescribedId {
    PrescribedId::astronomical_from_name("Earth").unwrap()
}

fn source() -> PrescribedId {
    PrescribedId::abstract_source("demo", "rig").unwrap()
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("soloc_e2e_{label}_{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    dir
}

type PoseRow = (PrescribedId, PrescribedId, [f64; 3], u64, EstimateType);
type TempRow = (PrescribedId, PrescribedId, [f64; 3], u64, EstimateType, f64);

fn entity_batch(rows: &[PoseRow]) -> RecordBatch {
    let mut b = EntityBuilder::new(rows.len());
    for &(id, frame, pos, ns, estimate) in rows {
        b.append_entity(
            id,
            frame,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            estimate,
            pos,
            [1.0, 0.0, 0.0, 0.0],
            0,
            ns,
            None,
            None,
            None,
            None,
            None,
            None,
        );
    }
    b.flush()
}

fn pose_batch(rows: &[PoseRow]) -> RecordBatch {
    let mut sts = SpaceTimestampBuilder::new(rows.len());
    for &(_, frame, pos, ns, estimate) in rows {
        sts.append_spacetimestamp(
            frame,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            estimate,
            pos,
            [1.0, 0.0, 0.0, 0.0],
            0,
            ns,
            None,
            None,
        );
    }
    let ids = FixedSizeBinaryArray::try_from_iter(rows.iter().map(|r| r.0.as_bytes())).unwrap();
    RecordBatch::try_new(
        pose_schema(),
        vec![Arc::new(ids), Arc::new(sts.finish_as_struct())],
    )
    .unwrap()
}

fn temperature_batch(rows: &[TempRow]) -> RecordBatch {
    let mut sts = SpaceTimestampBuilder::new(rows.len());
    let mut temps = Vec::with_capacity(rows.len());
    for &(_, frame, pos, ns, estimate, kelvin) in rows {
        sts.append_spacetimestamp(
            frame,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            estimate,
            pos,
            [1.0, 0.0, 0.0, 0.0],
            0,
            ns,
            None,
            None,
        );
        temps.push(kelvin);
    }
    let ids = FixedSizeBinaryArray::try_from_iter(rows.iter().map(|r| r.0.as_bytes())).unwrap();
    RecordBatch::try_new(
        temperature_schema(),
        vec![
            Arc::new(ids),
            Arc::new(sts.finish_as_struct()),
            Arc::new(Float64Array::from(temps)),
        ],
    )
    .unwrap()
}

fn assert_pos_close(actual: [f64; 3], expected: [f64; 3]) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() < 1e-9,
            "axis {axis}: expected {}, got {}",
            expected[axis],
            actual[axis]
        );
    }
}

#[test]
fn multi_table_ingest_query_current_state_and_cross_table_transform() {
    let mut ledger = Ledger::new();
    ledger.add_table("entities", &entity_schema()).unwrap();
    ledger.add_table("poses", &pose_schema()).unwrap();
    ledger
        .add_table("temperatures", &temperature_schema())
        .unwrap();

    assert_eq!(
        ledger.table_names().collect::<Vec<_>>(),
        ["entities", "poses", "temperatures"]
    );
    assert_eq!(
        ledger.table_for(&temperature_schema()),
        Some("temperatures")
    );
    assert_eq!(ledger.schema("poses"), Some(&pose_schema()));

    let (facility, robot, thermo) = (demo("facility"), demo("robot"), demo("thermo"));
    ledger.register_name(facility, "demo", "facility").unwrap();
    ledger.register_name(robot, "demo", "robot").unwrap();
    ledger.register_name(thermo, "demo", "thermo").unwrap();

    // 3-hop chain spanning all three tables: thermo (temperatures) → robot (poses) → facility (entities) → Earth.
    ledger
        .append(entity_batch(&[(
            facility,
            earth(),
            [1000.0, 0.0, 0.0],
            100,
            EstimateType::MEASURED,
        )]))
        .unwrap();
    ledger
        .append(pose_batch(&[(
            robot,
            facility,
            [0.0, 20.0, 0.0],
            100,
            EstimateType::ESTIMATED,
        )]))
        .unwrap();
    let reading = temperature_batch(&[
        (
            thermo,
            robot,
            [0.0, 0.0, 3.0],
            100,
            EstimateType::SIMULATED,
            290.0,
        ),
        (
            thermo,
            robot,
            [0.0, 0.0, 3.0],
            100,
            EstimateType::MEASURED,
            293.5,
        ),
        (
            thermo,
            robot,
            [0.0, 0.0, 4.0],
            500,
            EstimateType::ESTIMATED,
            295.0,
        ),
    ]);
    ledger.append(reading.clone()).unwrap();

    // Table-scoped and all-table queries preserve table order and omit empty tables.
    let t0 = j2000_tai() + Duration::from_parts(0, 200);
    let t1 = j2000_tai() + Duration::from_parts(0, 600);
    let late = SpatiotemporalFilter::new().with_time_range(t0, t1);
    let late_all = ledger.query(&late, None).unwrap();
    assert_eq!(late_all.len(), 1);
    assert_eq!(late_all[0].0, "temperatures");
    assert_eq!(late_all[0].1.num_rows(), 1);

    let all = SpatiotemporalFilter::new();
    let streamed: Vec<(&str, usize)> = ledger
        .stream_query(&all, Some(&["poses", "entities"]))
        .unwrap()
        .map(|(name, batch)| (name, batch.unwrap().num_rows()))
        .collect();
    assert_eq!(streamed, [("poses", 1), ("entities", 1)]);

    // current_state across all tables picks latest epoch per entity, and priority on ties.
    let now = ledger.current_state(None, None, None).unwrap();
    let names: Vec<&str> = now.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["entities", "poses", "temperatures"]);
    let temp_col = now[2]
        .1
        .column_by_name("temperature_k")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(temp_col.value(0), 295.0);

    // Filtered current_state narrows to owning tables only.
    let subset = ledger.current_state(Some(&[robot]), None, None).unwrap();
    assert_eq!(subset.len(), 1);
    assert_eq!(subset[0].0, "poses");
    let id_col = as_id_column(subset[0].1.column_by_name(ID_COLUMN).unwrap(), ID_COLUMN).unwrap();
    assert_eq!(id_at(id_col, 0).unwrap(), robot);

    // Cross-table transform into Earth composes all three tables and preserves payload columns.
    let almanac = Almanac::default();
    let in_earth = ledger
        .transform(&reading, earth(), LengthUnit::km, &almanac)
        .unwrap();
    let sts = StsColumns::try_new(&in_earth).unwrap();
    assert_pos_close(sts.position_at(0), [1000.0, 20.0, 3.0]);
    assert_pos_close(sts.position_at(2), [1000.0, 20.0, 4.0]);
    assert_eq!(sts.frame_at(0).unwrap(), earth());
    let kelvin = in_earth
        .column_by_name("temperature_k")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(kelvin.value(1), 293.5);

    // Cross-table transform into an entity target living in another table.
    let in_facility = ledger
        .transform(&reading, facility, LengthUnit::km, &almanac)
        .unwrap();
    let sts = StsColumns::try_new(&in_facility).unwrap();
    assert_pos_close(sts.position_at(2), [0.0, 20.0, 4.0]);
    assert_eq!(sts.frame_at(2).unwrap(), facility);
}

#[test]
fn multi_table_invariants_and_error_rejection() {
    let mut ledger = Ledger::new();
    ledger.add_table("entities", &entity_schema()).unwrap();
    // Re-adding identical name + schema is a no-op.
    ledger.add_table("entities", &entity_schema()).unwrap();

    // Name clash, shape clash, and invalid names are rejected.
    assert!(ledger.add_table("entities", &pose_schema()).is_err());
    assert!(ledger.add_table("entities_dup", &entity_schema()).is_err());
    assert!(ledger.add_table("Bad-Name", &pose_schema()).is_err());
    assert!(ledger.add_table("", &pose_schema()).is_err());

    // Appending an unregistered schema fails.
    let pose_row = pose_batch(&[(
        demo("bot"),
        earth(),
        [1.0, 0.0, 0.0],
        0,
        EstimateType::MEASURED,
    )]);
    assert!(ledger.append(pose_row.clone()).is_err());

    ledger.add_table("poses", &pose_schema()).unwrap();
    ledger
        .append(entity_batch(&[(
            demo("bot"),
            earth(),
            [1.0, 0.0, 0.0],
            0,
            EstimateType::MEASURED,
        )]))
        .unwrap();
    let before_len = ledger.len();
    let before_bytes = ledger.resident_bytes();

    // Same entity appended to another table is rejected atomically.
    let err = ledger.append(pose_row).unwrap_err();
    assert!(err.contains("entities"), "{err}");
    assert_eq!(ledger.len(), before_len);
    assert_eq!(ledger.resident_bytes(), before_bytes);

    // Unknown table name in query/current_state reports the bad name and valid tables.
    let err = ledger
        .query(&SpatiotemporalFilter::new(), Some(&["ghost"]))
        .unwrap_err();
    assert!(err.contains("ghost") && err.contains("entities"), "{err}");
}

#[test]
fn multi_table_memory_limit_eviction_and_pinning() {
    let mut ledger = Ledger::new();
    ledger.add_table("entities", &entity_schema()).unwrap();
    ledger
        .add_table("temperatures", &temperature_schema())
        .unwrap();

    let (base, sensor) = (demo("base"), demo("sensor"));
    for step in 0..120u64 {
        let ns = step * 1_000_000;
        ledger
            .append(entity_batch(&[(
                base,
                earth(),
                [step as f64, 0.0, 0.0],
                ns,
                EstimateType::MEASURED,
            )]))
            .unwrap();
        ledger
            .append(temperature_batch(&[(
                sensor,
                base,
                [0.0, 1.0, 0.0],
                ns,
                EstimateType::MEASURED,
                280.0 + step as f64,
            )]))
            .unwrap();
    }

    let full_bytes = ledger.resident_bytes();
    let limit = full_bytes / 2;
    ledger.set_memory_limit(Some(limit)).unwrap();
    assert!(
        ledger.resident_bytes() <= limit,
        "{} > {limit}",
        ledger.resident_bytes()
    );

    // Both entities remain visible at their latest epoch via pinned rows.
    let now = ledger.current_state(None, Some(j2000_tai()), None).unwrap();
    assert_eq!(now.len(), 2);
    let temp = now[1]
        .1
        .column_by_name("temperature_k")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert_eq!(temp, 399.0);

    // Cross-table resolution at latest epoch still composes through the pinned parent row.
    let resolved = ledger
        .resolve_to_root(sensor, j2000_tai() + Duration::from_parts(0, 119_000_000))
        .unwrap();
    let t = resolved.iso_km.translation.vector;
    assert_pos_close([t.x, t.y, t.z], [119.0, 1.0, 0.0]);
}

#[test]
fn multi_table_persistence_and_merge_round_trip() {
    let mut primary = Ledger::new();
    primary.add_table("entities", &entity_schema()).unwrap();
    primary.add_table("poses", &pose_schema()).unwrap();

    let (hub, rover, probe) = (demo("hub"), demo("rover"), demo("probe"));
    primary.register_name(hub, "demo", "hub").unwrap();
    primary.register_name(rover, "demo", "rover").unwrap();
    primary
        .append(entity_batch(&[(
            hub,
            earth(),
            [500.0, 0.0, 0.0],
            10,
            EstimateType::MEASURED,
        )]))
        .unwrap();
    primary
        .append(pose_batch(&[(
            rover,
            hub,
            [0.0, 5.0, 0.0],
            10,
            EstimateType::MEASURED,
        )]))
        .unwrap();

    // Directory persistence layout and reload.
    let dir = temp_dir("persist_merge");
    primary.save_ipc(&dir).unwrap();
    assert!(dir.join(MANIFEST_FILE).is_file());
    assert!(dir.join(NAMES_FILE).is_file());
    assert!(dir.join("tables/entities.arrow").is_file());
    assert!(dir.join("tables/poses.arrow").is_file());

    let mut reloaded = Ledger::load_ipc(&dir).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        reloaded.table_names().collect::<Vec<_>>(),
        ["entities", "poses"]
    );
    assert_eq!(reloaded.names().name_of(&hub), Some(("demo", "hub")));

    // In-memory file bundle round-trip matches directory reload.
    let via_bytes = Ledger::from_ipc_files(&reloaded.to_ipc_files().unwrap()).unwrap();
    assert_eq!(
        via_bytes.table_names().collect::<Vec<_>>(),
        ["entities", "poses"]
    );
    assert_eq!(via_bytes.len(), reloaded.len());

    // Merge a peer ledger carrying a new table whose sensor parents to `rover`.
    let mut peer = Ledger::new();
    peer.add_table("temperatures", &temperature_schema())
        .unwrap();
    peer.register_name(probe, "demo", "probe").unwrap();
    peer.append(temperature_batch(&[(
        probe,
        rover,
        [0.0, 0.0, 2.0],
        20,
        EstimateType::MEASURED,
        301.0,
    )]))
    .unwrap();

    reloaded.merge(&peer).unwrap();
    assert_eq!(
        reloaded.table_names().collect::<Vec<_>>(),
        ["entities", "poses", "temperatures"]
    );
    assert_eq!(reloaded.names().name_of(&probe), Some(("demo", "probe")));

    let resolved = reloaded
        .resolve_to_root(probe, j2000_tai() + Duration::from_parts(0, 20))
        .unwrap();
    let t = resolved.iso_km.translation.vector;
    assert_pos_close([t.x, t.y, t.z], [500.0, 5.0, 2.0]);

    // Merging a peer where an entity lives in a conflicting table is rejected.
    let mut clash = Ledger::new();
    clash.add_table("poses", &pose_schema()).unwrap();
    clash
        .append(pose_batch(&[(
            hub,
            earth(),
            [0.0, 0.0, 0.0],
            30,
            EstimateType::MEASURED,
        )]))
        .unwrap();
    let err = reloaded.merge(&clash).unwrap_err();
    assert!(err.contains("hub") && err.contains("entities"), "{err}");
}
