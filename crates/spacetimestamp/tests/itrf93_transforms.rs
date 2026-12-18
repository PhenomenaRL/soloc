//! Production transforms with explicitly supplied local Earth orientation data.
//!
//! These tests never download kernels. Supply a platform-separated path list containing
//! a planetary constants `.pca` (for IAU_EARTH) and an Earth `.bpc` covering 2020 and 2025:
//!
//! ```text
//! SOLOC_KERNEL_PATHS=/path/pck11.pca:/path/earth_latest_high_prec.bpc \
//!   cargo test -p spacetimestamp --test itrf93_transforms -- --ignored
//! ```
//!
//! The equator tests use fixed CSPICE reference positions. Other rotation tests compare
//! against ANISE directly to check Soloc's frame resolution, units and per-row composition.

use anise::constants::frames::{EARTH_ITRF93, EARTH_J2000, IAU_EARTH_FRAME};
use anise::constants::orientations::ITRF93;
use anise::prelude::{Almanac, Epoch, Frame};
use arrow::array::RecordBatch;
use hifitime::Duration;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};

use spacetimestamp::ephemeris::{epoch_from_parts, epoch_to_parts};
use spacetimestamp::gps::wgs84_to_frame_m;
use spacetimestamp::identity::PrescribedId;
use spacetimestamp::schema::StsColumns;
use spacetimestamp::schemas::entity::EntityBuilder;
use spacetimestamp::transforms::transform_batch;
use spacetimestamp::validation::validate_spacetimestamp_batch;
use spacetimestamp::vocabulary::{EstimateType, LengthUnit, TimeScaleCode};

const POSITION_KM: [f64; 3] = [6378.137, 0.0, 0.0];
const QUATERNION: [f64; 4] = [0.5, 0.5, 0.5, 0.5];
// Use ANISE's constants independently of Soloc's frame-name lookup.
const FRAME_PAIRS: [(&str, &str, Frame, Frame); 4] = [
    ("ITRF93", "IAU_EARTH", EARTH_ITRF93, IAU_EARTH_FRAME),
    ("IAU_EARTH", "ITRF93", IAU_EARTH_FRAME, EARTH_ITRF93),
    ("ITRF93", "GCRF", EARTH_ITRF93, EARTH_J2000),
    ("GCRF", "ITRF93", EARTH_J2000, EARTH_ITRF93),
];

fn local_almanac() -> Almanac {
    let paths = std::env::var_os("SOLOC_KERNEL_PATHS").expect(
        "set SOLOC_KERNEL_PATHS to local pck11.pca and Earth .bpc paths; no downloads occur",
    );
    let mut almanac = Almanac::default();
    for path in std::env::split_paths(&paths) {
        assert!(
            path.is_file(),
            "kernel is not a local file: {}",
            path.display()
        );
        assert!(
            matches!(
                path.extension().and_then(|s| s.to_str()),
                Some("pca" | "bpc")
            ),
            "these same-origin tests require only .pca/.bpc files: {}",
            path.display()
        );
        let name = path.to_str().expect("kernel path must be valid UTF-8");
        almanac = almanac
            .load(name)
            .unwrap_or_else(|error| panic!("cannot load kernel {name}: {error}"));
    }
    almanac
        .bpc_domain(ITRF93)
        .expect("SOLOC_KERNEL_PATHS must include an Earth BPC containing ITRF93");
    almanac
}

/// The id of a catalogued astronomical frame, as a transform target.
fn id(name: &str) -> PrescribedId {
    PrescribedId::astronomical_from_name(name).unwrap()
}

fn epoch(year: i32) -> Epoch {
    Epoch::from_gregorian_tai_at_midnight(year, 1, 1)
}

fn batch(frame: &str, samples: &[(Epoch, LengthUnit)]) -> RecordBatch {
    let frame = PrescribedId::astronomical_from_name(frame).unwrap();
    let entity = PrescribedId::new("itrf93-test", "receiver").unwrap();
    let mut builder = EntityBuilder::new(samples.len());
    for (row, &(epoch, units)) in samples.iter().enumerate() {
        let source =
            PrescribedId::abstract_source("itrf93-test", &format!("source-{row}")).unwrap();
        let (centuries, nanos) = epoch_to_parts(epoch);
        builder.append_entity(
            entity,
            frame,
            units,
            TimeScaleCode::TAI,
            source,
            EstimateType::MEASURED,
            POSITION_KM.map(|coordinate| units.from_km(coordinate)),
            QUATERNION,
            centuries,
            nanos,
            None,
            None,
            None,
            None,
            None,
            None,
        );
    }
    builder.flush()
}

#[test]
fn itrf93_identity_and_unit_conversion_need_no_kernels() {
    let almanac = Almanac::default();
    let input = batch(
        "ITRF93",
        &[(epoch(2020), LengthUnit::m), (epoch(2025), LengthUnit::km)],
    );
    validate_spacetimestamp_batch(&input).unwrap();
    let original = StsColumns::try_new(&input).unwrap();
    let [w, x, y, z] = QUATERNION;
    let input_quaternion = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));

    for output_unit in [LengthUnit::m, LengthUnit::km] {
        let output = transform_batch(&input, id("ITRF93"), &almanac, output_unit, None).unwrap();
        validate_spacetimestamp_batch(&output).unwrap();
        let actual = StsColumns::try_new(&output).unwrap();
        for row in 0..input.num_rows() {
            assert_eq!(
                actual.frame_at(row).unwrap(),
                original.frame_at(row).unwrap()
            );
            assert_eq!(actual.units_at(row).unwrap(), output_unit);
            assert_eq!(
                actual.position_at(row),
                POSITION_KM.map(|coordinate| output_unit.from_km(coordinate))
            );
            let [w, x, y, z] = actual.quaternion_at(row);
            let actual_quaternion = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));
            assert!(actual_quaternion.angle_to(&input_quaternion) < 1e-12);
            assert_eq!(actual.epoch_parts_at(row), original.epoch_parts_at(row));
            assert_eq!(actual.timescale_at(row).unwrap(), TimeScaleCode::TAI);
            assert_eq!(
                actual.source_at(row).unwrap(),
                original.source_at(row).unwrap()
            );
            assert_eq!(actual.estimate_at(row).unwrap(), EstimateType::MEASURED);
        }
        assert_eq!(input.column(0).to_data(), output.column(0).to_data());
    }
}

#[test]
#[ignore = "requires local .pca and Earth .bpc files in SOLOC_KERNEL_PATHS"]
fn itrf93_transforms_use_each_rows_epoch_and_units_and_preserve_metadata() {
    let almanac = local_almanac();
    let samples = [
        (epoch(2020), LengthUnit::m),
        (epoch(2020), LengthUnit::km),
        (epoch(2025), LengthUnit::m),
        (epoch(2025), LengthUnit::km),
    ];
    let [w, x, y, z] = QUATERNION;
    let input_quaternion = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));

    for (from, to, from_frame, to_frame) in FRAME_PAIRS {
        let mut almanac = almanac.clone();
        if from == "GCRF" || to == "GCRF" {
            // Earth-centred inertial transforms require the Earth BPC alone; neither
            // planetary constants nor an SPK is needed for a change of axes.
            almanac.planetary_data.clear();
        }
        let input = batch(from, &samples);
        validate_spacetimestamp_batch(&input).unwrap();
        let original = StsColumns::try_new(&input).unwrap();
        for output_unit in [LengthUnit::m, LengthUnit::km] {
            let output = transform_batch(&input, id(to), &almanac, output_unit, None).unwrap();
            validate_spacetimestamp_batch(&output).unwrap();
            let actual = StsColumns::try_new(&output).unwrap();
            for (row, &(at, _)) in samples.iter().enumerate() {
                let rotation = almanac.rotate(from_frame, to_frame, at).unwrap();
                let expected = rotation.rot_mat * Vector3::from(POSITION_KM);
                let position = Vector3::from(actual.position_at(row).map(|v| output_unit.to_km(v)));
                assert!(
                    (position - expected).norm() < 1e-8,
                    "{from} -> {to}, row {row}"
                );
                // Both frames have Earth's centre: a rotation preserves radius, and changing
                // the label alone would leave this equatorial point several kilometres off.
                assert!((position.norm() - Vector3::from(POSITION_KM).norm()).abs() < 1e-8);
                assert!((position - Vector3::from(POSITION_KM)).norm() > 0.01);

                let components = actual.quaternion_at(row);
                assert!((components.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
                let [w, x, y, z] = components;
                let actual_quaternion =
                    UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));
                for axis in [Vector3::x(), Vector3::y(), Vector3::z()] {
                    let expected_axis = rotation.rot_mat * (input_quaternion * axis);
                    assert!((actual_quaternion * axis - expected_axis).norm() < 1e-12);
                }
                assert_eq!(actual.frame_at(row).unwrap(), id(to));
                assert_eq!(actual.units_at(row).unwrap(), output_unit);
                assert_eq!(
                    actual.source_at(row).unwrap(),
                    original.source_at(row).unwrap()
                );
                assert_eq!(
                    actual.timescale_at(row).unwrap(),
                    original.timescale_at(row).unwrap()
                );
                // A transformed row is derived: MEASURED in, ESTIMATED out.
                assert_eq!(
                    actual.estimate_at(row).unwrap(),
                    original.estimate_at(row).unwrap().derived()
                );
                assert_eq!(actual.epoch_parts_at(row), original.epoch_parts_at(row));
            }
            // Parent schema fields are preserved when the nested spacetimestamp changes.
            for (index, field) in input.schema().fields().iter().enumerate() {
                if field.name() != "spacetimestamp" {
                    assert_eq!(
                        input.column(index).to_data(),
                        output.column(index).to_data()
                    );
                }
            }

            let round_trip =
                transform_batch(&output, id(from), &almanac, LengthUnit::km, None).unwrap();
            let recovered = StsColumns::try_new(&round_trip).unwrap();
            for row in 0..samples.len() {
                assert!(
                    (Vector3::from(recovered.position_at(row)) - Vector3::from(POSITION_KM)).norm()
                        < 1e-8
                );
                let [w, x, y, z] = recovered.quaternion_at(row);
                let recovered_quaternion =
                    UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));
                assert!(recovered_quaternion.angle_to(&input_quaternion) < 1e-12);
            }
        }
    }
}

#[test]
fn gps_equator_in_itrf93() {
    let at = Epoch::from_gregorian_utc_at_noon(2025, 1, 1);
    let actual = wgs84_to_frame_m(0.0, 0.0, 0.0, at, "ITRF93", &Almanac::default()).unwrap();
    assert_eq!(actual, [6_378_137.0, 0.0, 0.0]);
}

#[test]
#[ignore = "requires a local Earth .bpc file in SOLOC_KERNEL_PATHS"]
fn gps_equator_in_gcrf() {
    let at = Epoch::from_gregorian_utc_at_noon(2025, 1, 1);
    let mut almanac = local_almanac();
    almanac.planetary_data.clear();
    let actual = wgs84_to_frame_m(0.0, 0.0, 0.0, at, "GCRF", &almanac).unwrap();
    let expected = Vector3::new(1_224_894.349, -6_259_413.537, -2_756.118);
    let error_m = (Vector3::from(actual) - expected).norm();
    assert!(error_m < 0.02, "GCRF differs from CSPICE by {error_m} m");
}

#[test]
#[ignore = "requires local .pca and Earth .bpc files in SOLOC_KERNEL_PATHS"]
fn gps_equator_in_iau_earth() {
    let at = Epoch::from_gregorian_utc_at_noon(2025, 1, 1);
    let actual = wgs84_to_frame_m(0.0, 0.0, 0.0, at, "IAU_EARTH", &local_almanac()).unwrap();
    let expected = Vector3::new(6_378_130.362, 9_198.490, 263.623);
    let error_m = (Vector3::from(actual) - expected).norm();
    assert!(
        error_m < 0.02,
        "IAU_EARTH differs from CSPICE by {error_m} m"
    );
}

#[test]
#[ignore = "requires local .pca and Earth .bpc files in SOLOC_KERNEL_PATHS"]
fn gps_rotates_into_the_requested_frame_at_each_epoch() {
    let almanac = local_almanac();
    let latitude_deg = 53.0 + 48.0 / 60.0 + 33.820 / 3600.0;
    let longitude_deg = 2.0 + 7.0 / 60.0 + 46.380 / 3600.0;
    let height_m = 73.0;
    let ecef_m = Vector3::new(3_771_793.968, 140_253.342, 5_124_304.349);

    for at in [epoch(2020), epoch(2025)] {
        for (target, frame) in [
            ("GCRF", EARTH_J2000),
            ("EME2000", EARTH_J2000),
            ("IAU_EARTH", IAU_EARTH_FRAME),
            ("Earth", IAU_EARTH_FRAME),
        ] {
            let expected = almanac.rotate(EARTH_ITRF93, frame, at).unwrap().rot_mat * ecef_m;
            let actual =
                wgs84_to_frame_m(latitude_deg, longitude_deg, height_m, at, target, &almanac)
                    .unwrap();
            let error_m = (Vector3::from(actual) - expected).norm();
            assert!(error_m < 0.001, "{target} at {at} differs by {error_m} m");
        }
    }
}

// This test still tests ITRF93 even though production validation works generally now
#[test]
#[ignore = "requires local .pca and Earth .bpc files in SOLOC_KERNEL_PATHS"]
fn missing_earth_orientation_data_returns_an_error() {
    let almanac = local_almanac();
    let mut without_bpc = almanac.clone();
    without_bpc.bpc_data.clear();
    for (from, to, _, _) in FRAME_PAIRS {
        let input = batch(from, &[(epoch(2020), LengthUnit::m)]);
        let error = transform_batch(&input, id(to), &without_bpc, LengthUnit::m, None)
            .unwrap_err()
            .to_string();

        // Missing ITRF93 orientation data must make the rotation fail.
        assert!(error.contains("Anise rotate error"), "{error}");
        assert!(error.contains("row 0"), "{error}");
        assert!(error.contains(&epoch(2020).to_string()), "{error}");
    }

    let mut without_planetary_constants = almanac;
    without_planetary_constants.planetary_data.clear();
    for (from, to) in [("ITRF93", "IAU_EARTH"), ("IAU_EARTH", "ITRF93")] {
        let input = batch(from, &[(epoch(2020), LengthUnit::m)]);
        let error = transform_batch(
            &input,
            id(to),
            &without_planetary_constants,
            LengthUnit::m,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("Anise rotate error"), "{error}");
        assert!(error.contains("row 0"), "{error}");
        assert!(error.contains(&epoch(2020).to_string()), "{error}");
    }
}

#[test]
#[ignore = "requires local .pca and Earth .bpc files in SOLOC_KERNEL_PATHS"]
fn earth_bpc_coverage_is_checked_for_the_observation_row_in_both_directions() {
    let almanac = local_almanac();
    let (start, end) = almanac.bpc_domain(ITRF93).unwrap();
    for outside in [
        start - Duration::from_seconds(1.0),
        end + Duration::from_seconds(1.0),
    ] {
        // Use the same TAI representation as the input row.
        let outside = outside.to_time_scale(TimeScaleCode::TAI.into());
        let (centuries, nanos) = epoch_to_parts(outside);
        let at = epoch_from_parts(centuries, nanos, TimeScaleCode::TAI.into());
        let gps = wgs84_to_frame_m(0.0, 0.0, 0.0, at, "GCRF", &almanac);
        assert!(
            gps.is_err(),
            "GPS rotation succeeded outside coverage at {at}"
        );
        for (from, to, _, _) in FRAME_PAIRS {
            let input = batch(from, &[(epoch(2020), LengthUnit::m), (at, LengthUnit::m)]);
            let error = transform_batch(&input, id(to), &almanac, LengthUnit::m, None)
                .unwrap_err()
                .to_string();
            assert!(error.contains("Anise rotate error"), "{error}");
            assert!(error.contains("row 1"), "{error}");
            assert!(error.contains(&at.to_string()), "{error}");
        }
    }
}
