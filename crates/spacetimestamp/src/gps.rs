//! Coordinate conversion for WGS84 GPS positions.

use anise::constants::frames::EARTH_ITRF93;
use anise::prelude::{Almanac, Epoch, Frame};
use nalgebra::Vector3;

use crate::ephemeris::frame_pair;

// WGS84 defining ellipsoid parameters.
// https://earth-info.nga.mil/index.php?action=wgs84&dir=wgs84

// This is the equatorial radius
const WGS84_SEMI_MAJOR_M: f64 = 6_378_137.0;

// Factor to account for earths shape
const WGS84_FLATTENING: f64 = 1.0 / 298.257_223_563;

/// Converts geodetic latitude, longitude and ellipsoidal height to ECEF.
pub fn wgs84_to_ecef_m(
    latitude_deg: f64,
    longitude_deg: f64,
    ellipsoidal_height_m: f64,
) -> Result<[f64; 3], String> {
    // check here that the lat, long, and ellip inputs are valid
    if !(-90.0..=90.0).contains(&latitude_deg) {
        return Err(format!(
            "latitude_deg must be finite and within [-90, 90], got {latitude_deg}"
        ));
    }

    if !(-180.0..=180.0).contains(&longitude_deg) {
        return Err(format!(
            "longitude_deg must be finite and within [-180, 180], got {longitude_deg}"
        ));
    }

    if !ellipsoidal_height_m.is_finite() {
        return Err(format!(
            "ellipsoidal_height_m must be finite, got {ellipsoidal_height_m}"
        ));
    }

    // convert lat from deg to rad
    let (sin_lat, cos_lat) = latitude_deg.to_radians().sin_cos();

    // convert long from deg to rad
    let (sin_lon, cos_lon) = longitude_deg.to_radians().sin_cos();

    // shape factors
    let eccentricity_squared = WGS84_FLATTENING * (2.0 - WGS84_FLATTENING);
    let prime_vertical_radius =
        WGS84_SEMI_MAJOR_M / (1.0 - eccentricity_squared * sin_lat * sin_lat).sqrt();
    let equatorial_radius = (prime_vertical_radius + ellipsoidal_height_m) * cos_lat;

    // make the conversions into x, y, and z
    let x = equatorial_radius * cos_lon;
    let y = equatorial_radius * sin_lon;
    let z = (prime_vertical_radius * (1.0 - eccentricity_squared) + ellipsoidal_height_m) * sin_lat;

    // return the final result
    Ok([x, y, z])
}

/// Converts WGS84 latitude and longitude (degrees) and ellipsoidal height (metres)
/// into `[x, y, z]` metres in a named Earth-centred frame at the observation epoch.
///
/// For ordinary GPS tracking, this treats WGS84 ECEF coordinates as ITRF93.
/// This approximation omits realization- and epoch-dependent datum corrections.
/// An ITRF93 result needs no kernels. For GCRF (EME2000), load an Earth BPC
/// covering the epoch. For IAU_EARTH (Earth), also load planetary constants.
pub fn wgs84_to_frame_m(
    latitude_deg: f64,
    longitude_deg: f64,
    ellipsoidal_height_m: f64,
    epoch: Epoch,
    target_frame_name: &str,
    almanac: &Almanac,
) -> Result<[f64; 3], String> {
    let (origin, orientation) = frame_pair(target_frame_name)
        .ok_or_else(|| format!("Unknown astronomical frame '{target_frame_name}'"))?;
    let target = Frame::new(origin, orientation);
    if !EARTH_ITRF93.ephem_origin_match(target) {
        return Err(format!(
            "GPS conversion requires an Earth-centred frame, got '{target_frame_name}'"
        ));
    }

    let ecef_m = wgs84_to_ecef_m(latitude_deg, longitude_deg, ellipsoidal_height_m)?;
    let rotation = almanac
        .rotate(EARTH_ITRF93, target, epoch)
        .map_err(|error| {
            format!("Rotation from ITRF93 to '{target_frame_name}' failed at {epoch}: {error}")
        })?;
    let position_m = rotation.rot_mat * Vector3::from(ecef_m);
    if !position_m.iter().all(|coordinate| coordinate.is_finite()) {
        return Err(format!(
            "Rotation from ITRF93 to '{target_frame_name}' produced non-finite coordinates at {epoch}"
        ));
    }
    Ok([position_m.x, position_m.y, position_m.z])
}

#[cfg(test)]
mod tests {
    use super::{Almanac, Epoch, wgs84_to_ecef_m, wgs84_to_frame_m};

    // Earths polar radius
    const POLAR_RADIUS_M: f64 = 6_356_752.314_245_179;

    // Allow for rounding when the sine or cosine should be zero.
    const AXIS_TOLERANCE_M: f64 = 1e-8;

    #[test]
    fn north_pole_has_positive_z() {
        let latitude_deg = 90.0;
        let longitude_deg = 47.0;
        let height_m = 0.0;

        let [x, y, z] = wgs84_to_ecef_m(latitude_deg, longitude_deg, height_m).unwrap();

        assert!(x.abs() < AXIS_TOLERANCE_M, "expected x near zero, got {x}");
        assert!(y.abs() < AXIS_TOLERANCE_M, "expected y near zero, got {y}");
        assert!((z - POLAR_RADIUS_M).abs() < AXIS_TOLERANCE_M, "got z = {z}");
    }

    #[test]
    fn south_pole_has_negative_z() {
        let latitude_deg = -90.0;
        let longitude_deg = -123.0;
        let height_m = 0.0;

        let [x, y, z] = wgs84_to_ecef_m(latitude_deg, longitude_deg, height_m).unwrap();
        let expected_z = -POLAR_RADIUS_M;

        assert!(x.abs() < AXIS_TOLERANCE_M, "expected x near zero, got {x}");
        assert!(y.abs() < AXIS_TOLERANCE_M, "expected y near zero, got {y}");
        assert!((z - expected_z).abs() < AXIS_TOLERANCE_M, "got z = {z}");
    }

    #[test]
    fn equator_at_prime_meridian() {
        let latitude_deg = 0.0;
        let longitude_deg = 0.0;
        let height_m = 0.0;

        let [x, y, z] = wgs84_to_ecef_m(latitude_deg, longitude_deg, height_m).unwrap();

        // At zero height, x is the WGS84 equatorial radius in metres.
        assert_eq!(x, 6_378_137.0);
        assert_eq!(y, 0.0);
        assert_eq!(z, 0.0);
    }

    #[test]
    fn negative_height_at_equator() {
        let [x, y, z] = wgs84_to_ecef_m(0.0, -90.0, -100.0).unwrap();
        let expected_y = -6_378_037.0;
        assert!(x.abs() < AXIS_TOLERANCE_M, "got x = {x}");
        assert!((y - expected_y).abs() < AXIS_TOLERANCE_M, "got y = {y}");
        assert_eq!(z, 0.0);
    }

    #[test]
    fn antimeridian_endpoints_match() {
        let expected_x = -6_378_137.0;
        for longitude_deg in [-180.0, 180.0] {
            let [x, y, z] = wgs84_to_ecef_m(0.0, longitude_deg, 0.0).unwrap();

            assert!((x - expected_x).abs() < AXIS_TOLERANCE_M, "got x = {x}");
            assert!(y.abs() < AXIS_TOLERANCE_M, "got y = {y}");
            assert_eq!(z, 0.0);
        }
    }

    #[test]
    fn matches_iogp_worked_example() {
        // EPSG method 9602, IOGP Guidance Note 7-2, section 4.1.1.
        // https://www.iogp.org/wp-content/uploads/2019/09/373-07-02.pdf#page=96
        // Convert the published latitude and longitude from degrees, minutes and seconds.
        let latitude_deg = 53.0 + 48.0 / 60.0 + 33.820 / 3600.0;
        let longitude_deg = 2.0 + 7.0 / 60.0 + 46.380 / 3600.0;
        let height_m = 73.0;

        let [x, y, z] = wgs84_to_ecef_m(latitude_deg, longitude_deg, height_m).unwrap();

        // The published x, y and z values are rounded to the nearest millimetre.
        let expected_x = 3_771_793.968;
        let expected_y = 140_253.342;
        let expected_z = 5_124_304.349;
        let tolerance_m = 0.001;
        assert!((x - expected_x).abs() < tolerance_m, "got x = {x}");
        assert!((y - expected_y).abs() < tolerance_m, "got y = {y}");
        assert!((z - expected_z).abs() < tolerance_m, "got z = {z}");
    }

    #[test]
    fn rejects_invalid_latitude() {
        for latitude_deg in [-90.001, 90.001, f64::NAN, f64::INFINITY] {
            let result = wgs84_to_ecef_m(latitude_deg, 0.0, 0.0);
            assert!(result.is_err(), "accepted latitude {latitude_deg}");
        }
    }

    #[test]
    fn rejects_invalid_longitude() {
        for longitude_deg in [-180.001, 180.001, f64::NAN, f64::NEG_INFINITY] {
            let result = wgs84_to_ecef_m(0.0, longitude_deg, 0.0);
            assert!(result.is_err(), "accepted longitude {longitude_deg}");
        }
    }

    #[test]
    fn rejects_non_finite_height() {
        for height_m in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = wgs84_to_ecef_m(0.0, 0.0, height_m);
            assert!(result.is_err(), "accepted height {height_m}");
        }
    }

    #[test]
    fn itrf93_returns_ecef_without_kernels() {
        let epoch = Epoch::from_gregorian_tai_at_midnight(2025, 1, 1);
        let expected = wgs84_to_ecef_m(45.0, -75.0, 120.0).unwrap();
        let actual =
            wgs84_to_frame_m(45.0, -75.0, 120.0, epoch, "ITRF93", &Almanac::default()).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn rejects_unknown_and_non_earth_frames() {
        let epoch = Epoch::from_gregorian_tai_at_midnight(2025, 1, 1);
        let almanac = Almanac::default();
        let unknown = wgs84_to_frame_m(0.0, 0.0, 0.0, epoch, "UNKNOWN", &almanac).unwrap_err();
        assert!(unknown.contains("Unknown astronomical frame"), "{unknown}");
        // ICRF uses the same axes as GCRF but its origin is the solar system barycentre.
        let wrong_origin = wgs84_to_frame_m(0.0, 0.0, 0.0, epoch, "ICRF", &almanac).unwrap_err();
        assert!(wrong_origin.contains("Earth-centred"), "{wrong_origin}");
    }

    #[test]
    fn missing_orientation_reports_frame_and_epoch() {
        let epoch = Epoch::from_gregorian_tai_at_midnight(2025, 1, 1);
        for target in ["GCRF", "IAU_EARTH"] {
            let error =
                wgs84_to_frame_m(0.0, 0.0, 0.0, epoch, target, &Almanac::default()).unwrap_err();
            assert!(error.contains(target), "{error}");
            assert!(error.contains(&epoch.to_string()), "{error}");
        }
    }
}
