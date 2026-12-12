//! Transformation Engine for projecting spacetimestamps into any frame of the topology.
//!
//! This module provides the core transformation anywhere in the solar system, taking raw
//! `RecordBatch` data containing embedded `spacetimestamp`s and mathematically
//! projecting their coordinates into a target reference frame: either an astronomical frame
//! or any entity whose pose chain the caller can resolve.
//!
//! It combines caller-supplied frame resolution (the ledger's derived transform tree) with
//! dynamic, time-varying orbital traversals (using `anise::Almanac`).
//!
//! # Transform Pipeline
//!
//! Each row is carried into the target by composing three isometries, all in km:
//!
//! ```text
//! T_target←row = (T_rootB←target)⁻¹ · T_rootB←rootA(t) · T_rootA←row
//!                 └─ target chain ─┘   └── almanac ──┘   └ row chain ┘
//! ```
//!
//! - `T_rootA←row`: up from the row's frame to the astronomical root its chain ends in, from
//!   the caller's resolver. The identity when the row's frame is already a root.
//! - `T_rootB←rootA(t)`: across between the two roots at the row's epoch, from `anise`. The
//!   identity when both chains end in the same root, in which case the almanac is not
//!   consulted at all and a transform local to one tree needs no kernels.
//! - `(T_rootB←target)⁻¹`: down from the target's root to the target, the inverse of the
//!   target's own chain. The identity for an astronomical target.
//!
//! The target is not moved in the topology: it stays a child in its own tree, and the output
//! simply expresses each row relative to it.
//!
//! Positions are applied as `Point3` (rotation and translation), orientations as
//! `UnitQuaternion` (rotation only). Kinematic fields outside the spacetimestamp struct
//! (velocity, angular_velocity, acceleration) are passed through unchanged; the caller is
//! responsible for reprojecting those. The output is the **geometric** state: no light-time
//! or aberration correction is applied.
//!
//! # Estimate Type
//!
//! A transformed row is a derived value: it folds in every pose on both chains plus the
//! ephemeris, and its covariance is dropped (null). Its `estimate_type` is the worst of the
//! source row's and every composed pose's (see [`EstimateType::worst`]), then
//! [`derived`](EstimateType::derived): SIMULATED stays SIMULATED, everything else becomes
//! ESTIMATED. A row already expressed in the target frame is not transformed and keeps its
//! estimate type and covariances; only its units are converted.
//!
//! # Anise Convention
//!
//! `almanac.translate(from_frame, to_frame, epoch, ...)` returns a `CartesianState` whose
//! `radius_km` is the position of the `from_frame` origin relative to the `to_frame` origin,
//! expressed in **J2000 axes** whatever either frame's orientation: anise does not rotate SPK
//! data. It must be rotated J2000 → target before it is added, which `root_to_root` does.
//! Skipping that rotation is exact only for a J2000-aligned target (ICRF, GCRF), and is off
//! by up to the origin distance otherwise. anise's own `Almanac::transform` skips it too;
//! `transform_to` does not.
//!
//! # Timescale Note
//!
//! `duration_centuries` + `duration_ns` are offsets from that row's `timescale_id` J2000
//! epoch, and [`epoch_from_parts`] applies the right reference for it, so a reconstructed
//! epoch is physically correct whatever the row was stored in. A ledger normalises everything
//! to TAI at append; a batch reaching this function directly need not be.
//!
//! # Unit Convention for Resolved Frames
//!
//! Isometries returned by the resolver are always in kilometres, regardless of the row's
//! `units_pos` field. Row coordinates are converted to km before the isometry is applied.

use anise::constants::orientations::J2000;
use anise::prelude::*;
use arrow::array::{Array, Int16Builder, StructArray, UInt8Builder, UInt64Builder};
use arrow::record_batch::RecordBatch;
use nalgebra::{Isometry3, Point3, Quaternion, Rotation3, Translation3, UnitQuaternion, Vector3};
use std::collections::HashMap;
use std::sync::Arc;

use crate::ephemeris::{epoch_from_parts, epoch_to_parts};
use crate::identity::PrescribedId;
use crate::schema::{
    DURATION_CENTURIES_COLUMN, DURATION_NS_COLUMN, STS_COLUMN, SpaceTimestampBuilder, StsColumns,
    TIMESCALE_ID_COLUMN,
};
use crate::vocabulary::{EstimateType, LengthUnit, TimeScaleCode, Vocabulary};

/// A frame resolved to the root its pose chain terminates in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedFrame {
    /// The terminal frame of the chain: an astronomical frame or body handed to `anise`.
    pub root: PrescribedId,
    /// Takes coordinates in the resolved frame into `root`. Always kilometres.
    pub iso_km: Isometry3<f64>,
    /// The worst [`EstimateType`] of any pose composed into `iso_km`, by
    /// [`EstimateType::worst`]. MEASURED is the neutral value for a chain with no poses.
    pub estimate: EstimateType,
}

impl ResolvedFrame {
    /// Bundles a resolved chain.
    pub fn new(root: PrescribedId, iso_km: Isometry3<f64>, estimate: EstimateType) -> Self {
        Self {
            root,
            iso_km,
            estimate,
        }
    }

    /// A frame that is its own root: no poses composed, so the identity isometry and the
    /// neutral estimate type.
    fn identity(root: PrescribedId) -> Self {
        Self::new(root, Isometry3::identity(), EstimateType::MEASURED)
    }
}

/// Places a [`KIND_SOLOC`](crate::identity::KIND_SOLOC) frame id at a given epoch, as its
/// chain to an astronomical root: see [`transform_batch`]. An `Err` says why the frame
/// cannot be placed, and is reported as [`TransformError::Unresolved`].
pub type DynamicFrameResolver<'a> =
    &'a dyn Fn(PrescribedId, Epoch) -> Result<ResolvedFrame, String>;

/// Why [`transform_batch`] failed, split by who can fix it.
#[derive(Debug, Clone, PartialEq)]
pub enum TransformError {
    /// The request is malformed: an abstract target, an entity frame with no resolver to
    /// place it, or a batch whose spacetimestamp column cannot be read.
    InvalidInput(String),
    /// The request is well formed, but a frame cannot be placed at some row's epoch: the
    /// resolver has no pose chain for it, or the almanac lacks the ephemeris or orientation
    /// data to cross between roots.
    Unresolved(String),
    /// The output batch could not be assembled.
    Internal(String),
}

impl std::fmt::Display for TransformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) | Self::Unresolved(msg) | Self::Internal(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for TransformError {}

/// An instant as TAI `(centuries, nanoseconds)`, used as a cache key.
///
/// Converting to one timescale first means the same instant always gets the same key,
/// whatever timescale its row was stored in.
type EpochKey = (i16, u64);

// The two caches below use the standard hasher, not `IdMap`'s `IdHasher`. `IdHasher` is
// built for keys that are *only* an id, whose bytes are already random; here part of each
// key is a structured epoch, which would go through `IdHasher`'s untuned fallback. Hashing
// cost is negligible next to the work either cache saves.

/// Resolver answers per `(frame, epoch)`. Only successes are kept: a failure ends the call.
type ResolverCache = HashMap<(PrescribedId, EpochKey), ResolvedFrame>;

/// Root-to-root isometries per `(from_root, to_root, epoch)`: see [`root_to_root`].
type AlmanacCache = HashMap<(PrescribedId, PrescribedId, EpochKey), Isometry3<f64>>;

/// How the target frame is placed relative to its own root.
enum TargetPlacement<'a> {
    /// An astronomical target is its own root at every epoch.
    Fixed(ResolvedFrame),
    /// An entity target can move or be re-parented, so it is resolved at each row's epoch.
    PerEpoch(DynamicFrameResolver<'a>),
}

/// The `anise` [`Frame`] an astronomical root id embeds.
///
/// A KIND_ASTRO id carries its `(ephemeris_id, orientation_id)` pair, so the frame is read
/// straight out of the id. `epoch` is only used in the error message.
fn anise_frame(id: PrescribedId, epoch: Epoch) -> Result<Frame, String> {
    if id.is_soloc() {
        return Err(format!(
            "Failed resolving frame {id} at {epoch}: an entity is not an astronomical root"
        ));
    }
    let (ephemeris_id, orientation_id) = id.astro_frame().ok_or_else(|| {
        format!("Failed resolving frame {id}: abstract ids label provenance and are never frames")
    })?;
    Ok(Frame::new(ephemeris_id, orientation_id))
}

/// A human label for a frame in an error message: its canonical name for an astronomical
/// frame, or the hyphenated id for anything else.
fn frame_display(id: PrescribedId) -> String {
    id.astro_frame()
        .and_then(|(e, o)| crate::ephemeris::frame_name(e, o))
        .map(String::from)
        .unwrap_or_else(|| id.to_hyphenated())
}

/// Calls `resolve` for `frame` at `epoch`, memoised so a single-epoch batch costs one call
/// per frame rather than one per row. A failure names the frame and epoch around the
/// resolver's own reason.
fn resolve_cached(
    cache: &mut ResolverCache,
    resolve: DynamicFrameResolver<'_>,
    frame: PrescribedId,
    epoch: Epoch,
    epoch_key: EpochKey,
) -> Result<ResolvedFrame, TransformError> {
    if let Some(resolved) = cache.get(&(frame, epoch_key)) {
        return Ok(*resolved);
    }
    let resolved = resolve(frame, epoch).map_err(|e| {
        TransformError::Unresolved(format!(
            "Frame {} could not be placed at {epoch}: {e}",
            frame_display(frame)
        ))
    })?;
    cache.insert((frame, epoch_key), resolved);
    Ok(resolved)
}

/// The isometry taking coordinates in root `from` into root `to` at `epoch`, built from the
/// almanac. See the module's [Anise Convention](self#anise-convention).
fn root_to_root(
    almanac: &Almanac,
    from: PrescribedId,
    to: PrescribedId,
    epoch: Epoch,
) -> Result<Isometry3<f64>, String> {
    let from_frame = anise_frame(from, epoch)?;
    let to_frame = anise_frame(to, epoch)?;
    let anise_err = |op: &str, e: &dyn std::fmt::Display| {
        format!(
            "Anise {op} error at epoch {epoch} ('{}' → '{}'): {e}",
            frame_display(from),
            frame_display(to)
        )
    };

    // Re-orients `from`'s axes into `to`'s: v_to = R · v_from.
    let dcm = almanac
        .rotate(from_frame, to_frame, epoch)
        .map_err(|e| anise_err("rotate", &e))?;
    let rotation =
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(dcm.rot_mat));

    // Same origin, different axes (e.g. ITRF93 and GCRF, both Earth-centred): a pure
    // rotation. Answered here rather than by `translate`, whose own shortcut only catches
    // fully equal frames and would otherwise demand SPK data for a zero offset.
    if from_frame.ephem_origin_match(to_frame) {
        return Ok(Isometry3::from_parts(Translation3::identity(), rotation));
    }

    // `from`'s origin relative to `to`'s, but in J2000 axes, whatever the frames' axes.
    let origin_j2000 = almanac
        .translate(from_frame, to_frame, epoch, None)
        .map_err(|e| {
            format!(
                "{}; check that the loaded SPK ephemerides cover both origins at this epoch",
                anise_err("translate", &e)
            )
        })?
        .radius_km;

    // Rotate that offset into `to`'s axes, unless `to` already uses J2000 axes.
    let j2000_to_target = if to_frame.orientation_id == J2000 {
        Rotation3::identity()
    } else {
        let dcm = almanac
            .rotate(to_frame.with_orient(J2000), to_frame, epoch)
            .map_err(|e| {
                format!(
                    "Anise rotate error at epoch {epoch} ('J2000' → '{}'): {e}",
                    frame_display(to)
                )
            })?;
        Rotation3::from_matrix_unchecked(dcm.rot_mat)
    };

    Ok(Isometry3::from_parts(
        Translation3::from(j2000_to_target * origin_j2000),
        rotation,
    ))
}

/// Reprojects the `spacetimestamp` struct column of a batch into `target`: an astronomical
/// frame, or any [`KIND_SOLOC`](crate::identity::KIND_SOLOC) entity the resolver can place.
///
/// A pure projection: the input is unmodified and only the spacetimestamp struct column is
/// replaced in the result. Callers are responsible for transforming fields in parent
/// schemas (for now). Every output row has `frame_id = target`, `units_pos = target_unit`,
/// and an estimate type set as described in the [module docs](self#estimate-type).
///
/// # Arguments
/// * `resolve_dynamic_frame`: places an entity frame at an epoch, returning its chain to an
///   astronomical root. Called for each row's `frame_id` and, for an entity `target`, for the
///   target, always at **that row's own epoch**: a batch spanning several timesteps sees the
///   poses current at each one, including a moving target's. Answers are memoised per
///   `(frame, epoch)`. It is only asked about entity frames; every astronomical frame is a
///   root already.
///
/// # Errors
/// The whole batch fails on the first error, classified by [`TransformError`]:
/// [`InvalidInput`](TransformError::InvalidInput) for an abstract target or row frame, an
/// entity frame with no resolver given, or an unreadable spacetimestamp column;
/// [`Unresolved`](TransformError::Unresolved) when the resolver cannot place a frame at a
/// row's epoch or the almanac cannot cross between two roots.
///
/// # Kernels
/// Only crossing between two different astronomical roots consults the almanac, at each
/// row's epoch. Rows already in the target frame, and transforms within one tree, need no
/// kernels. A change of axes between roots that share an origin (e.g. ITRF93 ↔ GCRF) needs
/// orientation data only (an Earth `.bpc`, or planetary constants for `IAU_*` frames);
/// different origins additionally need SPK ephemerides covering both.
pub fn transform_batch(
    batch: &RecordBatch,
    target: PrescribedId,
    almanac: &Almanac,
    target_unit: LengthUnit,
    resolve_dynamic_frame: Option<DynamicFrameResolver<'_>>,
) -> Result<RecordBatch, TransformError> {
    use TransformError::{Internal, InvalidInput, Unresolved};

    if target.is_abstract() {
        return Err(InvalidInput(format!(
            "Invalid target frame {target}: abstract ids label provenance and are never frames"
        )));
    }
    let placement = if target.is_soloc() {
        let resolve = resolve_dynamic_frame.ok_or_else(|| {
            InvalidInput(format!(
                "Target frame {} is an entity, which needs a frame resolver to place it",
                frame_display(target)
            ))
        })?;
        TargetPlacement::PerEpoch(resolve)
    } else {
        TargetPlacement::Fixed(ResolvedFrame::identity(target))
    };

    let schema = batch.schema();
    let col_idx = schema
        .index_of(STS_COLUMN)
        .map_err(|_| InvalidInput(format!("Column '{STS_COLUMN}' not found")))?;

    let cols = StsColumns::try_new(batch).map_err(InvalidInput)?;

    let num_rows = batch.num_rows();
    let mut sts_builder = SpaceTimestampBuilder::new(num_rows);

    // Both live for this call only: the ledger behind the resolver can change between calls.
    let mut resolver_cache: ResolverCache = HashMap::new();
    let mut almanac_cache: AlmanacCache = HashMap::new();

    for i in 0..num_rows {
        let row_frame = cols.frame_at(i).map_err(InvalidInput)?;
        let source_id = cols.source_at(i).map_err(InvalidInput)?;
        let row_unit = cols.units_at(i).map_err(InvalidInput)?;
        let ts = cols.timescale_at(i).map_err(InvalidInput)?;
        let est = cols.estimate_at(i).map_err(InvalidInput)?;
        let [px, py, pz] = cols.position_at(i);
        let [qw, qx, qy, qz] = cols.quaternion_at(i);
        let (centuries, ns) = cols.epoch_parts_at(i);

        // The stored parts are an offset from J2000 in the row's own timescale.
        let epoch = epoch_from_parts(centuries, ns, ts.into());
        let epoch_key: EpochKey = epoch.to_tai_duration().to_parts();

        // Every isometry is in km, so positions are converted once up front.
        let pos_km = Vector3::new(row_unit.to_km(px), row_unit.to_km(py), row_unit.to_km(pz));
        let quat = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz));

        let (pos_km_out, quat_out, est_out, covariance_out) = if row_frame == target {
            // Already in the target frame. Nothing is composed, so nothing is derived: the
            // row keeps its estimate type and covariances, and only the units change. A
            // position variance scales by the unit factor squared, so convert twice.
            let position_covariance = cols.position_covariance_at(i).map(|c| {
                c.map(|v| {
                    let once = LengthUnit::convert(v, row_unit, target_unit);
                    LengthUnit::convert(once, row_unit, target_unit)
                })
            });
            (
                pos_km,
                quat,
                est,
                (position_covariance, cols.orientation_covariance_at(i)),
            )
        } else {
            // Row frame → its root (rootA). Only entity frames go to the resolver: an
            // astronomical frame is a root already.
            let source = if row_frame.is_abstract() {
                return Err(InvalidInput(format!(
                    "Row {i} has frame {row_frame}: abstract ids label provenance and are \
                     never frames"
                )));
            } else if row_frame.is_soloc() {
                let resolve = resolve_dynamic_frame.ok_or_else(|| {
                    InvalidInput(format!(
                        "Row {i} is in entity frame {row_frame}, which needs a frame \
                         resolver to place it"
                    ))
                })?;
                resolve_cached(&mut resolver_cache, resolve, row_frame, epoch, epoch_key)?
            } else {
                ResolvedFrame::identity(row_frame)
            };

            // Target → its root (rootB).
            let target_chain = match placement {
                TargetPlacement::Fixed(chain) => chain,
                TargetPlacement::PerEpoch(resolve) => {
                    resolve_cached(&mut resolver_cache, resolve, target, epoch, epoch_key)?
                }
            };

            // rootA → rootB. A shared root makes this the identity, so the almanac is not
            // consulted and a transform local to one tree needs no kernels.
            let across = if source.root == target_chain.root {
                Isometry3::identity()
            } else {
                let key = (source.root, target_chain.root, epoch_key);
                match almanac_cache.get(&key) {
                    Some(iso) => *iso,
                    None => {
                        let iso = root_to_root(almanac, source.root, target_chain.root, epoch)
                            .map_err(|e| Unresolved(format!("row {i}: {e}")))?;
                        almanac_cache.insert(key, iso);
                        iso
                    }
                }
            };

            // Up the row's chain, across the roots, then down the target's chain.
            let row_to_target = target_chain.iso_km.inverse() * across * source.iso_km;

            (
                (row_to_target * Point3::from(pos_km)).coords,
                row_to_target.rotation * quat,
                est.worst(source.estimate)
                    .worst(target_chain.estimate)
                    .derived(),
                // TODO(covariance): not yet propagated. Doing so needs the rotation Jacobian,
                // C' = R·C·Rᵀ, plus each composed pose's covariance. Until then a transformed
                // row carries none, rather than covariance silently expressed in the old frame.
                (None, None),
            )
        };

        let pos_out = pos_km_out.map(|v| target_unit.from_km(v));

        sts_builder.append_spacetimestamp(
            target,
            target_unit,
            ts,
            source_id,
            est_out,
            [pos_out.x, pos_out.y, pos_out.z],
            [quat_out.w, quat_out.i, quat_out.j, quat_out.k],
            centuries,
            ns,
            covariance_out.0,
            covariance_out.1,
        );
    }

    // Swap in the new spacetimestamp column; every other column passes through untouched.
    // The field takes the type of the struct actually built, which can differ from the
    // input's in field metadata alone (pyarrow adds an empty `ARROW:extension:metadata`), and
    // Arrow rejects a column whose type does not match its field exactly.
    let sts = sts_builder.finish_as_struct();
    let mut fields = schema.fields().to_vec();
    fields[col_idx] = Arc::new(
        fields[col_idx]
            .as_ref()
            .clone()
            .with_data_type(sts.data_type().clone()),
    );
    let schema = Arc::new(arrow::datatypes::Schema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ));

    let mut final_columns = batch.columns().to_vec();
    final_columns[col_idx] = Arc::new(sts);

    RecordBatch::try_new(schema, final_columns)
        .map_err(|e| Internal(format!("Batch rebuild error: {e}")))
}

/// Rewrites the time fields in the named spacetimestamp struct column so every row is stored
/// relative to J2000 TAI, regardless of the original `timescale_id`.
///
/// After normalization, `timescale_id` is `TAI` for all rows and `(duration_centuries,
/// duration_ns)` are SI-second offsets from `2000-01-01T12:00:00 TAI`. Rows already in TAI
/// are passed through unchanged (fast path when all rows are TAI returns a cheap clone).
///
/// This is called by `soloc_ledger::ledger::Ledger::append` so that all stored data shares a
/// single timescale, making temporal comparisons and almanac queries unambiguous.
pub fn normalize_batch_to_tai(batch: &RecordBatch) -> Result<RecordBatch, String> {
    let schema = batch.schema();
    let col_idx = schema
        .index_of(STS_COLUMN)
        .map_err(|_| format!("Column '{}' not found in batch", STS_COLUMN))?;

    let struct_array = batch
        .column(col_idx)
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| format!("'{}' is not a StructArray", STS_COLUMN))?;

    let cols = StsColumns::try_new(batch)?;

    // Fast path: every row is already TAI, nothing to do.
    let scales: Vec<TimeScaleCode> = (0..cols.len())
        .map(|i| cols.timescale_at(i))
        .collect::<Result<_, _>>()?;
    if scales.iter().all(|ts| *ts == TimeScaleCode::TAI) {
        return Ok(batch.clone());
    }

    let num_rows = batch.num_rows();
    let mut new_cents = Int16Builder::with_capacity(num_rows);
    let mut new_ns = UInt64Builder::with_capacity(num_rows);
    let mut new_ts = UInt8Builder::with_capacity(num_rows);

    for (i, ts) in scales.into_iter().enumerate() {
        let (centuries, ns) = cols.epoch_parts_at(i);
        let (c, n) = if ts == TimeScaleCode::TAI {
            (centuries, ns)
        } else {
            epoch_to_parts(epoch_from_parts(centuries, ns, ts.into()))
        };
        new_cents.append_value(c);
        new_ns.append_value(n);
        new_ts.append_value(TimeScaleCode::TAI.code());
    }

    // Rebuild the struct: replace only the three time-related child arrays.
    let struct_fields = struct_array.fields().clone();
    let mut new_children: Vec<Arc<dyn Array>> =
        struct_array.columns().iter().map(Arc::clone).collect();

    let ts_idx = struct_fields
        .iter()
        .position(|f| f.name() == TIMESCALE_ID_COLUMN)
        .unwrap();
    let cent_idx = struct_fields
        .iter()
        .position(|f| f.name() == DURATION_CENTURIES_COLUMN)
        .unwrap();
    let ns_idx = struct_fields
        .iter()
        .position(|f| f.name() == DURATION_NS_COLUMN)
        .unwrap();

    new_children[ts_idx] = Arc::new(new_ts.finish());
    new_children[cent_idx] = Arc::new(new_cents.finish());
    new_children[ns_idx] = Arc::new(new_ns.finish());

    let new_struct =
        StructArray::try_new(struct_fields, new_children, struct_array.nulls().cloned())
            .map_err(|e| format!("Failed to rebuild spacetimestamp struct: {e}"))?;

    let mut final_columns = batch.columns().to_vec();
    final_columns[col_idx] = Arc::new(new_struct);

    RecordBatch::try_new(schema, final_columns)
        .map_err(|e| format!("Failed to rebuild batch after TAI normalization: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anise::math::cartesian::CartesianState;
    use arrow::datatypes::{DataType, Field, Schema};
    use nalgebra::Translation3;

    use crate::schema::{SpaceTimestampBuilder, sts_schema};
    use crate::vocabulary::EstimateType;

    /// Build a one-column RecordBatch wrapping a SpaceTimestamp StructArray.
    fn make_sts_batch(builder: &mut SpaceTimestampBuilder) -> RecordBatch {
        let struct_array = builder.finish_as_struct();
        let sts_ref = sts_schema();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "spacetimestamp",
            DataType::Struct(sts_ref.fields().clone()),
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(struct_array)]).unwrap()
    }

    /// An entity frame, as a client would mint one.
    fn entity(name: &str) -> PrescribedId {
        PrescribedId::new("bot", name).unwrap()
    }

    fn source() -> PrescribedId {
        PrescribedId::abstract_source("test", "s").unwrap()
    }

    /// Builds a resolver that places each frame id at a fixed `(root, isometry)`,
    /// standing in for what `Ledger::resolve_to_root` supplies in production. Isometries
    /// are in km, per the resolver contract.
    fn fixed_resolver(
        placements: Vec<(PrescribedId, PrescribedId, Isometry3<f64>)>,
    ) -> impl Fn(PrescribedId, Epoch) -> Result<ResolvedFrame, String> {
        move |frame: PrescribedId, _epoch: Epoch| {
            placements
                .iter()
                .find(|(id, _, _)| *id == frame)
                .map(|(_, root, iso)| ResolvedFrame::new(*root, *iso, EstimateType::MEASURED))
                .ok_or_else(|| format!("no placement for {frame}"))
        }
    }

    fn iso_km(translation: [f64; 3], quat_wxyz: [f64; 4]) -> Isometry3<f64> {
        Isometry3::from_parts(
            Translation3::new(translation[0], translation[1], translation[2]),
            UnitQuaternion::from_quaternion(Quaternion::new(
                quat_wxyz[0],
                quat_wxyz[1],
                quat_wxyz[2],
                quat_wxyz[3],
            )),
        )
    }

    fn read_output_pos(result: &RecordBatch, row: usize) -> [f64; 3] {
        StsColumns::try_new(result).unwrap().position_at(row)
    }

    fn read_output_quat(result: &RecordBatch, row: usize) -> [f64; 4] {
        StsColumns::try_new(result).unwrap().quaternion_at(row)
    }

    #[test]
    fn test_rotation_missing_data_and_unknown_target_are_distinct() {
        let almanac = Almanac::default();
        let epoch = Epoch::from_gregorian_tai_at_midnight(2025, 1, 1);
        let (c, n) = epoch_to_parts(epoch);
        let frame = |name: &str| PrescribedId::astronomical_from_name(name).unwrap();
        let (itrf93, gcrf) = (frame("ITRF93"), frame("GCRF"));
        let receiver = entity("receiver");
        let resolver = fixed_resolver(vec![(receiver, itrf93, Isometry3::identity())]);

        // Data requirements apply to both endpoints and to resolved entity roots,
        // whether the missing orientation normally comes from BPC or planetary data.
        for (row_frame, target) in [
            (itrf93, gcrf),
            (receiver, gcrf),
            (gcrf, itrf93),
            (frame("IAU_EARTH"), gcrf),
            (gcrf, frame("IAU_EARTH")),
            (frame("IAU_MARS"), gcrf),
            (gcrf, frame("IAU_MARS")),
        ] {
            let mut builder = SpaceTimestampBuilder::new(1);
            builder.append_spacetimestamp(
                row_frame,
                LengthUnit::m,
                TimeScaleCode::TAI,
                source(),
                EstimateType::MEASURED,
                [6_378_137.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                c,
                n,
                None,
                None,
            );
            let batch = make_sts_batch(&mut builder);
            let err = transform_batch(&batch, target, &almanac, LengthUnit::m, Some(&resolver))
                .unwrap_err();
            assert!(matches!(err, TransformError::Unresolved(_)), "{err}");
            let err = err.to_string();
            assert!(err.contains("Anise rotate error"), "{err}");
            assert!(err.contains("row 0"), "{err}");
            assert!(err.contains(&epoch.to_string()), "{err}");
            assert!(err.contains("GCRF"), "{err}");
        }

        // An unknown frame name never reaches a transform: it fails when the id is minted.
        let err = PrescribedId::astronomical_from_name("UNKNOWN_FRAME").unwrap_err();
        assert!(err.contains("UNKNOWN_FRAME"), "{err}");
    }

    /// A frame the resolver places one hop from its root. `bot:cam` sits at [1, 0, 0] km
    /// from Earth, so a point at the cam origin should appear at [1, 0, 0] km in Earth frame.
    #[test]
    fn test_resolved_single_hop_translation() {
        let (cam, earth) = (
            entity("cam"),
            PrescribedId::astronomical_from_name("Earth").unwrap(),
        );

        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            cam,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
        );

        let batch = make_sts_batch(&mut builder);
        let resolver = fixed_resolver(vec![(
            cam,
            earth,
            iso_km([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )]);
        let result = transform_batch(
            &batch,
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            &Almanac::default(),
            LengthUnit::km,
            Some(&resolver),
        )
        .unwrap();

        let pos = read_output_pos(&result, 0);
        assert_eq!(pos, [1.0, 0.0, 0.0]);
    }

    /// A multi-hop chain arrives here already composed. The ledger walks cam → base_link →
    /// Earth and hands back a single isometry. base_link is at [0, 1, 0] km from Earth and cam
    /// is at [1, 0, 0] km from base_link, so the composed offset is [1, 1, 0] km.
    #[test]
    fn test_resolved_composed_chain() {
        let (cam, earth) = (
            entity("cam"),
            PrescribedId::astronomical_from_name("Earth").unwrap(),
        );

        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            cam,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
        );

        let batch = make_sts_batch(&mut builder);
        let resolver = fixed_resolver(vec![(
            cam,
            earth,
            iso_km([1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )]);
        let result = transform_batch(
            &batch,
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            &Almanac::default(),
            LengthUnit::km,
            Some(&resolver),
        )
        .unwrap();

        let pos = read_output_pos(&result, 0);
        assert!((pos[0] - 1.0).abs() < 1e-10, "x={}", pos[0]);
        assert!((pos[1] - 1.0).abs() < 1e-10, "y={}", pos[1]);
        assert!(pos[2].abs() < 1e-10, "z={}", pos[2]);
    }

    /// Rotation-only placement: cam is rotated 90° about Z relative to Earth (no translation).
    /// A point along +X in cam frame should appear along +Y in Earth frame, and the output
    /// quaternion should carry the same 90°-Z rotation.
    #[test]
    fn test_resolved_rotation_only() {
        use std::f64::consts::FRAC_PI_2;
        // 90° rotation about Z: quaternion = [cos(45°), 0, 0, sin(45°)] = [√2/2, 0, 0, √2/2]
        let half = FRAC_PI_2 / 2.0;
        let (cos_h, sin_h) = (half.cos(), half.sin());

        let (cam, earth) = (
            entity("cam"),
            PrescribedId::astronomical_from_name("Earth").unwrap(),
        );

        let mut builder = SpaceTimestampBuilder::new(1);
        // Point at [1, 0, 0] in cam frame; after 90°-Z rotation it should be at [0, 1, 0] in Earth.
        builder.append_spacetimestamp(
            cam,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0], // identity orientation of the sensor itself
            0,
            0,
            None,
            None,
        );

        let batch = make_sts_batch(&mut builder);
        let resolver = fixed_resolver(vec![(
            cam,
            earth,
            iso_km([0.0, 0.0, 0.0], [cos_h, 0.0, 0.0, sin_h]),
        )]);
        let result = transform_batch(
            &batch,
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            &Almanac::default(),
            LengthUnit::km,
            Some(&resolver),
        )
        .unwrap();

        let pos = read_output_pos(&result, 0);
        assert!(pos[0].abs() < 1e-10, "x should be ~0, got {}", pos[0]);
        assert!(
            (pos[1] - 1.0).abs() < 1e-10,
            "y should be ~1, got {}",
            pos[1]
        );
        assert!(pos[2].abs() < 1e-10, "z should be ~0, got {}", pos[2]);

        // The output quaternion should be the sensor orientation composed with the frame rotation.
        // identity sensor * 90°-Z frame = 90°-Z.
        let [qw, qx, qy, qz] = read_output_quat(&result, 0);
        assert!((qw - cos_h).abs() < 1e-10, "qw={qw}");
        assert!(qx.abs() < 1e-10, "qx={qx}");
        assert!(qy.abs() < 1e-10, "qy={qy}");
        assert!((qz - sin_h).abs() < 1e-10, "qz={qz}");
    }

    /// Mixed batch: row 0 is already in Earth frame (resolver declines it, so it passes through),
    /// row 1 is in a resolved frame at [2, 0, 0] km from Earth. Both transform in one call.
    #[test]
    fn test_mixed_frame_batch() {
        let (arm, earth) = (
            entity("arm"),
            PrescribedId::astronomical_from_name("Earth").unwrap(),
        );

        let mut builder = SpaceTimestampBuilder::new(2);
        // Row 0: already in Earth frame at position [5, 0, 0]
        builder.append_spacetimestamp(
            earth,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [5.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
        );
        // Row 1: in arm frame at [0, 0, 0] → should become [2, 0, 0] in Earth
        builder.append_spacetimestamp(
            arm,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
        );

        let batch = make_sts_batch(&mut builder);
        let resolver = fixed_resolver(vec![(
            arm,
            earth,
            iso_km([2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        )]);
        let result = transform_batch(
            &batch,
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            &Almanac::default(),
            LengthUnit::km,
            Some(&resolver),
        )
        .unwrap();

        let pos0 = read_output_pos(&result, 0);
        assert!((pos0[0] - 5.0).abs() < 1e-10, "row0 x={}", pos0[0]);

        let pos1 = read_output_pos(&result, 1);
        assert!((pos1[0] - 2.0).abs() < 1e-10, "row1 x={}", pos1[0]);
    }

    /// Unit conversion: a point at [1000, 0, 0] m in a frame with no offset
    /// should appear at [1.0, 0, 0] km after transforming with target_unit = km.
    #[test]
    fn test_unit_conversion_m_to_km() {
        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            LengthUnit::m,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [1000.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
        );

        let batch = make_sts_batch(&mut builder);
        let result = transform_batch(
            &batch,
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            &Almanac::default(),
            LengthUnit::km,
            None,
        )
        .unwrap();

        let pos = read_output_pos(&result, 0);
        assert!(
            (pos[0] - 1.0).abs() < 1e-10,
            "expected 1.0 km, got {}",
            pos[0]
        );
    }

    /// A batch whose struct fields differ from the canonical ones only in metadata, as pyarrow
    /// writes `arrow.uuid` fields, must still transform.
    #[test]
    fn test_transform_accepts_struct_fields_with_extra_metadata() {
        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
        );
        let canonical = builder.finish_as_struct();
        let fields: Vec<Field> = canonical
            .fields()
            .iter()
            .map(|f| {
                let mut metadata = f.metadata().clone();
                if !metadata.contains_key("ARROW:extension:metadata") {
                    metadata.insert("ARROW:extension:metadata", "");
                }
                f.as_ref().clone().with_metadata(metadata)
            })
            .collect();
        let sts = StructArray::try_new(fields.into(), canonical.columns().to_vec(), None).unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "spacetimestamp",
            sts.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(sts)]).unwrap();

        let result = transform_batch(
            &batch,
            PrescribedId::astronomical_from_name("Earth").unwrap(),
            &Almanac::default(),
            LengthUnit::km,
            None,
        )
        .expect("metadata alone must not fail the rebuild");
        assert_eq!(read_output_pos(&result, 0), [1.0, 0.0, 0.0]);
    }

    // -----------------------------------------------------------------------
    // Entity targets, estimate types, covariance and errors
    //
    // Every chain here ends in Earth, so the almanac is never consulted and an empty one
    // is enough.
    // -----------------------------------------------------------------------

    /// One input row. `ns` is TAI nanoseconds past J2000.
    struct Row {
        frame: PrescribedId,
        unit: LengthUnit,
        estimate: EstimateType,
        pos: [f64; 3],
        quat: UnitQuaternion<f64>,
        ns: u64,
        position_covariance: Option<[f64; 6]>,
        orientation_covariance: Option<[f64; 6]>,
    }

    impl Row {
        /// A MEASURED km row at J2000 with identity orientation and no covariance.
        fn at(frame: PrescribedId, pos: [f64; 3]) -> Self {
            Self {
                frame,
                unit: LengthUnit::km,
                estimate: EstimateType::MEASURED,
                pos,
                quat: UnitQuaternion::identity(),
                ns: 0,
                position_covariance: None,
                orientation_covariance: None,
            }
        }
    }

    fn batch_of(rows: &[Row]) -> RecordBatch {
        let mut builder = SpaceTimestampBuilder::new(rows.len());
        for r in rows {
            builder.append_spacetimestamp(
                r.frame,
                r.unit,
                TimeScaleCode::TAI,
                source(),
                r.estimate,
                r.pos,
                [r.quat.w, r.quat.i, r.quat.j, r.quat.k],
                0,
                r.ns,
                r.position_covariance,
                r.orientation_covariance,
            );
        }
        make_sts_batch(&mut builder)
    }

    fn earth() -> PrescribedId {
        PrescribedId::astronomical_from_name("Earth").unwrap()
    }

    fn tai_ns(ns: u64) -> Epoch {
        epoch_from_parts(0, ns, TimeScaleCode::TAI.into())
    }

    /// A translation by `t` km after a rotation of `deg` degrees about z.
    fn pose(t: [f64; 3], deg: f64) -> Isometry3<f64> {
        Isometry3::from_parts(
            Translation3::new(t[0], t[1], t[2]),
            UnitQuaternion::from_axis_angle(&Vector3::z_axis(), deg.to_radians()),
        )
    }

    fn assert_pos(result: &RecordBatch, row: usize, expected: [f64; 3]) {
        let got = Vector3::from(read_output_pos(result, row));
        assert!(
            (got - Vector3::from(expected)).norm() < 1e-9,
            "row {row}: expected {expected:?}, got {got:?}"
        );
    }

    fn output_quat(result: &RecordBatch, row: usize) -> UnitQuaternion<f64> {
        let [w, x, y, z] = read_output_quat(result, row);
        UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z))
    }

    fn output_estimate(result: &RecordBatch, row: usize) -> EstimateType {
        StsColumns::try_new(result)
            .unwrap()
            .estimate_at(row)
            .unwrap()
    }

    /// Transforms with an empty almanac, so any cross-root step would fail loudly.
    fn run(
        batch: &RecordBatch,
        target: PrescribedId,
        resolver: &dyn Fn(PrescribedId, Epoch) -> Result<ResolvedFrame, String>,
    ) -> Result<RecordBatch, TransformError> {
        transform_batch(
            batch,
            target,
            &Almanac::default(),
            LengthUnit::km,
            Some(resolver),
        )
    }

    /// Checks a transform into a sibling whose frame is rotated, so the target's rotation
    /// must be inverted along with its offset. The truck is at (100, 0, 0) turned 90° about
    /// z and the drone at (100, 10, 0), so the drone is 10 km along the truck's +x, turned
    /// -90°.
    #[test]
    fn test_entity_target_sibling_in_a_rotated_frame() {
        let (truck, drone) = (entity("truck"), entity("drone"));
        let resolver = fixed_resolver(vec![
            (truck, earth(), pose([100.0, 0.0, 0.0], 90.0)),
            (drone, earth(), pose([100.0, 10.0, 0.0], 0.0)),
        ]);

        let result = run(&batch_of(&[Row::at(drone, [0.0; 3])]), truck, &resolver).unwrap();

        assert_pos(&result, 0, [10.0, 0.0, 0.0]);
        let expected = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -90f64.to_radians());
        assert!(output_quat(&result, 0).angle_to(&expected) < 1e-12);
        assert_eq!(
            StsColumns::try_new(&result).unwrap().frame_at(0).unwrap(),
            truck
        );
    }

    /// Checks transforms up and down one tree. The drone is 2 km past the truck, which is
    /// 100 km from Earth.
    #[test]
    fn test_entity_target_ancestor_and_descendant() {
        let (truck, drone) = (entity("truck"), entity("drone"));
        let resolver = fixed_resolver(vec![
            (truck, earth(), pose([100.0, 0.0, 0.0], 0.0)),
            (drone, earth(), pose([102.0, 0.0, 0.0], 0.0)),
        ]);

        // Drone frame into its ancestor, the truck.
        let up = run(
            &batch_of(&[Row::at(drone, [1.0, 0.0, 0.0])]),
            truck,
            &resolver,
        )
        .unwrap();
        assert_pos(&up, 0, [3.0, 0.0, 0.0]);

        // Earth and truck frames into their descendant, the drone.
        let rows = [
            Row::at(earth(), [105.0, 0.0, 0.0]),
            Row::at(truck, [5.0, 0.0, 0.0]),
        ];
        let down = run(&batch_of(&rows), drone, &resolver).unwrap();
        assert_pos(&down, 0, [3.0, 0.0, 0.0]);
        assert_pos(&down, 1, [3.0, 0.0, 0.0]);
    }

    /// Checks that a moving target is placed at each row's epoch, not once per batch.
    #[test]
    fn test_moving_target_is_placed_at_each_rows_epoch() {
        let truck = entity("truck");
        let resolver = move |frame: PrescribedId, at: Epoch| {
            assert_eq!(frame, truck);
            let x = if at == tai_ns(0) {
                100.0
            } else if at == tai_ns(50) {
                150.0
            } else {
                return Err(format!("no pose at {at}"));
            };
            Ok(ResolvedFrame::new(
                earth(),
                pose([x, 0.0, 0.0], 0.0),
                EstimateType::MEASURED,
            ))
        };
        let rows = [
            Row::at(earth(), [200.0, 0.0, 0.0]),
            Row {
                ns: 50,
                ..Row::at(earth(), [200.0, 0.0, 0.0])
            },
        ];

        let result = run(&batch_of(&rows), truck, &resolver).unwrap();

        assert_pos(&result, 0, [100.0, 0.0, 0.0]);
        assert_pos(&result, 1, [50.0, 0.0, 0.0]);
    }

    /// Checks that Earth → entity → Earth returns every row's position and orientation.
    #[test]
    fn test_round_trip_through_an_entity_target() {
        let truck = entity("truck");
        let truck_pose = Isometry3::from_parts(
            Translation3::new(100.0, 20.0, -5.0),
            UnitQuaternion::from_axis_angle(
                &nalgebra::Unit::new_normalize(Vector3::new(1.0, 1.0, 0.0)),
                0.5,
            ),
        );
        let resolver = fixed_resolver(vec![(truck, earth(), truck_pose)]);
        let rows = [
            Row {
                quat: UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3),
                ..Row::at(earth(), [7.0, -3.0, 2.0])
            },
            Row {
                ns: 10,
                quat: UnitQuaternion::from_euler_angles(-0.4, 0.0, 1.2),
                ..Row::at(earth(), [-50.0, 0.5, 9.0])
            },
        ];

        let there = run(&batch_of(&rows), truck, &resolver).unwrap();
        let back = run(&there, earth(), &resolver).unwrap();

        for (i, row) in rows.iter().enumerate() {
            assert_pos(&back, i, row.pos);
            assert!(output_quat(&back, i).angle_to(&row.quat) < 1e-12, "row {i}");
        }
    }

    /// Checks the output estimate type: the worst of the row and every pose on both chains,
    /// then derived (SIMULATED stays SIMULATED, anything else becomes ESTIMATED).
    #[test]
    fn test_estimate_type_is_the_worst_input_then_derived() {
        use EstimateType::{ESTIMATED, MEASURED, SIMULATED};
        let (measured_cam, simulated_cam, estimated_truck) =
            (entity("cam"), entity("sim_cam"), entity("truck"));
        let resolver = move |frame: PrescribedId, _: Epoch| {
            let estimate = match frame {
                f if f == measured_cam => MEASURED,
                f if f == simulated_cam => SIMULATED,
                f if f == estimated_truck => ESTIMATED,
                _ => return Err("unknown".to_string()),
            };
            Ok(ResolvedFrame::new(earth(), Isometry3::identity(), estimate))
        };

        // (row estimate, row frame, target, expected output)
        for (row_estimate, frame, target, expected) in [
            (MEASURED, measured_cam, earth(), ESTIMATED),
            (ESTIMATED, measured_cam, earth(), ESTIMATED),
            (SIMULATED, measured_cam, earth(), SIMULATED),
            (MEASURED, simulated_cam, earth(), SIMULATED),
            (MEASURED, earth(), estimated_truck, ESTIMATED),
            (MEASURED, earth(), simulated_cam, SIMULATED),
            (MEASURED, measured_cam, estimated_truck, ESTIMATED),
        ] {
            let row = Row {
                estimate: row_estimate,
                ..Row::at(frame, [1.0, 0.0, 0.0])
            };
            let result = run(&batch_of(&[row]), target, &resolver).unwrap();
            assert_eq!(
                output_estimate(&result, 0),
                expected,
                "{row_estimate:?} row in {frame} → {target}"
            );
        }
    }

    /// Checks that rows already in the target frame keep their position, orientation and
    /// estimate type, for astronomical and entity targets.
    #[test]
    fn test_rows_already_in_the_target_frame_pass_through() {
        let truck = entity("truck");
        let resolver = fixed_resolver(vec![(truck, earth(), pose([100.0, 0.0, 0.0], 45.0))]);
        let turned = UnitQuaternion::from_euler_angles(0.0, 0.0, 0.7);

        for target in [earth(), truck] {
            let rows = [
                Row {
                    quat: turned,
                    ..Row::at(target, [1.0, 2.0, 3.0])
                },
                Row {
                    estimate: EstimateType::SIMULATED,
                    ..Row::at(target, [4.0, 5.0, 6.0])
                },
            ];
            let result = run(&batch_of(&rows), target, &resolver).unwrap();
            assert_pos(&result, 0, [1.0, 2.0, 3.0]);
            assert_pos(&result, 1, [4.0, 5.0, 6.0]);
            assert!(output_quat(&result, 0).angle_to(&turned) < 1e-15);
            assert_eq!(output_estimate(&result, 0), EstimateType::MEASURED);
            assert_eq!(output_estimate(&result, 1), EstimateType::SIMULATED);
        }
    }

    /// Checks that rows already in the target frame keep their covariances, with position
    /// covariance rescaled to the target unit, and that transformed rows drop them.
    #[test]
    fn test_covariance_is_kept_on_passthrough_and_dropped_on_transform() {
        let cam = entity("cam");
        let resolver = fixed_resolver(vec![(cam, earth(), pose([1.0, 0.0, 0.0], 0.0))]);
        let orientation = Some([0.1, 0.0, 0.0, 0.2, 0.0, 0.3]);
        let rows = [
            // In metres: 1, 4, 9 m² are 1e-6, 4e-6, 9e-6 km².
            Row {
                unit: LengthUnit::m,
                position_covariance: Some([1.0, 0.0, 0.0, 4.0, 0.0, 9.0]),
                orientation_covariance: orientation,
                ..Row::at(earth(), [2000.0, 0.0, 0.0])
            },
            // Already km: copied exactly.
            Row {
                position_covariance: Some([0.25, 0.01, 0.0, 0.5, 0.0, 0.75]),
                orientation_covariance: orientation,
                ..Row::at(earth(), [3.0, 0.0, 0.0])
            },
            // No covariance: stays null.
            Row::at(earth(), [4.0, 0.0, 0.0]),
            // Transformed: dropped.
            Row {
                position_covariance: Some([1.0; 6]),
                orientation_covariance: orientation,
                ..Row::at(cam, [0.0; 3])
            },
        ];

        let result = run(&batch_of(&rows), earth(), &resolver).unwrap();
        let out = StsColumns::try_new(&result).unwrap();

        let scaled = out.position_covariance_at(0).unwrap();
        for (got, want) in scaled.iter().zip([1e-6, 0.0, 0.0, 4e-6, 0.0, 9e-6]) {
            assert!((got - want).abs() < 1e-18, "{scaled:?}");
        }
        assert_eq!(out.orientation_covariance_at(0), orientation);
        assert_eq!(
            out.position_covariance_at(1),
            Some([0.25, 0.01, 0.0, 0.5, 0.0, 0.75])
        );
        assert_eq!(out.orientation_covariance_at(1), orientation);
        assert_eq!(out.position_covariance_at(2), None);
        assert_eq!(out.orientation_covariance_at(2), None);
        assert_eq!(out.position_covariance_at(3), None);
        assert_eq!(out.orientation_covariance_at(3), None);
    }

    /// Checks that malformed requests fail as `InvalidInput`.
    #[test]
    fn test_malformed_requests_are_invalid_input() {
        let cam = entity("cam");
        let resolver = fixed_resolver(vec![(cam, earth(), Isometry3::identity())]);
        let invalid = |result: Result<RecordBatch, TransformError>| {
            matches!(result, Err(TransformError::InvalidInput(_)))
        };
        let in_earth = batch_of(&[Row::at(earth(), [1.0, 0.0, 0.0])]);
        let in_cam = batch_of(&[Row::at(cam, [1.0, 0.0, 0.0])]);
        let no_kernels = Almanac::default();

        // An abstract id names no frame, as a target or as a row's frame.
        assert!(invalid(run(&in_earth, source(), &resolver)));
        assert!(invalid(run(
            &batch_of(&[Row::at(source(), [0.0; 3])]),
            earth(),
            &resolver
        )));
        // An entity, as the target or as a row's frame, needs a resolver to place it.
        assert!(invalid(transform_batch(
            &in_earth,
            cam,
            &no_kernels,
            LengthUnit::km,
            None
        )));
        assert!(invalid(transform_batch(
            &in_cam,
            earth(),
            &no_kernels,
            LengthUnit::km,
            None
        )));
    }

    /// Checks that a resolver failure, on the row's side or the target's, fails as
    /// `Unresolved` with the resolver's reason and the frame id in the message.
    #[test]
    fn test_resolver_failure_is_unresolved_and_keeps_its_reason() {
        let (cam, truck) = (entity("cam"), entity("truck"));
        let resolver = |frame: PrescribedId, _: Epoch| -> Result<ResolvedFrame, String> {
            Err(format!("no pose for {frame} before the row"))
        };

        for (row_frame, target, missing) in [(cam, earth(), cam), (earth(), truck, truck)] {
            let err = run(
                &batch_of(&[Row::at(row_frame, [0.0; 3])]),
                target,
                &resolver,
            )
            .unwrap_err();
            assert!(matches!(err, TransformError::Unresolved(_)), "{err}");
            let msg = err.to_string();
            assert!(msg.contains("before the row"), "{msg}");
            assert!(msg.contains(&missing.to_hyphenated()), "{msg}");
        }
    }

    /// Checks that the resolver is only asked about entity frames, once per (frame, epoch).
    #[test]
    fn test_resolver_is_asked_about_entities_once_per_frame_and_epoch() {
        use std::cell::RefCell;
        use std::collections::HashSet;
        let (cam, truck) = (entity("cam"), entity("truck"));
        let calls = RefCell::new(Vec::new());
        let resolver = |frame: PrescribedId, at: Epoch| {
            calls.borrow_mut().push((frame, epoch_to_parts(at)));
            Ok(ResolvedFrame::new(
                earth(),
                Isometry3::identity(),
                EstimateType::MEASURED,
            ))
        };
        let rows = [
            Row::at(cam, [1.0, 0.0, 0.0]),
            Row::at(cam, [2.0, 0.0, 0.0]),
            Row::at(earth(), [3.0, 0.0, 0.0]),
            Row {
                ns: 5,
                ..Row::at(cam, [4.0, 0.0, 0.0])
            },
        ];

        run(&batch_of(&rows), truck, &resolver).unwrap();

        let calls = calls.into_inner();
        let unique: HashSet<_> = calls.iter().copied().collect();
        let expected: HashSet<_> = [(cam, 0), (truck, 0), (cam, 5), (truck, 5)]
            .into_iter()
            .map(|(frame, ns)| (frame, epoch_to_parts(tai_ns(ns))))
            .collect();
        assert_eq!(unique, expected);
        assert_eq!(
            calls.len(),
            expected.len(),
            "a (frame, epoch) was asked twice"
        );
    }

    // -----------------------------------------------------------------------
    // normalize_batch_to_tai tests
    // -----------------------------------------------------------------------

    fn read_timescale(batch: &RecordBatch, row: usize) -> TimeScaleCode {
        StsColumns::try_new(batch)
            .unwrap()
            .timescale_at(row)
            .unwrap()
    }

    fn read_centuries_ns(batch: &RecordBatch, row: usize) -> (i16, u64) {
        StsColumns::try_new(batch).unwrap().epoch_parts_at(row)
    }

    #[test]
    fn test_normalize_tai_is_noop() {
        let mut builder = SpaceTimestampBuilder::new(2);
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            0,
            1000,
            None,
            None,
        );
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            0,
            2000,
            None,
            None,
        );
        let batch = make_sts_batch(&mut builder);
        let result = normalize_batch_to_tai(&batch).unwrap();
        // Should be a cheap clone — same pointer
        assert_eq!(result.num_rows(), 2);
        assert_eq!(read_timescale(&result, 0), TimeScaleCode::TAI);
        assert_eq!(read_centuries_ns(&result, 0), (0, 1000));
    }

    #[test]
    fn test_normalize_utc_to_tai_shifts_by_leap_seconds() {
        use crate::ephemeris::{epoch_from_parts, epoch_to_parts, j2000_in_timescale};
        // Build a batch with timescale_id = "UTC" and parts relative to J2000 UTC.
        let j2000_utc = j2000_in_timescale(TimeScale::UTC);
        let offset = hifitime::Duration::from_parts(0, 5_000_000_000u64); // 5 seconds
        let utc_epoch = j2000_utc + offset;
        let (utc_c, utc_n) = (utc_epoch - j2000_utc).to_parts();

        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::UTC,
            source(),
            EstimateType::MEASURED,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            utc_c,
            utc_n,
            None,
            None,
        );
        let batch = make_sts_batch(&mut builder);

        let result = normalize_batch_to_tai(&batch).unwrap();

        // After normalization: timescale_id should be TAI.
        assert_eq!(read_timescale(&result, 0), TimeScaleCode::TAI);

        // The stored TAI parts should represent the same physical moment.
        let (tai_c, tai_n) = read_centuries_ns(&result, 0);
        let recovered = epoch_from_parts(tai_c, tai_n, TimeScale::TAI);
        assert_eq!(
            recovered, utc_epoch,
            "normalized TAI epoch should equal original UTC epoch"
        );

        // The TAI parts differ from the UTC parts (TAI J2000 ≠ UTC J2000).
        let expected_tai_parts = epoch_to_parts(utc_epoch);
        assert_eq!((tai_c, tai_n), expected_tai_parts);
    }

    #[test]
    fn test_normalize_mixed_timescales() {
        use crate::ephemeris::{epoch_from_parts, j2000_in_timescale};
        // Row 0: TAI, should be unchanged.
        // Row 1: UTC, should be converted.
        let j2000_utc = j2000_in_timescale(TimeScale::UTC);
        let utc_epoch = j2000_utc + hifitime::Duration::from_parts(0, 10_000_000_000u64);
        let (utc_c, utc_n) = (utc_epoch - j2000_utc).to_parts();

        let mut builder = SpaceTimestampBuilder::new(2);
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            0,
            500,
            None,
            None,
        );
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::UTC,
            source(),
            EstimateType::MEASURED,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            utc_c,
            utc_n,
            None,
            None,
        );
        let batch = make_sts_batch(&mut builder);

        let result = normalize_batch_to_tai(&batch).unwrap();

        assert_eq!(read_timescale(&result, 0), TimeScaleCode::TAI);
        assert_eq!(read_timescale(&result, 1), TimeScaleCode::TAI);
        assert_eq!(read_centuries_ns(&result, 0), (0, 500));
        let (c1, n1) = read_centuries_ns(&result, 1);
        assert_eq!(epoch_from_parts(c1, n1, TimeScale::TAI), utc_epoch);
    }

    // -----------------------------------------------------------------------
    // Root → target against real kernels (T1)
    // -----------------------------------------------------------------------

    /// Transforms one row at `pos_km` in `root` into `target` and checks it against anise's
    /// `transform_to` on the same state. `transform_to` is the oracle because it rotates into
    /// J2000 before translating; anise's `transform(root, target)` does not, and shares T1.
    fn assert_matches_anise(almanac: &Almanac, root: &str, target: &str, pos_km: [f64; 3]) {
        let epoch = Epoch::from_gregorian_tai_at_midnight(2026, 1, 1);
        let root_id = PrescribedId::astronomical_from_name(root).unwrap();
        let target_id = PrescribedId::astronomical_from_name(target).unwrap();
        let root_frame = anise_frame(root_id, epoch).unwrap();
        let target_frame = anise_frame(target_id, epoch).unwrap();
        let (centuries, ns) = epoch_to_parts(epoch);

        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            root_id,
            LengthUnit::km,
            TimeScaleCode::TAI,
            source(),
            EstimateType::MEASURED,
            pos_km,
            [1.0, 0.0, 0.0, 0.0],
            centuries,
            ns,
            None,
            None,
        );
        let batch = make_sts_batch(&mut builder);
        let result = transform_batch(&batch, target_id, almanac, LengthUnit::km, None).unwrap();
        let got = read_output_pos(&result, 0);

        let state = CartesianState::new(
            pos_km[0], pos_km[1], pos_km[2], 0.0, 0.0, 0.0, epoch, root_frame,
        );
        let expected = almanac
            .transform_to(state, target_frame, None)
            .unwrap()
            .radius_km;

        let err = (Vector3::from(got) - expected).norm();
        assert!(
            err < 1e-5,
            "{root} → {target}: got {got:?}, anise {expected:?}, off by {err} km"
        );
    }

    fn real_almanac() -> Almanac {
        MetaAlmanac::latest().expect("MetaAlmanac::latest() should succeed")
    }

    const P_KM: [f64; 3] = [7000.0, -1200.0, 300.0];

    // Rotating targets with a different origin: wrong before the T1 fix.

    #[test]
    #[ignore = "requires DE440s ephemeris (~150 MB download on first run, then cached)"]
    fn test_icrf_to_iau_sun_matches_anise() {
        assert_matches_anise(&real_almanac(), "ICRF", "IAU_SUN", P_KM);
    }

    #[test]
    #[ignore = "requires DE440s ephemeris (~150 MB download on first run, then cached)"]
    fn test_gcrf_to_iau_moon_matches_anise() {
        assert_matches_anise(&real_almanac(), "GCRF", "IAU_MOON", P_KM);
    }

    #[test]
    #[ignore = "requires DE440s ephemeris (~150 MB download on first run, then cached)"]
    fn test_iau_moon_to_iau_earth_matches_anise() {
        assert_matches_anise(&real_almanac(), "IAU_MOON", "IAU_EARTH", P_KM);
    }

    // Regressions: same origin, and inertial → inertial.

    #[test]
    #[ignore = "requires DE440s ephemeris (~150 MB download on first run, then cached)"]
    fn test_iau_earth_to_gcrf_matches_anise() {
        assert_matches_anise(&real_almanac(), "IAU_EARTH", "GCRF", P_KM);
    }

    #[test]
    #[ignore = "requires DE440s ephemeris (~150 MB download on first run, then cached)"]
    fn test_icrf_to_gcrf_matches_anise() {
        assert_matches_anise(&real_almanac(), "ICRF", "GCRF", P_KM);
    }
}
