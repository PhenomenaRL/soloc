//! One schema's stored rows: bounded, indexed segments.

use arrow::array::{Array, ArrayData, BooleanBuilder, FixedSizeBinaryArray, UInt64Array};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use hifitime::Duration;
use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
use std::collections::HashMap;

use spacetimestamp::ephemeris::{epoch_from_parts, j2000_tai};
use spacetimestamp::identity::{ID_COLUMN, IdMap, IdSet, PrescribedId, as_id_column, id_at};
use spacetimestamp::query::{SpatiotemporalFilter, apply_boolean_mask, filter_batch};
use spacetimestamp::schema::StsColumns;
use spacetimestamp::vocabulary::TimeScaleCode;

use crate::ledger::{LatestPose, ParentPose};

/// Seal the unsealed tail into one segment when it holds more batches than this, to keep
/// query latency bounded.
///
/// Benchmarks show ~11 µs fixed overhead per batch. At 50 batches of ≥1000 rows each,
/// time-filter queries stay under ~1 ms. Beyond this threshold, merging pays off.
pub(crate) const SEGMENT_THRESHOLD: usize = 50;

/// One schema's stored rows, as pinned, sealed and tail segments.
#[derive(Debug)]
pub(crate) struct Table {
    /// The table's name, unique in its ledger.
    pub(crate) name: String,
    /// The Arrow schema this table was created with. Stored so it is always
    /// available even when the table is empty (no batches yet).
    pub(crate) schema: SchemaRef,
    /// Rows kept past eviction because each is still its entity's latest. First in
    /// iteration order (see [`Table::all_segments`]).
    pub(crate) pinned: Option<Segment>,
    /// Sealed segments, oldest first. A sealed segment is never copied again.
    pub(crate) segments: Vec<Segment>,
    /// One segment per append since the last seal, oldest first.
    pub(crate) tail: Vec<Segment>,
    /// Sum of [`Segment::bytes`] over `pinned`, `segments` and `tail`.
    pub(crate) resident_bytes: usize,
}

/// One immutable stored batch, with its epoch range and size measured once.
#[derive(Debug)]
pub(crate) struct Segment {
    pub(crate) batch: RecordBatch,
    /// Earliest row epoch, as an offset from J2000 TAI. For an empty batch it is greater than
    /// `max_epoch`, so every range check skips it.
    pub(crate) min_epoch: Duration,
    /// Latest row epoch, as an offset from J2000 TAI.
    pub(crate) max_epoch: Duration,
    /// Each entity's row numbers, sorted by (epoch, row). See [`build_index`].
    pub(crate) index: IdMap<Vec<u32>>,
    /// [`allocated_bytes`] of `batch`, plus the index's [`index_bytes`].
    pub(crate) bytes: usize,
}

impl Segment {
    /// Measures and indexes `batch`. Epochs honour each row's `timescale_id`, so the range is
    /// right even for a loaded batch that was never normalised to TAI.
    pub(crate) fn new(batch: RecordBatch) -> Result<Self, String> {
        let (mut min_epoch, mut max_epoch) = (Duration::MAX, Duration::MIN);
        let sts = StsColumns::try_new(&batch)?;
        for row in 0..batch.num_rows() {
            let (centuries, nanos) = sts.epoch_parts_at(row);
            let epoch = match sts.timescale_at(row)? {
                TimeScaleCode::TAI => Duration::from_parts(centuries, nanos),
                ts => epoch_from_parts(centuries, nanos, ts.into()) - j2000_tai(),
            };
            min_epoch = min_epoch.min(epoch);
            max_epoch = max_epoch.max(epoch);
        }
        let index = build_index(&batch);
        let bytes = allocated_bytes(&batch) + index_bytes(&index);
        Ok(Self {
            batch,
            min_epoch,
            max_epoch,
            index,
            bytes,
        })
    }

    /// Whether any row may fall in the inclusive range `[start, end]`.
    fn overlaps(&self, start: Duration, end: Duration) -> bool {
        self.min_epoch <= end && self.max_epoch >= start
    }
}

/// Each entity's row numbers in `batch`, sorted by (epoch, row). Rows whose id does not decode
/// are left out, and a batch without a readable id column gets an empty index.
fn build_index(batch: &RecordBatch) -> IdMap<Vec<u32>> {
    let mut index: IdMap<Vec<u32>> = IdMap::default();
    let Some(cols) = PoseColumns::try_new(batch) else {
        return index;
    };
    for row in 0..batch.num_rows() {
        if let Some(id) = cols.id_at(row) {
            index.entry(id).or_default().push(row as u32);
        }
    }
    for rows in index.values_mut() {
        // Stable, so equal epochs stay in row order.
        rows.sort_by_key(|&r| cols.epoch_at(r as usize));
    }
    index
}

/// Estimated heap bytes of an index: each map slot (id, `Vec` header, control byte) plus the
/// row numbers.
pub(crate) fn index_bytes(index: &IdMap<Vec<u32>>) -> usize {
    let slot = size_of::<PrescribedId>() + size_of::<Vec<u32>>() + 1;
    let rows: usize = index
        .values()
        .map(|r| r.capacity() * size_of::<u32>())
        .sum();
    index.capacity() * slot + rows
}

/// Every allocation `batch`'s buffers live in: its start address → its capacity in bytes.
pub(crate) fn allocations(batch: &RecordBatch) -> HashMap<*const u8, usize> {
    let mut found = HashMap::new();
    let mut pending: Vec<ArrayData> = batch.columns().iter().map(|c| c.to_data()).collect();
    while let Some(data) = pending.pop() {
        let nulls = data.nulls().map(|n| n.buffer());
        for buffer in data.buffers().iter().chain(nulls) {
            found.insert(buffer.data_ptr().as_ptr().cast_const(), buffer.capacity());
        }
        pending.extend(data.child_data().iter().cloned());
    }
    found
}

/// Bytes held by `batch`'s buffers, counting each underlying allocation once.
///
/// Arrow's `get_array_memory_size` charges a shared allocation to every array that slices
/// it. A batch decoded from IPC or Flight keeps all its arrays in one message body, so that
/// count comes out many times what the batch actually holds.
pub(crate) fn allocated_bytes(batch: &RecordBatch) -> usize {
    allocations(batch).values().sum()
}

/// Whether `bytes` is close enough to `target` to leave unsplit: at most an eighth over.
///
/// The slack stops a chunk that was cut to size from being split again when it is
/// re-measured a few bytes larger (buffer padding, or the IPC body it is reloaded into).
pub(crate) fn within_target(bytes: usize, target: usize) -> bool {
    bytes <= target + target / 8
}

/// `batch` as segments of about `max_bytes` each: one uncopied segment when it is
/// [`within_target`], else row-range chunks in order, cut to `max_bytes`. A chunk can exceed
/// its share by its buffers' 64-byte alignment padding.
///
/// Each chunk is copied into its own buffers, so evicting one frees its memory. A zero-copy
/// slice would keep the whole original allocation alive, and so would a single-input
/// `concat`, which arrow returns as a slice.
pub(crate) fn split_oversized(
    batch: &RecordBatch,
    max_bytes: usize,
) -> Result<Vec<Segment>, String> {
    let (bytes, rows) = (allocated_bytes(batch), batch.num_rows());
    if within_target(bytes, max_bytes) || rows < 2 {
        return Ok(vec![Segment::new(batch.clone())?]);
    }
    // Rounded down, so a chunk's share of the bytes stays within `max_bytes`.
    let chunk_rows = (rows * max_bytes / bytes).max(1);
    (0..rows)
        .step_by(chunk_rows)
        .map(|start| {
            let end = (start + chunk_rows).min(rows) as u64;
            let indices = UInt64Array::from_iter_values(start as u64..end);
            let chunk = arrow::compute::take_record_batch(batch, &indices)
                .map_err(|e| format!("failed to split a batch: {e}"))?;
            Segment::new(chunk)
        })
        .collect()
}

impl Table {
    /// An empty table `name` for `schema`, both of which the caller has validated.
    pub(crate) fn new(name: &str, schema: SchemaRef) -> Self {
        Self {
            name: name.to_string(),
            schema,
            pinned: None,
            segments: Vec::new(),
            tail: Vec::new(),
            resident_bytes: 0,
        }
    }

    /// Every stored segment in insertion order: pinned, then sealed, then tail.
    pub(crate) fn all_segments(&self) -> impl Iterator<Item = &Segment> {
        self.pinned.iter().chain(&self.segments).chain(&self.tail)
    }

    /// Every stored batch, in the order of [`Table::all_segments`].
    pub(crate) fn all_batches(&self) -> impl Iterator<Item = &RecordBatch> {
        self.all_segments().map(|s| &s.batch)
    }

    /// The stored batches that may hold rows passing `filter`'s time range.
    pub(crate) fn batches_for<'a>(
        &'a self,
        filter: &SpatiotemporalFilter,
    ) -> impl Iterator<Item = &'a RecordBatch> + 'a {
        let range = filter
            .time_range
            .map(|(start, end)| (start - j2000_tai(), end - j2000_tai()));
        self.all_segments()
            .filter(move |s| range.is_none_or(|(start, end)| s.overlaps(start, end)))
            .map(|s| &s.batch)
    }

    /// Adds `segment` to the tail, then seals the tail if it has grown past a threshold.
    pub(crate) fn push(&mut self, segment: Segment, target: usize) {
        self.resident_bytes += segment.bytes;
        self.tail.push(segment);
        self.seal_tail_if_needed(target);
    }

    /// Splits every sealed segment not [`within_target`] of `target`, in
    /// place and in order. A segment that fails to split is kept whole (with one warning), so the ledger
    /// is never left part-way.
    pub(crate) fn split_sealed_segments(&mut self, target: usize) {
        for segment in std::mem::take(&mut self.segments) {
            if within_target(segment.bytes, target) {
                self.segments.push(segment);
                continue;
            }
            match split_oversized(&segment.batch, target) {
                Ok(chunks) => {
                    let chunk_bytes: usize = chunks.iter().map(|c| c.bytes).sum();
                    self.resident_bytes = self.resident_bytes - segment.bytes + chunk_bytes;
                    self.segments.extend(chunks);
                }
                Err(e) => {
                    log::warn!("ledger kept a {}-byte segment whole: {e}", segment.bytes);
                    self.segments.push(segment);
                }
            }
        }
    }

    /// The oldest `max_epoch` among the sealed segments, the next one eviction would take.
    pub(crate) fn oldest_sealed_epoch(&self) -> Option<Duration> {
        self.segments.iter().map(|s| s.max_epoch).min()
    }

    /// Evicts the sealed segment with the oldest `max_epoch`, first moving its rows that are
    /// still their entity's latest into `pinned`. Returns `false` if there is no sealed
    /// segment. On error nothing has changed.
    pub(crate) fn evict_oldest_segment(
        &mut self,
        latest_pose: &IdMap<LatestPose>,
    ) -> Result<bool, String> {
        let Some(idx) = (0..self.segments.len()).min_by_key(|&i| self.segments[i].max_epoch) else {
            return Ok(false);
        };

        // Build the new pinned set before touching anything. Re-filtering the old pinned
        // rows drops those a later row has since superseded.
        let survivors = self.still_latest(&self.segments[idx].batch, latest_pose)?;
        let pinned = match &self.pinned {
            Some(old) => {
                let merged = arrow::compute::concat_batches(&self.schema, [&old.batch, &survivors])
                    .map_err(|e| format!("failed to merge pinned rows: {e}"))?;
                self.still_latest(&merged, latest_pose)?
            }
            None => survivors,
        };
        let pinned = match pinned.num_rows() {
            0 => None,
            _ => Some(Segment::new(pinned)?),
        };

        let victim = self.segments.remove(idx);
        self.resident_bytes -= victim.bytes;
        if let Some(old) = self.pinned.take() {
            self.resident_bytes -= old.bytes;
        }
        if let Some(new) = &pinned {
            self.resident_bytes += new.bytes;
        }
        self.pinned = pinned;
        Ok(true)
    }

    /// The rows of `batch` still at their entity's latest epoch, which eviction must keep.
    ///
    /// Every row at that epoch is kept, not just one, so `current_state`'s priority rule
    /// still sees every candidate.
    fn still_latest(
        &self,
        batch: &RecordBatch,
        latest_pose: &IdMap<LatestPose>,
    ) -> Result<RecordBatch, String> {
        let Some(cols) = PoseColumns::try_new(batch) else {
            return Ok(RecordBatch::new_empty(self.schema.clone()));
        };
        let mut mask = BooleanBuilder::with_capacity(batch.num_rows());
        for row in 0..batch.num_rows() {
            let latest = cols.id_at(row).and_then(|id| latest_pose.get(&id));
            mask.append_value(latest.is_some_and(|p| cols.epoch_at(row) == p.epoch));
        }
        apply_boolean_mask(batch, &mask.finish())
    }

    /// The epoch the table holds in full from: the oldest row outside `pinned`.
    pub(crate) fn window_start(&self) -> Option<Duration> {
        self.segments
            .iter()
            .chain(&self.tail)
            .filter(|s| s.batch.num_rows() > 0)
            .map(|s| s.min_epoch)
            .min()
    }

    /// Seals the tail once it holds more than [`SEGMENT_THRESHOLD`] batches or
    /// `target` bytes: concatenated into one batch (a lone append is used
    /// as it is), then split down to the segment target.
    ///
    /// Only the tail is copied, never an older segment, so total copy work is linear in the
    /// rows ingested and the extra memory a seal needs is one segment. If the copy fails
    /// (OOM), the tail stays unsealed and the ledger is otherwise unchanged.
    fn seal_tail_if_needed(&mut self, target: usize) {
        let tail_bytes: usize = self.tail.iter().map(|s| s.bytes).sum();
        if self.tail.len() <= SEGMENT_THRESHOLD && tail_bytes <= target {
            return;
        }
        let merged = match self.tail.as_slice() {
            [only] => Ok(only.batch.clone()),
            tail => arrow::compute::concat_batches(&self.schema, tail.iter().map(|s| &s.batch))
                .map_err(|e| e.to_string()),
        };
        let sealed = merged.and_then(|batch| split_oversized(&batch, target));
        let Ok(sealed) = sealed else {
            return;
        };
        let sealed_bytes: usize = sealed.iter().map(|s| s.bytes).sum();
        self.resident_bytes = self.resident_bytes - tail_bytes + sealed_bytes;
        self.tail.clear();
        self.segments.extend(sealed);
    }

    /// Returns the maximum stored timestamp as a J2000-relative [`Duration`], or `None`
    /// if the table holds no rows.
    pub(crate) fn latest_stored_duration(&self) -> Option<Duration> {
        self.all_segments()
            .filter(|s| s.batch.num_rows() > 0)
            .map(|s| s.max_epoch)
            .max()
    }

    /// The rows passing `filter`, concatenated; an empty batch when none match.
    pub(crate) fn query(&self, filter: &SpatiotemporalFilter) -> Result<RecordBatch, String> {
        let mut kept: Vec<RecordBatch> = Vec::new();

        for batch in self.batches_for(filter) {
            let filtered = filter_batch(batch, filter)?;
            if filtered.num_rows() > 0 {
                kept.push(filtered);
            }
        }

        if kept.is_empty() {
            return Ok(RecordBatch::new_empty(self.schema.clone()));
        }

        arrow::compute::concat_batches(&self.schema, &kept)
            .map_err(|e| format!("Failed to concatenate filtered batches: {e}"))
    }

    /// The rows passing `filter`, one filtered batch per stored batch.
    pub(crate) fn stream_query<'a>(
        &'a self,
        filter: &'a SpatiotemporalFilter,
    ) -> impl Iterator<Item = Result<RecordBatch, String>> + 'a {
        self.batches_for(filter)
            .map(move |batch| filter_batch(batch, filter))
    }

    /// The best row per entity at or after `cutoff`; see `Ledger::current_state`.
    pub(crate) fn current_state(
        &self,
        id_filter_set: Option<&IdSet>,
        cutoff: Option<Duration>,
    ) -> Result<RecordBatch, String> {
        // id → (epoch_dur, priority, batch_idx, row_idx)
        let mut best: IdMap<(Duration, u8, usize, usize)> = IdMap::default();

        let batches: Vec<&RecordBatch> = self.all_batches().collect();
        for (batch_idx, batch) in batches.iter().enumerate() {
            let Some(cols) = PoseColumns::try_new(batch) else {
                continue;
            };

            for row in 0..batch.num_rows() {
                // A row whose id will not decode cannot be grouped with anything.
                let Some(id) = cols.id_at(row) else {
                    continue;
                };

                if let Some(filter) = id_filter_set
                    && !filter.contains(&id)
                {
                    continue;
                }

                let dur = cols.epoch_at(row);

                if let Some(c) = cutoff
                    && dur < c
                {
                    continue;
                }

                let priority = cols.sts.estimate_at(row)?.priority();

                let update = match best.get(&id) {
                    None => true,
                    Some(&(best_dur, best_pri, _, _)) => {
                        dur > best_dur || (dur == best_dur && priority < best_pri)
                    }
                };

                if update {
                    best.insert(id, (dur, priority, batch_idx, row));
                }
            }
        }

        if best.is_empty() {
            return Ok(RecordBatch::new_empty(self.schema.clone()));
        }

        let mut rows: Vec<RecordBatch> = Vec::with_capacity(best.len());
        for (_, _, batch_idx, row_idx) in best.values() {
            let batch = batches[*batch_idx];
            let mut mask = BooleanBuilder::with_capacity(batch.num_rows());
            for i in 0..batch.num_rows() {
                mask.append_value(i == *row_idx);
            }
            rows.push(apply_boolean_mask(batch, &mask.finish())?);
        }

        arrow::compute::concat_batches(&self.schema, &rows)
            .map_err(|e| format!("failed to concatenate current_state rows: {e}"))
    }
}

/// Type-checks an id column and rejects one carrying nulls, or `None` to skip the batch.
pub(crate) fn id_column_of<'a>(arr: &'a dyn Array, name: &str) -> Option<&'a FixedSizeBinaryArray> {
    let col = as_id_column(arr, name).ok()?;
    (col.null_count() == 0).then_some(col)
}

/// The identity and pose columns of one batch.
///
/// Shared by [`build_index`], `Ledger::resolve_frame_at`, `Ledger::update_pose_cache` and
/// [`Table::current_state`]
/// so they can never drift in how they read a row. Every accessor is indexed by row number.
pub(crate) struct PoseColumns<'a> {
    ids: &'a FixedSizeBinaryArray,
    sts: StsColumns<'a>,
}

impl<'a> PoseColumns<'a> {
    /// Locates every column needed to read a pose, or `None` if any is absent or has an
    /// unexpected type
    pub(crate) fn try_new(batch: &'a RecordBatch) -> Option<Self> {
        Some(Self {
            ids: id_column_of(batch.column_by_name(ID_COLUMN)?, ID_COLUMN)?,
            sts: StsColumns::try_new(batch).ok()?,
        })
    }

    /// The entity id at `row`, or `None` if those 16 bytes are not a valid id.
    #[inline]
    pub(crate) fn id_at(&self, row: usize) -> Option<PrescribedId> {
        id_at(self.ids, row).ok()
    }

    /// The timestamp at `row`, as an offset from the J2000 TAI epoch.
    pub(crate) fn epoch_at(&self, row: usize) -> Duration {
        let (centuries, nanos) = self.sts.epoch_parts_at(row);
        Duration::from_parts(centuries, nanos)
    }

    /// The pose at `row`, with the translation converted to km, or `None` if any of its
    /// fields fails to decode.
    pub(crate) fn pose_at(&self, row: usize) -> Option<ParentPose> {
        let unit = self.sts.units_at(row).ok()?;

        let [px, py, pz] = self.sts.position_at(row);
        let translation = Translation3::new(unit.to_km(px), unit.to_km(py), unit.to_km(pz));

        let [qw, qx, qy, qz] = self.sts.quaternion_at(row);
        let rotation = UnitQuaternion::from_quaternion(Quaternion::new(qw, qx, qy, qz));

        Some(ParentPose {
            parent: self.sts.frame_at(row).ok()?,
            iso_km: Isometry3::from_parts(translation, rotation),
            estimate: self.sts.estimate_at(row).ok()?,
        })
    }
}
