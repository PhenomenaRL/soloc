//! Soloc Ledger: Append-only RecordBatch Store for Soloc Schemas.
//!
//! The [`Ledger`] accumulates Arrow [`RecordBatch`]es or validated Soloc Schemas, and never
//! overwrites existing data. Measured observations (from telescopes, sensors, manual input)
//! and simulation outputs (`estimate_type = SIMULATED`) coexist in the same store
//! and are distinguished by their `estimate_type` field.
//!
//! Batches are held as bounded segments. Under a memory limit
//! ([`Ledger::set_memory_limit`]) the oldest segments are evicted, keeping each entity's
//! latest row, so the ledger holds a rolling window of recent history.

use arrow::array::{Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use hifitime::{Duration, Epoch};
use nalgebra::Isometry3;
use std::path::Path;
use std::sync::Arc;

use anise::prelude::Almanac;
use spacetimestamp::ephemeris::j2000_tai;
use spacetimestamp::identity::{IdMap, IdSet, NameRegistry, PrescribedId, registry_schema};
use spacetimestamp::ipc;
use spacetimestamp::query::SpatiotemporalFilter;
use spacetimestamp::schema::StsColumns;
use spacetimestamp::topology::TransformTree;
use spacetimestamp::transforms::{
    ResolvedFrame, TransformError, normalize_batch_to_tai, transform_batch,
};
use spacetimestamp::validation::{
    validate_id_schema, validate_spacetimestamp_batch, validate_sts_schema,
};
use spacetimestamp::vocabulary::{EstimateType, LengthUnit};

use crate::table::{PoseColumns, Segment, Table};

/// The largest segment the ledger holds with no memory limit: the tail seals when it holds
/// more bytes than this, so a few large appends still produce bounded segments. Under a limit
/// the target can be smaller (see [`Ledger::segment_target`]).
const SEGMENT_TARGET_BYTES: usize = 256 * 1024 * 1024;

/// Under a memory limit, segments are kept to at most this fraction of it (see
/// [`Ledger::segment_target`]), so eviction never has to drop more than an eighth of the
/// budget at once.
const SEGMENTS_PER_LIMIT: usize = 8;

/// Default staleness window for [`Ledger::current_state`] when `not_before` is not supplied.
/// Rows older than (latest stored timestamp − this window) are excluded.
const CURRENT_STATE_WINDOW_NS: u64 = 3_600 * 1_000_000_000; // 1 hour

/// How many conflicting entities an ownership error names before summarising the rest.
const CLASHES_SHOWN: usize = 5;

/// The file of a saved ledger that lists its tables, in creation order.
pub const MANIFEST_FILE: &str = "manifest.arrow";

/// The file of a saved ledger that holds its name registry.
pub const NAMES_FILE: &str = "names.arrow";

/// The folder of a saved ledger that holds one file per table.
const TABLES_DIR: &str = "tables";

/// An append-only store of [`RecordBatch`]es forming the soloc Universal Ledger.
///
/// Rows live in named tables, one per schema. Each schema has an
/// [`ID_COLUMN`](spacetimestamp::identity::ID_COLUMN) and embeds a
/// spacetimestamp struct column; an appended batch goes to the table of its schema's shape,
/// and an entity's rows all live in one table. Time, topology and queries are ledger-wide.
///
/// ```
/// use soloc_ledger::schemas::entity::entity_schema;
/// use soloc_ledger::ledger::Ledger;
///
/// let mut ledger = Ledger::new();
/// ledger.add_table("entities", &entity_schema()).unwrap();
/// ```
#[derive(Debug, Default)]
pub struct Ledger {
    /// The stored rows, one table per schema, in creation order.
    tables: Vec<Table>,
    /// Each entity's table, as an index into `tables`.
    owner: IdMap<usize>,
    /// Byte budget for `resident_bytes`, enforced by eviction. `None` keeps every row.
    memory_limit: Option<usize>,
    /// Set once the over-budget warning has been logged, so it is not repeated on every
    /// append. Cleared when eviction brings the ledger back within budget.
    over_budget_warned: bool,
    /// Parent graph derived from appended rows. Topology only, never a pose value.
    transform_tree: TransformTree,
    /// Highest-epoch pose seen for each entity, so the common "where is X now" lookup
    /// needs no index search. See [`LatestPose`].
    latest_pose: IdMap<LatestPose>,
    /// Display names for the ids this ledger has been told about.
    names: NameRegistry,
}

/// One entity's pose relative to its parent frame, as stored in a single row.
///
/// A single hop of a chain, as opposed to a [`ResolvedFrame`], which is a whole chain
/// composed down to its astronomical root.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParentPose {
    /// The `frame_id` the pose is expressed in: another entity, or an astronomical frame.
    pub parent: PrescribedId,
    /// Takes coordinates in the entity's frame into `parent`'s. Always kilometres.
    pub iso_km: Isometry3<f64>,
    /// The row's `estimate_type`.
    pub estimate: EstimateType,
}

/// The most recent pose ingested for one entity. This is the pose cache for
/// [`Ledger::resolve_frame_at`]'s fast path.
///
/// Populated in [`Ledger::append`] from the winning row indices `ingest_batch` already
/// computed, so maintaining it costs k targeted reads per append rather than a second
/// full scan. `epoch` is the highest epoch *ever ingested* for the entity, which is what
/// makes the fast path sound: a query at or after `epoch` cannot have a newer row to find.
#[derive(Debug, Clone)]
pub(crate) struct LatestPose {
    /// The pose itself, normalised to kilometres.
    pose: ParentPose,
    /// Offset from the J2000 TAI epoch.
    pub(crate) epoch: Duration,
}

impl Ledger {
    /// Creates an empty ledger with no tables.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds table `name` for `schema`. Re-adding the same name and shape is a no-op.
    ///
    /// Errors if `name` is not non-empty lowercase `[a-z0-9_]`, if `schema` lacks a
    /// `"spacetimestamp"` struct or a valid `id` column, or if it clashes with a table:
    /// the same name with another shape, or the same shape under another name.
    pub fn add_table(&mut self, name: &str, schema: &SchemaRef) -> Result<(), String> {
        if !self.check_table(name, schema)? {
            self.tables.push(Table::new(name, schema.clone()));
        }
        Ok(())
    }

    /// Whether table `name` already exists with `schema`'s shape (`false`: it can be added);
    /// an error for any rule [`Ledger::add_table`] enforces.
    fn check_table(&self, name: &str, schema: &SchemaRef) -> Result<bool, String> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return Err(format!(
                "table name '{name}' must be non-empty lowercase letters, digits or '_'"
            ));
        }
        Self::validate_schema(schema)?;
        if let Some(table) = self.tables.iter().find(|t| t.name == name) {
            return match same_shape(&table.schema, schema) {
                true => Ok(true),
                false => Err(format!("table '{name}' already exists with another schema")),
            };
        }
        if let Some(table) = self.tables.iter().find(|t| same_shape(&t.schema, schema)) {
            return Err(format!(
                "table '{}' already has this schema; a schema belongs to one table",
                table.name
            ));
        }
        Ok(false)
    }

    /// The table names, in creation order.
    pub fn table_names(&self) -> impl Iterator<Item = &str> {
        self.tables.iter().map(|t| t.name.as_str())
    }

    /// The schema of table `name`, or `None` if there is no such table.
    pub fn schema(&self, name: &str) -> Option<&SchemaRef> {
        self.tables
            .iter()
            .find(|t| t.name == name)
            .map(|t| &t.schema)
    }

    /// The indices of `names`, or of every table for `None`. Errors on an unknown name.
    fn select(&self, names: Option<&[&str]>) -> Result<Vec<usize>, String> {
        let Some(names) = names else {
            return Ok((0..self.tables.len()).collect());
        };
        names
            .iter()
            .map(|name| {
                self.tables
                    .iter()
                    .position(|t| t.name == *name)
                    .ok_or_else(|| self.unknown_table(name))
            })
            .collect()
    }

    /// The error for a table name that does not exist, listing the ones that do.
    fn unknown_table(&self, name: &str) -> String {
        let names: Vec<&str> = self.table_names().collect();
        format!("no table '{name}'; tables: {names:?}")
    }

    /// Returns this ledger's display-name registry.
    pub fn names(&self) -> &NameRegistry {
        &self.names
    }

    /// Records the common name `id` was minted from, rejecting a binding that does not hash.
    ///
    /// Nothing about identity, joins, topology, or pose resolution depends on this. An id
    /// with no registered name is a first-class citizen everywhere except rendering. The one
    /// exception is [`Ledger::transform`], which hands astronomical roots to `anise` by name.
    pub fn register_name(
        &mut self,
        id: PrescribedId,
        authority: &str,
        common_name: &str,
    ) -> Result<(), String> {
        self.names.insert(id, authority, common_name)
    }

    /// Renders `id` for a human: its registered common name, or the hyphenated id.
    ///
    /// Error messages go through this so an unregistered id still reads as *something*
    /// rather than making the message conditional on the registry being populated.
    fn display(&self, id: PrescribedId) -> String {
        self.names.display(id)
    }

    /// Validates that `schema` has a `"spacetimestamp"` struct with all required STS fields
    /// and a valid `id` column.
    fn validate_schema(schema: &SchemaRef) -> Result<(), String> {
        validate_sts_schema(schema)?;
        validate_id_schema(schema)
    }

    /// Validates and appends a batch to the table of its schema's shape, normalizing all
    /// timestamps to TAI.
    ///
    /// Validation checks `timescale_id` and `frame_id` values against hifitime and anise
    /// standards. Returns `Err` if any value is unrecognized, if no table has the batch's
    /// schema, or if an entity in it already lives in another table; the ledger is then
    /// unchanged.
    ///
    /// Rows whose `timescale_id` is already `TAI` are passed through with no allocation.
    /// Rows in other timescales (UTC, GPS, TDB, …) are converted to TAI-relative
    /// `(duration_centuries, duration_ns)`. After this call all stored data is TAI.
    pub fn append(&mut self, batch: RecordBatch) -> Result<(), String> {
        let idx = self.route(&batch.schema())?;
        let batch = conform_to_schema(batch, &self.tables[idx].schema)?;
        validate_spacetimestamp_batch(&batch)?;
        // Measured before anything is mutated, so a failure here leaves the ledger unchanged.
        let segment = Segment::new(normalize_batch_to_tai(&batch)?)?;
        self.check_owners(&segment, idx)?;

        // Topology is derived from the *normalised* rows so every epoch compared is on the
        // TAI scale. A batch that would introduce a cycle, or that names a frame which
        // cannot exist, is rejected as a whole; `ingest_batch` stages its edges internally,
        // so a rejected batch leaves the tree untouched and nothing is pushed below.
        let outcome = self.transform_tree.ingest_batch(&segment.batch)?;
        self.update_pose_cache(&segment.batch, outcome.latest_rows);
        for &id in segment.index.keys() {
            self.owner.insert(id, idx);
        }

        self.push_segment(idx, segment);
        Ok(())
    }

    /// The table whose schema has `schema`'s shape.
    fn route(&self, schema: &SchemaRef) -> Result<usize, String> {
        self.tables
            .iter()
            .position(|t| same_shape(&t.schema, schema))
            .ok_or_else(|| {
                let names: Vec<&str> = self.table_names().collect();
                format!("batch schema matches no table; tables: {names:?}")
            })
    }

    /// The table a batch of `schema` would be appended to, or `None` if no table has its shape.
    pub fn table_for(&self, schema: &SchemaRef) -> Option<&str> {
        let idx = self.route(schema).ok()?;
        Some(self.tables[idx].name.as_str())
    }

    /// Rejects `segment`, bound for table `idx`, if any of its entities lives in another table.
    fn check_owners(&self, segment: &Segment, idx: usize) -> Result<(), String> {
        let clashes: Vec<(PrescribedId, usize)> = segment
            .index
            .keys()
            .filter_map(|&id| {
                let owner = *self.owner.get(&id)?;
                (owner != idx).then_some((id, owner))
            })
            .collect();
        if clashes.is_empty() {
            return Ok(());
        }
        let what = format!("in this batch for table '{}'", self.tables[idx].name);
        Err(self.owner_clash_error(&clashes, &what))
    }

    /// The error for entities (each with its owning table's index) that already live in
    /// another table: the first [`CLASHES_SHOWN`] by name, the rest counted.
    fn owner_clash_error(&self, clashes: &[(PrescribedId, usize)], what: &str) -> String {
        let mut shown: Vec<String> = clashes
            .iter()
            .take(CLASHES_SHOWN)
            .map(|&(id, owner)| {
                format!(
                    "'{}' (table '{}')",
                    self.display(id),
                    self.tables[owner].name
                )
            })
            .collect();
        if clashes.len() > CLASHES_SHOWN {
            shown.push(format!("and {} more", clashes.len() - CLASHES_SHOWN));
        }
        format!(
            "an entity lives in one table; {} {what} already live in another: {}",
            clashes.len(),
            shown.join(", ")
        )
    }

    /// Appends `other` to this ledger: tables this ledger lacks are added, every stored batch
    /// goes through [`Ledger::append`] table by table, and the names are merged. Rows this
    /// ledger already holds are stored again.
    ///
    /// Before anything changes, every table of `other` must fit (new, or the same name and
    /// shape), each of its entities must live in the same table here, and its names must
    /// verify. A later failure (e.g. a frame cycle across the two ledgers) stops the merge, and
    /// the error says how many batches went in. The memory limit applies as for any append.
    pub fn merge(&mut self, other: &Ledger) -> Result<(), String> {
        for table in &other.tables {
            self.check_table(&table.name, &table.schema)?;
        }
        let clashes: Vec<(PrescribedId, usize)> = (other.owner.iter())
            .filter_map(|(&id, &theirs)| {
                let mine = *self.owner.get(&id)?;
                (self.tables[mine].name != other.tables[theirs].name).then_some((id, mine))
            })
            .collect();
        if !clashes.is_empty() {
            return Err(self.owner_clash_error(&clashes, "entities of the merged ledger"));
        }
        self.names.merge_batches(&[other.export_names()?])?;

        let total = other.len();
        let mut merged = 0;
        for table in &other.tables {
            self.add_table(&table.name, &table.schema)?;
            for batch in table.all_batches() {
                self.append(batch.clone())
                    .map_err(|e| format!("merge stopped after {merged} of {total} batches: {e}"))?;
                merged += 1;
            }
        }
        Ok(())
    }

    /// Rebuilds `owner`, `transform_tree` and `latest_pose` from the batches already in `self`.
    ///
    /// Errors if an entity has rows in two tables, or if the stored data contains a cycle,
    /// which a ledger built through `append` cannot produce; a file that trips this was
    /// written by something that bypassed it.
    fn rebuild_derived_state(&mut self) -> Result<(), String> {
        for (idx, table) in self.tables.iter().enumerate() {
            for segment in table.all_segments() {
                for &id in segment.index.keys() {
                    if let Some(other) = self.owner.insert(id, idx)
                        && other != idx
                    {
                        return Err(format!(
                            "'{}' has rows in tables '{}' and '{}'",
                            self.names.display(id),
                            self.tables[other].name,
                            table.name
                        ));
                    }
                }
            }
        }
        // Cloned (cheap, `Arc`s) so the ingest below can mutate self.
        let batches: Vec<RecordBatch> = self.all_batches().cloned().collect();
        for batch in &batches {
            let outcome = self.transform_tree.ingest_batch(batch)?;
            self.update_pose_cache(batch, outcome.latest_rows);
        }
        Ok(())
    }

    /// Every stored segment: table by table, each pinned, then sealed, then tail.
    fn all_segments(&self) -> impl Iterator<Item = &Segment> {
        self.tables.iter().flat_map(Table::all_segments)
    }

    /// Every stored batch, in the order of [`Ledger::all_segments`].
    fn all_batches(&self) -> impl Iterator<Item = &RecordBatch> {
        self.all_segments().map(|s| &s.batch)
    }

    /// Drops the pose cache, forcing [`Ledger::resolve_frame_at`] down its indexed path.
    /// Test-only: lets a test compare the fast path against the fallback.
    #[cfg(test)]
    fn clear_pose_cache(&mut self) {
        self.latest_pose.clear();
    }

    /// Refreshes the pose cache from the winning row indices `ingest_batch` already found.
    fn update_pose_cache(&mut self, batch: &RecordBatch, latest_rows: IdMap<usize>) {
        if latest_rows.is_empty() {
            return;
        }
        let Some(cols) = PoseColumns::try_new(batch) else {
            return;
        };

        for (id, row) in latest_rows {
            let epoch = cols.epoch_at(row);
            // Strictly-greater, so an equal epoch keeps the entry already cached. This
            // matches resolve_frame_at's indexed path, which walks segments in insertion order
            // and only replaces its best on a strictly later row. The two must never disagree.
            // It also means a backfilled older batch cannot clobber a newer cached pose.
            if self
                .latest_pose
                .get(&id)
                .is_some_and(|cached| epoch <= cached.epoch)
            {
                continue;
            }
            let Some(pose) = cols.pose_at(row) else {
                continue;
            };
            self.latest_pose.insert(id, LatestPose { pose, epoch });
        }
    }

    /// Adds `segment` to table `idx`'s tail, seals the tail if it has grown past a threshold,
    /// then evicts down to the memory limit.
    fn push_segment(&mut self, idx: usize, segment: Segment) {
        let target = self.segment_target();
        self.tables[idx].push(segment, target);
        self.enforce_memory_limit();
    }

    /// Caps [`Ledger::resident_bytes`] at `limit` by evicting the oldest data, or lifts the
    /// cap with `None`. Applies immediately.
    ///
    /// Eviction drops whole sealed segments, oldest `max_epoch` first across all tables, and
    /// evicted rows are gone. Each entity's latest row is kept ("pinned"), so `current_state` and
    /// present-epoch transforms still see every entity, and the topology log is trimmed to
    /// the window that remains. The unsealed tail is never evicted, so the ledger can stay
    /// over budget by up to the tail plus the pinned rows.
    ///
    /// The limit bounds [`Ledger::resident_bytes`], not the process: decode buffers and
    /// memory the allocator keeps after frees come on top of it.
    ///
    /// Segments are kept to about an eighth of the limit (at most 256 MiB). Sealed segments
    /// well over that (e.g. a file saved before segments existed) are first split into copied
    /// chunks, one segment at a time, so eviction can drop them a piece at a time.
    pub fn set_memory_limit(&mut self, limit: Option<usize>) -> Result<(), String> {
        self.memory_limit = limit;
        self.over_budget_warned = false;
        let target = self.segment_target();
        for table in &mut self.tables {
            table.split_sealed_segments(target);
        }
        self.enforce_memory_limit();
        Ok(())
    }

    /// The largest segment the ledger should hold: [`SEGMENT_TARGET_BYTES`], or
    /// 1/[`SEGMENTS_PER_LIMIT`] of the memory limit when that is smaller.
    fn segment_target(&self) -> usize {
        self.memory_limit.map_or(SEGMENT_TARGET_BYTES, |limit| {
            (limit / SEGMENTS_PER_LIMIT).clamp(1, SEGMENT_TARGET_BYTES)
        })
    }

    /// Evicts sealed segments until within the memory limit, then trims the topology log.
    fn enforce_memory_limit(&mut self) {
        let Some(limit) = self.memory_limit else {
            return;
        };
        let mut evicted = false;
        while self.resident_bytes() > limit {
            let stopped = match self.evict_oldest_segment() {
                Ok(true) => {
                    evicted = true;
                    continue;
                }
                Ok(false) => format!(
                    "only pinned rows and the unsealed tail remain ({} bytes)",
                    self.resident_bytes()
                ),
                Err(e) => format!("eviction failed: {e}"),
            };
            if !self.over_budget_warned {
                log::warn!("ledger is over its {limit}-byte memory limit: {stopped}");
                self.over_budget_warned = true;
            }
            break;
        }
        if self.resident_bytes() <= limit {
            self.over_budget_warned = false;
        }
        if evicted && let Some(start) = self.window_start() {
            self.transform_tree.trim_before(start);
        }
    }

    /// Evicts the sealed segment with the oldest `max_epoch` in any table (the earlier table
    /// on a tie). Returns `false` if no table has a sealed segment. On error nothing has
    /// changed.
    fn evict_oldest_segment(&mut self) -> Result<bool, String> {
        let oldest = (self.tables.iter().enumerate())
            .filter_map(|(i, t)| Some((t.oldest_sealed_epoch()?, i)))
            .min();
        let Some((_, idx)) = oldest else {
            return Ok(false);
        };
        self.tables[idx].evict_oldest_segment(&self.latest_pose)
    }

    /// The epoch the ledger holds in full from: the oldest row outside `pinned`, in any table.
    fn window_start(&self) -> Option<Duration> {
        self.tables.iter().filter_map(Table::window_start).min()
    }

    /// Returns `true` if `entity_id` has a place in this ledger's topology, i.e. some
    /// appended row (or merged topology event) gave it a parent frame.
    pub fn contains_entity(&self, entity_id: PrescribedId) -> bool {
        self.transform_tree.current_parent(entity_id).is_some()
    }

    /// Returns the number of batches currently stored.
    pub fn len(&self) -> usize {
        self.all_segments().count()
    }

    /// Returns `true` if the ledger holds no batches.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes held by the stored batches, each underlying allocation counted once. This is
    /// what the memory limit bounds; the process uses more (see [`Ledger::set_memory_limit`]).
    pub fn resident_bytes(&self) -> usize {
        self.tables.iter().map(|t| t.resident_bytes).sum()
    }

    /// Filters the batches of `tables` (`None` = all) and returns each table's matching rows
    /// as one concatenated [`RecordBatch`], in table order. Tables with no match are left out.
    ///
    /// Uses [`spacetimestamp::query::filter_batch`] internally, so the same frame-uniformity
    /// rules apply: spatial filters require all rows to be in the same frame.
    ///
    /// A segment whose epoch range misses the filter's time range is skipped unread. Errors
    /// for an empty ledger or an unknown table name.
    pub fn query(
        &self,
        filter: &SpatiotemporalFilter,
        tables: Option<&[&str]>,
    ) -> Result<Vec<(String, RecordBatch)>, String> {
        if self.is_empty() {
            return Err("Ledger is empty".to_string());
        }
        let mut found = Vec::new();
        for idx in self.select(tables)? {
            let table = &self.tables[idx];
            let rows = table.query(filter)?;
            if rows.num_rows() > 0 {
                found.push((table.name.clone(), rows));
            }
        }
        Ok(found)
    }

    /// Lazily yields filtered batches one at a time without concatenation, table by table
    /// (`None` = all), each with its table's name.
    ///
    /// This is the preferred API for streaming data to eg. a UI renderer. the first
    /// matching batch is yielded immediately rather than waiting for a full ledger scan.
    /// A segment whose epoch range misses the filter's time range yields nothing. Errors
    /// for an unknown table name.
    pub fn stream_query<'a>(
        &'a self,
        filter: &'a SpatiotemporalFilter,
        tables: Option<&[&str]>,
    ) -> Result<impl Iterator<Item = (&'a str, Result<RecordBatch, String>)> + 'a, String> {
        Ok(self.select(tables)?.into_iter().flat_map(move |idx| {
            let table = &self.tables[idx];
            table
                .stream_query(filter)
                .map(move |batch| (table.name.as_str(), batch))
        }))
    }

    /// Transforms `batch` into `target`, resolving entity frame chains against this ledger's
    /// current contents. Transformed rows are returned, never appended.
    ///
    /// `target` is an astronomical frame, or any entity in this ledger's topology (see
    /// [`Ledger::contains_entity`]); one with no pose at a row's epoch fails the batch. The target
    /// is not moved in the topology: each row is expressed relative to it, using its pose at
    /// that row's epoch. Every [`KIND_SOLOC`](spacetimestamp::identity::KIND_SOLOC) frame on
    /// the way, on the rows' side and the target's, is placed the same way: its latest pose at
    /// or before the row's epoch, composed along the topology derived from appended rows.
    ///
    /// See [`transform_batch`] for the output's frame, units and estimate type.
    ///
    /// Not compiled. This needs a populated `Almanac`, which means a kernel download.
    /// ```rust,ignore
    /// let icrf = PrescribedId::astronomical_from_name("ICRF")?;
    /// let result = ledger.transform(&my_batch, icrf, LengthUnit::km, &almanac)?;
    /// ```
    pub fn transform(
        &self,
        batch: &RecordBatch,
        target: PrescribedId,
        target_units: LengthUnit,
        almanac: &Almanac,
    ) -> Result<RecordBatch, TransformError> {
        if target.is_soloc() && !self.contains_entity(target) {
            return Err(TransformError::InvalidInput(format!(
                "Target entity '{}' is not in this ledger",
                self.display(target)
            )));
        }

        // Only pay for a resolver if something needs placing: an entity target, or a row
        // expressed relative to an entity.
        if !target.is_soloc() && !batch_references_entity_frames(batch) {
            return transform_batch(batch, target, almanac, target_units, None);
        }

        let resolver = |frame: PrescribedId, epoch: Epoch| self.resolve_to_root(frame, epoch);
        transform_batch(batch, target, almanac, target_units, Some(&resolver))
    }

    /// Returns the pose of `entity_id` relative to its parent, from its row with the latest
    /// timestamp ≤ `epoch`.
    ///
    /// Returns `None` if the entity has no entry at or before `epoch`.
    pub fn resolve_frame_at(&self, entity_id: PrescribedId, epoch: Epoch) -> Option<ParentPose> {
        let target_dur = epoch - j2000_tai();

        // Fast path. The cached epoch is the highest ever ingested for this entity, so if
        // it is already at or before the query there cannot be a later row to find, and
        // the lookup below would settle on exactly this pose.
        if let Some(cached) = self.latest_pose.get(&entity_id)
            && cached.epoch <= target_dur
        {
            return Some(cached.pose);
        }

        // Slow path: the query predates the entity's latest row. Each segment of the entity's
        // table indexes its last decodable row at or before the query. Segments go in
        // insertion order and only a strictly later epoch replaces `best`, so an equal-epoch
        // tie keeps the first row stored.
        let table = &self.tables[*self.owner.get(&entity_id)?];
        let mut best: Option<(Duration, ParentPose)> = None;

        for segment in table.all_segments() {
            let Some(rows) = segment.index.get(&entity_id) else {
                continue;
            };
            let Some(cols) = PoseColumns::try_new(&segment.batch) else {
                continue;
            };
            let epoch_of = |r: &u32| cols.epoch_at(*r as usize);

            // Walk back one run of equal epochs at a time, so a row that cannot decode falls
            // back to the next-best one rather than shadowing it.
            let mut end = rows.partition_point(|r| epoch_of(r) <= target_dur);
            while end > 0 {
                let epoch = epoch_of(&rows[end - 1]);
                if best.as_ref().is_some_and(|(b, _)| epoch <= *b) {
                    break;
                }
                let start = rows[..end].partition_point(|r| epoch_of(r) < epoch);
                if let Some(pose) = rows[start..end]
                    .iter()
                    .find_map(|&r| cols.pose_at(r as usize))
                {
                    best = Some((epoch, pose));
                    break;
                }
                end = start;
            }
        }

        best.map(|(_, pose)| pose)
    }

    /// Composes `frame`'s chain into one isometry to its astronomical root at `epoch`, shaped
    /// for use as [`spacetimestamp::transforms::transform_batch`]'s resolver.
    ///
    /// Each hop is the entity's latest pose at or before `epoch`; the estimate type is the
    /// worst of them. An astronomical `frame` is its own root: the identity, MEASURED.
    ///
    /// Fails if `frame` is not in the topology, or an entity on its chain has no pose at or
    /// before `epoch`.
    pub fn resolve_to_root(
        &self,
        frame: PrescribedId,
        epoch: Epoch,
    ) -> Result<ResolvedFrame, String> {
        let chain = self
            .transform_tree
            .ancestry_at(frame, epoch - j2000_tai())?;

        // `ancestry_at` never returns an empty chain: the last element is the astronomical
        // root, everything before it is an entity needing a pose lookup.
        let Some((root, hops)) = chain.split_last() else {
            return Err(format!("Empty frame chain for '{}'", self.display(frame)));
        };

        // Walk inward from the root so each hop composes onto its parent's accumulated pose.
        let mut iso_km = Isometry3::identity();
        let mut estimate = EstimateType::MEASURED;
        for &node in hops.iter().rev() {
            let pose = self.resolve_frame_at(node, epoch).ok_or_else(|| {
                format!(
                    "Entity '{}' not found in ledger at or before {epoch}",
                    self.display(node)
                )
            })?;
            iso_km *= pose.iso_km;
            estimate = estimate.worst(pose.estimate);
        }
        Ok(ResolvedFrame::new(*root, iso_km, estimate))
    }

    /// Exports this ledger's full topology history as a [`RecordBatch`] for federation.
    pub fn export_topology(&self) -> Result<RecordBatch, String> {
        self.transform_tree.to_log_batch()
    }

    /// Merges a topology log exported by [`Ledger::export_topology`] (possibly by a
    /// federated peer) into this ledger's tree. Returns the number of events applied.
    pub fn merge_topology(&mut self, batch: &RecordBatch) -> Result<usize, String> {
        self.transform_tree.merge_log_batch(batch)
    }

    /// Exports this ledger's name registry as a [`spacetimestamp::identity::registry_schema`]
    /// batch, for federation alongside [`Ledger::export_topology`].
    pub fn export_names(&self) -> Result<RecordBatch, String> {
        self.names.to_batch()
    }

    /// Serializes the name registry to an in-memory Arrow IPC buffer.
    pub fn names_to_ipc_bytes(&self) -> Result<Vec<u8>, String> {
        ipc::write_bytes(&[self.export_names()?], &registry_schema())
    }

    /// Merges a registry serialized by [`Ledger::names_to_ipc_bytes`]. Returns the number of
    /// names newly learned.
    pub fn merge_names_from_ipc_bytes(&mut self, bytes: &[u8]) -> Result<usize, String> {
        // Every batch is verified before any is applied, so a forged one rejects the payload
        // whole; that is why the read stops short of concatenating.
        let (_, batches) = ipc::read_bytes(bytes)?;
        self.names.merge_batches(&batches)
    }

    /// What a saved ledger holds, file by file, in write order: each table (one IPC batch per
    /// segment, nothing concatenated), the name registry, then the manifest.
    fn ipc_plan(&self) -> Result<Vec<(String, SchemaRef, Vec<RecordBatch>)>, String> {
        let mut files: Vec<(String, SchemaRef, Vec<RecordBatch>)> = (self.tables.iter())
            .map(|t| {
                let batches = t.all_batches().cloned().collect();
                (table_file(&t.name), t.schema.clone(), batches)
            })
            .collect();
        files.push((
            NAMES_FILE.to_string(),
            registry_schema(),
            vec![self.export_names()?],
        ));
        let names = StringArray::from_iter_values(self.table_names());
        let manifest = RecordBatch::try_new(manifest_schema(), vec![Arc::new(names)])
            .map_err(|e| format!("failed to build the manifest: {e}"))?;
        files.push((MANIFEST_FILE.to_string(), manifest_schema(), vec![manifest]));
        Ok(files)
    }

    /// Saves the ledger in directory `dir`, creating it if needed: [`MANIFEST_FILE`] (the
    /// table names, in creation order, written last), [`NAMES_FILE`], and one
    /// `tables/<name>.arrow` per table. An empty ledger saves too.
    pub fn save_ipc(&self, dir: &Path) -> Result<(), String> {
        let tables = dir.join(TABLES_DIR);
        std::fs::create_dir_all(&tables)
            .map_err(|e| format!("failed to create '{}': {e}", tables.display()))?;
        for (file, schema, batches) in self.ipc_plan()? {
            ipc::write_file(&dir.join(file), &batches, &schema)?;
        }
        Ok(())
    }

    /// The files [`Ledger::save_ipc`] writes, as `(relative path, bytes)` in write order:
    /// one consistent cut, for an object store or another process.
    pub fn to_ipc_files(&self) -> Result<Vec<(String, Vec<u8>)>, String> {
        (self.ipc_plan()?.into_iter())
            .map(|(file, schema, batches)| Ok((file, ipc::write_bytes(&batches, &schema)?)))
            .collect()
    }

    /// The table files `manifest` names, in order: what a loader fetches besides
    /// [`NAMES_FILE`].
    pub fn manifest_files(manifest: &[u8]) -> Result<Vec<String>, String> {
        Ok(read_manifest(manifest)?
            .iter()
            .map(|name| table_file(name))
            .collect())
    }

    /// Returns the maximum stored timestamp in any table as a J2000-relative [`Duration`],
    /// or `None` if the ledger holds no rows.
    fn latest_stored_duration(&self) -> Option<Duration> {
        self.tables
            .iter()
            .filter_map(Table::latest_stored_duration)
            .max()
    }

    /// Returns the single best pose per entity in `tables` (`None` = all), one batch per
    /// table in table order. Tables with no such entity are left out.
    ///
    /// "Best" is determined by:
    /// 1. Most recent timestamp (highest `duration_centuries` / `duration_ns`).
    /// 2. For equal timestamps, source priority: `MEASURED` > `ESTIMATED` > `SIMULATED`.
    /// 3. For equal timestamps and equal priority, the first row found wins: pinned, then
    ///    sealed, then tail rows, each in insertion order.
    ///
    /// `id_filter`: if `Some`, only rows whose id is in the set are included.
    ///
    /// `not_before`: rows whose timestamp is strictly before this epoch are excluded.
    ///   When `None`, defaults to one hour before the latest stored timestamp in any table.
    ///
    /// Errors for an empty ledger or an unknown table name.
    pub fn current_state(
        &self,
        id_filter: Option<&[PrescribedId]>,
        not_before: Option<Epoch>,
        tables: Option<&[&str]>,
    ) -> Result<Vec<(String, RecordBatch)>, String> {
        if self.is_empty() {
            return Err("Ledger is empty".to_string());
        }
        let mut selected = self.select(tables)?;

        let cutoff: Option<Duration> = match not_before {
            Some(ep) => Some(ep - j2000_tai()),
            None => self
                .latest_stored_duration()
                .map(|latest| latest - Duration::from_parts(0, CURRENT_STATE_WINDOW_NS)),
        };
        let id_filter_set: Option<IdSet> = id_filter.map(|ids| ids.iter().copied().collect());
        // Only the tables that own a requested id can hold its rows.
        if let Some(ids) = &id_filter_set {
            selected.retain(|idx| ids.iter().any(|id| self.owner.get(id) == Some(idx)));
        }

        let mut found = Vec::new();
        for idx in selected {
            let table = &self.tables[idx];
            let rows = table.current_state(id_filter_set.as_ref(), cutoff)?;
            if rows.num_rows() > 0 {
                found.push((table.name.clone(), rows));
            }
        }
        Ok(found)
    }

    /// Loads a ledger saved by [`Ledger::save_ipc`] in directory `dir`. Only the tables the
    /// manifest names are read; a missing [`NAMES_FILE`] loads with no names.
    pub fn load_ipc(dir: &Path) -> Result<Self, String> {
        let manifest = dir.join(MANIFEST_FILE);
        let manifest = std::fs::read(&manifest)
            .map_err(|e| format!("failed to read '{}': {e}", manifest.display()))?;
        let tables = (read_manifest(&manifest)?.into_iter())
            .map(|name| {
                let (schema, batches) = ipc::read_file(&dir.join(table_file(&name)))?;
                Ok((name, schema, batches))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let names = dir.join(NAMES_FILE);
        let names = match names.exists() {
            true => Some(
                std::fs::read(&names)
                    .map_err(|e| format!("failed to read '{}': {e}", names.display()))?,
            ),
            false => None,
        };
        Self::from_saved(tables, names.as_deref())
    }

    /// Loads a ledger from files as [`Ledger::to_ipc_files`] returns them. Files the manifest
    /// does not name are ignored; a missing [`NAMES_FILE`] loads with no names.
    pub fn from_ipc_files(files: &[(String, Vec<u8>)]) -> Result<Self, String> {
        let get = |file: &str| {
            (files.iter())
                .find(|(f, _)| f == file)
                .map(|(_, bytes)| bytes.as_slice())
        };
        let manifest = get(MANIFEST_FILE).ok_or_else(|| format!("no '{MANIFEST_FILE}'"))?;
        let tables = (read_manifest(manifest)?.into_iter())
            .map(|name| {
                let file = table_file(&name);
                let bytes =
                    get(&file).ok_or_else(|| format!("no '{file}', which the manifest names"))?;
                let (schema, batches) = ipc::read_bytes(bytes)?;
                Ok((name, schema, batches))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Self::from_saved(tables, get(NAMES_FILE))
    }

    /// Rebuilds a saved ledger from its tables, in manifest order, and its registry bytes.
    ///
    /// Each batch becomes a sealed segment as it stands, in saved order: nothing is copied,
    /// and all of it can be evicted. A loaded ledger has no memory limit yet; setting one
    /// splits any oversized segment (see [`Ledger::set_memory_limit`]). A table this ledger
    /// wrote holds at most [`SEGMENT_THRESHOLD`](crate::table::SEGMENT_THRESHOLD) small
    /// batches (its old tail), so the segment count stays bounded.
    fn from_saved(
        tables: Vec<(String, SchemaRef, Vec<RecordBatch>)>,
        names: Option<&[u8]>,
    ) -> Result<Self, String> {
        let mut ledger = Self::new();
        for (name, schema, batches) in tables {
            let idx = ledger.tables.len();
            ledger.add_table(&name, &schema)?;
            if ledger.tables.len() == idx {
                return Err(format!("the manifest names table '{name}' twice"));
            }
            let table = &mut ledger.tables[idx];
            for batch in batches {
                let segment = Segment::new(batch)?;
                table.resident_bytes += segment.bytes;
                table.segments.push(segment);
            }
        }
        if let Some(bytes) = names {
            ledger.merge_names_from_ipc_bytes(bytes)?;
        }
        ledger.rebuild_derived_state()?;
        Ok(ledger)
    }
}

/// A saved ledger's file for table `name`.
fn table_file(name: &str) -> String {
    format!("{TABLES_DIR}/{name}.arrow")
}

/// The schema of [`MANIFEST_FILE`]: the table names, one per row, in creation order.
fn manifest_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "table",
        DataType::Utf8,
        false,
    )]))
}

/// The table names a manifest lists, in order.
fn read_manifest(bytes: &[u8]) -> Result<Vec<String>, String> {
    let (schema, batches) = ipc::read_bytes(bytes)?;
    if !same_shape(&schema, &manifest_schema()) {
        return Err(format!(
            "'{MANIFEST_FILE}' has an unexpected schema: {schema:?}"
        ));
    }
    let mut names = Vec::new();
    for batch in &batches {
        let column = (batch.column(0).as_any())
            .downcast_ref::<StringArray>()
            .ok_or_else(|| format!("'{MANIFEST_FILE}' column is not Utf8"))?;
        if column.null_count() > 0 {
            return Err(format!("'{MANIFEST_FILE}' lists a null table name"));
        }
        names.extend(column.iter().flatten().map(str::to_string));
    }
    Ok(names)
}

/// Whether `a` and `b` have the same shape: the same fields in the same order, differing at
/// most in field metadata (see [`same_but_metadata`]). Exact equality is checked first.
fn same_shape(a: &SchemaRef, b: &SchemaRef) -> bool {
    a == b
        || (a.fields().len() == b.fields().len()
            && (a.fields().iter())
                .zip(b.fields())
                .all(|(f, g)| same_but_metadata(f, g)))
}

/// Relabels `batch` with its table's `schema`, which has the same shape (see [`same_shape`])
/// but may differ in field metadata.
///
/// Every stored batch must carry its table's schema exactly, or a later concat
/// (`current_state`, `save_ipc`) fails for the whole table. pyarrow, for one, writes
/// `arrow.uuid` fields with an empty `ARROW:extension:metadata`. The relabel swaps only the
/// type, never the buffers.
fn conform_to_schema(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, String> {
    if batch.schema() == *schema {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(col, field)| {
            col.to_data()
                .into_builder()
                .data_type(field.data_type().clone())
                .build()
                .map(arrow::array::make_array)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("failed to relabel batch with the ledger schema: {e}"))?;
    RecordBatch::try_new(schema.clone(), columns)
        .map_err(|e| format!("failed to relabel batch with the ledger schema: {e}"))
}

/// `a` and `b` agree in name, nullability and type, recursively, ignoring field metadata.
///
/// Unlike `DataType::equals_datatype`, nested names count: two id fields swapped inside a
/// struct must not pass.
fn same_but_metadata(a: &Field, b: &Field) -> bool {
    use arrow::datatypes::DataType::{FixedSizeList, LargeList, List, Struct};
    a.name() == b.name()
        && a.is_nullable() == b.is_nullable()
        && match (a.data_type(), b.data_type()) {
            (Struct(x), Struct(y)) => {
                x.len() == y.len() && x.iter().zip(y).all(|(f, g)| same_but_metadata(f, g))
            }
            (FixedSizeList(f, n), FixedSizeList(g, m)) => n == m && same_but_metadata(f, g),
            (List(f), List(g)) | (LargeList(f), LargeList(g)) => same_but_metadata(f, g),
            (x, y) => x == y,
        }
}

/// Whether any `frame_id` in `batch` names another entity rather than an astronomical frame.
pub fn batch_references_entity_frames(batch: &RecordBatch) -> bool {
    let Ok(sts) = StsColumns::try_new(batch) else {
        return false;
    };
    (0..sts.frames().len()).any(|row| sts.frame_at(row).is_ok_and(|id| id.is_soloc()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{
        SEGMENT_THRESHOLD, allocated_bytes, allocations, id_column_of, index_bytes,
        split_oversized, within_target,
    };
    use arrow::array::{FixedSizeBinaryArray, StringArray, StructArray, UInt8Array, UInt64Array};
    use arrow::datatypes::{DataType, Field, Fields, Schema};
    use hifitime::Duration;
    use spacetimestamp::ephemeris::j2000_tai;
    use spacetimestamp::identity::id_at;
    use spacetimestamp::query::{SpatiotemporalFilter, filter_batch};
    use spacetimestamp::schema::STS_COLUMN;
    use spacetimestamp::schema::{SpaceTimestampBuilder, sts_field};
    use spacetimestamp::schemas::pose::pose_schema;
    use spacetimestamp::schemas::temperature::temperature_schema;
    use spacetimestamp::vocabulary::{EstimateType, TimeScaleCode, Vocabulary};
    use std::sync::Arc;

    fn j2000() -> Epoch {
        j2000_tai()
    }

    /// The Earth body-fixed frame, as a transform target.
    fn earth_frame() -> PrescribedId {
        PrescribedId::astronomical_from_name("Earth").unwrap()
    }

    /// An entity this module owns. `"demo"` is the authority.
    fn demo(name: &str) -> PrescribedId {
        PrescribedId::new("demo", name).expect("demo entity names are valid")
    }

    /// The test source id
    fn test_source() -> PrescribedId {
        PrescribedId::abstract_source("test", "src").expect("test source id is valid")
    }

    /// Removes a directory `save_ipc` wrote.
    fn remove_saved_ledger(dir: &Path) {
        std::fs::remove_dir_all(dir).ok();
    }

    /// `ledger` saved with `to_ipc_files` and loaded back with `from_ipc_files`.
    fn round_trip(ledger: &Ledger) -> Ledger {
        Ledger::from_ipc_files(&ledger.to_ipc_files().unwrap()).unwrap()
    }

    /// Build a single-row pose batch for `demo("probe")`.
    fn make_batch(pos: [f64; 3], ns: u64) -> RecordBatch {
        let mut builder = SpaceTimestampBuilder::new(1);
        builder.append_spacetimestamp(
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::TAI,
            test_source(),
            EstimateType::MEASURED,
            pos,
            [1.0, 0.0, 0.0, 0.0],
            0,
            ns,
            None,
            None,
        );
        let struct_array = builder.finish_as_struct();
        let ids =
            FixedSizeBinaryArray::try_from_iter(std::iter::once(demo("probe").as_bytes())).unwrap();
        RecordBatch::try_new(pose_schema(), vec![Arc::new(ids), Arc::new(struct_array)]).unwrap()
    }

    /// A ledger with one table, `poses`, for the pose schema.
    fn make_pose_ledger() -> Ledger {
        let mut ledger = Ledger::new();
        ledger.add_table("poses", &pose_schema()).unwrap();
        ledger
    }

    /// A ledger with one table, `entities`, for the entity schema.
    fn make_entity_ledger() -> Ledger {
        use crate::schemas::entity::entity_schema;
        let mut ledger = Ledger::new();
        ledger.add_table("entities", &entity_schema()).unwrap();
        ledger
    }

    /// The batch of a result holding exactly one table.
    fn only(found: Vec<(String, RecordBatch)>) -> RecordBatch {
        let [(_, batch)] = <[_; 1]>::try_from(found).expect("exactly one table");
        batch
    }

    /// The error `add_table` gives for `schema` on an empty ledger.
    fn add_table_err(schema: &SchemaRef) -> String {
        Ledger::new().add_table("t", schema).unwrap_err()
    }

    #[test]
    fn test_append_and_len() {
        let mut ledger = make_pose_ledger();
        assert!(ledger.is_empty());
        ledger.append(make_batch([0.0, 0.0, 0.0], 0)).unwrap();
        ledger.append(make_batch([1.0, 0.0, 0.0], 1000)).unwrap();
        assert_eq!(ledger.len(), 2);
    }

    #[test]
    fn test_query_no_filter_returns_all_rows() {
        let mut ledger = make_pose_ledger();
        ledger.append(make_batch([0.0, 0.0, 0.0], 0)).unwrap();
        ledger.append(make_batch([10.0, 0.0, 0.0], 1000)).unwrap();
        let result = only(ledger.query(&SpatiotemporalFilter::new(), None).unwrap());
        assert_eq!(result.num_rows(), 2);
    }

    #[test]
    fn test_query_spatial_filter() {
        let mut ledger = make_pose_ledger();
        ledger.append(make_batch([1.0, 0.0, 0.0], 0)).unwrap();
        ledger.append(make_batch([100.0, 0.0, 0.0], 0)).unwrap();
        let filter = SpatiotemporalFilter::new().with_spatial([0.0, 0.0, 0.0], 5.0);
        let result = only(ledger.query(&filter, None).unwrap());
        assert_eq!(result.num_rows(), 1);
    }

    #[test]
    fn test_query_time_filter() {
        let j2000 = j2000();
        let t1 = j2000 + Duration::from_parts(0, 400);
        let t2 = j2000 + Duration::from_parts(0, 600);

        let mut ledger = make_pose_ledger();
        ledger.append(make_batch([0.0, 0.0, 0.0], 0)).unwrap();
        ledger.append(make_batch([1.0, 0.0, 0.0], 500)).unwrap();
        ledger.append(make_batch([2.0, 0.0, 0.0], 9999)).unwrap();

        let filter = SpatiotemporalFilter::new().with_time_range(t1, t2);
        let result = only(ledger.query(&filter, None).unwrap());
        assert_eq!(result.num_rows(), 1);
    }

    #[test]
    fn test_stream_query_yields_per_batch() {
        let mut ledger = make_pose_ledger();
        ledger.append(make_batch([0.0, 0.0, 0.0], 0)).unwrap();
        ledger.append(make_batch([1.0, 0.0, 0.0], 1000)).unwrap();

        let total_rows: usize = ledger
            .stream_query(&SpatiotemporalFilter::new(), None)
            .unwrap()
            .filter_map(|(_, b)| b.ok())
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(total_rows, 2);
    }

    #[test]
    fn test_seal_merges_batches_at_threshold() {
        let mut ledger = make_pose_ledger();
        for i in 0..=SEGMENT_THRESHOLD {
            ledger
                .append(make_batch([i as f64, 0.0, 0.0], i as u64))
                .unwrap();
        }
        assert_eq!(ledger.len(), 1);
        assert_eq!(
            (ledger.tables[0].segments.len(), ledger.tables[0].tail.len()),
            (1, 0)
        );
    }

    /// The column of `segment` as a bare address, to tell whether it was copied.
    fn column_addr(segment: &Segment) -> *const () {
        Arc::as_ptr(segment.batch.column(0)) as *const ()
    }

    /// A second seal concatenates only the new tail; the first sealed segment keeps its
    /// buffers, so no row is ever copied twice.
    #[test]
    fn test_seal_never_recopies_a_sealed_segment() {
        let mut ledger = make_pose_ledger();
        let n = SEGMENT_THRESHOLD + 1;
        for i in 0..n {
            ledger.append(make_batch([0.0; 3], i as u64)).unwrap();
        }
        let first = column_addr(&ledger.tables[0].segments[0]);

        for i in n..2 * n {
            ledger.append(make_batch([0.0; 3], i as u64)).unwrap();
        }
        assert_eq!(ledger.tables[0].segments.len(), 2);
        assert_eq!(column_addr(&ledger.tables[0].segments[0]), first);
        assert_eq!(ledger.tables[0].segments[0].batch.num_rows(), n);
        assert_eq!(ledger.tables[0].segments[1].batch.num_rows(), n);
    }

    /// Bytes held by every stored batch and its index.
    fn held_bytes(ledger: &Ledger) -> usize {
        ledger
            .all_segments()
            .map(|s| allocated_bytes(&s.batch) + index_bytes(&s.index))
            .sum()
    }

    /// `resident_bytes` tracks the batches and indexes actually held, through appends and seals.
    #[test]
    fn test_resident_bytes_is_the_sum_of_stored_batches() {
        let mut ledger = make_pose_ledger();
        assert_eq!(ledger.resident_bytes(), 0);
        for i in 0..SEGMENT_THRESHOLD + 5 {
            ledger.append(make_batch([0.0; 3], i as u64)).unwrap();
            assert_eq!(
                ledger.resident_bytes(),
                held_bytes(&ledger),
                "after append {i}"
            );
        }
    }

    /// Segment epoch ranges come from the rows, including a sealed segment's.
    #[test]
    fn test_segment_epoch_range() {
        let mut ledger = make_pose_ledger();
        for i in 0..=SEGMENT_THRESHOLD {
            ledger
                .append(make_batch([0.0; 3], 1000 + i as u64))
                .unwrap();
        }
        let sealed = &ledger.tables[0].segments[0];
        assert_eq!(sealed.min_epoch, Duration::from_parts(0, 1000));
        assert_eq!(
            sealed.max_epoch,
            Duration::from_parts(0, 1000 + SEGMENT_THRESHOLD as u64)
        );
        assert_eq!(
            ledger.latest_stored_duration(),
            Some(Duration::from_parts(0, 1000 + SEGMENT_THRESHOLD as u64))
        );
    }

    /// A time range that misses whole segments skips them, and returns exactly the rows a
    /// full scan would.
    #[test]
    fn test_time_range_query_prunes_segments_but_returns_the_same_rows() {
        let mut ledger = make_pose_ledger();
        let n = SEGMENT_THRESHOLD + 1;
        // Two sealed segments, ns [0, n) and [n, 2n), and a tail at ns [2n, 2n + 3).
        for i in 0..2 * n + 3 {
            ledger
                .append(make_batch([i as f64, 0.0, 0.0], i as u64))
                .unwrap();
        }
        assert_eq!(
            (ledger.tables[0].segments.len(), ledger.tables[0].tail.len()),
            (2, 3)
        );

        let at = |ns: usize| j2000() + Duration::from_parts(0, ns as u64);
        let filter = SpatiotemporalFilter::new().with_time_range(at(n + 5), at(n + 9));
        assert_eq!(
            ledger.tables[0].batches_for(&filter).count(),
            1,
            "only the second segment overlaps"
        );

        let pruned = only(ledger.query(&filter, None).unwrap());
        let mut scanned = 0;
        for batch in ledger.all_batches() {
            scanned += filter_batch(batch, &filter).unwrap().num_rows();
        }
        assert_eq!(pruned.num_rows(), 5);
        assert_eq!(pruned.num_rows(), scanned);
        let streamed: usize = ledger
            .stream_query(&filter, None)
            .unwrap()
            .map(|(_, b)| b.unwrap().num_rows())
            .sum();
        assert_eq!(streamed, 5);
    }

    #[test]
    fn test_seal_preserves_row_count() {
        let mut ledger = make_pose_ledger();
        let n = SEGMENT_THRESHOLD + 1;
        for i in 0..n {
            ledger
                .append(make_batch([i as f64, 0.0, 0.0], i as u64))
                .unwrap();
        }
        let total: usize = ledger
            .stream_query(&SpatiotemporalFilter::new(), None)
            .unwrap()
            .filter_map(|(_, b)| b.ok())
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(total, n);
    }

    #[test]
    fn test_no_seal_below_threshold() {
        let mut ledger = make_pose_ledger();
        for i in 0..SEGMENT_THRESHOLD {
            ledger
                .append(make_batch([i as f64, 0.0, 0.0], i as u64))
                .unwrap();
        }
        assert_eq!(ledger.len(), SEGMENT_THRESHOLD);
    }

    /// Both transports, because they are separate entry points: the byte form is what the
    /// server hands to an object store, and the directory form streams each file to disk.
    #[test]
    fn test_save_and_load_ipc_round_trips_through_both_transports() {
        let mut ledger = make_pose_ledger();
        ledger.append(make_batch([1.0, 2.0, 3.0], 0)).unwrap();
        ledger.append(make_batch([4.0, 5.0, 6.0], 1000)).unwrap();

        let dir = std::env::temp_dir().join("soloc_ledger_test");
        ledger.save_ipc(&dir).unwrap();

        for loaded in [round_trip(&ledger), Ledger::load_ipc(&dir).unwrap()] {
            // Each stored batch is saved as its own IPC batch, so both come back.
            assert_eq!(loaded.len(), 2);
            let total_rows: usize = loaded.all_batches().map(|b| b.num_rows()).sum();
            assert_eq!(total_rows, 2);
        }

        remove_saved_ledger(&dir);
    }

    /// A ledger of sealed segments plus a tail saves as many IPC batches and reloads to the
    /// same batches, in the same order.
    #[test]
    fn test_multi_batch_ipc_round_trip_keeps_batches_and_order() {
        let mut ledger = make_pose_ledger();
        for i in 0..2 * (SEGMENT_THRESHOLD + 1) + 3 {
            ledger
                .append(make_batch([i as f64, 0.0, 0.0], i as u64))
                .unwrap();
        }
        let loaded = round_trip(&ledger);

        assert_eq!(loaded.len(), ledger.len());
        let before: Vec<&RecordBatch> = ledger.all_batches().collect();
        let after: Vec<&RecordBatch> = loaded.all_batches().collect();
        assert_eq!(before, after);
        assert_eq!(loaded.resident_bytes(), held_bytes(&loaded));
    }

    /// Saving after a seal keeps an entity ledger whole: the reloaded ledger has the same
    /// current state, and resolves the same entity chain at the same epochs.
    #[test]
    fn test_save_after_a_seal_round_trips_entity_data() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let (base, rover) = (demo("base"), demo("rover"));
        let ident = [1.0, 0.0, 0.0, 0.0];

        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(base, earth, [10.0, 0.0, 0.0], ident, 0))
            .unwrap();
        for i in 1..=SEGMENT_THRESHOLD + 5 {
            ledger
                .append(make_entity_batch(
                    rover,
                    base,
                    [i as f64, 0.0, 0.0],
                    ident,
                    i as u64,
                ))
                .unwrap();
        }
        assert_eq!(ledger.tables[0].segments.len(), 1, "a seal has happened");

        let loaded = round_trip(&ledger);

        let sorted = |l: &Ledger| {
            let state = only(l.current_state(None, Some(j2000()), None).unwrap());
            let ids = state.column_by_name("id").unwrap();
            let order = arrow::compute::sort_to_indices(ids, None, None).unwrap();
            arrow::compute::take_record_batch(&state, &order).unwrap()
        };
        assert_eq!(sorted(&loaded), sorted(&ledger));

        // ns 0 predates the rover's first row, so both must agree it does not resolve.
        assert!(ledger.resolve_to_root(rover, j2000()).is_err());
        for ns in [0, 1, 30, SEGMENT_THRESHOLD as u64 + 5] {
            let at = j2000() + Duration::from_parts(0, ns);
            let before = ledger.resolve_to_root(rover, at);
            let after = loaded.resolve_to_root(rover, at);
            assert_eq!(before, after, "at ns {ns}");
        }
        let latest = j2000() + Duration::from_parts(0, SEGMENT_THRESHOLD as u64 + 5);
        let ResolvedFrame { iso_km: iso, .. } = loaded.resolve_to_root(rover, latest).unwrap();
        assert_eq!(iso.translation.x, 10.0 + (SEGMENT_THRESHOLD + 5) as f64);
    }

    // -----------------------------------------------------------------------
    // memory limit and eviction
    // -----------------------------------------------------------------------

    /// One entity batch holding a row per `(entity, frame, x_km)`, all at epoch `ns`.
    fn entity_rows(rows: &[(PrescribedId, PrescribedId, f64)], ns: u64) -> RecordBatch {
        use crate::schemas::entity::EntityBuilder;
        let mut b = EntityBuilder::new(rows.len());
        for &(id, frame, x) in rows {
            b.append_entity(
                id,
                frame,
                LengthUnit::km,
                TimeScaleCode::TAI,
                test_source(),
                EstimateType::MEASURED,
                [x, 0.0, 0.0],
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

    fn at_ns(ns: u64) -> Epoch {
        j2000() + Duration::from_parts(0, ns)
    }

    /// The bytes a full unsealed tail of `batch(t)` appends occupies, so a test can set a
    /// limit that the tail alone never exceeds.
    fn full_tail_bytes(batch: impl Fn(u64) -> RecordBatch) -> usize {
        let mut probe = make_entity_ledger();
        for t in 0..SEGMENT_THRESHOLD as u64 {
            probe.append(batch(t)).unwrap();
        }
        probe.resident_bytes()
    }

    fn row_count(ledger: &Ledger) -> usize {
        ledger.all_batches().map(|b| b.num_rows()).sum()
    }

    /// A batch decoded from IPC (or Flight) keeps every array in one message body. Each
    /// allocation must count once, or a reloaded ledger reports many times its real size
    /// and the memory limit evicts far too much.
    #[test]
    fn test_resident_bytes_count_a_shared_ipc_allocation_once() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let mut ledger = make_entity_ledger();
        for t in 0..200 {
            ledger
                .append(entity_rows(&[(demo("bot"), earth, 1.0)], t))
                .unwrap();
        }
        let files = ledger.to_ipc_files().unwrap();
        let bytes: usize = files.iter().map(|(_, file)| file.len()).sum();
        let loaded = Ledger::from_ipc_files(&files).unwrap();
        assert!(
            loaded.resident_bytes() <= 2 * bytes,
            "{} resident for {bytes} bytes of files",
            loaded.resident_bytes()
        );
    }

    /// One batch holding `bot`'s track for epochs `0..n` ns, one row each, x = epoch: the
    /// shape of a file saved before segments existed.
    fn timeline(n: u64) -> RecordBatch {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let steps: Vec<RecordBatch> = (0..n)
            .map(|t| entity_rows(&[(demo("bot"), earth, t as f64)], t))
            .collect();
        arrow::compute::concat_batches(&steps[0].schema(), &steps).unwrap()
    }

    /// An oversized batch splits into copied chunks: they reassemble the original rows in
    /// order, each is within the cap, and none shares an allocation with the original, so
    /// evicting one frees its memory.
    #[test]
    fn test_split_oversized_copies_chunks_within_the_cap() {
        let batch = timeline(1000);
        let cap = allocated_bytes(&batch) / 4;
        let chunks = split_oversized(&batch, cap).unwrap();

        assert!(chunks.len() >= 4, "{} chunks", chunks.len());
        let rejoined =
            arrow::compute::concat_batches(&batch.schema(), chunks.iter().map(|c| &c.batch))
                .unwrap();
        assert_eq!(rejoined, batch);
        let original = allocations(&batch);
        for chunk in &chunks {
            // Each buffer is padded to 64 bytes, so a chunk may exceed its share by that much.
            let padding = 64 * allocations(&chunk.batch).len();
            assert!(chunk.bytes <= cap + padding, "{} > {cap}", chunk.bytes);
            assert!(
                allocations(&chunk.batch)
                    .keys()
                    .all(|p| !original.contains_key(p))
            );
        }
    }

    /// A batch within the cap comes back as it is, with no copy.
    #[test]
    fn test_split_oversized_keeps_a_batch_within_the_cap() {
        let batch = timeline(10);
        let chunks = split_oversized(&batch, allocated_bytes(&batch)).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(allocations(&chunks[0].batch), allocations(&batch));
    }

    /// A ledger loaded from a single-batch file holds one big segment. Setting a limit splits
    /// it to the segment target first, so eviction keeps a recent window rather than dropping
    /// the whole segment and leaving only pinned rows.
    #[test]
    fn test_memory_limit_splits_a_loaded_single_batch_segment() {
        let mut source = make_entity_ledger();
        source.append(timeline(1000)).unwrap();
        let mut ledger = round_trip(&source);
        assert_eq!(ledger.tables[0].segments.len(), 1);

        let limit = ledger.resident_bytes() / 2;
        ledger.set_memory_limit(Some(limit)).unwrap();

        assert!(ledger.resident_bytes() <= limit);
        let target = limit / SEGMENTS_PER_LIMIT;
        assert!(
            ledger.tables[0]
                .segments
                .iter()
                .all(|s| within_target(s.bytes, target))
        );
        let kept = row_count(&ledger);
        assert!(kept > 250, "only {kept} of 1000 rows kept");
        assert!(ledger.window_start().unwrap() > Duration::from_parts(0, 0));
    }

    /// Segments cut to size under a limit are not split again when the ledger is saved and
    /// reloaded under the same limit, though the reload measures them a few bytes larger.
    #[test]
    fn test_reload_under_the_same_limit_does_not_resplit() {
        let batch = timeline(1000);
        let limit = allocated_bytes(&batch) / 2;
        let mut ledger = make_entity_ledger();
        ledger.set_memory_limit(Some(limit)).unwrap();
        ledger.append(batch).unwrap();

        let mut loaded = round_trip(&ledger);
        loaded.set_memory_limit(Some(limit)).unwrap();
        assert_eq!(loaded.len(), ledger.len());
        assert_eq!(row_count(&loaded), row_count(&ledger));
    }

    /// One append larger than the segment target is split when it seals, so eviction can
    /// still keep part of it.
    #[test]
    fn test_memory_limit_splits_an_oversized_append() {
        let batch = timeline(1000);
        let limit = allocated_bytes(&batch) / 2;
        let mut ledger = make_entity_ledger();
        ledger.set_memory_limit(Some(limit)).unwrap();
        ledger.append(batch).unwrap();

        assert!(ledger.resident_bytes() <= limit);
        let kept = row_count(&ledger);
        assert!(kept > 250, "only {kept} of 1000 rows kept");
        assert!(kept < 1000, "nothing was evicted");
    }

    /// Over a long run, resident bytes never exceed the limit (which is above what the tail
    /// alone can hold), old rows are evicted, and every entity's latest row survives.
    #[test]
    fn test_memory_limit_bounds_resident_bytes() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let (a, b) = (demo("a"), demo("b"));
        let batch = |t: u64| entity_rows(&[(a, earth, t as f64), (b, earth, 0.0)], t);
        let limit = 4 * full_tail_bytes(batch);

        let mut ledger = make_entity_ledger();
        ledger.set_memory_limit(Some(limit)).unwrap();
        let steps = 20 * (SEGMENT_THRESHOLD as u64 + 1);
        for t in 0..steps {
            ledger.append(batch(t)).unwrap();
            assert!(
                ledger.resident_bytes() <= limit,
                "step {t}: {} > {limit}",
                ledger.resident_bytes()
            );
        }

        assert!(
            row_count(&ledger) < 2 * steps as usize,
            "nothing was evicted"
        );
        assert!(ledger.window_start().unwrap() > Duration::from_parts(0, 0));
        let state = only(ledger.current_state(None, Some(j2000()), None).unwrap());
        assert_eq!(state.num_rows(), 2);
        let ParentPose { iso_km: iso, .. } = ledger.resolve_frame_at(a, at_ns(steps)).unwrap();
        assert_eq!(iso.translation.x, (steps - 1) as f64);
    }

    /// An entity appended once, at t0, has its only row pinned when that row's segment is
    /// evicted. `current_state` still returns it, and a chain through it still resolves.
    #[test]
    fn test_static_entity_survives_eviction() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let (beacon, rover) = (demo("beacon"), demo("rover"));
        let batch = |t: u64| entity_rows(&[(rover, beacon, t as f64)], t);

        let mut ledger = make_entity_ledger();
        ledger
            .set_memory_limit(Some(2 * full_tail_bytes(batch)))
            .unwrap();
        ledger
            .append(entity_rows(&[(beacon, earth, 100.0)], 0))
            .unwrap();
        let steps = 10 * (SEGMENT_THRESHOLD as u64 + 1);
        for t in 1..=steps {
            ledger.append(batch(t)).unwrap();
        }

        assert!(
            ledger.window_start().unwrap() > Duration::from_parts(0, 0),
            "the t0 segment must have been evicted"
        );
        let pinned = ledger.tables[0]
            .pinned
            .as_ref()
            .expect("the beacon row is pinned");
        assert_eq!(pinned.batch.num_rows(), 1);

        let state = only(ledger.current_state(None, Some(j2000()), None).unwrap());
        assert_eq!(state.num_rows(), 2, "beacon and rover");
        let ResolvedFrame {
            root, iso_km: iso, ..
        } = ledger.resolve_to_root(rover, at_ns(steps)).unwrap();
        assert_eq!(root, earth);
        assert_eq!(iso.translation.x, 100.0 + steps as f64);
    }

    /// After eviction, a save and reload keeps every entity's current parent and pose, and
    /// agrees on ancestry at every in-window epoch. The pre-window re-parent is trimmed from
    /// the topology log; the in-window one is kept.
    #[test]
    fn test_evict_save_reload_keeps_current_topology_and_poses() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let (beacon, rover, truck) = (demo("beacon"), demo("rover"), demo("truck"));
        let steps = 10 * (SEGMENT_THRESHOLD as u64 + 1);
        let (early_hop, late_hop) = (10, steps - 20);
        // rover: under Earth, then the beacon (pre-window), then the truck (in-window).
        let rover_parent = |t: u64| match t {
            t if t < early_hop => earth,
            t if t < late_hop => beacon,
            _ => truck,
        };
        let batch = |t: u64| {
            entity_rows(
                &[(rover, rover_parent(t), 1.0), (truck, earth, t as f64)],
                t,
            )
        };

        let mut ledger = make_entity_ledger();
        ledger
            .set_memory_limit(Some(2 * full_tail_bytes(batch)))
            .unwrap();
        ledger
            .append(entity_rows(&[(beacon, earth, 100.0)], 0))
            .unwrap();
        for t in 1..=steps {
            ledger.append(batch(t)).unwrap();
        }

        let window = ledger.window_start().unwrap();
        assert!(
            window > Duration::from_parts(0, early_hop)
                && window <= Duration::from_parts(0, late_hop)
        );
        // beacon@0, truck@1, rover@1 (Earth) trimmed, rover@early (beacon) in force, rover@late.
        assert_eq!(ledger.export_topology().unwrap().num_rows(), 4);

        let loaded = round_trip(&ledger);
        let future = at_ns(steps + 1000);
        for id in [beacon, rover, truck] {
            assert_eq!(
                loaded.transform_tree.current_parent(id),
                ledger.transform_tree.current_parent(id)
            );
            assert_eq!(
                loaded.resolve_frame_at(id, future),
                ledger.resolve_frame_at(id, future)
            );
        }

        let first = window.to_parts().1;
        for ns in [first, first + 7, late_hop - 1, late_hop, steps] {
            let at = Duration::from_parts(0, ns);
            for id in [beacon, rover, truck] {
                assert_eq!(
                    loaded.transform_tree.ancestry_at(id, at),
                    ledger.transform_tree.ancestry_at(id, at),
                    "ancestry of {id} at ns {ns}"
                );
            }
        }
    }

    /// A limit below what the tail alone holds evicts every sealed segment and then stops,
    /// keeping the tail and pinned rows rather than failing or looping.
    #[test]
    fn test_limit_below_the_tail_stops_without_losing_latest_rows() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let a = demo("a");
        let mut ledger = make_entity_ledger();
        ledger.set_memory_limit(Some(1)).unwrap();
        for t in 0..3 * (SEGMENT_THRESHOLD as u64 + 1) {
            ledger
                .append(entity_rows(&[(a, earth, t as f64)], t))
                .unwrap();
        }
        assert!(ledger.tables[0].segments.is_empty());
        assert!(ledger.resident_bytes() > 1);
        // Each of the three seals pinned `a`'s latest row; the two superseded ones are gone.
        let pinned = ledger.tables[0].pinned.as_ref().unwrap();
        assert_eq!(pinned.batch.num_rows(), 1);
        assert_eq!(
            pinned.max_epoch,
            Duration::from_parts(0, 3 * (SEGMENT_THRESHOLD as u64 + 1) - 1)
        );
        assert_eq!(
            only(ledger.current_state(None, Some(j2000()), None).unwrap()).num_rows(),
            1
        );
    }

    // -----------------------------------------------------------------------
    // saved ledger layout
    // -----------------------------------------------------------------------

    /// A ledger with no tables, and a table with no rows, both save and load back: a saved
    /// ledger is also how a schema is distributed.
    #[test]
    fn test_empty_ledgers_and_empty_tables_round_trip() {
        assert_eq!(round_trip(&Ledger::new()).table_names().count(), 0);

        let loaded = round_trip(&make_pose_ledger());
        assert!(loaded.is_empty());
        assert_eq!(loaded.schema("poses"), Some(&pose_schema()));
    }

    /// Load reads only the tables the manifest names, and a named file that is missing fails
    /// naming it.
    #[test]
    fn test_load_reads_only_what_the_manifest_names() {
        let mut ledger = make_pose_ledger();
        ledger.append(make_batch([1.0, 2.0, 3.0], 0)).unwrap();
        let dir = std::env::temp_dir().join("soloc_manifest_test");
        ledger.save_ipc(&dir).unwrap();

        let (manifest, poses) = (dir.join(MANIFEST_FILE), dir.join("tables/poses.arrow"));
        let files = Ledger::manifest_files(&std::fs::read(&manifest).unwrap()).unwrap();
        assert_eq!(files, ["tables/poses.arrow"]);

        std::fs::copy(&poses, dir.join("tables/stray.arrow")).unwrap();
        let loaded = Ledger::load_ipc(&dir).unwrap();
        assert_eq!(loaded.table_names().collect::<Vec<_>>(), ["poses"]);

        std::fs::remove_file(&poses).unwrap();
        let err = Ledger::load_ipc(&dir).unwrap_err();
        assert!(err.contains("poses.arrow"), "{err}");
        remove_saved_ledger(&dir);
    }

    #[test]
    fn test_from_ipc_files_names_a_missing_table_file() {
        let files = make_two_table_ledger().to_ipc_files().unwrap();
        let without: Vec<_> = (files.into_iter())
            .filter(|(f, _)| f != "tables/temperatures.arrow")
            .collect();
        let err = Ledger::from_ipc_files(&without).unwrap_err();
        assert!(err.contains("tables/temperatures.arrow"), "{err}");
    }

    #[test]
    fn test_new_rejects_missing_sts_column() {
        // A schema with no "spacetimestamp" column must be rejected.
        use arrow::datatypes::{DataType, Field, Schema};
        let schema = Arc::new(Schema::new(vec![Field::new(
            "other_col",
            DataType::Utf8,
            false,
        )]));
        let err = add_table_err(&schema);
        assert!(err.contains("spacetimestamp"), "got: {err}");
    }

    #[test]
    fn test_new_rejects_non_struct_sts_column() {
        use arrow::datatypes::{DataType, Field, Schema};
        let schema = Arc::new(Schema::new(vec![Field::new(
            "spacetimestamp",
            DataType::Utf8,
            false,
        )]));
        let err = add_table_err(&schema);
        assert!(err.contains("Struct"), "got: {err}");
    }

    #[test]
    fn test_new_rejects_missing_id_column() {
        let schema = Arc::new(Schema::new(vec![sts_field()]));
        let err = add_table_err(&schema);
        assert!(err.contains("'id'"), "got: {err}");
    }

    #[test]
    fn test_new_rejects_wrong_sts_field_type() {
        // Build a spacetimestamp struct where `duration_ns` is Int32 instead of UInt64.
        // validate_schema must catch the type mismatch before any runtime downcast panic.
        use spacetimestamp::schema::sts_schema;
        let sts_ref = sts_schema();
        let mut fields: Vec<Field> = sts_ref.fields().iter().map(|f| (**f).clone()).collect();
        let ns_idx = fields
            .iter()
            .position(|f| f.name() == "duration_ns")
            .unwrap();
        fields[ns_idx] = Field::new("duration_ns", DataType::Int32, false);
        let broken_sts = DataType::Struct(Fields::from(fields));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "spacetimestamp",
            broken_sts,
            false,
        )]));
        let err = add_table_err(&schema);
        assert!(
            err.contains("duration_ns"),
            "error should name the bad field: {err}"
        );
        assert!(
            err.contains("UInt64"),
            "error should name the expected type: {err}"
        );
    }

    #[test]
    fn test_new_rejects_missing_sts_field() {
        // Build a struct that is missing the `position` field entirely.
        use spacetimestamp::schema::sts_schema;
        let sts_ref = sts_schema();
        let fields: Vec<Field> = sts_ref
            .fields()
            .iter()
            .filter(|f| f.name() != "position")
            .map(|f| (**f).clone())
            .collect();
        let broken_sts = DataType::Struct(Fields::from(fields));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "spacetimestamp",
            broken_sts,
            false,
        )]));
        let err = add_table_err(&schema);
        assert!(
            err.contains("position"),
            "error should name the missing field: {err}"
        );
    }

    // -----------------------------------------------------------------------
    // entity frame chain resolution
    // -----------------------------------------------------------------------

    fn make_entity_batch(
        entity_id: PrescribedId,
        frame_id: PrescribedId,
        pos: [f64; 3],
        quat: [f64; 4],
        ns: u64,
    ) -> RecordBatch {
        use crate::schemas::entity::EntityBuilder;
        let mut b = EntityBuilder::new(1);
        b.append_entity(
            entity_id,
            frame_id,
            LengthUnit::km,
            TimeScaleCode::TAI,
            test_source(),
            EstimateType::MEASURED,
            pos,
            quat,
            0,
            ns,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        b.flush()
    }

    /// `batch` with an empty `ARROW:extension:metadata` added to each spacetimestamp field
    /// that lacks one, the way pyarrow writes `arrow.uuid` fields.
    fn with_pyarrow_metadata(batch: RecordBatch) -> RecordBatch {
        let idx = batch.schema().index_of(STS_COLUMN).unwrap();
        let sts = batch
            .column(idx)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let fields: Fields = sts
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
        let sts =
            StructArray::try_new(fields, sts.columns().to_vec(), sts.nulls().cloned()).unwrap();
        let mut schema_fields = batch.schema().fields().to_vec();
        schema_fields[idx] = Arc::new(
            schema_fields[idx]
                .as_ref()
                .clone()
                .with_data_type(sts.data_type().clone()),
        );
        let mut columns = batch.columns().to_vec();
        columns[idx] = Arc::new(sts);
        RecordBatch::try_new(Arc::new(Schema::new(schema_fields)), columns).unwrap()
    }

    /// A batch differing from the ledger schema only in field metadata is stored under the
    /// ledger schema, so the concats in `current_state` and `save_ipc` still succeed.
    #[test]
    fn test_append_relabels_a_metadata_only_schema_difference() {
        let mut ledger = make_entity_ledger();
        let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
        let identity = [1.0, 0.0, 0.0, 0.0];
        ledger
            .append(make_entity_batch(
                demo("a"),
                earth,
                [1.0, 0.0, 0.0],
                identity,
                0,
            ))
            .unwrap();
        ledger
            .append(with_pyarrow_metadata(make_entity_batch(
                demo("b"),
                earth,
                [2.0, 0.0, 0.0],
                identity,
                0,
            )))
            .unwrap();

        assert_eq!(
            only(ledger.current_state(None, None, None).unwrap()).num_rows(),
            2
        );
        ledger.to_ipc_files().unwrap();
    }

    /// Any difference beyond metadata is rejected at append, not left to fail a later concat.
    #[test]
    fn test_append_rejects_a_batch_of_another_schema() {
        let mut ledger = make_entity_ledger();
        let err = ledger.append(make_batch([0.0, 0.0, 0.0], 0)).unwrap_err();
        assert!(
            err.contains("matches no table") && err.contains("entities"),
            "{err}"
        );
        assert!(ledger.is_empty());
    }

    // -----------------------------------------------------------------------
    // multiple tables
    // -----------------------------------------------------------------------

    /// A temperature batch for `sensor`, `x_km` along `parent`'s x axis: one row per
    /// `(ns, temperature_k)`.
    fn temperature_rows(
        sensor: PrescribedId,
        parent: PrescribedId,
        x_km: f64,
        readings: &[(u64, f64)],
    ) -> RecordBatch {
        let mut sts = SpaceTimestampBuilder::new(readings.len());
        for &(ns, _) in readings {
            sts.append_spacetimestamp(
                parent,
                LengthUnit::km,
                TimeScaleCode::TAI,
                test_source(),
                EstimateType::MEASURED,
                [x_km, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
                ns,
                None,
                None,
            );
        }
        let ids = FixedSizeBinaryArray::try_from_iter(readings.iter().map(|_| sensor.as_bytes()))
            .unwrap();
        let temps = arrow::array::Float64Array::from_iter_values(readings.iter().map(|r| r.1));
        RecordBatch::try_new(
            temperature_schema(),
            vec![
                Arc::new(ids),
                Arc::new(sts.finish_as_struct()),
                Arc::new(temps),
            ],
        )
        .unwrap()
    }

    /// Tables `entities` (facility on Earth, robot 10 km along it) and `temperatures` (a
    /// sensor 2 km along the robot, reading 290 K at 0 ns and 291 K at 100 ns).
    fn make_two_table_ledger() -> Ledger {
        let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
        let mut ledger = make_entity_ledger();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        ledger
            .append(entity_rows(
                &[
                    (demo("facility"), earth, 0.0),
                    (demo("robot"), demo("facility"), 10.0),
                ],
                0,
            ))
            .unwrap();
        ledger
            .append(temperature_rows(
                demo("thermo"),
                demo("robot"),
                2.0,
                &[(0, 290.0), (100, 291.0)],
            ))
            .unwrap();
        ledger
    }

    /// `(table, rows)` for each entry of a per-table result.
    fn row_counts(found: &[(String, RecordBatch)]) -> Vec<(&str, usize)> {
        found
            .iter()
            .map(|(name, batch)| (name.as_str(), batch.num_rows()))
            .collect()
    }

    /// Batches route by shape; queries and `current_state` answer per table, in table order.
    #[test]
    fn test_tables_route_and_answer_per_table() {
        let ledger = make_two_table_ledger();
        let all = SpatiotemporalFilter::new();
        assert_eq!(
            ledger.table_names().collect::<Vec<_>>(),
            ["entities", "temperatures"]
        );
        assert_eq!(ledger.schema("temperatures"), Some(&temperature_schema()));
        assert_eq!(ledger.schema("nope"), None);

        let found = ledger.query(&all, None).unwrap();
        assert_eq!(row_counts(&found), [("entities", 2), ("temperatures", 2)]);
        let found = ledger.query(&all, Some(&["temperatures"])).unwrap();
        assert_eq!(row_counts(&found), [("temperatures", 2)]);

        let streamed: Vec<&str> = ledger
            .stream_query(&all, None)
            .unwrap()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(streamed, ["entities", "temperatures"]);

        let state = ledger.current_state(None, None, None).unwrap();
        assert_eq!(row_counts(&state), [("entities", 2), ("temperatures", 1)]);
        let temps = state[1].1.column_by_name("temperature_k").unwrap();
        let temps = temps
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(temps.value(0), 291.0, "the latest reading");

        // Asking for the sensor alone reads only the table that owns it.
        let state = ledger
            .current_state(Some(&[demo("thermo")]), None, None)
            .unwrap();
        assert_eq!(row_counts(&state), [("temperatures", 1)]);
    }

    /// A sensor in one table resolves through entities in another: one topology.
    #[test]
    fn test_a_frame_chain_crosses_tables() {
        let ledger = make_two_table_ledger();
        let reading = temperature_rows(demo("thermo"), demo("robot"), 2.0, &[(100, 291.0)]);
        let result = transform_to(&ledger, &reading, demo("facility")).unwrap();
        assert_eq!(output_x(&result, 0), 12.0);
        let pose = ledger.resolve_frame_at(demo("thermo"), at_ns(50)).unwrap();
        assert_eq!(pose.parent, demo("robot"));
    }

    /// An entity lives in one table: rows for it in another schema reject the whole batch.
    #[test]
    fn test_an_entity_lives_in_one_table() {
        let mut ledger = make_two_table_ledger();
        let (batches, rows) = (ledger.len(), row_count(&ledger));
        let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
        let err = ledger
            .append(entity_rows(
                &[(demo("rover"), earth, 1.0), (demo("thermo"), earth, 1.0)],
                200,
            ))
            .unwrap_err();
        assert!(
            err.contains("'temperatures'") && err.contains("'entities'"),
            "{err}"
        );
        assert_eq!((ledger.len(), row_count(&ledger)), (batches, rows));
        assert!(
            !ledger.contains_entity(demo("rover")),
            "nothing was ingested"
        );
    }

    /// An ownership error names the first few conflicting entities and counts the rest.
    #[test]
    fn test_ownership_error_names_five_and_counts_the_rest() {
        let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
        let mut ledger = make_entity_ledger();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        let sensors: Vec<PrescribedId> = (0..7).map(|i| demo(&format!("thermo_{i}"))).collect();
        for &sensor in &sensors {
            ledger
                .append(temperature_rows(sensor, earth, 0.0, &[(0, 290.0)]))
                .unwrap();
        }
        let rows: Vec<_> = sensors.iter().map(|&s| (s, earth, 1.0)).collect();
        let err = ledger.append(entity_rows(&rows, 100)).unwrap_err();
        assert!(err.contains("7 in this batch"), "{err}");
        assert_eq!(err.matches("(table 'temperatures')").count(), 5, "{err}");
        assert!(err.ends_with("and 2 more"), "{err}");
    }

    /// An unknown table name is an error naming it, never an empty answer.
    #[test]
    fn test_an_unknown_table_name_is_an_error() {
        let ledger = make_two_table_ledger();
        let all = SpatiotemporalFilter::new();
        let err = ledger.query(&all, Some(&["nope"])).unwrap_err();
        assert!(
            err.contains("'nope'") && err.contains("temperatures"),
            "{err}"
        );
        assert!(ledger.stream_query(&all, Some(&["nope"])).is_err());
        assert!(ledger.current_state(None, None, Some(&["nope"])).is_err());
    }

    /// Names are checked; an identical re-add is a no-op; a clash by name or shape errors.
    #[test]
    fn test_add_table_rules() {
        let mut ledger = make_two_table_ledger();
        for bad in ["", "Temperatures", "a-b", "a b"] {
            let err = ledger.add_table(bad, &pose_schema()).unwrap_err();
            assert!(err.contains("lowercase"), "{bad:?}: {err}");
        }
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        assert_eq!(ledger.table_names().count(), 2, "re-adding is a no-op");

        let err = ledger
            .add_table("temperatures", &pose_schema())
            .unwrap_err();
        assert!(err.contains("another schema"), "{err}");
        let err = ledger
            .add_table("probes", &temperature_schema())
            .unwrap_err();
        assert!(err.contains("'temperatures'"), "{err}");
    }

    /// Eviction takes the oldest sealed segment of any table, and pins its latest rows there.
    #[test]
    fn test_eviction_takes_the_oldest_segment_across_tables() {
        let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
        let mut ledger = make_entity_ledger();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        // Temperatures seal first with older rows, entities later with newer ones.
        for t in 0..=SEGMENT_THRESHOLD as u64 {
            ledger
                .append(temperature_rows(demo("thermo"), earth, 0.0, &[(t, 290.0)]))
                .unwrap();
        }
        for t in 1000..=1000 + SEGMENT_THRESHOLD as u64 {
            ledger
                .append(entity_rows(&[(demo("bot"), earth, 1.0)], t))
                .unwrap();
        }
        let sealed =
            |l: &Ledger| -> Vec<usize> { l.tables.iter().map(|t| t.segments.len()).collect() };
        assert_eq!(sealed(&ledger), [1, 1]);

        assert!(ledger.evict_oldest_segment().unwrap());
        assert_eq!(sealed(&ledger), [1, 0], "the temperatures segment is older");
        assert_eq!(
            ledger.tables[1].pinned.as_ref().unwrap().batch.num_rows(),
            1
        );
        assert!(ledger.evict_oldest_segment().unwrap());
        assert_eq!(sealed(&ledger), [0, 0]);
        assert!(!ledger.evict_oldest_segment().unwrap());
    }

    /// Every table saves and loads back, in creation order, with the same rows and owners.
    #[test]
    fn test_tables_round_trip_in_creation_order() {
        let ledger = make_two_table_ledger();
        let dir = std::env::temp_dir().join("soloc_two_tables");
        ledger.save_ipc(&dir).unwrap();

        for mut loaded in [round_trip(&ledger), Ledger::load_ipc(&dir).unwrap()] {
            assert_eq!(
                loaded.table_names().collect::<Vec<_>>(),
                ["entities", "temperatures"]
            );
            assert_eq!(loaded.schema("temperatures"), Some(&temperature_schema()));
            assert_eq!(
                loaded.current_state(None, None, None).unwrap(),
                ledger.current_state(None, None, None).unwrap()
            );
            let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
            let clash = loaded.append(entity_rows(&[(demo("thermo"), earth, 1.0)], 200));
            assert!(clash.is_err(), "ownership survives the reload");
        }
        remove_saved_ledger(&dir);
    }

    // -----------------------------------------------------------------------
    // merge
    // -----------------------------------------------------------------------

    /// Merging adds the tables the target lacks, with their rows and names.
    #[test]
    fn test_merge_adds_tables_rows_and_names() {
        let mut shared = make_two_table_ledger();
        shared
            .register_name(demo("thermo"), "demo", "thermo")
            .unwrap();
        let mut ledger = make_entity_ledger();

        ledger.merge(&shared).unwrap();
        assert_eq!(
            ledger.table_names().collect::<Vec<_>>(),
            ["entities", "temperatures"]
        );
        assert_eq!(row_count(&ledger), row_count(&shared));
        assert_eq!(
            ledger.current_state(None, None, None).unwrap(),
            shared.current_state(None, None, None).unwrap()
        );
        assert_eq!(
            ledger.names().name_of(&demo("thermo")),
            Some(("demo", "thermo"))
        );
    }

    /// Merging a ledger again stores its rows again, but names and the latest state stay.
    #[test]
    fn test_merging_twice_appends_rows_but_keeps_state_and_names() {
        let mut shared = make_two_table_ledger();
        shared
            .register_name(demo("thermo"), "demo", "thermo")
            .unwrap();
        let mut ledger = Ledger::new();
        ledger.merge(&shared).unwrap();
        let state = ledger.current_state(None, None, None).unwrap();

        ledger.merge(&shared).unwrap();
        assert_eq!(row_count(&ledger), 2 * row_count(&shared));
        assert_eq!(ledger.current_state(None, None, None).unwrap(), state);
        assert_eq!(ledger.names().len(), 1);
    }

    /// A merge that would put an entity in a second table, or clash with a table, changes
    /// nothing.
    #[test]
    fn test_merge_checks_owners_and_tables_before_changing_anything() {
        let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
        let mut ledger = make_two_table_ledger();
        let (batches, rows) = (ledger.len(), row_count(&ledger));

        let mut other = make_entity_ledger();
        other
            .append(entity_rows(&[(demo("thermo"), earth, 1.0)], 200))
            .unwrap();
        let err = ledger.merge(&other).unwrap_err();
        assert!(
            err.contains(&demo("thermo").to_hyphenated()) && err.contains("'temperatures'"),
            "{err}"
        );

        let mut other = Ledger::new();
        other.add_table("temperatures", &pose_schema()).unwrap();
        let err = ledger.merge(&other).unwrap_err();
        assert!(err.contains("another schema"), "{err}");

        assert_eq!((ledger.len(), row_count(&ledger)), (batches, rows));
        assert_eq!(ledger.table_names().count(), 2);
    }

    /// Rows per table, in table order.
    fn table_rows(ledger: &Ledger) -> Vec<usize> {
        (ledger.tables.iter())
            .map(|t| t.all_batches().map(|b| b.num_rows()).sum())
            .collect()
    }

    /// Time and spatial filters apply in every table; a table with no match is left out.
    #[test]
    fn test_filtered_queries_across_tables() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let mut ledger = make_entity_ledger();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        for t in 0..10u64 {
            ledger
                .append(entity_rows(&[(demo("bot"), earth, t as f64)], t))
                .unwrap();
            ledger
                .append(temperature_rows(
                    demo("thermo"),
                    earth,
                    100.0 + t as f64,
                    &[(t, 290.0)],
                ))
                .unwrap();
        }

        let window = SpatiotemporalFilter::new().with_time_range(at_ns(3), at_ns(5));
        let found = ledger.query(&window, None).unwrap();
        assert_eq!(row_counts(&found), [("entities", 3), ("temperatures", 3)]);

        let near = SpatiotemporalFilter::new().with_spatial([0.0, 0.0, 0.0], 4.5);
        let found = ledger.query(&near, None).unwrap();
        assert_eq!(
            row_counts(&found),
            [("entities", 5)],
            "no reading is that close"
        );
    }

    /// Under a memory limit, appends to two tables evict from both, oldest first, and each
    /// table keeps its entities' latest rows.
    #[test]
    fn test_memory_limit_evicts_across_tables_through_appends() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let entity = |t: u64| entity_rows(&[(demo("bot"), earth, t as f64)], t);
        // Room for both unsealed tails, which are never evicted.
        let limit = 8 * full_tail_bytes(entity);

        let mut ledger = make_entity_ledger();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        ledger.set_memory_limit(Some(limit)).unwrap();
        let steps = 20 * (SEGMENT_THRESHOLD as u64 + 1);
        for t in 0..steps {
            ledger.append(entity(t)).unwrap();
            ledger
                .append(temperature_rows(
                    demo("thermo"),
                    earth,
                    0.0,
                    &[(t, t as f64)],
                ))
                .unwrap();
            assert!(ledger.resident_bytes() <= limit, "step {t}");
        }

        let rows = table_rows(&ledger);
        assert!(
            rows.iter().all(|&r| r < steps as usize),
            "both evicted: {rows:?}"
        );
        let state = ledger.current_state(None, Some(j2000()), None).unwrap();
        assert_eq!(row_counts(&state), [("entities", 1), ("temperatures", 1)]);
        let latest = (state[1].1.column_by_name("temperature_k").unwrap().as_any())
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap()
            .value(0);
        assert_eq!(latest, (steps - 1) as f64);
        assert_eq!(x_at(&ledger, demo("bot"), steps), Some((steps - 1) as f64));
    }

    /// The default `current_state` cutoff is ledger-wide: an hour before the newest row in
    /// any table, so a table that stopped reporting drops out until `not_before` reaches back.
    #[test]
    fn test_the_default_cutoff_is_ledger_wide() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let two_hours = 2 * CURRENT_STATE_WINDOW_NS;
        let mut ledger = make_entity_ledger();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
        ledger
            .append(temperature_rows(demo("thermo"), earth, 0.0, &[(0, 290.0)]))
            .unwrap();
        ledger
            .append(entity_rows(&[(demo("bot"), earth, 1.0)], two_hours))
            .unwrap();

        let state = ledger.current_state(None, None, None).unwrap();
        assert_eq!(row_counts(&state), [("entities", 1)]);
        let state = ledger.current_state(None, Some(j2000()), None).unwrap();
        assert_eq!(row_counts(&state), [("entities", 1), ("temperatures", 1)]);
    }

    /// Nested field names count, which `DataType::equals_datatype` alone would ignore.
    #[test]
    fn test_same_but_metadata_distinguishes_swapped_nested_names() {
        let strukt = |a: &str, b: &str| {
            Field::new(
                "s",
                DataType::Struct(
                    vec![
                        Field::new(a, DataType::Int8, false),
                        Field::new(b, DataType::Int8, false),
                    ]
                    .into(),
                ),
                false,
            )
        };
        let (xy, yx) = (strukt("x", "y"), strukt("y", "x"));
        assert!(xy.data_type().equals_datatype(yx.data_type()));
        assert!(!same_but_metadata(&xy, &yx));
        assert!(same_but_metadata(&xy, &xy));
    }

    #[test]
    fn test_resolve_to_root_single_hop() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("truck_A"),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                [100.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("robot_truck"),
                demo("truck_A"),
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();

        let ResolvedFrame {
            root, iso_km: iso, ..
        } = ledger
            .resolve_to_root(demo("robot_truck"), j2000())
            .unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );

        let origin = nalgebra::Point3::new(0.0, 0.0, 0.0);
        let result = iso.transform_point(&origin);
        assert!(
            (result.x - 101.0).abs() < 1e-9,
            "expected x≈101, got {}",
            result.x
        );
        assert!(result.y.abs() < 1e-9);
        assert!(result.z.abs() < 1e-9);
    }

    #[test]
    fn test_resolve_to_root_two_hop() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("facility"),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                [50.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("robot"),
                demo("facility"),
                [5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();

        let ResolvedFrame {
            root, iso_km: iso, ..
        } = ledger.resolve_to_root(demo("robot"), j2000()).unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );

        let origin = nalgebra::Point3::new(0.0, 0.0, 0.0);
        let result = iso.transform_point(&origin);
        assert!(
            (result.x - 55.0).abs() < 1e-9,
            "expected x≈55, got {}",
            result.x
        );
    }

    #[test]
    fn test_resolve_to_root_unknown_entity_errors() {
        let ledger = make_entity_ledger();
        let epoch = j2000();
        let err = ledger.resolve_to_root(demo("ghost"), epoch).unwrap_err();
        assert!(
            err.contains(&demo("ghost").to_hyphenated()),
            "error should name the missing entity: {err}"
        );
    }

    /// Cycles are now rejected at append time by the transform tree, rather than being
    /// stored and only discovered later when someone tried to resolve a chain through them.
    #[test]
    fn test_append_rejects_cycle() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("A"),
                demo("B"),
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();

        let err = ledger
            .append(make_entity_batch(
                demo("B"),
                demo("A"),
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap_err();
        assert!(
            err.to_lowercase().contains("cycle"),
            "expected cycle error: {err}"
        );

        // The rejected batch must leave no trace: neither the rows nor the pose cache
        // entry it would have created.
        assert_eq!(ledger.len(), 1, "rejected batch must not be stored");
        assert!(
            ledger.resolve_frame_at(demo("B"), j2000()).is_none(),
            "rejected batch must not populate the pose cache"
        );
    }

    /// A parent frame that names nothing real would leave the child dangling off nothing.
    #[test]
    fn test_append_rejects_typo_and_abstract_frames() {
        let err = PrescribedId::astronomical_from_name("IAU_MRAS").unwrap_err();
        assert!(
            err.contains("IAU_MRAS"),
            "mint should name the offending frame: {err}"
        );

        let mut ledger = make_entity_ledger();
        let provenance = PrescribedId::abstract_source("demo", "rover-log").unwrap();
        let err = ledger
            .append(make_entity_batch(
                demo("rover"),
                provenance,
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap_err();
        assert!(
            err.contains(&provenance.to_hyphenated()),
            "error should name the offending frame: {err}"
        );
        assert_eq!(ledger.len(), 0, "rejected batch must not be stored");
    }

    /// The predicate that decides whether `transform` needs a resolver at all. Getting it
    /// backwards is silent in both directions
    #[test]
    fn test_batch_references_entity_frames_reads_the_kind_nibble() {
        let astro_rooted = make_entity_batch(
            demo("rover"),
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
        );
        assert!(
            !batch_references_entity_frames(&astro_rooted),
            "an astronomical root needs no ledger resolution"
        );

        let entity_rooted = make_entity_batch(
            demo("sensor"),
            demo("rover"),
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
        );
        assert!(
            batch_references_entity_frames(&entity_rooted),
            "a frame naming another entity must be resolved through the ledger"
        );
    }

    /// Raw NAIF integer IDs are a legal parent and must survive the floating-frame check.
    #[test]
    fn test_append_accepts_naif_integer_parent() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("lander"),
                PrescribedId::astronomical_from_name("Mars").unwrap(),
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        assert_eq!(ledger.len(), 1);
    }

    // -----------------------------------------------------------------------
    // topology derivation, persistence, and federation tests
    // -----------------------------------------------------------------------

    /// Builds a ledger holding demo's `robot` → demo's `facility` → `IAU_EARTH`.
    fn make_two_hop_ledger() -> Ledger {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("facility"),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                [50.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("robot"),
                demo("facility"),
                [5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
    }

    /// Topology is derived data. A reloaded ledger has to
    /// rebuild it from the rows, or chain resolution silently stops working.
    #[test]
    fn test_ipc_round_trip_rebuilds_topology() {
        let ledger = make_two_hop_ledger();
        let reloaded = round_trip(&ledger);

        let ResolvedFrame {
            root, iso_km: iso, ..
        } = reloaded.resolve_to_root(demo("robot"), j2000()).unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );
        assert!((iso.translation.vector.x - 55.0).abs() < 1e-9);
    }

    /// A subset ships only the subset's ids
    #[test]
    fn test_current_state_subset_carries_only_the_requested_ids() {
        let mut ledger = make_entity_ledger();
        let mut b = crate::schemas::entity::EntityBuilder::new(3);
        for name in ["alpha", "bravo", "charlie"] {
            b.append_entity(
                demo(name),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                LengthUnit::km,
                TimeScaleCode::TAI,
                test_source(),
                EstimateType::MEASURED,
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
            );
        }
        ledger.append(b.flush()).unwrap();

        let subset = only(
            ledger
                .current_state(Some(&[demo("alpha")]), None, None)
                .unwrap(),
        );
        assert_eq!(subset.num_rows(), 1);

        let ids = id_column_of(subset.column_by_name("id").unwrap(), "id").unwrap();
        assert_eq!(
            ids.value_data().len(),
            16,
            "one row must ship 16 bytes of identity, not the source batch's whole vocabulary"
        );
        for withheld in ["bravo", "charlie"] {
            assert!(
                !ids.value_data()
                    .windows(16)
                    .any(|w| w == demo(withheld).as_bytes()),
                "{withheld}'s id must not appear in a subset that did not ask for it"
            );
        }
    }

    /// The load path's regression test for the key-collision bug in topology Pass A/C.
    #[test]
    fn test_merged_reload_does_not_re_emit_topology_events() {
        let mut ledger = make_entity_ledger();
        // robot starts under facility, then re-parents to IAU_EARTH: two events, in two
        // separate batches so the merge has something to concatenate.
        ledger
            .append(make_entity_batch(
                demo("robot"),
                demo("facility"),
                [5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("robot"),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                [6.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                1_000,
            ))
            .unwrap();
        assert_eq!(ledger.export_topology().unwrap().num_rows(), 2);

        let reloaded = round_trip(&ledger);

        assert_eq!(
            reloaded.export_topology().unwrap().num_rows(),
            2,
            "reloading a merged ledger must replay the same events, not invent a third"
        );
        assert_eq!(
            reloaded.transform_tree.current_parent(demo("robot")),
            Some(PrescribedId::astronomical_from_name("IAU_EARTH").unwrap())
        );
    }

    #[test]
    fn test_ipc_round_trip_preserves_pose_cache() {
        let ledger = make_two_hop_ledger();
        let before = ledger.resolve_frame_at(demo("robot"), j2000()).unwrap();

        let mut reloaded = round_trip(&ledger);

        let cached = reloaded
            .resolve_frame_at(demo("robot"), j2000())
            .expect("the reloaded pose cache should answer this");
        assert_eq!(cached.parent, before.parent);
        assert!(
            (cached.iso_km.translation.vector.x - before.iso_km.translation.vector.x).abs() < 1e-9
        );

        // Drop the cache and make the index answer instead: the fast path and the fallback
        // read the same columns, so they must not be able to disagree.
        reloaded.clear_pose_cache();
        let indexed = reloaded.resolve_frame_at(demo("robot"), j2000()).unwrap();
        assert_eq!(indexed.parent, cached.parent);
        assert!(
            (indexed.iso_km.translation.vector.x - cached.iso_km.translation.vector.x).abs() < 1e-9
        );
    }

    #[test]
    fn test_export_topology_shape() {
        let ledger = make_two_hop_ledger();
        let exported = ledger.export_topology().unwrap();

        assert_eq!(
            exported.schema(),
            spacetimestamp::topology::topology_schema()
        );
        // One edge per entity: facility→IAU_EARTH and robot→facility.
        assert_eq!(exported.num_rows(), 2);
    }

    /// A federated peer receiving an exported log gets the *structure* only — poses still
    /// have to arrive as ordinary rows.
    #[test]
    fn test_topology_export_merges_into_peer() {
        let exported = make_two_hop_ledger().export_topology().unwrap();

        let mut peer = make_entity_ledger();
        assert_eq!(peer.merge_topology(&exported).unwrap(), 2);

        let err = peer.resolve_to_root(demo("robot"), j2000()).unwrap_err();
        assert!(
            err.contains("not found in ledger"),
            "expected a missing-pose error, got: {err}"
        );
    }

    /// The registry is a separate artifact from the rows, so a saved ledger has to carry it
    /// beside them or every reloaded id renders as hex.
    #[test]
    fn test_ipc_round_trip_preserves_names() {
        let mut ledger = make_two_hop_ledger();
        ledger
            .register_name(demo("robot"), "demo", "robot")
            .unwrap();

        let dir = std::env::temp_dir().join("soloc_names_round_trip");
        ledger.save_ipc(&dir).unwrap();
        assert!(
            dir.join(NAMES_FILE).exists(),
            "save_ipc must write the registry beside the rows"
        );

        let loaded = Ledger::load_ipc(&dir).unwrap();
        assert_eq!(
            loaded.names().name_of(&demo("robot")),
            Some(("demo", "robot"))
        );

        remove_saved_ledger(&dir);
    }

    /// Losing the registry degrades display and nothing else.
    #[test]
    fn test_load_ipc_without_registry_degrades_display_only() {
        let mut ledger = make_two_hop_ledger();
        ledger
            .register_name(demo("robot"), "demo", "robot")
            .unwrap();

        let dir = std::env::temp_dir().join("soloc_names_absent");
        ledger.save_ipc(&dir).unwrap();
        std::fs::remove_file(dir.join(NAMES_FILE)).unwrap();

        let loaded = Ledger::load_ipc(&dir).expect("an absent registry is not an error");
        assert!(loaded.names().is_empty());

        // The chain still resolves to the same root and the same offset.
        let ResolvedFrame {
            root, iso_km: iso, ..
        } = loaded.resolve_to_root(demo("robot"), j2000()).unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );
        assert!((iso.translation.vector.x - 55.0).abs() < 1e-9);

        remove_saved_ledger(&dir);
    }

    /// A peer's claimed binding is re-derived from the id, never trusted.
    #[test]
    fn test_merge_names_rejects_a_forged_binding() {
        let mut source = make_entity_ledger();
        source
            .register_name(demo("robot"), "demo", "robot")
            .unwrap();
        let exported = source.export_names().unwrap();

        // The same id, relabelled — exactly what a hostile or simply buggy peer would send.
        let forged = RecordBatch::try_new(
            exported.schema(),
            vec![
                exported.column(0).clone(),
                exported.column(1).clone(),
                Arc::new(StringArray::from(vec!["impostor"])),
                exported.column(3).clone(),
            ],
        )
        .unwrap();

        let buf = ipc::write_bytes(&[forged], &registry_schema()).unwrap();

        let mut peer = make_entity_ledger();
        let err = peer.merge_names_from_ipc_bytes(&buf).unwrap_err();
        assert!(
            err.contains("mints"),
            "error should say the claimed name hashes to something else: {err}"
        );
        assert!(
            peer.names().is_empty(),
            "a rejected registry must leave the peer's names untouched"
        );
    }

    #[test]
    fn test_merge_names_from_ipc_bytes_rejects_a_multi_batch_payload_atomically() {
        let mut source = make_entity_ledger();
        source
            .register_name(demo("robot"), "demo", "robot")
            .unwrap();
        let good = source.export_names().unwrap();

        let forged = RecordBatch::try_new(
            good.schema(),
            vec![
                good.column(0).clone(),
                good.column(1).clone(),
                Arc::new(StringArray::from(vec!["impostor"])),
                good.column(3).clone(),
            ],
        )
        .unwrap();

        // Two batches in one IPC file, so the forged batch stays a separate batch the reader
        // must reject on its own.
        let buf = ipc::write_bytes(&[good, forged], &registry_schema()).unwrap();

        let mut peer = make_entity_ledger();
        let err = peer.merge_names_from_ipc_bytes(&buf).unwrap_err();
        assert!(
            peer.names().is_empty(),
            "the honest leading batch must not survive the payload's rejection"
        );
        assert!(
            err.contains("registry batch 1"),
            "error should locate the bad batch: {err}"
        );
    }

    /// Two operators observing what they each call a `truck` and a `robot` produce two
    /// distinct sets of ids with nothing agreed in advance, and exchanging topology plus
    /// names leaves each side's own identities untouched.
    #[test]
    fn test_federation_keeps_distinct_ids_for_the_same_common_names() {
        fn under(authority: &str, name: &str) -> PrescribedId {
            PrescribedId::new(authority, name).expect("test authorities and names are valid")
        }
        fn rig(authority: &str, truck_x: f64, robot_x: f64) -> Ledger {
            let truck = under(authority, "truck");
            let robot = under(authority, "robot");
            let mut ledger = make_entity_ledger();
            let earth = PrescribedId::astronomical_from_name("IAU_EARTH").unwrap();
            ledger.register_name(truck, authority, "truck").unwrap();
            ledger.register_name(robot, authority, "robot").unwrap();
            ledger
                .append(make_entity_batch(
                    truck,
                    earth,
                    [truck_x, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    0,
                ))
                .unwrap();
            ledger
                .append(make_entity_batch(
                    robot,
                    truck,
                    [robot_x, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    0,
                ))
                .unwrap();
            ledger
        }

        let alpha = rig("alpha", 50.0, 5.0);
        let mut beta = rig("beta", 7.0, 2.0);

        // The names collide; the identities do not.
        assert_ne!(under("alpha", "truck"), under("beta", "truck"));
        assert_ne!(under("alpha", "robot"), under("beta", "robot"));

        let topology = alpha.export_topology().unwrap();
        let names = alpha.names_to_ipc_bytes().unwrap();
        assert_eq!(beta.merge_topology(&topology).unwrap(), 2);
        // `IAU_EARTH` is already known to beta: both peers minted the same id from the same
        // name without coordinating, which is the whole point. Only alpha's two are new.
        assert_eq!(beta.merge_names_from_ipc_bytes(&names).unwrap(), 2);

        // Beta's own robot still resolves to beta's own pose, nothing was remapped.
        let ResolvedFrame {
            root, iso_km: iso, ..
        } = beta
            .resolve_to_root(under("beta", "robot"), j2000())
            .unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );
        assert!(
            (iso.translation.vector.x - 9.0).abs() < 1e-9,
            "expected beta's own 7 + 2, got {}",
            iso.translation.vector.x
        );

        // Alpha's robot is structurally known to beta now, but beta holds no pose for it.
        let err = beta
            .resolve_to_root(under("alpha", "robot"), j2000())
            .unwrap_err();
        assert!(
            err.contains("not found in ledger"),
            "expected a missing-pose error, got: {err}"
        );

        // Both trucks are readable side by side, each under its own authority.
        assert_eq!(
            beta.names().name_of(&under("alpha", "truck")),
            Some(("alpha", "truck"))
        );
        assert_eq!(
            beta.names().name_of(&under("beta", "truck")),
            Some(("beta", "truck"))
        );

        // Re-importing the same export changes nothing.
        let log_len_before = beta.export_topology().unwrap().num_rows();
        let names_before = beta.names().len();
        assert_eq!(beta.merge_topology(&topology).unwrap(), 0);
        assert_eq!(beta.merge_names_from_ipc_bytes(&names).unwrap(), 0);
        assert_eq!(beta.export_topology().unwrap().num_rows(), log_len_before);
        assert_eq!(beta.names().len(), names_before);
    }

    /// End-to-end through the public `transform` API: topology derived from appended rows →
    /// pose cache → resolver → `transform_batch`.
    ///
    /// Chain: `demo:sensor` @ [1,0,0] in `demo:robot` @ [5,0,0] in `demo:facility` @ [50,0,0]
    /// in Earth. Reprojected into Earth the offsets sum to 56 km.
    #[test]
    fn test_transform_resolves_derived_chain_end_to_end() {
        let mut ledger = make_entity_ledger();
        // Rows carry ids; an astronomical root resolves straight from the id's embedded frame
        // pair, so no registration is needed.
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        ledger
            .append(make_entity_batch(
                demo("facility"),
                earth,
                [50.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("robot"),
                demo("facility"),
                [5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();

        // A reading expressed in the robot's frame
        let observation = make_entity_batch(
            demo("sensor"),
            demo("robot"),
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
        );

        let result = ledger
            .transform(
                &observation,
                earth_frame(),
                LengthUnit::km,
                &Almanac::default(),
            )
            .expect("transform should resolve the full derived chain");

        let sts = result
            .column_by_name(STS_COLUMN)
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let pos = sts
            .column_by_name("position")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::FixedSizeListArray>()
            .unwrap();
        let vals = pos
            .values()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();

        assert!(
            (vals.value(0) - 56.0).abs() < 1e-9,
            "expected 50 + 5 + 1 = 56 km, got {}",
            vals.value(0)
        );
        assert!(vals.value(1).abs() < 1e-9);
        assert!(vals.value(2).abs() < 1e-9);
    }

    #[test]
    fn test_astronomical_frame_resolves_identically_regardless_of_batch_composition() {
        let mut ledger = make_entity_ledger();
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let icrf = PrescribedId::astronomical_from_name("ICRF").unwrap();

        // Earth has rows of its own, displaced far from where the almanac puts it, and an
        // entity is parented to it so a mixed batch can reference an entity frame.
        ledger
            .append(make_entity_batch(
                earth,
                icrf,
                [1_000.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("robot"),
                earth,
                [5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();

        let sat = make_entity_batch(demo("sat"), earth, [7.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0);
        let sensor = make_entity_batch(
            demo("sensor"),
            demo("robot"),
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
        );
        let mixed = arrow::compute::concat_batches(&sat.schema(), [&sat, &sensor]).unwrap();

        let x_of = |batch: &RecordBatch, row: usize| -> f64 {
            let result = ledger
                .transform(batch, earth_frame(), LengthUnit::km, &Almanac::default())
                .expect("an astronomical frame needs no kernels to reach itself");
            let sts = result
                .column_by_name(STS_COLUMN)
                .unwrap()
                .as_any()
                .downcast_ref::<StructArray>()
                .unwrap();
            let pos = sts
                .column_by_name("position")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::FixedSizeListArray>()
                .unwrap();
            pos.values()
                .as_any()
                .downcast_ref::<arrow::array::Float64Array>()
                .unwrap()
                .value(row * 3)
        };

        assert!((x_of(&sat, 0) - 7.0).abs() < 1e-9, "fast path moved sat");
        assert!(
            (x_of(&mixed, 0) - 7.0).abs() < 1e-9,
            "resolver path moved sat"
        );
        // The entity frame still resolves through the ledger: 5 + 1 = 6 km.
        assert!((x_of(&mixed, 1) - 6.0).abs() < 1e-9, "sensor chain broke");
    }

    /// A batch with no entity frames must take `transform`'s no-resolver fast path and
    /// still come back correct.
    #[test]
    fn test_transform_passthrough_batch_needs_no_topology() {
        let ledger = make_entity_ledger();
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let observation = make_entity_batch(
            demo("probe"),
            earth,
            [7.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
        );

        let result = ledger
            .transform(
                &observation,
                earth_frame(),
                LengthUnit::km,
                &Almanac::default(),
            )
            .expect("astronomical-only batch needs no ledger topology");
        assert_eq!(result.num_rows(), 1);
    }

    /// Re-parenting is an ordinary append, and queries at different epochs must see the
    /// parent that was in effect at each one.
    #[test]
    fn test_resolve_to_root_follows_reparenting_over_time() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("hangar"),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                [10.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        // Starts parented to the hangar...
        ledger
            .append(make_entity_batch(
                demo("drone"),
                demo("hangar"),
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        // ...then is re-parented straight to IAU_EARTH once airborne.
        ledger
            .append(make_entity_batch(
                demo("drone"),
                PrescribedId::astronomical_from_name("IAU_EARTH").unwrap(),
                [500.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                1_000,
            ))
            .unwrap();

        // Before the re-parenting: through the hangar, so 10 + 1.
        let ResolvedFrame {
            root, iso_km: iso, ..
        } = ledger.resolve_to_root(demo("drone"), j2000()).unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );
        assert!((iso.translation.vector.x - 11.0).abs() < 1e-9);

        // After: direct, so just 500.
        let after = j2000() + Duration::from_parts(0, 1_000);
        let ResolvedFrame {
            root, iso_km: iso, ..
        } = ledger.resolve_to_root(demo("drone"), after).unwrap();
        assert_eq!(
            root,
            PrescribedId::astronomical_from_name("IAU_EARTH").unwrap()
        );
        assert!((iso.translation.vector.x - 500.0).abs() < 1e-9);
    }

    // -----------------------------------------------------------------------
    // Entity-target transforms
    // -----------------------------------------------------------------------

    /// One MEASURED km row placing `entity_id` at `x` along `frame_id`'s x axis.
    fn entity_row(entity_id: PrescribedId, frame_id: PrescribedId, x: f64, ns: u64) -> RecordBatch {
        entity_row_as(EstimateType::MEASURED, entity_id, frame_id, x, ns)
    }

    /// [`entity_row`] with the given estimate type.
    fn entity_row_as(
        estimate: EstimateType,
        entity_id: PrescribedId,
        frame_id: PrescribedId,
        x: f64,
        ns: u64,
    ) -> RecordBatch {
        use crate::schemas::entity::EntityBuilder;
        let mut b = EntityBuilder::new(1);
        b.append_entity(
            entity_id,
            frame_id,
            LengthUnit::km,
            TimeScaleCode::TAI,
            test_source(),
            estimate,
            [x, 0.0, 0.0],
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
        b.flush()
    }

    fn concat(batches: &[RecordBatch]) -> RecordBatch {
        arrow::compute::concat_batches(&batches[0].schema(), batches).unwrap()
    }

    /// `ledger.transform` into `target`, in km, with an empty almanac.
    fn transform_to(
        ledger: &Ledger,
        batch: &RecordBatch,
        target: PrescribedId,
    ) -> Result<RecordBatch, TransformError> {
        ledger.transform(batch, target, LengthUnit::km, &Almanac::default())
    }

    fn output_x(result: &RecordBatch, row: usize) -> f64 {
        StsColumns::try_new(result).unwrap().position_at(row)[0]
    }

    /// Checks that `contains_entity` is true for every entity in the topology, including
    /// one that arrived only through merged topology, and false for an unknown one.
    #[test]
    fn test_contains_entity_covers_every_entity_in_the_topology() {
        let ledger = make_two_hop_ledger();
        assert!(ledger.contains_entity(demo("facility")));
        assert!(ledger.contains_entity(demo("robot")));
        assert!(!ledger.contains_entity(demo("ghost")));

        let mut peer = make_entity_ledger();
        peer.merge_topology(&ledger.export_topology().unwrap())
            .unwrap();
        assert!(peer.contains_entity(demo("robot")));
    }

    /// Checks that rows in Earth, in an ancestor, and in the target itself all land in the
    /// target's frame, and that nothing is appended. The robot is 5 km past the facility,
    /// which is 50 km from Earth.
    #[test]
    fn test_transform_into_an_entity_frame() {
        let ledger = make_two_hop_ledger();
        let observations = concat(&[
            entity_row(demo("a"), earth_frame(), 56.0, 0),
            entity_row(demo("b"), demo("facility"), 3.0, 0),
            entity_row(demo("c"), demo("robot"), 1.0, 0),
        ]);

        let result = transform_to(&ledger, &observations, demo("robot")).unwrap();

        let out = StsColumns::try_new(&result).unwrap();
        for (row, x) in [(0, 1.0), (1, -2.0), (2, 1.0)] {
            assert!((output_x(&result, row) - x).abs() < 1e-9, "row {row}");
            assert_eq!(out.frame_at(row).unwrap(), demo("robot"));
        }
        assert!(!ledger.contains_entity(demo("a")));
    }

    /// Checks that the target is placed at each row's epoch across a re-parenting: 10 + 1 km
    /// out through the hangar before it, 500 km out directly under Earth after.
    #[test]
    fn test_transform_follows_a_target_reparented_mid_batch() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(entity_row(demo("hangar"), earth_frame(), 10.0, 0))
            .unwrap();
        ledger
            .append(entity_row(demo("drone"), demo("hangar"), 1.0, 0))
            .unwrap();
        ledger
            .append(entity_row(demo("drone"), earth_frame(), 500.0, 1_000))
            .unwrap();
        let observations = concat(&[
            entity_row(demo("obs"), earth_frame(), 600.0, 0),
            entity_row(demo("obs"), earth_frame(), 600.0, 1_000),
        ]);

        let result = transform_to(&ledger, &observations, demo("drone")).unwrap();

        assert!((output_x(&result, 0) - 589.0).abs() < 1e-9);
        assert!((output_x(&result, 1) - 100.0).abs() < 1e-9);
    }

    /// Checks that a chain's estimate type is the worst of its poses, an astronomical frame
    /// resolves as MEASURED, and a transform through a SIMULATED pose outputs SIMULATED.
    #[test]
    fn test_estimate_type_follows_the_worst_pose_on_the_chain() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(entity_row_as(
                EstimateType::SIMULATED,
                demo("facility"),
                earth_frame(),
                50.0,
                0,
            ))
            .unwrap();
        ledger
            .append(entity_row(demo("robot"), demo("facility"), 5.0, 0))
            .unwrap();
        ledger
            .append(entity_row(demo("beacon"), earth_frame(), 1.0, 0))
            .unwrap();

        let estimate = |id| ledger.resolve_to_root(id, j2000()).unwrap().estimate;
        assert_eq!(estimate(demo("robot")), EstimateType::SIMULATED);
        assert_eq!(estimate(demo("beacon")), EstimateType::MEASURED);
        assert_eq!(estimate(earth_frame()), EstimateType::MEASURED);

        let observation = entity_row(demo("obs"), earth_frame(), 60.0, 0);
        let result = transform_to(&ledger, &observation, demo("robot")).unwrap();
        let out = StsColumns::try_new(&result).unwrap();
        assert_eq!(out.estimate_at(0).unwrap(), EstimateType::SIMULATED);
    }

    /// Checks that a target entity not in the ledger fails as `InvalidInput`.
    #[test]
    fn test_transform_to_an_unknown_entity_is_invalid_input() {
        let ledger = make_two_hop_ledger();
        let observation = entity_row(demo("obs"), earth_frame(), 1.0, 0);

        let err = transform_to(&ledger, &observation, demo("ghost")).unwrap_err();

        assert!(matches!(err, TransformError::InvalidInput(_)), "{err}");
        assert!(err.to_string().contains("not in this ledger"), "{err}");
    }

    /// Checks that a target known only from merged topology, with no pose to place it,
    /// fails as `Unresolved`.
    #[test]
    fn test_transform_to_an_entity_with_no_pose_is_unresolved() {
        let mut peer = make_entity_ledger();
        peer.merge_topology(&make_two_hop_ledger().export_topology().unwrap())
            .unwrap();
        let observation = entity_row(demo("obs"), earth_frame(), 1.0, 0);

        let err = transform_to(&peer, &observation, demo("robot")).unwrap_err();

        assert!(matches!(err, TransformError::Unresolved(_)), "{err}");
        assert!(err.to_string().contains("not found in ledger"), "{err}");
    }

    // -----------------------------------------------------------------------
    // pose cache tests
    // -----------------------------------------------------------------------

    /// Checks that `resolve_frame_at`'s cache fast path and its indexed fallback give the same
    /// answer, including on the epoch-tie rule, where both must keep the *first* row seen.
    fn assert_cache_agrees_with_index(ledger: &Ledger, entity_id: PrescribedId, queries: &[Epoch]) {
        let mut indexed = round_trip(ledger);
        indexed.clear_pose_cache();

        for &epoch in queries {
            let cached = ledger.resolve_frame_at(entity_id, epoch);
            let indexed = indexed.resolve_frame_at(entity_id, epoch);
            assert_eq!(
                cached
                    .as_ref()
                    .map(|p| (p.parent, p.iso_km.translation.vector)),
                indexed
                    .as_ref()
                    .map(|p| (p.parent, p.iso_km.translation.vector)),
                "cache and index disagree for {entity_id} at {epoch}"
            );
        }
    }

    #[test]
    fn test_pose_cache_returns_latest_pose() {
        let mut ledger = make_entity_ledger();
        for (x, ns) in [(1.0, 0), (2.0, 1_000), (3.0, 2_000)] {
            ledger
                .append(make_entity_batch(
                    demo("A"),
                    PrescribedId::astronomical_from_name("ICRF").unwrap(),
                    [x, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    ns,
                ))
                .unwrap();
        }

        let at_latest = j2000() + Duration::from_parts(0, 2_000);
        let ParentPose {
            parent: frame,
            iso_km: iso,
            ..
        } = ledger.resolve_frame_at(demo("A"), at_latest).unwrap();
        assert_eq!(frame, PrescribedId::astronomical_from_name("ICRF").unwrap());
        assert_eq!(iso.translation.vector.x, 3.0);

        // Well past the last row — still the last row, served from the cache.
        let far_future = j2000() + Duration::from_parts(0, 999_999);
        let ParentPose { iso_km: iso, .. } =
            ledger.resolve_frame_at(demo("A"), far_future).unwrap();
        assert_eq!(iso.translation.vector.x, 3.0);

        assert_cache_agrees_with_index(&ledger, demo("A"), &[at_latest, far_future]);
    }

    #[test]
    fn test_resolve_frame_at_historical_query_bypasses_cache() {
        let mut ledger = make_entity_ledger();
        for (x, ns) in [(1.0, 0), (2.0, 1_000), (3.0, 2_000)] {
            ledger
                .append(make_entity_batch(
                    demo("A"),
                    PrescribedId::astronomical_from_name("ICRF").unwrap(),
                    [x, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    ns,
                ))
                .unwrap();
        }

        // Between rows: the cached epoch (2000) is after the query, so this must fall back
        // to the index and find the row at 1000 rather than returning the cached pose.
        let midpoint = j2000() + Duration::from_parts(0, 1_500);
        let ParentPose { iso_km: iso, .. } = ledger.resolve_frame_at(demo("A"), midpoint).unwrap();
        assert_eq!(iso.translation.vector.x, 2.0);

        // Before every row: no answer exists.
        assert!(
            ledger
                .resolve_frame_at(demo("A"), j2000() - Duration::from_parts(0, 1))
                .is_none()
        );

        assert_cache_agrees_with_index(
            &ledger,
            demo("A"),
            &[j2000(), midpoint, j2000() + Duration::from_parts(0, 1_000)],
        );
    }

    /// Appending an older batch after a newer one must not move the cache backwards.
    #[test]
    fn test_pose_cache_survives_backfilled_batch() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("A"),
                PrescribedId::astronomical_from_name("ICRF").unwrap(),
                [9.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                5_000,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("A"),
                PrescribedId::astronomical_from_name("ICRF").unwrap(),
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();

        let latest = j2000() + Duration::from_parts(0, 5_000);
        let ParentPose { iso_km: iso, .. } = ledger.resolve_frame_at(demo("A"), latest).unwrap();
        assert_eq!(
            iso.translation.vector.x, 9.0,
            "backfilled older row must not overwrite the cached newer pose"
        );

        // The backfilled row is still findable at its own epoch, via the indexed path.
        let ParentPose { iso_km: iso, .. } = ledger.resolve_frame_at(demo("A"), j2000()).unwrap();
        assert_eq!(iso.translation.vector.x, 1.0);

        assert_cache_agrees_with_index(&ledger, demo("A"), &[j2000(), latest]);
    }

    /// Two rows at the same epoch: the first one appended wins, in both code paths.
    #[test]
    fn test_pose_cache_epoch_tie_keeps_first_seen() {
        let mut ledger = make_entity_ledger();
        for x in [1.0, 2.0] {
            ledger
                .append(make_entity_batch(
                    demo("A"),
                    PrescribedId::astronomical_from_name("ICRF").unwrap(),
                    [x, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    0,
                ))
                .unwrap();
        }

        let ParentPose { iso_km: iso, .. } = ledger.resolve_frame_at(demo("A"), j2000()).unwrap();
        assert_eq!(iso.translation.vector.x, 1.0);

        assert_cache_agrees_with_index(&ledger, demo("A"), &[j2000()]);
    }

    /// Poses are cached in km regardless of the units the row was written in, matching
    /// what the indexed path returns.
    #[test]
    fn test_pose_cache_normalises_units_to_km() {
        use crate::schemas::entity::EntityBuilder;
        let mut ledger = make_entity_ledger();
        let mut b = EntityBuilder::new(1);
        b.append_entity(
            demo("A"),
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::m,
            TimeScaleCode::TAI,
            test_source(),
            EstimateType::MEASURED,
            [2_000.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        ledger.append(b.flush()).unwrap();

        let ParentPose { iso_km: iso, .. } = ledger.resolve_frame_at(demo("A"), j2000()).unwrap();
        assert_eq!(iso.translation.vector.x, 2.0);

        assert_cache_agrees_with_index(&ledger, demo("A"), &[j2000()]);
    }

    /// Independent entities each keep their own cache entry.
    #[test]
    fn test_pose_cache_is_per_entity() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch(
                demo("A"),
                PrescribedId::astronomical_from_name("ICRF").unwrap(),
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch(
                demo("B"),
                PrescribedId::astronomical_from_name("ICRF").unwrap(),
                [7.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                1_000,
            ))
            .unwrap();

        let at_b = j2000() + Duration::from_parts(0, 1_000);
        assert_eq!(
            ledger
                .resolve_frame_at(demo("A"), at_b)
                .unwrap()
                .iso_km
                .translation
                .vector
                .x,
            1.0
        );
        assert_eq!(
            ledger
                .resolve_frame_at(demo("B"), at_b)
                .unwrap()
                .iso_km
                .translation
                .vector
                .x,
            7.0
        );
        assert!(ledger.resolve_frame_at(demo("missing"), at_b).is_none());

        assert_cache_agrees_with_index(&ledger, demo("A"), &[j2000(), at_b]);
        assert_cache_agrees_with_index(&ledger, demo("B"), &[j2000(), at_b]);
    }

    // -----------------------------------------------------------------------
    // time index tests (the cache is cleared, so every lookup takes the indexed path)
    // -----------------------------------------------------------------------

    /// `entity`'s x (km) at `ns`, or `None`.
    fn x_at(ledger: &Ledger, entity: PrescribedId, ns: u64) -> Option<f64> {
        ledger
            .resolve_frame_at(entity, at_ns(ns))
            .map(|p| p.iso_km.translation.x)
    }

    /// Interleaved entities with older batches appended after newer ones.
    #[test]
    fn test_index_finds_interleaved_and_backfilled_rows() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let (a, b) = (demo("a"), demo("b"));
        let mut ledger = make_entity_ledger();
        for t in [10, 20, 30] {
            let rows = [(a, earth, t as f64), (b, earth, 100.0 + t as f64)];
            ledger.append(entity_rows(&rows, t)).unwrap();
        }
        for t in [15, 5] {
            ledger
                .append(entity_rows(&[(a, earth, t as f64)], t))
                .unwrap();
        }
        ledger.clear_pose_cache();

        for (ns, x) in [(5, 5.0), (14, 10.0), (15, 15.0), (29, 20.0), (1000, 30.0)] {
            assert_eq!(x_at(&ledger, a, ns), Some(x), "a at {ns}");
        }
        assert_eq!(x_at(&ledger, b, 15), Some(110.0));
        assert_eq!(x_at(&ledger, a, 4), None, "before a's first row");
        assert_eq!(x_at(&ledger, b, 9), None, "before b's first row");
        assert_eq!(x_at(&ledger, demo("ghost"), 20), None);
    }

    /// Lookups after a seal, after a split and eviction under a memory limit, and after a
    /// save and reload of the evicted ledger.
    #[test]
    fn test_index_survives_seal_split_eviction_and_reload() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let a = demo("bot");

        let mut sealed = make_entity_ledger();
        let steps = 3 * (SEGMENT_THRESHOLD as u64 + 1);
        for t in 0..steps {
            sealed
                .append(entity_rows(&[(a, earth, t as f64)], t))
                .unwrap();
        }
        assert!(!sealed.tables[0].segments.is_empty());
        sealed.clear_pose_cache();
        for ns in [0, 7, SEGMENT_THRESHOLD as u64 + 3, steps - 2] {
            assert_eq!(x_at(&sealed, a, ns), Some(ns as f64), "sealed, at {ns}");
        }

        // `timeline` holds `bot` at x = epoch for epochs 0..1000.
        let batch = timeline(1000);
        let mut evicted = make_entity_ledger();
        evicted
            .set_memory_limit(Some(allocated_bytes(&batch) / 2))
            .unwrap();
        evicted.append(batch).unwrap();
        let first = evicted.window_start().unwrap().to_parts().1;
        assert!(first > 0, "nothing was evicted");

        let mut reloaded = round_trip(&evicted);
        evicted.clear_pose_cache();
        reloaded.clear_pose_cache();
        for (name, ledger) in [("evicted", &evicted), ("reloaded", &reloaded)] {
            for ns in [first, first + 3, 998] {
                assert_eq!(x_at(ledger, a, ns), Some(ns as f64), "{name}, at {ns}");
            }
            assert_eq!(
                x_at(ledger, a, first - 1),
                None,
                "{name}: evicted rows are gone"
            );
        }
    }

    /// Equal-epoch rows: the first stored wins, within one segment and across segments.
    #[test]
    fn test_index_epoch_tie_keeps_first_stored() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let (a, b) = (demo("a"), demo("b"));
        let mut ledger = make_entity_ledger();
        ledger
            .append(entity_rows(&[(a, earth, 1.0), (a, earth, 2.0)], 10))
            .unwrap();
        ledger.append(entity_rows(&[(b, earth, 3.0)], 10)).unwrap();
        ledger.append(entity_rows(&[(b, earth, 4.0)], 10)).unwrap();
        ledger
            .append(entity_rows(&[(a, earth, 9.0), (b, earth, 9.0)], 20))
            .unwrap();
        ledger.clear_pose_cache();

        assert_eq!(x_at(&ledger, a, 15), Some(1.0), "within one segment");
        assert_eq!(x_at(&ledger, b, 15), Some(3.0), "across segments");
    }

    /// The index's bytes count toward `resident_bytes`.
    #[test]
    fn test_resident_bytes_include_the_index() {
        let earth = PrescribedId::astronomical_from_name("Earth").unwrap();
        let mut ledger = make_entity_ledger();
        for t in 0..10 {
            ledger
                .append(entity_rows(
                    &[(demo("a"), earth, 0.0), (demo("b"), earth, 0.0)],
                    t,
                ))
                .unwrap();
        }
        let batches: usize = ledger.all_batches().map(allocated_bytes).sum();
        assert!(
            ledger.resident_bytes() > batches,
            "{} resident, {batches} in batches",
            ledger.resident_bytes()
        );
    }

    // -----------------------------------------------------------------------
    // current_state tests
    // -----------------------------------------------------------------------

    fn make_entity_batch_et(
        entity_id: PrescribedId,
        pos: [f64; 3],
        ns: u64,
        estimate_type: EstimateType,
    ) -> RecordBatch {
        use crate::schemas::entity::EntityBuilder;
        let mut b = EntityBuilder::new(1);
        b.append_entity(
            entity_id,
            PrescribedId::astronomical_from_name("ICRF").unwrap(),
            LengthUnit::km,
            TimeScaleCode::TAI,
            test_source(),
            estimate_type,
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
        b.flush()
    }

    #[test]
    fn test_current_state_latest_wins() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch_et(
                demo("sat"),
                [1.0, 0.0, 0.0],
                1000,
                EstimateType::MEASURED,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch_et(
                demo("sat"),
                [2.0, 0.0, 0.0],
                5000,
                EstimateType::MEASURED,
            ))
            .unwrap();

        let result = only(ledger.current_state(None, None, None).unwrap());
        assert_eq!(result.num_rows(), 1);

        let sts = result
            .column_by_name("spacetimestamp")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::StructArray>()
            .unwrap();
        let ns_arr = sts
            .column_by_name("duration_ns")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(ns_arr.value(0), 5000);
    }

    #[test]
    fn test_current_state_priority_wins_same_epoch() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch_et(
                demo("sat"),
                [1.0, 0.0, 0.0],
                3000,
                EstimateType::MEASURED,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch_et(
                demo("sat"),
                [9.0, 0.0, 0.0],
                3000,
                EstimateType::SIMULATED,
            ))
            .unwrap();

        let result = only(ledger.current_state(None, None, None).unwrap());
        assert_eq!(result.num_rows(), 1);

        let sts = result
            .column_by_name("spacetimestamp")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::StructArray>()
            .unwrap();
        let et_col = sts
            .column_by_name("estimate_type")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();
        let et = EstimateType::from_code(et_col.value(0)).unwrap();
        assert_eq!(et, EstimateType::MEASURED);
    }

    #[test]
    fn test_current_state_staleness_cutoff() {
        let mut ledger = make_entity_ledger();
        ledger
            .append(make_entity_batch_et(
                demo("sat"),
                [1.0, 0.0, 0.0],
                100,
                EstimateType::MEASURED,
            ))
            .unwrap();
        ledger
            .append(make_entity_batch_et(
                demo("sat"),
                [2.0, 0.0, 0.0],
                2000,
                EstimateType::MEASURED,
            ))
            .unwrap();

        let cutoff = j2000() + Duration::from_parts(0, 500);
        let result = only(ledger.current_state(None, Some(cutoff), None).unwrap());
        assert_eq!(result.num_rows(), 1);

        let sts = result
            .column_by_name("spacetimestamp")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::StructArray>()
            .unwrap();
        let ns_arr = sts
            .column_by_name("duration_ns")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(ns_arr.value(0), 2000);
    }

    #[test]
    fn test_current_state_all_entities() {
        let mut ledger = make_entity_ledger();
        use crate::schemas::entity::EntityBuilder;
        let batch0 = {
            let mut b = EntityBuilder::new(2);
            b.append_entity(
                demo("A"),
                PrescribedId::astronomical_from_name("ICRF").unwrap(),
                LengthUnit::km,
                TimeScaleCode::TAI,
                test_source(),
                EstimateType::MEASURED,
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
                100,
                None,
                None,
                None,
                None,
                None,
                None,
            );
            b.append_entity(
                demo("B"),
                PrescribedId::astronomical_from_name("ICRF").unwrap(),
                LengthUnit::km,
                TimeScaleCode::TAI,
                test_source(),
                EstimateType::MEASURED,
                [2.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                0,
                100,
                None,
                None,
                None,
                None,
                None,
                None,
            );
            b.flush()
        };
        ledger.append(batch0).unwrap();
        ledger
            .append(make_entity_batch_et(
                demo("C"),
                [3.0, 0.0, 0.0],
                200,
                EstimateType::SIMULATED,
            ))
            .unwrap();

        let result = only(ledger.current_state(None, None, None).unwrap());
        assert_eq!(result.num_rows(), 3, "expected one row per entity");

        let eid_col = id_column_of(result.column_by_name("id").unwrap(), "id")
            .expect("id is a non-null FixedSizeBinary(16) column");
        let seen: IdSet = (0..result.num_rows())
            .map(|row| id_at(eid_col, row).unwrap())
            .collect();
        assert!(seen.contains(&demo("A")));
        assert!(seen.contains(&demo("B")));
        assert!(seen.contains(&demo("C")));
    }
}
