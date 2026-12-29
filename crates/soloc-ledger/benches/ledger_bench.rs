//! Criterion benchmarks for core and multi-schema `soloc-ledger` hot paths.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration as StdDuration;

use arrow::array::{FixedSizeBinaryArray, Float64Array};
use arrow::record_batch::RecordBatch;
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use hifitime::Duration;

use soloc_ledger::ledger::Ledger;
use soloc_ledger::schemas::entity::{EntityBuilder, entity_schema};
use soloc_ledger::schemas::pose::pose_schema;
use soloc_ledger::schemas::temperature::temperature_schema;
use soloc_ledger::spacetimestamp::ephemeris::j2000_tai;
use soloc_ledger::spacetimestamp::identity::PrescribedId;
use soloc_ledger::spacetimestamp::query::SpatiotemporalFilter;
use soloc_ledger::spacetimestamp::schema::SpaceTimestampBuilder;
use soloc_ledger::spacetimestamp::vocabulary::{EstimateType, LengthUnit, TimeScaleCode};

const NS_PER_SEC: u64 = 1_000_000_000;

fn demo(name: &str) -> PrescribedId {
    PrescribedId::new("demo", name).unwrap()
}

fn earth() -> PrescribedId {
    PrescribedId::astronomical_from_name("Earth").unwrap()
}

fn source() -> PrescribedId {
    PrescribedId::abstract_source("bench", "gen").unwrap()
}

fn ledger_with_tables(multi: bool) -> Ledger {
    let mut ledger = Ledger::new();
    ledger.add_table("entities", &entity_schema()).unwrap();
    if multi {
        ledger.add_table("poses", &pose_schema()).unwrap();
        ledger
            .add_table("temperatures", &temperature_schema())
            .unwrap();
    }
    ledger
}

fn make_entity_batch(
    ids: &[PrescribedId],
    frame: PrescribedId,
    start_s: u64,
    rows: usize,
) -> RecordBatch {
    let src = source();
    let mut b = EntityBuilder::new(rows);
    for i in 0..rows {
        let id = ids[i % ids.len()];
        let ns = (start_s + i as u64) * NS_PER_SEC;
        b.append_entity(
            id,
            frame,
            LengthUnit::km,
            TimeScaleCode::TAI,
            src,
            EstimateType::MEASURED,
            [i as f64 * 0.01, 1.0, 0.0],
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

fn make_pose_batch(
    ids: &[PrescribedId],
    frame: PrescribedId,
    start_s: u64,
    rows: usize,
) -> RecordBatch {
    let src = source();
    let mut sts = SpaceTimestampBuilder::new(rows);
    let mut row_ids = Vec::with_capacity(rows);
    for i in 0..rows {
        row_ids.push(ids[i % ids.len()]);
        let ns = (start_s + i as u64) * NS_PER_SEC;
        sts.append_spacetimestamp(
            frame,
            LengthUnit::km,
            TimeScaleCode::TAI,
            src,
            EstimateType::ESTIMATED,
            [0.0, i as f64 * 0.01, 2.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            ns,
            None,
            None,
        );
    }
    let id_col =
        FixedSizeBinaryArray::try_from_iter(row_ids.iter().map(|id| id.as_bytes())).unwrap();
    RecordBatch::try_new(
        pose_schema(),
        vec![Arc::new(id_col), Arc::new(sts.finish_as_struct())],
    )
    .unwrap()
}

fn make_temperature_batch(
    ids: &[PrescribedId],
    frame: PrescribedId,
    start_s: u64,
    rows: usize,
) -> RecordBatch {
    let src = source();
    let mut sts = SpaceTimestampBuilder::new(rows);
    let mut row_ids = Vec::with_capacity(rows);
    let mut temps = Vec::with_capacity(rows);
    for i in 0..rows {
        row_ids.push(ids[i % ids.len()]);
        let ns = (start_s + i as u64) * NS_PER_SEC;
        sts.append_spacetimestamp(
            frame,
            LengthUnit::km,
            TimeScaleCode::TAI,
            src,
            EstimateType::MEASURED,
            [0.0, 0.0, 3.0],
            [1.0, 0.0, 0.0, 0.0],
            0,
            ns,
            None,
            None,
        );
        temps.push(290.0 + (i % 40) as f64 * 0.1);
    }
    let id_col =
        FixedSizeBinaryArray::try_from_iter(row_ids.iter().map(|id| id.as_bytes())).unwrap();
    RecordBatch::try_new(
        temperature_schema(),
        vec![
            Arc::new(id_col),
            Arc::new(sts.finish_as_struct()),
            Arc::new(Float64Array::from(temps)),
        ],
    )
    .unwrap()
}

/// Builds a multi-table ledger holding `total_rows` across 10 time-ordered chunks per table
/// with a 3-hop cross-table chain: `thermo_0 -> pose_0 -> ent_0 -> Earth`.
struct MultiTableFixture {
    ledger: Ledger,
    subset_ids: Vec<PrescribedId>,
    thermo_id: PrescribedId,
    mid_epoch_s: u64,
    end_epoch_s: u64,
    entity_rows: usize,
    total_rows: usize,
}

fn build_fixture(entity_rows: usize, pose_rows: usize, temp_rows: usize) -> MultiTableFixture {
    let ent_ids: Vec<PrescribedId> = (0..40).map(|i| demo(&format!("ent_{i}"))).collect();
    let pose_ids: Vec<PrescribedId> = (0..30).map(|i| demo(&format!("pose_{i}"))).collect();
    let temp_ids: Vec<PrescribedId> = (0..30).map(|i| demo(&format!("thermo_{i}"))).collect();

    let mut ledger = ledger_with_tables(true);
    let chunks = 10usize;
    let ent_chunk = entity_rows / chunks;
    let pose_chunk = pose_rows / chunks;
    let temp_chunk = temp_rows / chunks;
    let stride = ent_chunk.max(pose_chunk).max(temp_chunk) as u64;

    for c in 0..chunks {
        let start_s = c as u64 * stride;
        ledger
            .append(make_entity_batch(&ent_ids, earth(), start_s, ent_chunk))
            .unwrap();
        ledger
            .append(make_pose_batch(&pose_ids, ent_ids[0], start_s, pose_chunk))
            .unwrap();
        ledger
            .append(make_temperature_batch(
                &temp_ids,
                pose_ids[0],
                start_s,
                temp_chunk,
            ))
            .unwrap();
    }

    let end_epoch_s = chunks as u64 * stride;
    MultiTableFixture {
        ledger,
        subset_ids: vec![ent_ids[0], pose_ids[0], temp_ids[0]],
        thermo_id: temp_ids[0],
        mid_epoch_s: end_epoch_s / 2,
        end_epoch_s,
        entity_rows,
        total_rows: entity_rows + pose_rows + temp_rows,
    }
}

fn bench_append(c: &mut Criterion) {
    let mut group = c.benchmark_group("append");
    group.warm_up_time(StdDuration::from_millis(500));
    group.measurement_time(StdDuration::from_secs(2));

    let ids: Vec<PrescribedId> = (0..20).map(|i| demo(&format!("e_{i}"))).collect();
    let small = make_entity_batch(&ids, earth(), 0, 10);
    let large = make_entity_batch(&ids, earth(), 0, 10_000);

    group.throughput(Throughput::Elements(10));
    for (label, multi) in [("10_rows_1_table", false), ("10_rows_3_tables", true)] {
        group.bench_function(label, |b| {
            b.iter_batched(
                || (ledger_with_tables(multi), small.clone()),
                |(mut ledger, batch)| {
                    ledger.append(black_box(batch)).unwrap();
                    black_box(ledger)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.sample_size(25);
    group.throughput(Throughput::Elements(10_000));
    for (label, multi) in [("10k_rows_1_table", false), ("10k_rows_3_tables", true)] {
        group.bench_function(label, |b| {
            b.iter_batched(
                || (ledger_with_tables(multi), large.clone()),
                |(mut ledger, batch)| {
                    ledger.append(black_box(batch)).unwrap();
                    black_box(ledger)
                },
                BatchSize::SmallInput,
            );
        });
    }

    // 55 batches of 200 rows crosses SEGMENT_THRESHOLD (50) and exercises tail sealing.
    let burst: Vec<RecordBatch> = (0..55u64)
        .map(|i| make_entity_batch(&ids, earth(), i * 200, 200))
        .collect();
    group.sample_size(20);
    group.throughput(Throughput::Elements(55 * 200));
    group.bench_function("seal_55x200_3_tables", |b| {
        b.iter_batched(
            || (ledger_with_tables(true), burst.clone()),
            |(mut ledger, batches)| {
                for batch in batches {
                    ledger.append(black_box(batch)).unwrap();
                }
                black_box(ledger)
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_query_and_current_state(c: &mut Criterion) {
    let fixture = build_fixture(50_000, 25_000, 25_000);
    let t0 = j2000_tai();
    let win_start = t0 + Duration::from_parts(0, fixture.mid_epoch_s * NS_PER_SEC);
    let win_end = t0
        + Duration::from_parts(
            0,
            (fixture.mid_epoch_s + fixture.end_epoch_s / 10) * NS_PER_SEC,
        );
    let filter = SpatiotemporalFilter::new().with_time_range(win_start, win_end);

    let mut q = c.benchmark_group("query");
    q.warm_up_time(StdDuration::from_millis(500));
    q.measurement_time(StdDuration::from_secs(2));
    q.sample_size(25);

    q.throughput(Throughput::Elements(fixture.entity_rows as u64));
    q.bench_function("10pct_window_1_table_50k", |b| {
        b.iter(|| {
            black_box(
                fixture
                    .ledger
                    .query(black_box(&filter), Some(&["entities"]))
                    .unwrap(),
            )
        });
    });

    q.throughput(Throughput::Elements(fixture.total_rows as u64));
    q.bench_function("10pct_window_all_tables_100k", |b| {
        b.iter(|| black_box(fixture.ledger.query(black_box(&filter), None).unwrap()));
    });
    q.finish();

    let mut cs = c.benchmark_group("current_state");
    cs.warm_up_time(StdDuration::from_millis(500));
    cs.measurement_time(StdDuration::from_secs(2));
    cs.sample_size(20);
    cs.throughput(Throughput::Elements(fixture.total_rows as u64));

    cs.bench_function("all_100_entities_100k", |b| {
        b.iter(|| black_box(fixture.ledger.current_state(None, Some(t0), None).unwrap()));
    });

    cs.bench_function("3_entities_100k", |b| {
        b.iter(|| {
            black_box(
                fixture
                    .ledger
                    .current_state(Some(black_box(&fixture.subset_ids)), Some(t0), None)
                    .unwrap(),
            )
        });
    });
    cs.finish();

    let mut res = c.benchmark_group("resolve_to_root");
    res.warm_up_time(StdDuration::from_millis(500));
    res.measurement_time(StdDuration::from_secs(2));
    let latest_ep = t0 + Duration::from_parts(0, fixture.end_epoch_s * NS_PER_SEC);
    let hist_ep = t0 + Duration::from_parts(0, fixture.mid_epoch_s * NS_PER_SEC);

    res.bench_function("3_hop_cross_table_latest_cache", |b| {
        b.iter(|| {
            black_box(
                fixture
                    .ledger
                    .resolve_to_root(black_box(fixture.thermo_id), black_box(latest_ep))
                    .unwrap(),
            )
        });
    });

    res.bench_function("3_hop_cross_table_historical_index", |b| {
        b.iter(|| {
            black_box(
                fixture
                    .ledger
                    .resolve_to_root(black_box(fixture.thermo_id), black_box(hist_ep))
                    .unwrap(),
            )
        });
    });
    res.finish();
}

fn bench_ipc(c: &mut Criterion) {
    let fixture = build_fixture(20_000, 15_000, 15_000);
    let files = fixture.ledger.to_ipc_files().unwrap();
    let total_bytes: u64 = files.iter().map(|(_, b)| b.len() as u64).sum();

    let mut group = c.benchmark_group("ipc");
    group.warm_up_time(StdDuration::from_millis(500));
    group.measurement_time(StdDuration::from_secs(2));
    group.sample_size(20);
    group.throughput(Throughput::Bytes(total_bytes));

    group.bench_function("to_ipc_files_50k_3_tables", |b| {
        b.iter(|| black_box(fixture.ledger.to_ipc_files().unwrap()));
    });

    group.bench_function("from_ipc_files_50k_3_tables", |b| {
        b.iter(|| black_box(Ledger::from_ipc_files(black_box(&files)).unwrap()));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_append,
    bench_query_and_current_state,
    bench_ipc
);
criterion_main!(benches);
