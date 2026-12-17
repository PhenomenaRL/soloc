use std::path::{Path, PathBuf};
use std::sync::Arc;

use anise::almanac::metaload::MetaAlmanac;
use anise::almanac::Almanac;
use arrow::datatypes::SchemaRef;
use serde::Deserialize;
use tokio::signal::unix::{signal, SignalKind};
use tonic::transport::Server;

mod service;
mod state;

use service::SolocFlightService;
use state::{LedgerStore, ServerState};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Server configuration loaded from `config.toml` (or `$SOLOC_CONFIG`).
///
/// All fields are optional and fall back to sensible defaults so the server
/// can start with zero configuration for local development.
#[derive(Deserialize, Default)]
struct Config {
    #[serde(default)]
    server: ServerConfig,
    #[serde(default)]
    storage: StorageConfig,
    #[serde(default)]
    ephemeris: EphemerisConfig,
}

#[derive(Deserialize)]
struct ServerConfig {
    /// TCP address to bind. Default: `0.0.0.0:50051`.
    #[serde(default = "default_bind")]
    bind: String,
    /// Largest gRPC message accepted or sent, in bytes. Default: 64 MiB (tonic's own is 4 MiB).
    #[serde(default = "default_max_message_size")]
    max_message_size: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            max_message_size: default_max_message_size(),
        }
    }
}

fn default_max_message_size() -> usize {
    service::DEFAULT_MAX_MESSAGE_SIZE
}

fn default_bind() -> String {
    "0.0.0.0:50051".to_string()
}

/// Persistence configuration for the ledger.
///
/// When omitted the server runs entirely in memory and all data is lost on shutdown.
///
/// `ledger_url` takes priority over `ledger_path` when both are set.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct StorageConfig {
    /// Object-store prefix the ledger's files go under, e.g.:
    ///   `s3://my-bucket/soloc/ledger`
    ///   `gs://my-bucket/soloc/ledger`
    ///   `az://my-container/soloc/ledger`
    ///   `file:///var/data/ledger`
    /// Resolved at startup (a bad URL stops it); loaded on startup, saved on clean shutdown.
    /// Credentials are resolved from the standard environment-variable chain.
    ledger_url: Option<String>,
    /// Local directory for the ledger's files. Used when `ledger_url` is not set.
    ledger_path: Option<String>,
    /// Tables a fresh ledger starts with (`[[storage.tables]]`). Applied only when no saved
    /// ledger exists; after that the saved ledger defines its tables, and more are added with
    /// the `add_table` action. Absent: the ledger starts with no tables.
    #[serde(default)]
    tables: Vec<TableConfig>,
    /// Cap on the ledger's resident memory, e.g. `"5GB"`, `"512MiB"` or `"1000000"` (bytes).
    /// When over it, the oldest rows are evicted for good, except each entity's latest row.
    /// Absent: every row is kept.
    memory_limit: Option<String>,
}

/// One `[[storage.tables]]` entry: a name and exactly one of `schema` or `builtin`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TableConfig {
    name: String,
    /// Path to a zero-row Arrow IPC file holding the schema (e.g. a saved table file).
    schema: Option<String>,
    /// A first-party schema: `entity`, `pose` or `temperature`.
    builtin: Option<String>,
}

impl TableConfig {
    /// The table's name and schema, read from its file or looked up among the built-ins.
    fn resolve(&self) -> Result<(String, SchemaRef), String> {
        let schema = match (&self.schema, &self.builtin) {
            (Some(path), None) => spacetimestamp::ipc::read_file_schema(Path::new(path))?,
            (None, Some(name)) => builtin_schema(name)?,
            _ => {
                return Err(format!(
                    "table '{}': give exactly one of `schema` or `builtin`",
                    self.name
                ));
            }
        };
        Ok((self.name.clone(), schema))
    }
}

/// The first-party schema called `name`.
fn builtin_schema(name: &str) -> Result<SchemaRef, String> {
    use soloc_ledger::schemas::{entity, pose, temperature};
    match name {
        "entity" => Ok(entity::entity_schema()),
        "pose" => Ok(pose::pose_schema()),
        "temperature" => Ok(temperature::temperature_schema()),
        other => Err(format!(
            "unknown builtin schema '{other}'; builtins: entity, pose, temperature"
        )),
    }
}

/// The units [`parse_byte_size`] accepts, matched case-insensitively.
const BYTE_UNITS: &[(&str, usize)] = &[
    ("", 1),
    ("B", 1),
    ("KB", 1_000),
    ("MB", 1_000_000),
    ("GB", 1_000_000_000),
    ("TB", 1_000_000_000_000),
    ("KiB", 1 << 10),
    ("MiB", 1 << 20),
    ("GiB", 1 << 30),
    ("TiB", 1 << 40),
];

/// Parses a byte count written as a whole number with an optional unit from
/// [`BYTE_UNITS`]: `"5GB"`, `"512 MiB"`, `"1000000"`.
fn parse_byte_size(text: &str) -> Result<usize, String> {
    let text = text.trim();
    let (digits, unit) = text.split_at(
        text.find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len()),
    );
    let scale = BYTE_UNITS
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(unit.trim()))
        .map(|&(_, scale)| scale);
    match (digits.parse::<usize>(), scale) {
        (Ok(count), Some(scale)) => count
            .checked_mul(scale)
            .ok_or_else(|| format!("byte size '{text}' overflows")),
        _ => Err(format!(
            "invalid byte size '{text}': expected a whole number with an optional unit \
             (B, KB, MB, GB, TB, KiB, MiB, GiB, TiB), e.g. \"5GB\" or \"512MiB\""
        )),
    }
}

/// Ephemeris kernel configuration.
///
/// Resolution order for kernels:
/// 1. `kernels` list in `config.toml`
/// 2. `SOLOC_KERNEL_PATHS` environment variable (colon-separated paths)
/// 3. `MetaAlmanac::latest()` — downloads DE440s + PCK files on first run (~150 MB cached)
/// 4. Empty almanac with a warning — server starts but astronomical transforms will fail
#[derive(Deserialize, Default)]
struct EphemerisConfig {
    /// List of local BSP/PCK/BPC kernel file paths.
    /// Use in production (ECS/EFS) where kernels are pre-mounted.
    #[serde(default)]
    kernels: Vec<String>,
}

/// Loads config from `$SOLOC_CONFIG` or `./config.toml`, or returns defaults when there is no
/// file. A file that exists but cannot be read or parsed is an error.
fn load_config() -> Result<Config, String> {
    let path = std::env::var("SOLOC_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("config.toml"));

    if !path.exists() {
        return Ok(Config::default());
    }
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("failed to read {path:?}: {e}"))?;
    let cfg = toml::from_str(&text).map_err(|e| format!("failed to parse {path:?}: {e}"))?;
    eprintln!("soloc-server: loaded config from {:?}", path);
    Ok(cfg)
}

// ---------------------------------------------------------------------------
// Almanac loading
// ---------------------------------------------------------------------------

fn load_almanac(cfg: &EphemerisConfig) -> Almanac {
    // 1. Explicit kernel list from config.
    if !cfg.kernels.is_empty() {
        let mut almanac = Almanac::default();
        for path in &cfg.kernels {
            match almanac.clone().load(path) {
                Ok(loaded) => {
                    eprintln!("soloc-server: loaded kernel {path}");
                    almanac = loaded;
                }
                Err(e) => eprintln!("soloc-server: WARNING — failed to load kernel '{path}': {e}"),
            }
        }
        return almanac;
    }

    // 2. Fall back to SOLOC_KERNEL_PATHS env var.
    if let Ok(kernel_paths) = std::env::var("SOLOC_KERNEL_PATHS") {
        let mut almanac = Almanac::default();
        for path in kernel_paths.split(':').filter(|p| !p.is_empty()) {
            match almanac.clone().load(path) {
                Ok(loaded) => {
                    eprintln!("soloc-server: loaded kernel {path}");
                    almanac = loaded;
                }
                Err(e) => eprintln!("soloc-server: WARNING — failed to load kernel '{path}': {e}"),
            }
        }
        return almanac;
    }

    // 3. MetaAlmanac auto-download.
    eprintln!("soloc-server: no kernels configured, attempting MetaAlmanac::latest() ...");
    match MetaAlmanac::latest() {
        Ok(almanac) => {
            eprintln!("soloc-server: MetaAlmanac loaded successfully");
            almanac
        }
        Err(e) => {
            eprintln!(
                "soloc-server: WARNING — MetaAlmanac::latest() failed ({e}). \
                 Astronomical frame transforms will not work. \
                 Set 'ephemeris.kernels' in config.toml or SOLOC_KERNEL_PATHS."
            );
            Almanac::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = load_config()?;

    let addr = cfg.server.bind.parse()?;
    let almanac = load_almanac(&cfg.ephemeris);

    let ledger_path = cfg.storage.ledger_path.map(PathBuf::from);
    let ledger_store = (cfg.storage.ledger_url.as_deref())
        .map(LedgerStore::parse)
        .transpose()
        .map_err(|e| format!("storage.ledger_url: {e}"))?;
    let seed_tables = (cfg.storage.tables.iter())
        .map(TableConfig::resolve)
        .collect::<Result<Vec<_>, String>>()
        .map_err(|e| format!("storage.tables: {e}"))?;
    let memory_limit = cfg
        .storage
        .memory_limit
        .as_deref()
        .map(parse_byte_size)
        .transpose()
        .map_err(|e| format!("storage.memory_limit: {e}"))?;

    let state = Arc::new(
        ServerState::new(
            almanac,
            ledger_path,
            ledger_store,
            &seed_tables,
            memory_limit,
        )
        .await?,
    );
    let service = SolocFlightService::new(state.clone());

    // SIGTERM handler: drain in-flight requests then save the ledger.
    // This is the safety-net path; the nominal path is DoAction("save_ledger").
    let mut sigterm = signal(SignalKind::terminate())?;
    let shutdown = async move {
        sigterm.recv().await;
    };

    eprintln!("soloc-server listening on {addr}");
    Server::builder()
        .add_service(service.into_server(cfg.server.max_message_size))
        .serve_with_shutdown(addr, shutdown)
        .await?;

    eprintln!("soloc-server: shutdown signal received, saving ledger ...");
    state.persist_ledger().await;
    eprintln!("soloc-server: goodbye");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The message size defaults the same way whether `[server]` is absent or present
    /// without the key, and a configured value is read.
    #[test]
    fn test_max_message_size_defaults_and_parses() {
        let default = service::DEFAULT_MAX_MESSAGE_SIZE;
        assert_eq!(Config::default().server.max_message_size, default);
        let parsed: Config = toml::from_str("[server]\nbind = \"127.0.0.1:1\"").unwrap();
        assert_eq!(parsed.server.max_message_size, default);
        let parsed: Config = toml::from_str("[server]\nmax_message_size = 1024").unwrap();
        assert_eq!(parsed.server.max_message_size, 1024);
    }

    /// A removed or misspelt `[storage]` key is an error naming it, not silently ignored.
    #[test]
    fn test_storage_rejects_unknown_keys() {
        let err = toml::from_str::<Config>("[storage]\nid_column = \"entity_id\"")
            .err()
            .expect("an unknown [storage] key must not parse");
        assert!(err.to_string().contains("id_column"), "{err}");
    }

    /// `[[storage.tables]]` entries resolve from a built-in or a schema file, and need
    /// exactly one of the two.
    #[test]
    fn test_storage_tables_resolve() {
        let schema_file = std::env::temp_dir().join("soloc_server_config_schema.arrow");
        let temperatures = soloc_ledger::schemas::temperature::temperature_schema();
        spacetimestamp::ipc::write_file(&schema_file, &[], &temperatures).unwrap();

        let toml = format!(
            "[[storage.tables]]\nname = \"entities\"\nbuiltin = \"entity\"\n\
             [[storage.tables]]\nname = \"temperatures\"\nschema = \"{}\"\n",
            schema_file.display()
        );
        let cfg: Config = toml::from_str(&toml).unwrap();
        let tables: Vec<(String, SchemaRef)> = (cfg.storage.tables.iter())
            .map(|t| t.resolve().unwrap())
            .collect();
        assert_eq!(tables[0].0, "entities");
        assert_eq!(tables[0].1, soloc_ledger::schemas::entity::entity_schema());
        assert_eq!(tables[1].1, temperatures);
        std::fs::remove_file(&schema_file).ok();

        for bad in [
            "[[storage.tables]]\nname = \"x\"\n",
            "[[storage.tables]]\nname = \"x\"\nbuiltin = \"entity\"\nschema = \"s.arrow\"\n",
            "[[storage.tables]]\nname = \"x\"\nbuiltin = \"robot\"\n",
        ] {
            let cfg: Config = toml::from_str(bad).unwrap();
            assert!(cfg.storage.tables[0].resolve().is_err(), "{bad}");
        }
    }

    #[test]
    fn test_memory_limit_is_absent_by_default() {
        assert_eq!(Config::default().storage.memory_limit, None);
        let parsed: Config = toml::from_str("[storage]\nledger_path = \"l.arrows\"").unwrap();
        assert_eq!(parsed.storage.memory_limit, None);
        let parsed: Config = toml::from_str("[storage]\nmemory_limit = \"5GB\"").unwrap();
        assert_eq!(parsed.storage.memory_limit.as_deref(), Some("5GB"));
    }

    #[test]
    fn test_parse_byte_size_units() {
        for (text, bytes) in [
            ("1000000", 1_000_000),
            ("5GB", 5_000_000_000),
            ("512MiB", 512 << 20),
            ("512 mib", 512 << 20),
            (" 2 KB ", 2_000),
            ("7B", 7),
            ("1TiB", 1 << 40),
        ] {
            assert_eq!(parse_byte_size(text), Ok(bytes), "{text:?}");
        }
    }

    #[test]
    fn test_parse_byte_size_rejects_bad_input() {
        for text in [
            "",
            "GB",
            "1.5GB",
            "-1",
            "5 XB",
            "5GBB",
            "99999999999999999999",
        ] {
            assert!(
                parse_byte_size(text).is_err(),
                "{text:?} should be rejected"
            );
        }
        assert!(
            parse_byte_size("18446744073709551615GB").is_err(),
            "overflow"
        );
    }
}
