use anise::almanac::Almanac;
use object_store::path::Path as StorePath;
use object_store::{ObjectStore, ObjectStoreExt};
use soloc_ledger::ledger::{Ledger, MANIFEST_FILE, NAMES_FILE};
use soloc_ledger::schemas::entity::entity_schema;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

pub struct ServerState {
    pub ledger: Arc<RwLock<Ledger>>,
    pub almanac: Arc<RwLock<Almanac>>,
    /// Local directory for the saved ledger.
    pub ledger_path: Option<PathBuf>,
    /// Object-store location for the saved ledger. When set, takes priority over
    /// `ledger_path` for both load-on-startup and save-on-shutdown.
    pub ledger_store: Option<LedgerStore>,
    /// `storage.memory_limit` in bytes, applied to every ledger the server holds, including
    /// one replaced by the `load_ledger` action.
    pub memory_limit: Option<usize>,
}

impl ServerState {
    pub async fn new(
        almanac: Almanac,
        ledger_path: Option<PathBuf>,
        ledger_store: Option<LedgerStore>,
        schema_path: Option<PathBuf>,
        memory_limit: Option<usize>,
    ) -> Self {
        let mut ledger = if let Some(ref store) = ledger_store {
            match store.load().await {
                Ok(Some(l)) => {
                    eprintln!(
                        "soloc-server: ledger loaded from {} ({})",
                        store.url,
                        describe(&l)
                    );
                    l
                }
                Ok(None) => {
                    eprintln!(
                        "soloc-server: no ledger saved at {} yet; starting empty",
                        store.url
                    );
                    new_empty_ledger(&schema_path)
                }
                Err(e) => {
                    eprintln!(
                        "soloc-server: WARNING — object-store load failed: {e}. \
                         Starting with empty ledger."
                    );
                    new_empty_ledger(&schema_path)
                }
            }
        } else {
            let loaded = ledger_path.as_ref().filter(|p| p.exists()).and_then(|p| {
                match Ledger::load_ipc(p) {
                    Ok(l) => {
                        eprintln!(
                            "soloc-server: ledger loaded from {:?} ({})",
                            p,
                            describe(&l)
                        );
                        Some(l)
                    }
                    Err(e) => {
                        eprintln!(
                            "soloc-server: WARNING — failed to load ledger from {:?}: {e}",
                            p
                        );
                        None
                    }
                }
            });
            loaded.unwrap_or_else(|| new_empty_ledger(&schema_path))
        };

        // Stores the limit that took effect, so `load_ledger` never re-applies a refused one.
        let memory_limit = match ledger.set_memory_limit(memory_limit) {
            Ok(()) => {
                if let Some(limit) = memory_limit {
                    eprintln!(
                        "soloc-server: memory limit {limit} bytes ({})",
                        describe(&ledger)
                    );
                }
                memory_limit
            }
            Err(e) => {
                eprintln!("soloc-server: WARNING — memory_limit ignored: {e}. Keeping every row.");
                None
            }
        };

        Self {
            ledger: Arc::new(RwLock::new(ledger)),
            almanac: Arc::new(RwLock::new(almanac)),
            ledger_path,
            ledger_store,
            memory_limit,
        }
    }

    /// Persists the ledger to the configured object store (if set) or the local directory.
    pub async fn persist_ledger(&self) {
        if let Some(ref store) = self.ledger_store {
            // Serialize while holding the lock, then release it BEFORE awaiting the
            // network upload. Holding a std lock across an await blocks executor
            // threads and can deadlock (clippy: await_holding_lock).
            let serialized = match self.ledger.read() {
                Ok(ledger) => match ledger.to_ipc_files() {
                    Ok(files) => Some((files, describe(&ledger))),
                    Err(e) => {
                        eprintln!("soloc-server: WARNING — ledger serialization failed: {e}");
                        None
                    }
                },
                Err(_) => {
                    eprintln!("soloc-server: WARNING — ledger lock poisoned, skipping save");
                    None
                }
            };
            if let Some((files, size)) = serialized {
                match store.save(files).await {
                    Ok(()) => eprintln!("soloc-server: ledger saved to {} ({size})", store.url),
                    Err(e) => {
                        eprintln!("soloc-server: WARNING — object-store upload failed: {e}")
                    }
                }
            }
            return;
        }

        if let Some(ref path) = self.ledger_path {
            match self.ledger.read() {
                Ok(ledger) => {
                    if let Err(e) = ledger.save_ipc(path) {
                        eprintln!(
                            "soloc-server: WARNING — failed to save ledger to {:?}: {e}",
                            path
                        );
                    } else {
                        eprintln!(
                            "soloc-server: ledger saved to {:?} ({})",
                            path,
                            describe(&ledger)
                        );
                    }
                }
                Err(_) => {
                    eprintln!("soloc-server: WARNING — ledger lock poisoned, skipping save")
                }
            }
        }
    }
}

/// A ledger's size as the server reports it in log lines and action replies.
pub fn describe(ledger: &Ledger) -> String {
    format!(
        "{} batches, {:.1} MB resident",
        ledger.len(),
        ledger.resident_bytes() as f64 / 1e6
    )
}

/// An empty ledger with the server's one table, `entities`, for `schema`.
fn ledger_with_table(schema: &arrow::datatypes::SchemaRef) -> Result<Ledger, String> {
    let mut ledger = Ledger::new();
    ledger.add_table("entities", schema)?;
    Ok(ledger)
}

/// Creates an empty ledger using `schema_path` (if provided) or the default entity schema.
fn new_empty_ledger(schema_path: &Option<PathBuf>) -> Ledger {
    if let Some(ref path) = schema_path {
        match spacetimestamp::ipc::read_file_schema(path) {
            Ok(schema) => match ledger_with_table(&schema) {
                Ok(l) => {
                    eprintln!("soloc-server: empty ledger created from schema {:?}", path);
                    return l;
                }
                Err(e) => eprintln!(
                    "soloc-server: WARNING — schema_path schema is invalid: {e}. \
                         Falling back to entity schema."
                ),
            },
            Err(e) => eprintln!(
                "soloc-server: WARNING — failed to read schema_path {:?}: {e}. \
                 Falling back to entity schema.",
                path
            ),
        }
    }

    ledger_with_table(&entity_schema()).expect("entity_schema is always a valid ledger schema")
}

/// Where a saved ledger lives in an object store: the store, and the prefix its files go
/// under (the layout of [`Ledger::save_ipc`]).
pub struct LedgerStore {
    store: Box<dyn ObjectStore>,
    prefix: StorePath,
    /// The URL this was resolved from, for log lines.
    pub url: String,
}

impl LedgerStore {
    /// Resolves an object-store URL such as `s3://bucket/soloc/ledger` or
    /// `file:///var/data/ledger`. Credentials come from the standard environment variables.
    pub fn parse(url: &str) -> Result<Self, String> {
        let parsed = url::Url::parse(url).map_err(|e| format!("invalid object-store URL: {e}"))?;
        let (store, prefix) = object_store::parse_url(&parsed)
            .map_err(|e| format!("object-store URL '{url}' parse failed: {e}"))?;
        Ok(Self {
            store,
            prefix,
            url: url.to_string(),
        })
    }

    /// The store path of `file`, a path relative to the saved ledger (e.g. `tables/x.arrow`).
    fn path(&self, file: &str) -> StorePath {
        file.split('/')
            .fold(self.prefix.clone(), |path, part| path.join(part))
    }

    /// The bytes of `file`, or `None` if it does not exist.
    async fn get(&self, file: &str) -> Result<Option<Vec<u8>>, String> {
        let read = match self.store.get(&self.path(file)).await {
            Ok(result) => result.bytes().await,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(e) => Err(e),
        };
        read.map(|bytes| Some(bytes.to_vec()))
            .map_err(|e| format!("object-store get '{}/{file}' failed: {e}", self.url))
    }

    /// The saved ledger, or `None` if nothing has been saved here (no manifest).
    pub async fn load(&self) -> Result<Option<Ledger>, String> {
        let Some(manifest) = self.get(MANIFEST_FILE).await? else {
            return Ok(None);
        };
        let table_files = Ledger::manifest_files(&manifest)?;
        let mut files = vec![(MANIFEST_FILE.to_string(), manifest)];
        for file in table_files {
            let bytes = (self.get(&file).await?).ok_or_else(|| {
                format!(
                    "'{}/{file}', which the manifest names, is missing",
                    self.url
                )
            })?;
            files.push((file, bytes));
        }
        if let Some(names) = self.get(NAMES_FILE).await? {
            files.push((NAMES_FILE.to_string(), names));
        }
        Ledger::from_ipc_files(&files).map(Some)
    }

    /// Writes `files` (from [`Ledger::to_ipc_files`]) in order, so the manifest goes last.
    pub async fn save(&self, files: Vec<(String, Vec<u8>)>) -> Result<(), String> {
        for (file, bytes) in files {
            self.store
                .put(&self.path(&file), bytes.into())
                .await
                .map_err(|e| format!("object-store put '{}/{file}' failed: {e}", self.url))?;
        }
        Ok(())
    }
}
