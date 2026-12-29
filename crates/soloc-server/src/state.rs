use anise::almanac::Almanac;
use arrow::datatypes::SchemaRef;
use object_store::path::Path as StorePath;
use object_store::{ObjectStore, ObjectStoreExt};
use soloc_ledger::ledger::{Ledger, MANIFEST_FILE, NAMES_FILE};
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
    /// Loads the saved ledger from `ledger_store` (or else the `ledger_path` directory), or,
    /// when nothing is saved yet, starts a fresh ledger with `seed_tables`. A saved ledger that
    /// fails to load is an error, so a shutdown save can never overwrite it.
    pub async fn new(
        almanac: Almanac,
        ledger_path: Option<PathBuf>,
        ledger_store: Option<LedgerStore>,
        seed_tables: &[(String, SchemaRef)],
        memory_limit: Option<usize>,
    ) -> Result<Self, String> {
        let saved = match (&ledger_store, ledger_path.as_ref().filter(|p| p.exists())) {
            (Some(store), _) => (store.load().await)
                .map_err(|e| format!("loading the ledger from {}: {e}", store.url))?
                .map(|l| (l, store.url.clone())),
            (None, Some(dir)) => {
                let l = Ledger::load_ipc(dir)
                    .map_err(|e| format!("loading the ledger from {}: {e}", dir.display()))?;
                Some((l, dir.display().to_string()))
            }
            (None, None) => None,
        };
        let mut ledger = match saved {
            Some((l, from)) => {
                eprintln!("soloc-server: ledger loaded from {from} ({})", describe(&l));
                if !seed_tables.is_empty() {
                    eprintln!(
                        "soloc-server: storage.tables not applied: the saved ledger defines its \
                         tables"
                    );
                }
                l
            }
            None => {
                let l = seed_ledger(seed_tables)?;
                let tables: Vec<&str> = l.table_names().collect();
                eprintln!("soloc-server: no saved ledger; starting with tables {tables:?}");
                l
            }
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

        Ok(Self {
            ledger: Arc::new(RwLock::new(ledger)),
            almanac: Arc::new(RwLock::new(almanac)),
            ledger_path,
            ledger_store,
            memory_limit,
        })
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

/// A fresh ledger with `tables`.
fn seed_ledger(tables: &[(String, SchemaRef)]) -> Result<Ledger, String> {
    let mut ledger = Ledger::new();
    for (name, schema) in tables {
        (ledger.add_table(name, schema)).map_err(|e| format!("storage.tables: {e}"))?;
    }
    Ok(ledger)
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
