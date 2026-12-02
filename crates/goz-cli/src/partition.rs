//! Automatic scope partitioning for queries too broad for one reply.
//!
//! The daemon collects and orders a query's whole match set before its first
//! page, so a very broad scope (a whole large volume) can miss the client's
//! first-byte deadline. Instead of failing, the client splits the scope:
//!
//! * each child **folder** of the scope is queried as its own scope (and split
//!   again, recursively, if it too is too broad);
//! * the scope folder's **direct entries** (which no child scope covers: a
//!   scope returns descendants only) are read from the filesystem and filtered
//!   with [`goz_core::query::entry_matches`], the engine's own predicate (a
//!   goz-core test pins the two together);
//! * reparse-point folders (junctions, symlinks, folder mounts) are listed but
//!   not descended: the index stores no children under them for this volume,
//!   so the unpartitioned query would not return any either.
//!
//! The union is then ordered with the daemon's sort keys and cut to the
//! requested limit, so it holds exactly the unpartitioned query's matches. Only
//! the relative order of rows with EQUAL sort keys may differ (the daemon breaks
//! such ties by internal index order, which a client cannot see); a path sort has
//! no ties. Partitions are queried at slightly different moments, so a file
//! created or moved between two partition requests is seen as of its partition.

use crate::client::{Client, ClientError, FIRST_BYTE_DEADLINE};
use goz_core::fold::fold;
use goz_core::proto::{QueryRequest, QueryResults, Request, Response, ResultItem};
use goz_core::query::{ParsedQuery, entry_matches};
use goz_core::types::{SortDir, SortKey, SortSpec};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::time::Duration;

/// Last-resort first-byte budget: a scope that cannot be partitioned further
/// (unlistable folder, or the depth cap) is asked once more with this patience.
const LAST_RESORT_DEADLINE: Duration = Duration::from_secs(600);

/// Partitioning never recurses deeper than this; past it the last-resort
/// deadline applies. Far beyond any real folder depth that is still "too broad".
const MAX_DEPTH: usize = 64;

const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;

/// Why a (possibly partitioned) fetch failed.
pub(crate) enum FetchError {
    Client(ClientError),
    /// The daemon rejected the query (bad query): exit 4.
    Daemon(String),
    /// The daemon answered with something that is not a results reply.
    Unexpected,
}

impl From<ClientError> for FetchError {
    fn from(e: ClientError) -> Self {
        Self::Client(e)
    }
}

/// The first-byte deadline, overridable for tuning and for tests through
/// `GOZ_FIRST_BYTE_MS` (0 forces partitioning at every level).
pub(crate) fn first_byte_deadline() -> Duration {
    std::env::var("GOZ_FIRST_BYTE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(FIRST_BYTE_DEADLINE)
}

pub(crate) struct Partitioner<'a> {
    base: &'a QueryRequest,
    parsed: &'a ParsedQuery,
    insecure: bool,
    first_byte: Duration,
    /// Volume mount prefixes (longest first), fetched on the first split.
    prefixes: Option<Vec<String>>,
    /// Whether any split happened (the merged set must then be re-ordered).
    pub(crate) split: bool,
}

impl<'a> Partitioner<'a> {
    pub(crate) fn new(base: &'a QueryRequest, parsed: &'a ParsedQuery, insecure: bool) -> Self {
        Self {
            base,
            parsed,
            insecure,
            first_byte: first_byte_deadline(),
            prefixes: None,
            split: false,
        }
    }

    /// Runs the query, partitioning on first-byte timeouts. `conn` is the
    /// already-open connection, used for the first request only (a timed-out
    /// connection is never reused).
    pub(crate) fn fetch(&mut self, conn: Client) -> Result<QueryResults, FetchError> {
        let scope = self.base.scope.clone();
        let mut results = match self.one(Some(conn), scope.as_deref(), self.first_byte) {
            Err(FetchError::Client(ClientError::FirstByteTimeout)) => match scope.as_deref() {
                Some(s) => self.split_scope(s, 0)?,
                None => self.split_volumes()?,
            },
            other => other?,
        };
        if self.split {
            order_and_limit(&mut results, self.base.sort, self.base.limit);
        }
        Ok(results)
    }

    /// One request for `scope` on `conn` (or a fresh connection).
    fn one(
        &self,
        conn: Option<Client>,
        scope: Option<&str>,
        first_byte: Duration,
    ) -> Result<QueryResults, FetchError> {
        let mut conn = match conn {
            Some(c) => c,
            None => Client::connect(self.insecure)?,
        };
        let mut req = self.base.clone();
        req.scope = scope.map(str::to_owned);
        match conn.request(&Request::Query(req), first_byte)? {
            Response::Results(r) => Ok(r),
            Response::Error { message, .. } => Err(FetchError::Daemon(message)),
            _ => Err(FetchError::Unexpected),
        }
    }

    /// A scope's results, splitting it if the daemon cannot answer in time.
    fn scope_results(&mut self, scope: &str, depth: usize) -> Result<QueryResults, FetchError> {
        match self.one(None, Some(scope), self.first_byte) {
            Err(FetchError::Client(ClientError::FirstByteTimeout)) => {
                self.split_scope(scope, depth)
            }
            other => other,
        }
    }

    fn volume_prefixes(&mut self) -> Result<Vec<String>, FetchError> {
        if let Some(p) = &self.prefixes {
            return Ok(p.clone());
        }
        let mut conn = Client::connect(self.insecure)?;
        let mut v: Vec<String> = match conn.request(&Request::Status, FIRST_BYTE_DEADLINE)? {
            Response::Status(s) => s
                .volumes
                .iter()
                .map(|v| v.mounts.first().unwrap_or(&v.guid).clone())
                .collect(),
            _ => return Err(FetchError::Unexpected),
        };
        v.sort_by_key(|p| std::cmp::Reverse(p.len()));
        self.prefixes = Some(v.clone());
        Ok(v)
    }

    /// Unscoped query: one partition per volume, each scoped at its prefix
    /// (exactly the volumes and the prefixes the daemon iterates).
    fn split_volumes(&mut self) -> Result<QueryResults, FetchError> {
        self.split = true;
        eprintln!("goz: query too broad for one reply; partitioning by volume");
        let mut merged = empty();
        for prefix in self.volume_prefixes()? {
            let r = self.scope_results(&prefix, 1)?;
            absorb(&mut merged, r);
        }
        Ok(merged)
    }

    fn split_scope(&mut self, scope: &str, depth: usize) -> Result<QueryResults, FetchError> {
        if depth >= MAX_DEPTH {
            return self.one(None, Some(scope), LAST_RESORT_DEADLINE);
        }
        let mut children: Vec<std::fs::DirEntry> = match std::fs::read_dir(scope) {
            Ok(rd) => match rd.collect::<Result<_, _>>() {
                Ok(v) => v,
                Err(_) => return self.one(None, Some(scope), LAST_RESORT_DEADLINE),
            },
            // Cannot list it from this (unelevated) client: the daemon still can,
            // given time.
            Err(_) => return self.one(None, Some(scope), LAST_RESORT_DEADLINE),
        };
        self.split = true;
        if depth == 0 {
            eprintln!("goz: '{scope}' is too broad for one reply; partitioning by subfolder");
        }
        children.sort_by_key(|e| e.file_name());
        let prefixes = self.volume_prefixes()?;
        let mount_len = prefixes
            .iter()
            .find(|p| starts_with_ci(scope, p))
            .map(|p| p.len());
        let base = scope.trim_end_matches(['\\', '/']);
        let mut merged = empty();
        for child in children {
            // The file's own record (what the index holds: $STANDARD_INFORMATION
            // times, real $DATA size), without following reparse points. Only if
            // that open is refused, fall back to the directory listing's copy
            // (FindNextFile), which needs no access but can lag behind.
            let md = match std::fs::symlink_metadata(child.path()) {
                Ok(m) => m,
                Err(_) => match child.metadata() {
                    Ok(m) => m,
                    Err(_) => continue,
                },
            };
            let attrs = md.file_attributes();
            let is_dir = attrs & FILE_ATTRIBUTE_DIRECTORY != 0;
            let reparse = attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0;
            let units: Vec<u16> = child.file_name().encode_wide().collect();
            let mut name = Vec::with_capacity(units.len());
            let lossless = goz_core::wtf8::from_utf16(&units, &mut name);
            let path = format!("{base}\\{}", child.file_name().to_string_lossy());
            let size = (!is_dir).then(|| md.file_size());
            // Volume-relative path, as the engine matches path terms.
            let rel: Vec<u8> = match mount_len {
                Some(n) => {
                    let mut full: Vec<u16> = std::ffi::OsStr::new(base).encode_wide().collect();
                    full.push(u16::from(b'\\'));
                    full.extend_from_slice(&units);
                    let mut w = Vec::new();
                    goz_core::wtf8::from_utf16(&full, &mut w);
                    w.get(n..).unwrap_or_default().to_vec()
                }
                None => name.clone(),
            };
            if entry_matches(self.parsed, &name, &rel, is_dir, size) {
                merged.total += 1;
                merged.items.push(ResultItem {
                    path_u16: (!lossless).then(|| {
                        let mut v: Vec<u16> = std::ffi::OsStr::new(base).encode_wide().collect();
                        v.push(u16::from(b'\\'));
                        v.extend_from_slice(&units);
                        v
                    }),
                    path: path.clone(),
                    size,
                    mtime_ft: Some(md.last_write_time() as i64),
                    is_dir,
                });
            }
            if is_dir && !reparse {
                let r = self.scope_results(&path, depth + 1)?;
                absorb(&mut merged, r);
            }
        }
        Ok(merged)
    }
}

fn empty() -> QueryResults {
    QueryResults {
        total: 0,
        items: Vec::new(),
        more: false,
        volumes_incomplete: false,
        metadata_pending: false,
        generation: 0,
    }
}

fn absorb(into: &mut QueryResults, from: QueryResults) {
    into.total += from.total;
    into.items.extend(from.items);
    into.volumes_incomplete |= from.volumes_incomplete;
    into.metadata_pending |= from.metadata_pending;
    into.generation = into.generation.max(from.generation);
}

fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn path_bytes(it: &ResultItem) -> Vec<u8> {
    match &it.path_u16 {
        Some(u) => {
            let mut w = Vec::new();
            goz_core::wtf8::from_utf16(u, &mut w);
            w
        }
        None => it.path.as_bytes().to_vec(),
    }
}

/// Orders merged partitions with the daemon's sort keys (folded name / folded
/// full path / size / mtime; see `sort_collected` in goz-daemon) and applies
/// the limit. Stable: equal keys keep partition order.
pub(crate) fn order_and_limit(r: &mut QueryResults, sort: SortSpec, limit: Option<u32>) {
    use std::cmp::Reverse;
    let desc = sort.dir == SortDir::Desc;
    let items = &mut r.items;
    match sort.key {
        SortKey::Name => {
            let key = |it: &ResultItem| {
                let p = path_bytes(it);
                let ns = p.iter().rposition(|&b| b == b'\\').map_or(0, |i| i + 1);
                fold(&p[ns..])
            };
            if desc {
                items.sort_by_cached_key(|it| Reverse(key(it)));
            } else {
                items.sort_by_cached_key(key);
            }
        }
        SortKey::Path => {
            if desc {
                items.sort_by_cached_key(|it| Reverse(fold(&path_bytes(it))));
            } else {
                items.sort_by_cached_key(|it| fold(&path_bytes(it)));
            }
        }
        SortKey::Size => {
            if desc {
                items.sort_by_key(|it| Reverse(it.size.unwrap_or(0)));
            } else {
                items.sort_by_key(|it| it.size.unwrap_or(0));
            }
        }
        SortKey::DateModified => {
            if desc {
                items.sort_by_key(|it| Reverse(it.mtime_ft.unwrap_or(i64::MIN)));
            } else {
                items.sort_by_key(|it| it.mtime_ft.unwrap_or(i64::MIN));
            }
        }
    }
    if let Some(n) = limit {
        items.truncate(n as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(path: &str, size: u64, mtime: i64) -> ResultItem {
        ResultItem {
            path: path.into(),
            path_u16: None,
            size: Some(size),
            mtime_ft: Some(mtime),
            is_dir: false,
        }
    }

    fn paths(r: &QueryResults) -> Vec<&str> {
        r.items.iter().map(|i| i.path.as_str()).collect()
    }

    #[test]
    fn merged_partitions_are_reordered_and_limited() {
        let mut r = empty();
        // Two partitions, each ordered on its own.
        absorb(
            &mut r,
            QueryResults {
                total: 2,
                items: vec![item("C:\\b\\Alpha", 5, 1), item("C:\\b\\zeta", 1, 3)],
                ..empty()
            },
        );
        absorb(
            &mut r,
            QueryResults {
                total: 5,
                items: vec![item("C:\\a\\beta", 9, 2), item("C:\\a\\Gamma", 3, 0)],
                volumes_incomplete: true,
                generation: 7,
                ..empty()
            },
        );
        assert_eq!(r.total, 7);
        assert!(r.volumes_incomplete);
        assert_eq!(r.generation, 7);

        let mut by_name = r.clone();
        order_and_limit(&mut by_name, SortSpec::default_for(SortKey::Name), None);
        assert_eq!(
            paths(&by_name),
            ["C:\\b\\Alpha", "C:\\a\\beta", "C:\\a\\Gamma", "C:\\b\\zeta"]
        );

        let mut by_path = r.clone();
        order_and_limit(&mut by_path, SortSpec::default_for(SortKey::Path), Some(3));
        assert_eq!(
            paths(&by_path),
            ["C:\\a\\beta", "C:\\a\\Gamma", "C:\\b\\Alpha"]
        );

        let mut by_size = r.clone();
        order_and_limit(&mut by_size, SortSpec::default_for(SortKey::Size), Some(2));
        assert_eq!(paths(&by_size), ["C:\\a\\beta", "C:\\b\\Alpha"]);

        let mut by_date = r;
        order_and_limit(
            &mut by_date,
            SortSpec::default_for(SortKey::DateModified),
            None,
        );
        assert_eq!(paths(&by_date)[0], "C:\\b\\zeta");
    }

    #[test]
    fn prefix_match_is_case_insensitive_and_char_safe() {
        assert!(starts_with_ci("c:\\Users", "C:\\"));
        assert!(!starts_with_ci("C:", "C:\\"));
        assert!(!starts_with_ci("ç:\\x", "C:\\"));
    }
}
