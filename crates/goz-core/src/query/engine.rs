//! The query executor: compile a [`ParsedQuery`] into finders, scan the
//! index, apply scope and sort, and return a page of hits.
//!
//! The scan matches each candidate against the index's precomputed folded name
//! (case-insensitive queries) and tests the cheapest predicates first: kind and
//! size, then name substrings and wildcards, then ext, then (only for
//! survivors) scope ancestry and the reconstructed full path. Path reconstruction, the one expensive step, is
//! deferred until a candidate has passed everything else.

use super::parse::{CodePointBuf, Filters, Kind, ParsedQuery, SizeRange};
use crate::index::VolumeIndex;
use crate::types::{EntryIdx, SortDir, SortKey, SortSpec};
use memchr::memmem;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::borrow::Cow;

/// One matched entry. The daemon prepends the volume mount prefix to `path`
/// and formats `mtime` for display.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryHit {
    pub idx: EntryIdx,
    /// Full path within the volume (WTF-8, no mount prefix).
    pub path: Vec<u8>,
    pub is_dir: bool,
    pub size: Option<u64>,
    pub mtime: Option<i64>,
}

/// Result of a query: the requested page plus the full match count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryOutcome {
    /// Total matches before offset/limit (es `totitems` semantics).
    pub total: u64,
    /// The requested page of hits, ordered per [`Self::sorted`].
    pub hits: Vec<QueryHit>,
    /// Whether [`Self::hits`] is already in sort order.
    ///
    /// `false` means the executor declined to order under the index lock and
    /// the CALLER must sort before any k-way merge that assumes sorted runs.
    /// Always `true` from [`run_query`], always `false` from
    /// [`run_query_unsorted`]; only [`run_query_deferrable`] varies.
    pub sorted: bool,
}

/// A [`ParsedQuery`]'s substring needles prebuilt into finders once (rather
/// than per candidate). The remaining predicates (wildcards, filters) are read
/// straight off the `ParsedQuery` in the scan loop.
pub struct CompiledQuery<'a> {
    name_finders: Vec<memmem::Finder<'a>>,
    path_finders: Vec<memmem::Finder<'a>>,
    /// The longest literal substring guaranteed present in any match, drawn
    /// from the name terms, from wildcard literals (e.g. `.dll` of `*.dll`), and
    /// from a single `ext:` value (`.ext`). Drives the folded-arena prefilter
    /// scan. `None` when nothing offers a usable literal (then the query
    /// iterates every entry).
    prefilter: Option<Vec<u8>>,
    /// Index in `name_finders` that equals `prefilter` (so name-level checks
    /// skip running the same `memmem` twice on case-insensitive queries).
    prefilter_name_idx: Option<usize>,
}

impl<'a> CompiledQuery<'a> {
    pub fn new(parsed: &'a ParsedQuery) -> Self {
        // The prefilter is the longest literal from any name term, wildcard, or
        // single `ext:` value;
        // every match must contain it, so scanning for it yields a superset of
        // matches that `evaluate` then verifies.
        // Borrow name terms and move owned wildcard/ext literals, materializing
        // exactly one owned Vec at the end instead of cloning every name term
        // and discarding all but the longest.
        let mut prefilter: Option<Cow<'a, [u8]>> = None;
        let mut prefilter_name_idx: Option<usize> = None;
        for (i, term) in parsed.name_terms.iter().enumerate() {
            if term.len() > prefilter.as_ref().map_or(0, |c| c.len()) {
                prefilter = Some(Cow::Borrowed(term.as_slice()));
                prefilter_name_idx = Some(i);
            }
        }
        for w in &parsed.wildcards {
            if let Some(lit) = w.longest_literal()
                && lit.len() > prefilter.as_ref().map_or(0, |c| c.len())
            {
                prefilter = Some(Cow::Owned(lit));
                prefilter_name_idx = None;
            }
        }
        // A single `ext:` value contributes `.ext`, which every match's name
        // contains, so an ext-only query scans the folded arena for `.ext`
        // instead of iterating every entry. Multiple extensions share no single
        // literal, so they keep the slow path.
        if let Some(exts) = &parsed.filters.ext
            && exts.len() == 1
            && !exts[0].is_empty()
        {
            let mut lit = Vec::with_capacity(exts[0].len() + 1);
            lit.push(b'.');
            lit.extend_from_slice(&exts[0]);
            if lit.len() > prefilter.as_ref().map_or(0, |c| c.len()) {
                prefilter = Some(Cow::Owned(lit));
                prefilter_name_idx = None;
            }
        }

        Self {
            name_finders: parsed
                .name_terms
                .iter()
                .map(|t| memmem::Finder::new(t.as_slice()))
                .collect(),
            path_finders: parsed
                .path_terms
                .iter()
                .map(|t| memmem::Finder::new(t.as_slice()))
                .collect(),
            prefilter: prefilter.map(Cow::into_owned),
            prefilter_name_idx,
        }
    }
}

/// A matched entry before its path is reconstructed (deferred to the final
/// page unless a path term or path-sort forces it earlier).
struct Candidate {
    idx: EntryIdx,
    is_dir: bool,
    size: Option<u64>,
    mtime: Option<i64>,
    /// Reconstructed volume-relative path, filled only when needed.
    path: Option<Vec<u8>>,
    /// Precomputed `-sort-path` key: `fold(parent path) + NUL + fold(name)`.
    /// Filled once per candidate for path sorts so the comparator is a plain
    /// byte compare instead of re-folding paths on every comparison.
    sort_key: Option<Vec<u8>>,
}

/// Runs a query over `index`.
///
/// `scope` (if any) restricts results to descendants of that directory entry;
/// the daemon resolves the `-path` folder via [`resolve_scope`]. Results are
/// sorted per `sort`, then `offset`/`limit` select the page; `total` reports
/// the full match count.
///
/// The common case, a case-insensitive query with at least one substring
/// term, scans the index's contiguous folded-name arena with a single
/// prebuilt `memmem` finder (SIMD over the whole buffer), maps each hit back to
/// its entry, and defers path reconstruction to the final page. That keeps the
/// hot path off per-query folding and off per-match path building.
pub fn run_query(
    index: &VolumeIndex,
    parsed: &ParsedQuery,
    scope: Option<EntryIdx>,
    sort: SortSpec,
    offset: u32,
    limit: Option<u32>,
) -> QueryOutcome {
    run_query_impl(index, parsed, scope, Some(sort), offset, limit, false)
}

/// Like [`run_query`], but allowed to hand back an UNSORTED page when ordering
/// under the index lock would buy nothing.
///
/// Ordering inside the lock earns its keep only when the page is a strict slice
/// of the match set: picking which `limit` matches survive needs the index, and
/// only that many paths are then reconstructed. When the page already covers
/// every match there is nothing to pick, so this returns the matches in scan
/// order with [`QueryOutcome::sorted`] set to `false` and leaves the ordering to
/// the caller, which can do it after releasing the lock.
///
/// That distinction is not knowable before the scan (it depends on the match
/// count), which is why it lives here rather than in the caller's dispatch.
///
/// The caller MUST check [`QueryOutcome::sorted`] and sort when it is `false`,
/// before any k-way merge that assumes sorted runs.
pub fn run_query_deferrable(
    index: &VolumeIndex,
    parsed: &ParsedQuery,
    scope: Option<EntryIdx>,
    sort: SortSpec,
    offset: u32,
    limit: Option<u32>,
) -> QueryOutcome {
    run_query_impl(index, parsed, scope, Some(sort), offset, limit, true)
}

/// Every match, with paths built, in scan order. The CALLER sorts.
///
/// For a full export (`limit: None`) the caller receives every match anyway, so
/// ordering is pure post-processing that needs no index at all: every sort key
/// is derivable from the returned [`QueryHit`] (name from the path's last
/// component, path from the path, size and mtime from the hit).
///
/// It matters because of who is waiting. The caller holds the volume's index
/// READ lock for as long as this runs, and the volume's tail thread cannot apply
/// a single journal record until that lock is released. Sorting a million rows
/// inside the lock stalled live updates for ~1.7 s; sorting them after it is
/// released stalls nothing.
///
/// The caller MUST sort the result before any k-way merge that assumes sorted
/// runs.
pub fn run_query_unsorted(
    index: &VolumeIndex,
    parsed: &ParsedQuery,
    scope: Option<EntryIdx>,
) -> QueryOutcome {
    run_query_impl(index, parsed, scope, None, 0, None, false)
}

/// A folder-scoped query walks the scope's subtree instead of scanning the
/// whole volume, up to this many visited entries. Past it (a near-volume
/// scope), the walk aborts and the ordinary scan+ancestry-filter path runs:
/// pointer-chasing millions of entries is slower than the SIMD arena scan.
/// The cutoff makes a Downloads-sized scope independent of disk size: the
/// old path cost ~300 ms on a broad query over 3.9M entries because every
/// candidate on the volume paid an ancestry check; the walk touches only
/// the folder.
/// Folder-scoped subtree walk ceiling scales with volume size so medium
/// monorepo roots (e.g. ~670k entries on a 5.2M volume) stay on the subtree
/// walk instead of falling back to a full-volume scan + ancestry checks.
const SUBTREE_WALK_MIN: usize = 200_000;
const SUBTREE_WALK_MAX: usize = 1_500_000;

/// Largest page (`offset + limit`) whose best candidates are kept while scanning
/// instead of after it. Bigger pages, and "everything" asked as a number, keep
/// the collect-then-order path and its lock-free deferral (`run_query_deferrable`).
const STREAM_KEEP_MAX: usize = 65_536;

/// One query's scan state: the predicates, the memos shared with the page
/// builder, the reused scratch buffers, and the candidate collector.
struct Scan<'q> {
    index: &'q VolumeIndex,
    parsed: &'q ParsedQuery,
    compiled: CompiledQuery<'q>,
    scope_memo: FxHashMap<EntryIdx, bool>,
    /// Per-candidate scratch buffers, allocated once and reused across the scan
    /// so wildcard decoding and extension folding don't heap-allocate per hit.
    cp_buf: CodePointBuf,
    ext_scratch: Vec<u8>,
    candidates: Vec<Candidate>,
    /// Every match counted, including the ones `keep` discarded.
    total: u64,
    /// `(k, sort)`: whenever `2k` candidates pile up, keep only the best `k`
    /// (quickselect, the same selection `order_top` does once at the end). A broad
    /// term like `er` matches ~1M of 6.4M entries; collecting them all to show 50
    /// cost ~1.4 s and an ~80 MB peak that the allocator then kept. Memory stays
    /// at 2k candidates; the page is unchanged because the best `k` of the
    /// best-`k`-so-far plus the rest is the best `k` overall.
    keep: Option<(usize, SortSpec)>,
    /// Current `k`-th best entry when `keep` is active with `SortKey::Name`
    /// and has truncated at least once: lets name-id scans reject strictly
    /// worse names without allocating `Candidate`s or re-running quickselect.
    name_cutoff: Option<EntryIdx>,
    /// Directory-first `path:` fast path: when true, the current entry is known
    /// to live strictly under a directory whose full path already satisfied all
    /// `path_terms`, so `evaluate` skips reconstructing the path.
    skip_path_terms: bool,
}

impl Scan<'_> {
    #[inline]
    fn offer(&mut self, idx: EntryIdx, scope: Option<EntryIdx>) {
        self.offer_inner(idx, scope, false);
    }

    #[inline]
    fn offer_inner(&mut self, idx: EntryIdx, scope: Option<EntryIdx>, name_checked: bool) {
        if self.index.is_synthetic(idx) {
            return;
        }
        let Some(c) = self.evaluate(idx, scope, name_checked) else {
            return;
        };
        self.total += 1;
        if let Some((_, sort)) = self.keep
            && sort.key == SortKey::Name
            && let Some(cutoff_idx) = self.name_cutoff
        {
            let ord = self
                .index
                .folded_name(idx)
                .cmp(self.index.folded_name(cutoff_idx));
            let dominated = match sort.dir {
                SortDir::Asc => ord.is_gt(),
                SortDir::Desc => ord.is_lt(),
            };
            if dominated {
                return;
            }
        }
        self.candidates.push(c);
        if let Some((k, sort)) = self.keep
            && self.candidates.len() >= 2 * k
        {
            let ix = self.index;
            goz_bellek::keep_best(&mut self.candidates, k, |a, b| {
                cmp_candidate(ix, sort, a, b)
            });
            if sort.key == SortKey::Name && self.candidates.len() == k {
                self.name_cutoff = Some(self.candidates[k - 1].idx);
            }
        }
    }

    /// Offers every live entry carrying `id` after the caller has already
    /// verified all name, wildcard, and extension predicates against `id`.
    /// When a `SortKey::Name` cutoff strictly beats this name, only `total` is
    /// updated (O(1) via `refcount` when no entry-level filters apply).
    fn offer_name_id(&mut self, id: crate::index::store::NameId, scope: Option<EntryIdx>) {
        if let Some((_, sort)) = self.keep
            && sort.key == SortKey::Name
            && let Some(cutoff_idx) = self.name_cutoff
        {
            let ord = self
                .index
                .folded_name_by_id(id)
                .cmp(self.index.folded_name(cutoff_idx));
            let dominated = match sort.dir {
                SortDir::Asc => ord.is_gt(),
                SortDir::Desc => ord.is_lt(),
            };
            if dominated {
                let no_entry_filters = scope.is_none()
                    && self.parsed.filters.kind.is_none()
                    && self.parsed.filters.size.is_none()
                    && self.parsed.path_terms.is_empty();
                if no_entry_filters {
                    self.total += self.index.presentable_name_count(id) as u64;
                    return;
                }
                for idx in self.index.name_chain(id) {
                    if !self.index.is_synthetic(idx) && self.evaluate_entry_only(idx, scope) {
                        self.total += 1;
                    }
                }
                return;
            }
        }
        for idx in self.index.name_chain(id) {
            self.offer_inner(idx, scope, true);
        }
    }

    /// Entry-level predicate check (kind, size, scope, orphans, path_terms)
    /// used when name/wildcard/ext already passed and a name cutoff rejected
    /// the candidate from the top-`k` page.
    fn evaluate_entry_only(&mut self, idx: EntryIdx, scope: Option<EntryIdx>) -> bool {
        let Self {
            index,
            parsed,
            compiled,
            scope_memo,
            skip_path_terms,
            ..
        } = self;
        let (index, parsed) = (*index, *parsed);
        let entry = index.entry(idx);
        if !kind_matches(parsed.filters.kind, entry.is_dir()) {
            return false;
        }
        if !size_matches(parsed.filters.size, entry.size()) {
            return false;
        }
        if let Some(root) = scope
            && !in_scope(index, idx, root, scope_memo)
        {
            return false;
        }
        if !index.is_presentable(idx) {
            return false;
        }
        if !parsed.path_terms.is_empty() && !*skip_path_terms {
            let mut buf = Vec::new();
            if !matches!(index.path_of(idx, &mut buf), crate::index::PathStatus::Ok) {
                return false;
            }
            let folded_p = if parsed.match_case { buf } else { fold(&buf) };
            if !compiled
                .path_finders
                .iter()
                .all(|f| f.find(&folded_p).is_some())
            {
                return false;
            }
        }
        true
    }

    /// Checks name, wildcard, and extension predicates once per interned
    /// `NameId` before expanding its same-name chain.
    fn name_id_matches(
        &mut self,
        id: crate::index::store::NameId,
        skip_name_idx: Option<usize>,
    ) -> bool {
        let hay_name = self.index.folded_name_by_id(id);
        for (i, f) in self.compiled.name_finders.iter().enumerate() {
            if skip_name_idx == Some(i) {
                continue;
            }
            if f.find(hay_name).is_none() {
                return false;
            }
        }
        if !self
            .parsed
            .wildcards
            .iter()
            .all(|w| w.matches_into(hay_name, &mut self.cp_buf))
        {
            return false;
        }
        ext_matches(
            &self.parsed.filters,
            self.index.raw_name(id),
            &mut self.ext_scratch,
        )
    }
}

/// `sort: None` skips ordering entirely and returns every match.
///
/// `allow_defer` lets the executor drop the ordering when the page turns out to
/// cover every match (see [`run_query_deferrable`]); the reported
/// [`QueryOutcome::sorted`] says which happened.
fn run_query_impl(
    index: &VolumeIndex,
    parsed: &ParsedQuery,
    scope: Option<EntryIdx>,
    sort: Option<SortSpec>,
    offset: u32,
    limit: Option<u32>,
    allow_defer: bool,
) -> QueryOutcome {
    // A small page under a non-path sort keeps only the best `offset + limit`
    // candidates while scanning (see `Scan::keep`).
    let k = limit.map_or(0, |n| offset as usize + n as usize);
    let small = (1..=STREAM_KEEP_MAX).contains(&k);
    let keep = sort
        .filter(|s| small && s.key != SortKey::Path)
        .map(|s| (k, s));
    let mut scan = Scan {
        index,
        parsed,
        compiled: CompiledQuery::new(parsed),
        scope_memo: FxHashMap::default(),
        cp_buf: CodePointBuf::new(),
        ext_scratch: Vec::new(),
        candidates: Vec::new(),
        total: 0,
        keep,
        name_cutoff: None,
        skip_path_terms: false,
    };

    // Folder scope: walk the scope subtree via the child chains, so cost
    // tracks the folder, not the volume. Membership is by construction, so
    // `evaluate` runs without the scope (its ancestry walk is the expensive
    // part this path exists to avoid); every other predicate is identical to
    // the scan paths below. Oversized scopes abort to those paths.
    let subtree_max = (index.len() / 4).clamp(SUBTREE_WALK_MIN, SUBTREE_WALK_MAX);
    let mut subtree_done = false;
    if let Some(root) = scope {
        let mut visited = 0usize;
        subtree_done = true;
        for idx in index.subtree_entries(root) {
            visited += 1;
            if visited > subtree_max {
                scan.candidates.clear();
                scan.total = 0;
                scan.name_cutoff = None;
                subtree_done = false;
                break;
            }
            scan.offer(idx, None);
        }
    }

    // Fast path: case-insensitive query with a usable literal → scan the
    // folded arena for the prefilter literal and verify the rest per hit.
    if subtree_done {
        // Scoped walk answered the query; the scan paths are skipped.
    } else if parsed.name_terms.is_empty()
        && parsed.wildcards.is_empty()
        && let Some(exts) = parsed.filters.ext.as_ref()
    {
        // Extension-index fast path: single or multi-`ext:` queries jump
        // directly to matching `NameId`s instead of scanning every live entry.
        // Always case-insensitive (es semantics), so works under `case:` too.
        let mut seen_hashes: SmallVec<[u64; 16]> = SmallVec::new();
        for ext in exts {
            if ext.is_empty() {
                continue;
            }
            let h = {
                use core::hash::{Hash, Hasher};
                let mut hasher = rustc_hash::FxHasher::default();
                ext.hash(&mut hasher);
                hasher.finish()
            };
            if seen_hashes.contains(&h) {
                continue;
            }
            seen_hashes.push(h);
            for &id in index.ext_name_ids(ext) {
                if ext_matches(&parsed.filters, index.raw_name(id), &mut scan.ext_scratch) {
                    scan.offer_name_id(id, scope);
                }
            }
        }
    } else if !parsed.match_case
        && let Some(needle) = scan.compiled.prefilter.clone()
    {
        let driver = memmem::Finder::new(&needle);
        let skip_name_idx = scan.compiled.prefilter_name_idx;
        let hay = index.folded_bytes();
        let pairs = index.name_pairs();
        let mut cursor = 0usize;
        let mut seeded = false;
        let mut last_id = u32::MAX;
        for pos in driver.find_iter(hay) {
            let pos = pos as u32;
            if pairs.is_empty() {
                break;
            }
            if !seeded {
                cursor = pairs
                    .partition_point(|p| p.folded.off <= pos)
                    .saturating_sub(1);
                seeded = true;
            } else {
                while cursor + 1 < pairs.len() && pairs[cursor + 1].folded.off <= pos {
                    cursor += 1;
                }
            }
            let id = cursor as u32;
            if id == last_id {
                continue; // driver term appears twice in one name
            }
            last_id = id;
            if !scan.name_id_matches(id, skip_name_idx) {
                continue;
            }
            scan.offer_name_id(id, scope);
        }
    } else if !parsed.match_case && !parsed.path_terms.is_empty() {
        // Directory-first fast path for `path:`-only queries: scan unique
        // names for the longest `\`-separated component, verify only matched
        // directories, and walk their subtrees instead of calling `path_of`
        // + `fold` on every entry in the volume.
        if parsed.path_terms.iter().any(|t| t.contains(&b'/')) {
            // `VolumeIndex::path_of` emits only `\`, never `/`.
        } else if let Some(comp) = parsed
            .path_terms
            .iter()
            .flat_map(|t| t.split(|&b| b == b'\\'))
            .filter(|c| !c.is_empty())
            .max_by_key(|c| c.len())
            .map(|c| c.to_vec())
        {
            let driver = memmem::Finder::new(&comp);
            let hay = index.folded_bytes();
            let pairs = index.name_pairs();
            let mut matched_dirs: FxHashSet<EntryIdx> = FxHashSet::default();
            let mut direct_hits: Vec<EntryIdx> = Vec::new();
            let mut cursor = 0usize;
            let mut seeded = false;
            let mut last_id = u32::MAX;
            for pos in driver.find_iter(hay) {
                let pos = pos as u32;
                if pairs.is_empty() {
                    break;
                }
                if !seeded {
                    cursor = pairs
                        .partition_point(|p| p.folded.off <= pos)
                        .saturating_sub(1);
                    seeded = true;
                } else {
                    while cursor + 1 < pairs.len() && pairs[cursor + 1].folded.off <= pos {
                        cursor += 1;
                    }
                }
                let id = cursor as u32;
                if id == last_id {
                    continue;
                }
                last_id = id;
                for idx in index.name_chain(id) {
                    if index.is_synthetic(idx) {
                        continue;
                    }
                    if index.entry(idx).is_dir() {
                        matched_dirs.insert(idx);
                    } else {
                        direct_hits.push(idx);
                    }
                }
            }
            // Keep only top-most matched directories so subtrees are disjoint
            // and no entry is ever visited twice.
            let top_dirs: FxHashSet<EntryIdx> = matched_dirs
                .iter()
                .copied()
                .filter(|&d| !has_ancestor_in(index, d, &matched_dirs))
                .collect();
            let mut path_buf = Vec::new();
            for &d in &top_dirs {
                path_buf.clear();
                if !matches!(
                    index.path_of(d, &mut path_buf),
                    crate::index::PathStatus::Ok
                ) {
                    continue; // unpresentable dir -> entire subtree unpresentable
                }
                let folded_d = fold(&path_buf);
                let dir_satisfies_all = scan
                    .compiled
                    .path_finders
                    .iter()
                    .all(|f| f.find(&folded_d).is_some());
                scan.offer(d, scope);
                if dir_satisfies_all {
                    scan.skip_path_terms = true;
                    for child in index.subtree_entries(d) {
                        scan.offer(child, scope);
                    }
                    scan.skip_path_terms = false;
                } else {
                    for child in index.subtree_entries(d) {
                        scan.offer(child, scope);
                    }
                }
            }
            for idx in direct_hits {
                if !has_ancestor_in(index, idx, &top_dirs) {
                    scan.offer(idx, scope);
                }
            }
        } else {
            for idx in index.live_entries() {
                scan.offer(idx, scope);
            }
        }
    } else {
        // Slow path: case-sensitive, or no positive substring term (only
        // wildcards / filters / path terms). Iterate every live entry.
        for idx in index.live_entries() {
            scan.offer(idx, scope);
        }
    }

    let (total, mut candidates) = (scan.total, scan.candidates);
    // Each page row's parent path, or None when it has none: siblings share it.
    let mut dir_paths: FxHashMap<EntryIdx, Option<Vec<u8>>> = FxHashMap::default();

    let start = (offset as usize).min(candidates.len());
    let end = match limit {
        Some(n) => (start + n as usize).min(candidates.len()),
        None => candidates.len(),
    };

    // A page that covers every match has nothing to select, so ordering it here
    // buys nothing the caller cannot do itself once it has released the index
    // lock. Dropping the sort in that case is the whole point of
    // `run_query_deferrable`: see `run_query_unsorted` for who is waiting on
    // that lock. `end` is already clamped to the match count, so this is exactly
    // "the page is the whole set".
    //
    // Everything below keys off the rebound `sort`, so a deferred query also
    // skips the path-key precompute it would never consult.
    let sort = match sort {
        Some(s) if !(allow_defer && end == candidates.len()) => Some(s),
        _ => None,
    };
    let sorted = sort.is_some();

    // Sort-by-path: precompute each candidate's comparison key ONCE,
    // fold(parent dir path) + NUL + fold(name), so ordering is a plain byte
    // compare instead of re-folding both paths inside every comparison (the
    // dominant cost on common queries with many matches). The parent path's
    // folded form is memoized per directory (siblings share it), so each
    // directory is walked and folded once. Raw display paths are reconstructed
    // later, only for the page. The NUL separator (< any real byte, absent from
    // names) makes the byte order equal es's `(parent, name)` tuple order.
    if sort.is_some_and(|s| matches!(s.key, SortKey::Path)) {
        let mut folded_dirs: FxHashMap<EntryIdx, Option<Vec<u8>>> = FxHashMap::default();
        for c in &mut candidates {
            let parent = index.entry(c.idx).parent();
            let folded_parent = folded_dirs
                .entry(parent)
                .or_insert_with(|| {
                    let mut buf = Vec::new();
                    match index.path_of(parent, &mut buf) {
                        crate::index::PathStatus::Ok => Some(fold(&buf)),
                        _ => None, // parent under lost+found or a cycle: not presentable
                    }
                })
                .clone();
            if let Some(fp) = folded_parent {
                let mut key = fp;
                key.push(0);
                key.extend_from_slice(&fold(index.entry(c.idx).name()));
                c.sort_key = Some(key);
            }
        }
    }

    // Order only enough to fill the page: quickselect the top `end` by the
    // sort key (O(M)), then sort just that prefix (O(end log end)). This avoids
    // an O(M log M) sort of the entire match set on common queries.
    if let Some(sort) = sort {
        order_top(index, &mut candidates, sort, end);
    }

    // Reconstruct paths only for the requested page. A broad result set holds
    // millions of files under far fewer distinct directories, so memoize each
    // parent directory's reconstructed path (`path_of` runs once per directory)
    // and build every file's path as `parent + '\' + name` instead of walking
    // the whole parent chain per hit. This mirrors the folded-parent memoization
    // the path-sort branch already uses (`folded_dirs` above). Correct because
    // `path_of(child) == path_of(parent) + '\' + name` for any presentable child
    // (a parent under lost+found or a cycle is `None` and the hit is dropped,
    // exactly as the per-hit `path_of` did); real volumes never approach the
    // MAX_PATH_HOPS depth where the two could diverge.
    let mut hits = Vec::with_capacity(end - start);
    for c in &candidates[start..end] {
        // Path-term / path-sort queries already reconstructed the path in eval.
        if let Some(p) = &c.path {
            hits.push(QueryHit {
                idx: c.idx,
                path: p.clone(),
                is_dir: c.is_dir,
                size: c.size,
                mtime: c.mtime,
            });
            continue;
        }
        let entry = index.entry(c.idx);
        let parent = entry.parent();
        let parent_path = dir_paths.entry(parent).or_insert_with(|| {
            let mut buf = Vec::new();
            match index.path_of(parent, &mut buf) {
                crate::index::PathStatus::Ok => Some(buf),
                _ => None, // parent under lost+found or a cycle: not presentable
            }
        });
        let Some(parent_path) = parent_path.as_deref() else {
            continue; // parent not presentable -> path_of(idx) would be non-Ok too
        };
        let name = entry.name();
        let mut path = Vec::with_capacity(parent_path.len() + 1 + name.len());
        if parent_path.is_empty() {
            path.extend_from_slice(name); // a file/dir directly under the volume root
        } else {
            path.extend_from_slice(parent_path);
            path.push(b'\\');
            path.extend_from_slice(name);
        }
        hits.push(QueryHit {
            idx: c.idx,
            path,
            is_dir: c.is_dir,
            size: c.size,
            mtime: c.mtime,
        });
    }

    QueryOutcome {
        total,
        hits,
        sorted,
    }
}

impl Scan<'_> {
    /// Verifies all predicates for one candidate, returning it (with a
    /// pre-reconstructed path when path terms forced one) if it matches.
    fn evaluate(
        &mut self,
        idx: EntryIdx,
        scope: Option<EntryIdx>,
        name_checked: bool,
    ) -> Option<Candidate> {
        let Self {
            index,
            parsed,
            compiled,
            scope_memo,
            cp_buf,
            ext_scratch,
            skip_path_terms,
            ..
        } = self;
        let (index, parsed) = (*index, *parsed);
        let has_path_terms = !parsed.path_terms.is_empty() && !*skip_path_terms;
        let entry = index.entry(idx);
        if !kind_matches(parsed.filters.kind, entry.is_dir()) {
            return None;
        }
        if !size_matches(parsed.filters.size, entry.size()) {
            return None;
        }

        if !name_checked {
            // Name/wildcard predicates run against the precomputed folded name
            // (case-insensitive) or the raw name (case-sensitive), matching how
            // the needles were folded at parse time.
            let hay_name = if parsed.match_case {
                entry.name()
            } else {
                index.folded_name(idx)
            };
            if !compiled
                .name_finders
                .iter()
                .all(|f| f.find(hay_name).is_some())
            {
                return None;
            }
            if !parsed
                .wildcards
                .iter()
                .all(|w| w.matches_into(hay_name, cp_buf))
            {
                return None;
            }
            // The ext check folds the candidate extension, so it runs after the
            // allocation-free name/wildcard predicates that reject most candidates.
            if !ext_matches(&parsed.filters, entry.name(), ext_scratch) {
                return None;
            }
        }

        if let Some(root) = scope
            && !in_scope(index, idx, root, scope_memo)
        {
            return None;
        }

        // An entry with no presentable path (ancestry ends in lost+found or a
        // cycle) is dropped by the page loop. Reject it here in O(1) via the
        // index's exact orphan cache.
        if !index.is_presentable(idx) {
            return None;
        }

        let mut path = None;
        if has_path_terms {
            let mut buf = Vec::new();
            if !matches!(index.path_of(idx, &mut buf), crate::index::PathStatus::Ok) {
                return None;
            }
            let folded_p = if parsed.match_case {
                buf.clone()
            } else {
                fold(&buf)
            };
            if !compiled
                .path_finders
                .iter()
                .all(|f| f.find(&folded_p).is_some())
            {
                return None;
            }
            path = Some(buf);
        }

        Some(Candidate {
            idx,
            is_dir: entry.is_dir(),
            size: entry.size(),
            mtime: entry.mtime(),
            path,
            sort_key: None,
        })
    }
}

fn kind_matches(kind: Option<Kind>, is_dir: bool) -> bool {
    match kind {
        None => true,
        Some(Kind::File) => !is_dir,
        Some(Kind::Folder) => is_dir,
    }
}

/// A size filter excludes entries whose size is unknown (not yet enriched):
/// we cannot confirm the predicate, so we do not claim a match.
fn size_matches(filter: Option<SizeRange>, size: Option<u64>) -> bool {
    match filter {
        None => true,
        Some(range) => size.is_some_and(|s| range.contains(s)),
    }
}

/// Extension matching is always case-insensitive (es semantics): the filter
/// values are folded at parse time, so the candidate extension is folded here
/// unconditionally, even under a case-sensitive query.
fn ext_matches(filters: &Filters, name: &[u8], scratch: &mut Vec<u8>) -> bool {
    let Some(exts) = &filters.ext else {
        return true;
    };
    let Some(dot) = name.iter().rposition(|&b| b == b'.') else {
        return false; // no extension → cannot match an ext: filter
    };
    scratch.clear();
    crate::fold::fold_into(&name[dot + 1..], scratch);
    exts.iter().any(|e| e.as_slice() == scratch.as_slice())
}

fn fold(bytes: &[u8]) -> Vec<u8> {
    crate::fold::fold(bytes)
}

/// Evaluates `parsed` against ONE entry described from outside the index, with
/// exactly the predicates [`Scan::evaluate`] applies to an indexed entry: kind,
/// size, name terms, wildcards, extension and path terms (scope and the
/// orphan/presentability check are the caller's business).
///
/// `name` is the raw file name and `rel_path` the VOLUME-RELATIVE path
/// (`Users\me\x.txt`, no mount prefix), both WTF-8: the engine matches path
/// terms against `path_of`, which has no mount prefix. `size` is `None` for a
/// directory or an unknown size (a size filter then rejects, as in the engine).
///
/// Used by a client that partitions a too-broad scope: the daemon answers each
/// child folder's subtree, and the scope folder's own direct entries are
/// filtered here, so the union equals the unpartitioned query's match set. The
/// `entry_matches_agrees_with_engine` test pins the two to each other.
pub fn entry_matches(
    parsed: &ParsedQuery,
    name: &[u8],
    rel_path: &[u8],
    is_dir: bool,
    size: Option<u64>,
) -> bool {
    if !kind_matches(parsed.filters.kind, is_dir) {
        return false;
    }
    if !size_matches(parsed.filters.size, size) {
        return false;
    }
    let hay_name: Cow<'_, [u8]> = if parsed.match_case {
        Cow::Borrowed(name)
    } else {
        Cow::Owned(fold(name))
    };
    if !parsed
        .name_terms
        .iter()
        .all(|t| memmem::find(&hay_name, t).is_some())
    {
        return false;
    }
    if !parsed.wildcards.iter().all(|w| w.matches(&hay_name)) {
        return false;
    }
    let mut scratch = Vec::new();
    if !ext_matches(&parsed.filters, name, &mut scratch) {
        return false;
    }
    if !parsed.path_terms.is_empty() {
        let hay_path: Cow<'_, [u8]> = if parsed.match_case {
            Cow::Borrowed(rel_path)
        } else {
            Cow::Owned(fold(rel_path))
        };
        if !parsed
            .path_terms
            .iter()
            .all(|t| memmem::find(&hay_path, t).is_some())
        {
            return false;
        }
    }
    true
}

/// Returns `true` if any strict ancestor of `node` is in `set`.
fn has_ancestor_in(index: &VolumeIndex, node: EntryIdx, set: &FxHashSet<EntryIdx>) -> bool {
    let mut cur = index.entry(node).parent();
    let mut hops = 0usize;
    while cur != crate::types::NIL && hops < 4096 {
        if set.contains(&cur) {
            return true;
        }
        cur = index.entry(cur).parent();
        hops += 1;
    }
    false
}

/// Is `node` a descendant of `root`? Memoized parent walk.
fn in_scope(
    index: &VolumeIndex,
    node: EntryIdx,
    root: EntryIdx,
    memo: &mut FxHashMap<EntryIdx, bool>,
) -> bool {
    // A scope excludes the folder itself (es: descendants only).
    if node == root {
        return false;
    }
    // Mirrors `VolumeIndex::path_of`: directory depths under 32 stay on the
    // stack, so the per-candidate ancestry walk doesn't heap-allocate.
    let mut chain: SmallVec<[EntryIdx; 32]> = SmallVec::new();
    let mut cur = node;
    let verdict = loop {
        if cur == root {
            break true;
        }
        if let Some(&v) = memo.get(&cur) {
            break v;
        }
        let parent = index.entry(cur).parent();
        if parent == crate::types::NIL {
            break false;
        }
        chain.push(cur);
        cur = parent;
        if chain.len() > 4096 {
            break false; // cycle guard
        }
    };
    for e in chain {
        memo.insert(e, verdict);
    }
    verdict
}

/// Total ordering of two candidates under `sort` (direction included), so the
/// "smallest" `end` candidates are exactly the page to display.
fn cmp_candidate(
    index: &VolumeIndex,
    sort: SortSpec,
    a: &Candidate,
    b: &Candidate,
) -> core::cmp::Ordering {
    let base = match sort.key {
        // Folded names are precomputed, so these are cheap byte compares.
        SortKey::Name => index
            .folded_name(a.idx)
            .cmp(index.folded_name(b.idx))
            .then_with(|| a.idx.cmp(&b.idx)),
        SortKey::Path => {
            // Keys were precomputed for path-sort: fold(parent)+NUL+fold(name).
            let empty: &[u8] = b"";
            a.sort_key
                .as_deref()
                .unwrap_or(empty)
                .cmp(b.sort_key.as_deref().unwrap_or(empty))
                .then_with(|| a.idx.cmp(&b.idx))
        }
        SortKey::Size => a
            .size
            .unwrap_or(0)
            .cmp(&b.size.unwrap_or(0))
            .then_with(|| index.folded_name(a.idx).cmp(index.folded_name(b.idx))),
        SortKey::DateModified => a
            .mtime
            .unwrap_or(i64::MIN)
            .cmp(&b.mtime.unwrap_or(i64::MIN))
            .then_with(|| index.folded_name(a.idx).cmp(index.folded_name(b.idx))),
    };
    if sort.dir == SortDir::Desc {
        base.reverse()
    } else {
        base
    }
}

/// Places the top `end` candidates (by `sort`) in `cands[..end]`, sorted. Uses
/// quickselect to partition when `end` is a small slice of a large match set.
fn order_top(index: &VolumeIndex, cands: &mut [Candidate], sort: SortSpec, end: usize) {
    if end == 0 {
        return;
    }
    // `cmp_candidate` breaks ties on the unique `idx`, so the order is total and
    // stability is irrelevant: unstable sort avoids driftsort's scratch buffer
    // and uses the faster ipnsort.
    //
    // A broad query with no limit sorts the whole match set (millions of
    // candidates); that is done in parallel across cores. Quickselect + small
    // sorts stay serial: they touch far less data and the rayon fan-out is not
    // worth it there.
    use rayon::slice::ParallelSliceMut;
    const PARALLEL_SORT_MIN: usize = 100_000;
    if end < cands.len() {
        cands.select_nth_unstable_by(end - 1, |a, b| cmp_candidate(index, sort, a, b));
        // The selected prefix is not always small: a page asking for all but a
        // handful of matches selects nearly everything, and ordering that
        // serially held the index read lock ~6x longer than the parallel branch
        // below does for the same row count, stalling the volume's tail thread
        // for the difference. Same threshold, same work, just not on one core.
        if end >= PARALLEL_SORT_MIN {
            cands[..end].par_sort_unstable_by(|a, b| cmp_candidate(index, sort, a, b));
        } else {
            cands[..end].sort_unstable_by(|a, b| cmp_candidate(index, sort, a, b));
        }
    } else if cands.len() >= PARALLEL_SORT_MIN {
        cands.par_sort_unstable_by(|a, b| cmp_candidate(index, sort, a, b));
    } else {
        cands.sort_unstable_by(|a, b| cmp_candidate(index, sort, a, b));
    }
}

/// Resolves a scope folder path (WTF-8, no volume prefix) to its entry,
/// walking components from the volume root: case-insensitively via the folded
/// directory index, or case-sensitively against raw names when `match_case`. Returns `None`
/// if any component is missing.
pub fn resolve_scope(index: &VolumeIndex, path: &[u8], match_case: bool) -> Option<EntryIdx> {
    let components: Vec<&[u8]> = path
        .split(|&b| b == b'\\' || b == b'/')
        .filter(|c| !c.is_empty())
        .collect();
    if components.is_empty() {
        return Some(index.root());
    }

    // Common case: walk the persistent directory index, O(components). It is
    // keyed by folded name, so it serves case-insensitive scopes directly with
    // no per-query scan of the volume.
    if !match_case {
        let mut cur = index.root();
        for comp in components {
            // `child_dir` folds the component itself and needs the raw bytes
            // to tell accent-only sibling twins (`Özet`/`Ozet`) apart.
            cur = index.child_dir(cur, comp)?;
        }
        return Some(cur);
    }

    // Case-sensitive scopes are rare (the persistent index is folded), so we do
    // not build a whole-volume raw-name map (one key Vec per directory) per
    // query. Walk each component with a linear scan of the live entries,
    // comparing raw names directly (no allocation), stopping at the first
    // matching sibling. NOTE: do not reuse the folded `child_dir` walk with a
    // post-hoc raw-name check: `dir_children` keeps a single entry per
    // (parent, folded name), so it cannot represent case-variant siblings and
    // would miss a legitimately case-matching sibling that folding collapsed.
    let mut cur = index.root();
    'components: for comp in components {
        for idx in index.live_entries() {
            if index.is_synthetic(idx) {
                continue;
            }
            let e = index.entry(idx);
            if e.is_dir() && e.parent() == cur && e.name() == comp {
                cur = idx;
                continue 'components;
            }
        }
        return None;
    }
    Some(cur)
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
