//! Lazily-built exact cache of non-presentable and synthetic entries.
//! Kept as a child module of `volume` so it shares private access to
//! `VolumeIndex` fields without widening their visibility.

use super::{EntryIdx, FxHashMap, FxHashSet, NameId, PathStatus, VolumeIndex};

/// Cached view of non-presentable (`path_status != Ok`) and synthetic entries,
/// rebuilt lazily on the first query after a mutation touching `lost_found`,
/// placeholders, or `CHAIN_DETACHED` entries. Reads are lock-free.
#[derive(Debug, Default)]
pub(super) struct OrphanCache {
    /// Live entries with `path_status(idx) != PathStatus::Ok` (`root` excluded;
    /// includes `lost_found`, placeholders, orphans under `lost_found`, and
    /// unreachable `CHAIN_DETACHED` entries/subtrees).
    non_presentable_entries: FxHashSet<EntryIdx>,
    /// Exact count per `NameId` of live entries where
    /// `is_synthetic(idx) || path_status(idx) != PathStatus::Ok` (`root` and
    /// `lost_found` included).
    non_presentable_by_name: FxHashMap<NameId, u32>,
}

impl VolumeIndex {
    #[inline]
    pub(super) fn invalidate_orphan_cache(&mut self) {
        let _ = self.orphan_cache.take();
    }

    #[inline]
    pub(super) fn maybe_invalidate_orphan_cache(&mut self, entry: EntryIdx, parent: EntryIdx) {
        if let Some(c) = self.orphan_cache.get()
            && (entry == self.lost_found
                || parent == self.lost_found
                || c.non_presentable_entries.contains(&entry)
                || c.non_presentable_entries.contains(&parent))
        {
            self.invalidate_orphan_cache();
        }
    }

    pub(super) fn orphan_cache(&self) -> &OrphanCache {
        self.orphan_cache.get_or_init(|| self.build_orphan_cache())
    }

    fn build_orphan_cache(&self) -> OrphanCache {
        let mut cache = OrphanCache::default();
        // `root` is synthetic (though `path_status == Ok`).
        *cache
            .non_presentable_by_name
            .entry(self.entries.name_id(self.root))
            .or_insert(0) += 1;
        if self.forced_cycle {
            for e in self.entries.iter_live() {
                if e == self.root {
                    continue;
                }
                let ok = self.path_status(e) == PathStatus::Ok;
                if !ok {
                    cache.non_presentable_entries.insert(e);
                }
                if !ok || self.is_synthetic(e) {
                    *cache
                        .non_presentable_by_name
                        .entry(self.entries.name_id(e))
                        .or_insert(0) += 1;
                }
            }
            return cache;
        }
        let mut mark = |e: EntryIdx| {
            if cache.non_presentable_entries.insert(e) {
                *cache
                    .non_presentable_by_name
                    .entry(self.entries.name_id(e))
                    .or_insert(0) += 1;
            }
        };
        mark(self.lost_found);
        for e in self.subtree_entries(self.lost_found) {
            mark(e);
        }
        for &d in &self.detached_entries {
            if !self.entries.is_tombstone(d) && self.path_status(d) != PathStatus::Ok {
                mark(d);
                for c in self.subtree_entries(d) {
                    mark(c);
                }
            }
        }
        cache
    }

    /// O(1) presentability check (`path_status(idx) == PathStatus::Ok`).
    #[inline]
    pub(crate) fn is_presentable(&self, idx: EntryIdx) -> bool {
        if !self.has_orphans() && self.detached_entries.is_empty() && !self.forced_cycle {
            return idx != self.lost_found;
        }
        !self.orphan_cache().non_presentable_entries.contains(&idx)
    }

    /// Exact count of live, non-synthetic, presentable entries bearing `id`.
    #[inline]
    pub(crate) fn presentable_name_count(&self, id: NameId) -> u32 {
        let rc = self.names.refcount(id);
        if rc == 0 {
            return 0;
        }
        let bad = self
            .orphan_cache()
            .non_presentable_by_name
            .get(&id)
            .copied()
            .unwrap_or(0);
        debug_assert!(rc >= bad, "orphan cache exceeded refcount for name {id}");
        rc.saturating_sub(bad)
    }

    #[cfg(test)]
    pub fn orphan_cache_matches_rebuild(&self) -> bool {
        let mut expected_by_name: FxHashMap<NameId, u32> = FxHashMap::default();
        for idx in self.entries.iter_live() {
            let is_ok = self.path_status(idx) == PathStatus::Ok;
            if self.is_presentable(idx) != is_ok {
                return false;
            }
            if is_ok && !self.is_synthetic(idx) {
                *expected_by_name
                    .entry(self.entries.name_id(idx))
                    .or_insert(0) += 1;
            }
        }
        for id in 0..self.names.ids() as NameId {
            let want = expected_by_name.get(&id).copied().unwrap_or(0);
            if self.presentable_name_count(id) != want {
                return false;
            }
        }
        true
    }
}
