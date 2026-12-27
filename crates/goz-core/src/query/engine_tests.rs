use super::*;
use crate::index::store::FrnMap;
use crate::index::{NTFS_ROOT_FRN, VolumeIndex};
use crate::query::parse::parse_query;
use crate::types::Frn;
use crate::usn::record::{FILE_ATTRIBUTE_DIRECTORY, ParsedUsnRecord, USN_REASON_FILE_CREATE};

fn frn(rec: u64) -> Frn {
    Frn(rec | (1u64 << 48))
}

fn enum_rec(f: Frn, parent: Frn, name: &str, is_dir: bool) -> ParsedUsnRecord {
    ParsedUsnRecord {
        major_version: 2,
        frn: f,
        parent_frn: parent,
        usn: 0,
        timestamp_ft: 0,
        reason: USN_REASON_FILE_CREATE,
        attributes: if is_dir { FILE_ATTRIBUTE_DIRECTORY } else { 0 },
        name: name.as_bytes().to_vec(),
        name_lossy: false,
    }
}

/// Builds: docs/ (100), docs/sub/ (101), docs/sub/Report.PDF (102, 4KB),
/// docs/notes.txt (103, 200B), photo.JPG (104, 2MB) at root.
fn sample_index() -> VolumeIndex {
    let mut idx = VolumeIndex::new(NTFS_ROOT_FRN, FrnMap::sparse());
    let root = NTFS_ROOT_FRN;
    for r in [
        enum_rec(frn(100), root, "docs", true),
        enum_rec(frn(101), frn(100), "sub", true),
        enum_rec(frn(102), frn(101), "Report.PDF", false),
        enum_rec(frn(103), frn(100), "notes.txt", false),
        enum_rec(frn(104), root, "photo.JPG", false),
    ] {
        idx.insert_enum(&r);
    }
    // Enrich sizes via the layout path.
    set_size(&mut idx, frn(102), 4096);
    set_size(&mut idx, frn(103), 200);
    set_size(&mut idx, frn(104), 2 * 1024 * 1024);
    idx
}

/// An orphan: a real file whose parent was never seen, so the parent is a
/// placeholder under lost+found and the file has no presentable path.
/// Reachable whenever a genuine gap exists (journal wrap, missed parent
/// record, FRN sequence mismatch), and densest during bootstrap and rescan,
/// which are exactly the windows the server still queries.
fn index_with_orphans() -> VolumeIndex {
    let mut idx = VolumeIndex::new(NTFS_ROOT_FRN, FrnMap::sparse());
    let root = NTFS_ROOT_FRN;
    // Two presentable hits.
    idx.insert_enum(&enum_rec(frn(100), root, "real1.log", false));
    idx.insert_enum(&enum_rec(frn(101), root, "real2.log", false));
    // Three orphans: parent 999 is never inserted, so it is synthesized as a
    // placeholder under lost+found and path_of on it is not Ok.
    for (f, n) in [
        (200, "ghost1.log"),
        (201, "ghost2.log"),
        (202, "ghost3.log"),
    ] {
        idx.insert_enum(&enum_rec(frn(f), frn(999), n, false));
    }
    idx
}

/// `total` and the page must count the same things.
///
/// The page loop drops any hit whose parent has no presentable path, but
/// `total` was counted before that and the orphans still occupied page slots.
/// So an unlimited query returned the 2 real hits while a limited one spent
/// its whole page on orphans and returned NOTHING, with total claiming 5.
/// Silent: the user sees an empty result for a file that exists.
#[test]
fn orphans_are_excluded_from_total_and_never_eat_the_page() {
    let idx = index_with_orphans();
    let parsed = parse_query("log").unwrap();

    let all = run_query(
        &idx,
        &parsed,
        None,
        SortSpec::default_for(SortKey::Name),
        0,
        None,
    );
    assert_eq!(all.hits.len(), 2, "only the presentable files are hits");
    assert_eq!(
        all.total, 2,
        "total must count what the page can actually return, not orphans"
    );

    // The failing case: a limit small enough that orphans would have filled it.
    for key in [SortKey::Name, SortKey::Path] {
        let page = run_query(&idx, &parsed, None, SortSpec::default_for(key), 0, Some(3));
        assert_eq!(
            page.hits.len(),
            2,
            "{key:?}: a limited query must still return the real hits"
        );
        assert_eq!(
            page.total, 2,
            "{key:?}: total must not count dropped orphans"
        );
    }
}

fn set_size(idx: &mut VolumeIndex, f: Frn, size: u64) {
    use crate::layout::{LayoutFile, LayoutName};
    // Reuse the existing name/parent by reading them back.
    let head = idx.head_of(f).unwrap();
    let e = idx.entry(head);
    let name = e.name().to_vec();
    let parent_frn = idx.entry(e.parent()).frn();
    idx.enrich(&LayoutFile {
        frn: f,
        attributes: 0x20,
        size: Some(size),
        mtime_ft: Some(1000),
        names: vec![LayoutName {
            parent_frn,
            name,
            name_lossy: false,
            dos_only: false,
        }],
    });
}

fn run(idx: &VolumeIndex, query: &str) -> Vec<String> {
    let parsed = parse_query(query).unwrap();
    let out = run_query(idx, &parsed, None, SortSpec::default(), 0, None);
    out.hits
        .iter()
        .map(|h| crate::wtf8::to_string_lossy(&h.path))
        .collect()
}

/// Streaming top-k (`Scan::keep`) must return exactly the first `k` rows of
/// the full ordering, and the full `total`, for every non-path sort, both
/// directions, and pages smaller than, equal to and larger than the match set.
#[test]
fn streamed_page_equals_prefix_of_full_order() {
    let mut idx = VolumeIndex::new(NTFS_ROOT_FRN, FrnMap::sparse());
    let root = NTFS_ROOT_FRN;
    let n = 300u64;
    for i in 0..n {
        // Scrambled names so scan order is not sort order; sizes repeat so
        // the size sort has ties to break.
        let name = format!("Er{:03}.txt", (i * 7919) % n);
        idx.insert_enum(&enum_rec(frn(100 + i), root, &name, false));
        idx.insert_enum(&enum_rec(frn(1000 + i), root, &format!("zz{i}"), false));
    }
    for i in 0..n {
        set_size(&mut idx, frn(100 + i), (i * 37) % 11);
    }
    let parsed = parse_query("er").unwrap();
    for key in [SortKey::Name, SortKey::Size, SortKey::DateModified] {
        for dir in [SortDir::Asc, SortDir::Desc] {
            let sort = SortSpec { key, dir };
            let full = run_query(&idx, &parsed, None, sort, 0, None);
            assert_eq!(full.total, n);
            for k in [1u32, 2, 7, 50, 299, 300, 301] {
                let page = run_query(&idx, &parsed, None, sort, 0, Some(k));
                assert_eq!(page.total, n, "{key:?}/{dir:?} k={k}: total");
                let want = &full.hits[..(k as usize).min(full.hits.len())];
                assert_eq!(page.hits, want, "{key:?}/{dir:?} k={k}");
                let off = run_query(&idx, &parsed, None, sort, 3, Some(k));
                let want = &full.hits[3.min(n as usize)..(3 + k as usize).min(n as usize)];
                assert_eq!(off.hits, want, "{key:?}/{dir:?} k={k} offset 3");
            }
        }
    }
}

#[test]
fn case_insensitive_substring_over_names() {
    let idx = sample_index();
    assert_eq!(run(&idx, "report"), vec!["docs\\sub\\Report.PDF"]);
    assert_eq!(run(&idx, "REPORT"), vec!["docs\\sub\\Report.PDF"]);
}

#[test]
fn multi_term_and() {
    let idx = sample_index();
    // Both terms must be substrings of the same name.
    assert!(run(&idx, "notes zzz").is_empty()); // "zzz" is in no name
    assert_eq!(run(&idx, "notes txt"), vec!["docs\\notes.txt"]);
}

#[test]
fn ext_filter() {
    let idx = sample_index();
    assert_eq!(run(&idx, "ext:pdf"), vec!["docs\\sub\\Report.PDF"]);
    let mut jpg = run(&idx, "ext:jpg");
    jpg.sort();
    assert_eq!(jpg, vec!["photo.JPG"]);
}

#[test]
fn size_filter_excludes_unknown_and_out_of_range() {
    let idx = sample_index();
    // > 1MB → only the 2MB photo.
    assert_eq!(run(&idx, "size:>1mb"), vec!["photo.JPG"]);
    // tiny (≤10KB) → notes (200B) and report (4KB), not the 2MB photo.
    let mut tiny = run(&idx, "size:tiny");
    tiny.sort();
    assert_eq!(tiny, vec!["docs\\notes.txt", "docs\\sub\\Report.PDF"]);
}

#[test]
fn kind_filters() {
    let idx = sample_index();
    let mut folders = run(&idx, "folder:");
    folders.sort();
    assert_eq!(folders, vec!["docs", "docs\\sub"]);
}

#[test]
fn wildcard_whole_name() {
    let idx = sample_index();
    assert_eq!(run(&idx, "*.pdf"), vec!["docs\\sub\\Report.PDF"]);
    assert!(run(&idx, "*.zip").is_empty());
}

#[test]
fn path_term_matches_full_path() {
    let idx = sample_index();
    let mut hits = run(&idx, "docs\\sub");
    hits.sort();
    // Every entry whose full path contains "docs\sub".
    assert_eq!(hits, vec!["docs\\sub", "docs\\sub\\Report.PDF"]);
}

#[test]
fn scope_restricts_to_descendants() {
    let idx = sample_index();
    let parsed = parse_query("").unwrap();
    let scope = resolve_scope(&idx, b"docs\\sub", false).unwrap();
    let out = run_query(&idx, &parsed, Some(scope), SortSpec::default(), 0, None);
    let paths: Vec<String> = out
        .hits
        .iter()
        .map(|h| crate::wtf8::to_string_lossy(&h.path))
        .collect();
    assert_eq!(paths, vec!["docs\\sub\\Report.PDF"]); // descendants only, not "docs\sub" itself
}

/// Turkish names match without their accents, and accent-only sibling
/// folders stay distinct as scopes (typed accents pick the twin).
#[test]
fn accents_fold_for_names_but_scope_twins_stay_distinct() {
    let mut idx = VolumeIndex::new(NTFS_ROOT_FRN, FrnMap::sparse());
    let root = NTFS_ROOT_FRN;
    for r in [
        enum_rec(frn(100), root, "Özet", true),
        enum_rec(frn(101), root, "Ozet", true),
        enum_rec(frn(102), frn(100), "hikâye.docx", false),
        enum_rec(frn(103), frn(101), "düz.txt", false),
        enum_rec(frn(104), root, "Kâtip", true),
        enum_rec(frn(105), frn(104), "a.txt", false),
    ] {
        idx.insert_enum(&r);
    }
    assert_eq!(run(&idx, "hikaye"), vec!["Özet\\hikâye.docx"]);
    assert_eq!(run(&idx, "HİKÂYE"), vec!["Özet\\hikâye.docx"]);
    let ad = |e| crate::wtf8::to_string_lossy(idx.entry(e).name());
    assert_eq!(
        ad(resolve_scope(&idx, "özet".as_bytes(), false).unwrap()),
        "Özet"
    );
    assert_eq!(ad(resolve_scope(&idx, b"OZET", false).unwrap()), "Ozet");
    // A single candidate scopes without typed accents.
    assert_eq!(ad(resolve_scope(&idx, b"katip", false).unwrap()), "Kâtip");
}

#[test]
fn sort_path_orders_by_parent_then_name() {
    let idx = sample_index();
    let parsed = parse_query("").unwrap();
    let out = run_query(
        &idx,
        &parsed,
        None,
        SortSpec {
            key: SortKey::Path,
            dir: SortDir::Asc,
        },
        0,
        None,
    );
    let paths: Vec<String> = out
        .hits
        .iter()
        .map(|h| crate::wtf8::to_string_lossy(&h.path))
        .collect();
    // Root-level entries (empty parent) sort first, then docs\, then docs\sub\.
    assert_eq!(
        paths,
        vec![
            "docs",
            "photo.JPG",
            "docs\\notes.txt",
            "docs\\sub",
            "docs\\sub\\Report.PDF",
        ]
    );
}

#[test]
fn offset_and_limit_paginate_but_total_is_full_count() {
    let idx = sample_index();
    let parsed = parse_query("").unwrap();
    let out = run_query(
        &idx,
        &parsed,
        None,
        SortSpec {
            key: SortKey::Name,
            dir: SortDir::Asc,
        },
        1,
        Some(2),
    );
    assert_eq!(out.total, 5);
    assert_eq!(out.hits.len(), 2);
}

/// Ordering under the index lock earns its keep only when the limit really
/// slices the match set: picking the survivors needs the index, and only
/// that many paths get reconstructed. A page that already covers every
/// match has nothing to pick, so the executor must hand the ordering back
/// rather than do it while the caller holds the lock.
///
/// Regression: the daemon chose by `limit.is_none()`, so a client asking for
/// everything as a NUMBER (`-n 4294967295`, or any limit at or above the
/// match count) took the in-lock path and sorted the entire set with the
/// volume's tail thread blocked behind it. The protection was one number
/// away from being skipped.
#[test]
fn a_page_covering_every_match_defers_the_sort() {
    let idx = sample_index();
    let parsed = parse_query("").unwrap();
    let sort = SortSpec::default_for(SortKey::Name);
    let total = run_query(&idx, &parsed, None, sort, 0, None).total as u32;
    assert!(total > 1, "fixture must have several matches to slice");

    for limit in [None, Some(u32::MAX), Some(total), Some(total + 1)] {
        let out = run_query_deferrable(&idx, &parsed, None, sort, 0, limit);
        assert!(
            !out.sorted,
            "limit {limit:?} covers all {total} matches; ordering must be deferred off-lock"
        );
        assert_eq!(
            out.hits.len(),
            total as usize,
            "limit {limit:?}: a covering page still returns every match"
        );
    }

    // A limit that genuinely slices still orders here, where the index is
    // available to pick which matches survive.
    let sliced = run_query_deferrable(&idx, &parsed, None, sort, 0, Some(total - 1));
    assert!(sliced.sorted, "a real slice must still order in-lock");
    assert_eq!(sliced.hits.len(), total as usize - 1);

    // `run_query` keeps its unconditional promise for direct callers.
    assert!(
        run_query(&idx, &parsed, None, sort, 0, Some(u32::MAX)).sorted,
        "run_query must always return sorted hits"
    );
}

#[test]
fn case_sensitive_query_respects_case() {
    let idx = sample_index();
    // Report.PDF has capital R; case: makes "report" not match.
    assert!(run(&idx, "report case:").is_empty());
    assert_eq!(run(&idx, "Report case:"), vec!["docs\\sub\\Report.PDF"]);
}

#[test]
fn ext_filter_is_case_insensitive_even_under_case_directive() {
    // Regression: Report.PDF has an uppercase extension; ext: is always
    // case-insensitive, even when the query is otherwise case-sensitive.
    let idx = sample_index();
    assert_eq!(
        run(&idx, "Report ext:pdf case:"),
        vec!["docs\\sub\\Report.PDF"]
    );
    assert_eq!(
        run(&idx, "Report ext:PDF case:"),
        vec!["docs\\sub\\Report.PDF"]
    );
}

/// `entry_matches` (the index-free predicate a partitioning client applies to
/// a scope folder's direct entries) must select exactly the set the engine
/// selects, for every predicate kind: name terms, wildcards, ext, size, kind,
/// path terms (volume-relative!) and case.
#[test]
fn entry_matches_agrees_with_engine() {
    let mut idx = sample_index();
    let root = NTFS_ROOT_FRN;
    for r in [
        enum_rec(frn(105), root, "Ödev Notları", true),
        enum_rec(frn(106), frn(105), "İŞ.txt", false),
        enum_rec(frn(107), frn(105), "rapor.tar.gz", false),
        enum_rec(frn(108), frn(101), "noext", false),
    ] {
        idx.insert_enum(&r);
    }
    set_size(&mut idx, frn(106), 10);
    set_size(&mut idx, frn(107), 5000);
    let every = run_query(
        &idx,
        &parse_query("").unwrap(),
        None,
        SortSpec::default(),
        0,
        None,
    );
    assert!(every.hits.len() >= 9);
    for q in [
        "",
        "report",
        "REPORT",
        "o",
        "o t",
        "*.pdf",
        "*.PDF case:",
        "r*",
        "?????.txt",
        "ext:pdf",
        "ext:txt;gz",
        "ext:gz",
        "size:>1kb",
        "size:<300",
        "file:",
        "folder:",
        "folder: o",
        "docs\\sub",
        "docs\\",
        "\\report",
        "ödev",
        "iş",
        "Report case:",
        "report case:",
        "noext",
        "file: ext:txt notes",
    ] {
        let parsed = parse_query(q).unwrap();
        let engine: BTreeSet<Vec<u8>> =
            run_query(&idx, &parsed, None, SortSpec::default(), 0, None)
                .hits
                .into_iter()
                .map(|h| h.path)
                .collect();
        let filtered: BTreeSet<Vec<u8>> = every
            .hits
            .iter()
            .filter(|h| {
                let ns = h
                    .path
                    .iter()
                    .rposition(|&b| b == b'\\')
                    .map_or(0, |i| i + 1);
                entry_matches(&parsed, &h.path[ns..], &h.path, h.is_dir, h.size)
            })
            .map(|h| h.path.clone())
            .collect();
        assert_eq!(engine, filtered, "query {q:?}");
    }
}

// -- oracle property test --------------------------------------------

use proptest::prelude::*;

/// A flat index of random-named files at the root.
fn flat_index(names: &[String]) -> VolumeIndex {
    let mut idx = VolumeIndex::new(NTFS_ROOT_FRN, FrnMap::sparse());
    for (i, n) in names.iter().enumerate() {
        idx.insert_enum(&enum_rec(frn(1000 + i as u64), NTFS_ROOT_FRN, n, false));
    }
    idx
}

/// Naive oracle: a file matches iff its folded name contains every folded
/// term as a substring.
fn oracle(names: &[String], terms: &[String]) -> BTreeSet<String> {
    names
        .iter()
        .filter(|n| {
            let fn_ = crate::fold::fold(n.as_bytes());
            terms.iter().all(|t| {
                let ft = crate::fold::fold(t.as_bytes());
                fn_.windows(ft.len().max(1)).any(|w| w == ft.as_slice()) || ft.is_empty()
            })
        })
        .cloned()
        .collect()
}

use std::collections::BTreeSet;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// The engine's name-term matching agrees with the naive oracle over
    /// random corpora and needles (mixed case, unicode letters).
    #[test]
    fn matcher_agrees_with_oracle(
        names in prop::collection::vec("[a-zA-Zçğ0-9._]{1,10}", 1..30),
        terms in prop::collection::vec("[a-zA-Zçğ]{1,4}", 0..3),
    ) {
        // Names must be unique so a path set is a faithful comparison.
        let mut uniq: Vec<String> = Vec::new();
        for (i, n) in names.iter().enumerate() {
            uniq.push(format!("{n}_{i}"));
        }
        let idx = flat_index(&uniq);
        let query = terms.join(" ");
        let parsed = parse_query(&query).unwrap();
        let out = run_query(&idx, &parsed, None, SortSpec::default(), 0, None);
        let engine: BTreeSet<String> = out
            .hits
            .iter()
            .map(|h| crate::wtf8::to_string_lossy(&h.path))
            .collect();
        prop_assert_eq!(engine, oracle(&uniq, &terms));
    }
}

/// Naive full-scan oracle that bypasses fast paths by evaluating every live
/// non-synthetic entry with `entry_matches`.
fn full_scan_paths(idx: &VolumeIndex, query: &str, scope: Option<EntryIdx>) -> BTreeSet<String> {
    let parsed = parse_query(query).unwrap();
    let mut scope_memo = FxHashMap::default();
    let mut out = BTreeSet::new();
    let mut buf = Vec::new();
    for e in idx.live_entries() {
        if idx.is_synthetic(e) {
            continue;
        }
        if let Some(root) = scope
            && !in_scope(idx, e, root, &mut scope_memo)
        {
            continue;
        }
        buf.clear();
        if !matches!(idx.path_of(e, &mut buf), crate::index::PathStatus::Ok) {
            continue;
        }
        let ev = idx.entry(e);
        if entry_matches(&parsed, ev.name(), &buf, ev.is_dir(), ev.size()) {
            out.insert(crate::wtf8::to_string_lossy(&buf));
        }
    }
    out
}

#[test]
fn ext_index_matches_full_scan_and_survives_compaction() {
    let mut idx = sample_index();
    let root = NTFS_ROOT_FRN;
    for (i, name) in [
        "a.pdf",
        "B.PDF",
        "c.md",
        "d.txt",
        "e.tar.gz",
        ".gitignore",
        "noext",
        "trail.",
        "delete_me.md",
    ]
    .into_iter()
    .enumerate()
    {
        idx.insert_enum(&enum_rec(frn(500 + i as u64), root, name, false));
    }
    // Delete + add enough unique names to trigger compaction.
    idx.apply_batch(&[ParsedUsnRecord {
        major_version: 2,
        frn: frn(508),
        parent_frn: root,
        usn: 0,
        timestamp_ft: 0,
        reason: crate::usn::record::USN_REASON_FILE_DELETE,
        attributes: 0,
        name: b"delete_me.md".to_vec(),
        name_lossy: false,
    }]);
    for i in 0..400u64 {
        idx.insert_enum(&enum_rec(
            frn(1000 + i),
            root,
            &format!("filler_{i:04}_longname.tmp"),
            false,
        ));
        idx.apply_batch(&[ParsedUsnRecord {
            major_version: 2,
            frn: frn(1000 + i),
            parent_frn: root,
            usn: 0,
            timestamp_ft: 0,
            reason: crate::usn::record::USN_REASON_FILE_DELETE,
            attributes: 0,
            name: format!("filler_{i:04}_longname.tmp").into_bytes(),
            name_lossy: false,
        }]);
    }
    if let Some(plan) = idx.plan_compaction() {
        idx.apply_compaction(plan);
    }
    for q in [
        "ext:pdf",
        "ext:pdf;PDF",
        "ext:pdf;md;txt",
        "ext:gz;gitignore",
        "ext:pdf case:",
        "ext:docx;pdf;md;zzznope",
    ] {
        let got: BTreeSet<String> = run(&idx, q).into_iter().collect();
        let want = full_scan_paths(&idx, q, None);
        assert_eq!(got, want, "ext query {q:?}");
    }
}

#[test]
fn path_term_directory_first_matches_oracle() {
    let mut idx = sample_index();
    let root = NTFS_ROOT_FRN;
    for r in [
        enum_rec(frn(200), root, "a", true),
        enum_rec(frn(201), frn(200), "a", true),
        enum_rec(frn(202), frn(201), "nested.txt", false),
        enum_rec(frn(203), frn(200), "mid.txt", false),
        enum_rec(frn(204), root, "docs_other", true),
        enum_rec(frn(205), frn(204), "inside.md", false),
        // Unpresentable orphan dir subtree
        enum_rec(frn(206), frn(999), "docs", true),
        enum_rec(frn(207), frn(206), "ghost.txt", false),
    ] {
        idx.insert_enum(&r);
    }
    let scope = resolve_scope(&idx, b"docs", false);
    for q in [
        "path:docs",
        "path:docs\\sub",
        "path:docs\\",
        "path:\\report",
        "path:a",
        "path:a\\a",
        "path:notes",
        "folder: path:docs",
        "path:docs/sub",
    ] {
        let got: BTreeSet<String> = run(&idx, q).into_iter().collect();
        let want = full_scan_paths(&idx, q, None);
        assert_eq!(got, want, "path query {q:?}");
        let parsed = parse_query(q).unwrap();
        let scoped_got: BTreeSet<String> =
            run_query(&idx, &parsed, scope, SortSpec::default(), 0, None)
                .hits
                .into_iter()
                .map(|h| crate::wtf8::to_string_lossy(&h.path))
                .collect();
        let scoped_want = full_scan_paths(&idx, q, scope);
        assert_eq!(scoped_got, scoped_want, "scoped path query {q:?}");
    }
}

#[test]
fn name_sort_cutoff_matches_full_order_with_and_without_orphans() {
    for with_orphans in [false, true] {
        let mut idx = VolumeIndex::new(NTFS_ROOT_FRN, FrnMap::sparse());
        let root = NTFS_ROOT_FRN;
        // Create duplicate names across folders to exercise tie-breaking on `idx`.
        for d in 0..4u64 {
            idx.insert_enum(&enum_rec(frn(10 + d), root, &format!("d{d}"), true));
            for i in 0..40u64 {
                let letter = (b'a' + ((i * 7 + d) % 26) as u8) as char;
                let name = format!("{letter}_item_{:02}.txt", i % 10);
                idx.insert_enum(&enum_rec(frn(100 + d * 100 + i), frn(10 + d), &name, false));
            }
        }
        if with_orphans {
            for i in 0..20u64 {
                idx.insert_enum(&enum_rec(
                    frn(900 + i),
                    frn(9999),
                    &format!("a_ghost_{i}.txt"),
                    false,
                ));
            }
        }
        let parsed = parse_query("txt").unwrap();
        for dir in [SortDir::Asc, SortDir::Desc] {
            let sort = SortSpec {
                key: SortKey::Name,
                dir,
            };
            let full = run_query(&idx, &parsed, None, sort, 0, None);
            for k in [1u32, 3, 7, 15, 40] {
                let page = run_query(&idx, &parsed, None, sort, 0, Some(k));
                assert_eq!(
                    page.total, full.total,
                    "orphans={with_orphans} dir={dir:?} k={k}: total"
                );
                assert_eq!(
                    page.hits,
                    &full.hits[..k as usize],
                    "orphans={with_orphans} dir={dir:?} k={k}: hits"
                );
            }
        }
    }
}
