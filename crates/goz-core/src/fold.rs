//! Case folding for case-insensitive matching.
//!
//! Two tiers: an ASCII fast path (`A..=Z` → `+0x20`) and, for non-ASCII,
//! canonical decomposition, a simple 1:1 Unicode lowercase of each scalar (the
//! first scalar of `char::to_lowercase`), then canonical RECOMPOSITION. NFD makes the same text fold
//! identically whether it arrived precomposed (NFC, `é` = U+00E9) or decomposed
//! (NFD, `e` + U+0301): a filename copied from macOS matches a query
//! typed on Windows. Combining marks are KEPT, so unifying the normalization
//! form never merges genuinely distinct letters (Cyrillic `й` stays distinct
//! from `и`).
//!
//! [`fold`] (the MATCH fold) is additionally accent-insensitive for LATIN
//! letters: combining marks on a Latin base are dropped, so `â`/`a`, `ş`/`s`,
//! `ç`/`c`, `ğ`/`g`, `ö`/`o`, `ü`/`u` meet. A Turkish user types either form
//! for a name spelled with the other ("hikaye" for "hikâye.docx", "ozet" for
//! "özet"). Non-Latin bases keep their marks (`й` ≠ `и`). Identity comparisons
//! (scope directory lookup, cache validation) use [`fold_case`], which keeps
//! accents, so sibling folders `Özet` and `Ozet` stay distinct. The result is
//! close to, but not identical to, NTFS's own `$UpCase` comparison: `$UpCase` is
//! a per-code-unit table and does not normalize, so goz additionally treats NFC
//! and NFD spellings of the same text as equal (any precomposed letter with a
//! canonical decomposition). Matching never affects index integrity. Both the
//! needle and each candidate name are folded with the same function, so
//! comparisons stay consistent.
//!
//! Input and output are WTF-8. Unpaired surrogates (code points `U+D800..=
//! U+DFFF`, which a real text needle can never contain) pass through
//! unchanged.

use crate::wtf8::CodePoints;
use smallvec::SmallVec;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::decompose_canonical;

/// Folds `bytes` (WTF-8) into `out` (WTF-8), case- and Latin-accent-insensitively.
pub fn fold_into(bytes: &[u8], out: &mut Vec<u8>) {
    fold_into_with(bytes, out, true);
}

/// Case-only fold (accents KEPT): for identity comparisons, not matching.
pub fn fold_case(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    fold_into_with(bytes, &mut out, false);
    out
}

#[inline]
fn fold_into_with(bytes: &[u8], out: &mut Vec<u8>, strip: bool) {
    // ASCII fast path: no canonical decomposition or combining marks are
    // possible below U+0080, so fold byte-wise with no decode.
    if bytes.is_ascii() {
        out.reserve(bytes.len());
        for &b in bytes {
            out.push(b.to_ascii_lowercase());
        }
        return;
    }
    fold_non_ascii(bytes, out, strip);
}

/// The non-ASCII path, deliberately OUT of line.
///
/// It needs a `SmallVec<[char; 256]>` scratch, which is a 1 KiB stack frame, and
/// Rust reserves a function's whole frame on entry. Inlined into `fold_into`
/// that 1 KiB was paid by the ASCII fast path too, on every call, including the
/// per-candidate extension folding on the query hot path. Splitting it out keeps
/// `fold_into` small enough to inline and leaves the big frame to the rare path
/// that actually needs it.
#[inline(never)]
fn fold_non_ascii(bytes: &[u8], out: &mut Vec<u8>, strip: bool) {
    // Decompose (unify normalization form), simple-lowercase each scalar, then
    // RECOMPOSE. The round trip is what makes NFC and NFD spellings equal
    // without also making `é` equal to `e`: emitting the decomposed form would
    // leave "café" as "cafe" + U+0301, which a substring search for "cafe"
    // matches on the prefix, and which counts as five code points so `????`
    // stops matching a four-character name.
    //
    // Composition spans code points (an NFD name arrives as `e` then U+0301 as
    // two separate ones), so this buffers a run rather than working per input
    // scalar. The run is stack-sized for any NTFS name; only the non-ASCII path
    // pays for it at all.
    let mut run: SmallVec<[char; 256]> = SmallVec::new();
    // Whether the last base (non-mark) scalar was Latin: the match fold drops
    // its combining marks.
    let mut latin_base = false;
    for cp in CodePoints::new(bytes) {
        match char::from_u32(cp) {
            // `İ` decomposes to `I` + U+0307; the dot would survive lowering and
            // "İSTANBUL" would never match "istanbul".
            Some('İ') => {
                run.push('i');
                latin_base = true;
            }
            Some(c) => decompose_canonical(c, |d| {
                if is_combining_mark(d) {
                    if !(strip && latin_base) {
                        run.push(d);
                    }
                } else {
                    let l = lower_char(d);
                    let l = if strip { strip_latin(l) } else { l };
                    latin_base = is_latin(l);
                    run.push(l);
                }
            }),
            // Surrogate / non-scalar (WTF-8): it can take part in no
            // composition, so flush the run and pass it through unchanged.
            None => {
                compose_into(&mut run, out);
                encode(cp, out);
                latin_base = false;
            }
        }
    }
    compose_into(&mut run, out);
}

/// Canonically composes `run` into `out` as WTF-8 and clears it.
fn compose_into(run: &mut SmallVec<[char; 256]>, out: &mut Vec<u8>) {
    // An empty run composes to nothing; no early return needed.
    for c in run.iter().copied().nfc() {
        encode(c as u32, out);
    }
    run.clear();
}

pub fn fold(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    fold_into(bytes, &mut out);
    out
}

/// Simple 1:1 lowercase of one scalar: the first scalar of the full lowercase
/// mapping. 1:1 and stable, unlike full folding (ß→ss) which is not
/// length-preserving and diverges from filesystem semantics.
///
/// Turkish dotless `ı` also folds to `i`: `I` already lowers to `i` and `İ` to
/// `i` + U+0307 (first scalar `i`), so without this "IŞIK" never finds
/// "ışık.txt". All four i-letters meet at `i`; accents are still kept.
/// (`to_lowercase` always yields a scalar, so the fallback is only ever `ı`.)
fn lower_char(c: char) -> char {
    c.to_lowercase().next().filter(|&l| l != 'ı').unwrap_or('i')
}

/// Combining Diacritical Marks block (U+0300..=U+036F): the marks canonical
/// decomposition of a precomposed Latin letter produces.
fn is_combining_mark(c: char) -> bool {
    ('\u{0300}'..='\u{036F}').contains(&c)
}

/// Latin-script bases (Basic Latin letters, Latin-1 Supplement through Latin
/// Extended-B, Latin Extended Additional). Marks on these drop in the match fold.
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
        || ('\u{00C0}'..='\u{024F}').contains(&c)
        || ('\u{1E00}'..='\u{1EFF}').contains(&c)
}

/// Latin letters whose stroke/slash is not a canonical decomposition, mapped
/// 1:1 to their base (arity-preserving).
fn strip_latin(c: char) -> char {
    match c {
        'ø' => 'o',
        'ł' => 'l',
        'đ' => 'd',
        'ħ' => 'h',
        _ => c,
    }
}

/// Encodes one code point as WTF-8 (surrogates permitted).
fn encode(cp: u32, out: &mut Vec<u8>) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.push(0xC0 | (cp >> 6) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    } else if cp < 0x10000 {
        out.push(0xE0 | (cp >> 12) as u8);
        out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    } else {
        out.push(0xF0 | (cp >> 18) as u8);
        out.push(0x80 | ((cp >> 12) & 0x3F) as u8);
        out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
        out.push(0x80 | (cp & 0x3F) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_folds_case() {
        assert_eq!(fold(b"Report.PDF"), b"report.pdf");
        assert_eq!(fold(b"already lower"), b"already lower");
        assert_eq!(fold(b"MiXeD123"), b"mixed123");
    }

    #[test]
    fn fold_is_idempotent() {
        for s in ["Foo", "ÇAĞAÇ", "Straße", "ФайЛ"] {
            let once = fold(s.as_bytes());
            let twice = fold(&once);
            assert_eq!(once, twice, "fold not idempotent for {s}");
        }
    }

    /// Turkish i-letters meet at `i` whichever case the name or the query uses.
    #[test]
    fn turkish_i_letters_fold_together() {
        assert_eq!(fold("IŞIK".as_bytes()), fold("ışık".as_bytes()));
        assert_eq!(fold("İSTANBUL".as_bytes()), fold(b"istanbul"));
        assert_eq!(fold("ılık".as_bytes()), "ilik".as_bytes());
        assert_eq!(fold("çay".as_bytes()), fold(b"cay"), "Latin accents fold");
        assert_ne!(
            fold_case("çay".as_bytes()),
            fold_case(b"cay"),
            "fold_case keeps accents"
        );
    }

    #[test]
    fn needle_and_haystack_fold_consistently() {
        // A folded needle is found in a folded haystack regardless of the
        // original case of either.
        let hay = fold("MyÇAĞAÇFile".as_bytes());
        let needle = fold("çağaç".as_bytes());
        assert!(
            hay.windows(needle.len()).any(|w| w == needle.as_slice()),
            "case-insensitive substring should match across cases"
        );
    }

    #[test]
    fn non_ascii_lowercases() {
        // Turkish/Cyrillic uppercase → lowercase (via NFD + simple lowercase).
        assert!(!fold("İ".as_bytes()).is_empty());
        // Case-insensitive Cyrillic: upper and lower fold to the same thing.
        assert_eq!(fold("ФАЙЛ".as_bytes()), fold("файл".as_bytes()));
    }

    #[test]
    fn nfc_and_nfd_fold_identically() {
        // "café": precomposed (NFC, é = U+00E9) vs decomposed (NFD, e + U+0301)
        // must fold to the same bytes so a query matches regardless of the
        // normalization form the filename was stored in.
        let nfc = "caf\u{00E9}"; // café, precomposed
        let nfd = "cafe\u{0301}"; // café, e + combining acute
        assert_ne!(nfc.as_bytes(), nfd.as_bytes(), "inputs differ byte-wise");
        assert_eq!(fold(nfc.as_bytes()), fold(nfd.as_bytes()));
        // The match fold drops Latin marks; the case fold keeps them but still
        // unifies the two normalization forms.
        assert_eq!(fold("cafe".as_bytes()), fold(nfc.as_bytes()));
        assert_eq!(fold_case(nfc.as_bytes()), fold_case(nfd.as_bytes()));
        assert_ne!(fold_case("cafe".as_bytes()), fold_case(nfc.as_bytes()));
    }

    /// Turkish and other Latin accents meet their base letter in the match
    /// fold, both directions and in either normalization form.
    #[test]
    fn latin_accents_fold_for_matching() {
        for (a, b) in [
            ("hikâye", "hikaye"),
            ("ÖZET", "ozet"),
            ("şehir", "sehir"),
            ("Üçbirim", "ucbirim"),
            ("dağ", "dag"),
            ("kâtip", "katip"),
            ("cafe\u{0301}", "cafe"),
            ("Łódź", "lodz"),
        ] {
            assert_eq!(fold(a.as_bytes()), fold(b.as_bytes()), "{a} vs {b}");
        }
        let hay = fold("Tez_Özeti_hikâye.docx".as_bytes());
        let needle = fold(b"ozeti_hikaye");
        assert!(hay.windows(needle.len()).any(|w| w == needle.as_slice()));
        // Non-Latin bases keep their marks: Cyrillic U+0439 = U+0438 + U+0306.
        assert_ne!(fold("\u{0439}".as_bytes()), fold("\u{0438}".as_bytes()));
        assert_eq!(fold("Й".as_bytes()), fold("й".as_bytes()));
    }

    /// The case fold (identity comparisons) must not smuggle in
    /// accent-insensitivity: emitting the DECOMPOSED form once left "cafe" +
    /// U+0301, which CONTAINS "cafe". The invariant is that the folded needle
    /// does not OCCUR in the folded haystack.
    #[test]
    fn case_fold_is_not_accent_insensitive() {
        let needle = fold_case("cafe".as_bytes());
        assert_eq!(fold_case("ÖZET".as_bytes()), fold_case("özet".as_bytes()));
        assert_eq!(fold_case("IŞIK".as_bytes()), fold_case("ışık".as_bytes()));
        for spelling in ["caf\u{00E9}", "cafe\u{0301}"] {
            let hay = fold_case(spelling.as_bytes());
            assert!(
                !hay.windows(needle.len()).any(|w| w == needle.as_slice()),
                "{spelling:?}: a search for cafe must not match an accented name"
            );
        }
        // The same rule from the other side: a genuinely distinct letter stays
        // distinct through the decompose/recompose round trip. Cyrillic U+0439
        // decomposes to U+0438 + U+0306.
        assert_ne!(fold("\u{0439}".as_bytes()), fold("\u{0438}".as_bytes()));
    }

    /// A precomposed character folds to ONE code point, so `?` (which matches
    /// exactly one) keeps counting visible characters. The decomposed form made
    /// a 4-character name 5 code points and quietly broke `????`.
    #[test]
    fn folding_preserves_code_point_arity() {
        for spelling in ["caf\u{00E9}", "cafe\u{0301}"] {
            let folded = fold(spelling.as_bytes());
            assert_eq!(
                crate::wtf8::to_utf16(&folded).len(),
                4,
                "{spelling:?} must fold to 4 code points, not a decomposed 5"
            );
        }
    }

    #[test]
    fn surrogates_pass_through() {
        // Lone high surrogate embedded in WTF-8 survives folding.
        let mut bytes = Vec::new();
        crate::wtf8::from_utf16(&[0x0041, 0xD800, 0x0042], &mut bytes);
        let folded = fold(&bytes);
        // 'A' → 'a', 'B' → 'b', surrogate unchanged.
        assert_eq!(crate::wtf8::to_utf16(&folded), vec![0x0061, 0xD800, 0x0062]);
    }

    use proptest::prelude::*;

    proptest! {
        /// `fold` is total (never panics) and idempotent over arbitrary UTF-16
        /// (unpaired surrogates included): it is the case-fold basis of every
        /// query match, so folding a folded name must be a fixpoint.
        #[test]
        fn fold_is_total_and_idempotent(units in proptest::collection::vec(any::<u16>(), 0..64)) {
            let mut bytes = Vec::new();
            crate::wtf8::from_utf16(&units, &mut bytes);
            let once = fold(&bytes);
            let twice = fold(&once);
            prop_assert_eq!(once, twice);
            let once = fold_case(&bytes);
            let twice = fold_case(&once);
            prop_assert_eq!(once, twice);
        }

        /// The match fold is a coarsening of the case fold: names equal under
        /// `fold_case` are equal under `fold` (needed for scope disambiguation).
        #[test]
        fn match_fold_coarsens_case_fold(units in proptest::collection::vec(any::<u16>(), 0..32)) {
            let mut bytes = Vec::new();
            crate::wtf8::from_utf16(&units, &mut bytes);
            prop_assert_eq!(fold(&fold_case(&bytes)), fold(&bytes));
        }

        /// The decoder path inside `fold` is total on arbitrary bytes.
        #[test]
        fn fold_never_panics_on_arbitrary_bytes(bytes in proptest::collection::vec(any::<u8>(), 0..128)) {
            let _ = fold(&bytes);
        }
    }
}
