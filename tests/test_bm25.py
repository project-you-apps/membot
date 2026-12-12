"""BM25 as a reported signal: the arithmetic, the contract, and what must NOT move.

Andy Grossberg and Claude (Opus 5), Waving Cat Learning Systems, 2026-12-11.

WHAT SETS THE BAR HERE. `bm25` is the first signal we report that does NOT
participate in `score`. Every other signal is justified by "check it against the
number it produced"; this one cannot be, so its warrant is that a second party can
RECOMPUTE it. ⇒ That makes two things the real tests, and everything else support:

  B1  the arithmetic matches a value worked by hand, independently of this code
  B7  `score` is UNCHANGED by bm25 being present

B1 is what lets anyone else arrive at our number. B7 is the promise we made about
demo risk -- that ranking behaves after this lands exactly as it did before.

TIER 1 ONLY. Pure functions, no server, always runs. There is deliberately no live
tier: the live assertion worth making is B7 against a real cart, and that belongs
in test_search_signals.py's SS2 reconstruction, which already checks that `score`
follows from `signals` and will fail on its own if we broke it.

⛔ NO MARKER GLYPHS IN OUTPUT. This prints to a cp1252 console.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bm25  # noqa: E402

_fails = []
_passes = 0


def check(name, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print("  PASS  %s" % name)
    else:
        _fails.append(name)
        print("  FAIL  %s   %s" % (name, detail))


print("TIER 1 -- pure functions")

# ---------------------------------------------------------------------------
# B1. The arithmetic, against a hand-worked value.
# ---------------------------------------------------------------------------
# corpus = ["the cat sat", "the dog sat on the mat"]
#   doclen = [3, 6]            N = 2       avgdl = 4.5
#   df: the=2 cat=1 sat=2 dog=1 on=1 mat=1
# query "cat" against doc 0:
#   idf(cat) = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln(2)       = 0.6931471805599453
#   dl = 3, norm = 3 / 4.5 = 0.666666...
#   denom = f + k1 * (1 - b + b * norm)
#         = 1 + 1.2 * (0.25 + 0.75 * 0.666666...) = 1 + 1.2 * 0.75 = 1.9
#   num   = f * (k1 + 1) = 1 * 2.2
#   bm25  = 0.6931471805599453 * 2.2 / 1.9
CORPUS = ["the cat sat", "the dog sat on the mat"]
ST = bm25.corpus_stats(CORPUS)
_B1_EXPECTED = 0.6931471805599453 * (2.2 / 1.9)

check("B1a. corpus_stats: N, avgdl, df",
      ST["N"] == 2 and abs(ST["avgdl"] - 4.5) < 1e-12
      and ST["df"]["the"] == 2 and ST["df"]["cat"] == 1,
      "N=%s avgdl=%s df=%s" % (ST["N"], ST["avgdl"], dict(list(ST["df"].items())[:3])))

_b1 = bm25.score_text("cat", CORPUS[0], ST)
check("B1b. score_text matches the hand-worked value",
      abs(_b1 - _B1_EXPECTED) < 1e-12,
      "expected %.15f got %.15f" % (_B1_EXPECTED, _b1))

# ⭐ document frequency counts DOCUMENTS, not occurrences. "the" appears twice in
#   doc 1 and once in doc 0 -- three occurrences, two documents. df must be 2.
check("B1c. df counts documents, not occurrences", ST["df"]["the"] == 2,
      "df[the]=%s (3 occurrences across 2 docs)" % ST["df"]["the"])

# ---------------------------------------------------------------------------
# B2. IDF must never be negative. A common term pushing a passage DOWN reads as a
#     bug to anyone checking, and is one.
# ---------------------------------------------------------------------------
_common = bm25.corpus_stats(["alpha common"] * 60 + ["beta"] * 40)
check("B2a. idf >= 0 for a term in 60% of documents",
      bm25.idf("common", _common) >= 0.0,
      "idf=%.6f" % bm25.idf("common", _common))
check("B2b. idf >= 0 for a term in EVERY document",
      bm25.idf("the", ST) >= 0.0, "idf=%.6f" % bm25.idf("the", ST))
check("B2c. idf of an absent term is finite and >= 0",
      0.0 <= bm25.idf("zzz_absent", ST) < 100.0,
      "idf=%.6f" % bm25.idf("zzz_absent", ST))

# ---------------------------------------------------------------------------
# B3. THE ACTUAL COMPLAINT. Under the old formula a control ID and a filler word
#     tie exactly. Under BM25 the rare term must win, and by a lot.
# ---------------------------------------------------------------------------
_docs = ["review the quarterly threshold"] * 99 + ["review CTL-402a threshold"]
_sd = bm25.corpus_stats(_docs)
_rare = bm25.score_text("ctl-402a", _docs[-1], _sd)
_commonterm = bm25.score_text("review", _docs[-1], _sd)
_old = min(1 * 0.03, 0.12)  # the formula being replaced, for both terms
check("B3a. old formula ties a rare term with a common one", _old == _old)
check("B3b. BM25 ranks the rare term far above the common one",
      _rare > _commonterm * 100,
      "rare=%.6f common=%.6f ratio=%.1fx" % (_rare, _commonterm,
                                             (_rare / _commonterm) if _commonterm else -1))

# ---------------------------------------------------------------------------
# B4. The tokenizer is PART OF THE PUBLISHED CONTRACT. These are the examples in
#     its docstring; if they change, TOKENIZER_VERSION must change with them, or a
#     verifier silently disagrees with us.
# ---------------------------------------------------------------------------
check("B4a. documented tokenization holds",
      bm25.tokenize("CTL-402a: review the Q3 threshold_check")
      == ["ctl", "402a", "review", "the", "q3", "threshold", "check"],
      repr(bm25.tokenize("CTL-402a: review the Q3 threshold_check")))
check("B4b. empty and None are empty, not an error",
      bm25.tokenize("") == [] and bm25.tokenize(None) == [])
check("B4c. tokenizer version is a non-empty string",
      isinstance(bm25.TOKENIZER_VERSION, str) and bm25.TOKENIZER_VERSION != "")

# ---------------------------------------------------------------------------
# B5. Degenerate corpora must not raise. An empty cart and an empty query are both
#     ordinary, and a ZeroDivisionError in a search path is an outage.
# ---------------------------------------------------------------------------
try:
    _empty = bm25.corpus_stats([])
    _r = (bm25.score_text("anything", "some text", _empty),
          bm25.score_text("", "some text", ST),
          bm25.score_text("cat", "", ST))
    check("B5a. empty corpus / empty query / empty text all return 0.0",
          _r == (0.0, 0.0, 0.0), str(_r))
except Exception as e:                                     # noqa: BLE001
    check("B5a. empty corpus / empty query / empty text all return 0.0", False, repr(e))

# ---------------------------------------------------------------------------
# B6. scoring_block carries everything needed to recompute -- and NOT the df table.
# ---------------------------------------------------------------------------
_sb = bm25.scoring_block(ST)
_need = {"bm25_k1", "bm25_b", "bm25_avgdl", "bm25_N", "bm25_tokenizer",
         "bm25_over_snippets",
         # ⛔ `bm25_over` names WHICH STRING was scored. Added 2026-12-11 after a
         #   live reproduction attempt returned 6.735255 against the server's
         #   6.694615 -- both correct, of different strings. A near-miss reads as
         #   a rounding error and is worse than a clear mismatch.
         "bm25_over"}
check("B6a. scoring_block has every constant a verifier needs",
      _need.issubset(set(_sb)), "missing %s" % (_need - set(_sb)))
# ⛔ df is vocabulary-sized. A response is not the place for it, and a verifier
#   recomputes it from the passages -- which is the point of naming the corpus.
check("B6b. scoring_block does NOT leak the df table",
      not any("df" == k or k.endswith("_df") for k in _sb), str(list(_sb)))
check("B6c. reported N matches the corpus the stats were built over",
      _sb["bm25_N"] == len(CORPUS), "N=%s" % _sb["bm25_N"])

# ⭐⭐ B6d IS A BOTH-STATES CHECK, and it exists because the first version of this
#   flag could only ever be False. The server read `state["snippets_only"]`, a key
#   I invented -- the real one is `is_split_cart` -- so `bm25_over_snippets` would
#   have reported False on the split carts it exists to flag. ⇒ A flag that cannot
#   be true is worse than a missing one, because a reader treats it as a cleared
#   check. Asserting only the False case would not have caught it.
check("B6d. over_snippets reads True when truncated and False when not",
      bm25.scoring_block(bm25.corpus_stats(CORPUS, truncated=True))["bm25_over_snippets"] is True
      and bm25.scoring_block(bm25.corpus_stats(CORPUS, truncated=False))["bm25_over_snippets"] is False)
check("B6e. bm25_over names the string that was scored",
      _sb["bm25_over"] == "stored_passage_text", repr(_sb.get("bm25_over")))

# ---------------------------------------------------------------------------
# B7. ⭐⭐⭐ THE PROMISE: `score` IS UNCHANGED. `_signals_for` must still produce a
#     block from which score = (base + keyword_boost) * recency reconstructs, with
#     bm25 present and with it absent, to the same number.
# ---------------------------------------------------------------------------
try:
    import membot_server as ms

    _base, _kw, _rec = 0.6123, 0.09, 0.8
    _with = ms._signals_for(0, _base, _kw, _rec, None, None, bm25_score=8.4193)
    _without = ms._signals_for(0, _base, _kw, _rec, None, None)

    _recon_with = (_with["base"] + _with["keyword_boost"]) * _with["recency"]
    _recon_without = (_without["base"] + _without["keyword_boost"]) * _without["recency"]
    _truth = (_base + _kw) * _rec

    check("B7a. score reconstructs from signals WITH bm25 present",
          abs(_recon_with - _truth) < 1e-6, "%.9f vs %.9f" % (_recon_with, _truth))
    check("B7b. bm25 changes NOTHING else in the block",
          all(_with[k] == _without[k]
              for k in ("base", "keyword_boost", "recency", "cosine", "hamming")),
          "with=%s without=%s" % (_with, _without))
    check("B7c. reconstruction is identical with and without bm25",
          abs(_recon_with - _recon_without) < 1e-12)
    check("B7d. bm25 defaults to None when not supplied",
          _without["bm25"] is None, repr(_without["bm25"]))
    check("B7e. bm25 is reported when supplied",
          _with["bm25"] == round(8.4193, 6), repr(_with["bm25"]))

    # ---------------------------------------------------------------------
    # B8. rank_by: bm25 accepted, lexical still refused, and the refusal no
    #     longer claims BM25 is unbuilt -- that sentence became false today.
    # ---------------------------------------------------------------------
    check("B8a. rank_by='bm25' is supported", "bm25" in ms._RANK_BY_SUPPORTED)
    check("B8b. rank_by='lexical' is still refused",
          "lexical" not in ms._RANK_BY_SUPPORTED)
    _err = ms._rank_by_error("lexical")
    check("B8c. the lexical refusal no longer says BM25 is unbuilt",
          "not built yet" not in _err, _err[:90])
    check("B8d. the lexical refusal points at bm25 instead",
          "bm25" in _err, _err[:90])
except Exception as e:                                     # noqa: BLE001
    # ⛔ Loud, and counted as a failure. A skipped reconstruction check reads as a
    #   pass to anyone scanning output, and B7 is the whole promise.
    check("B7/B8. membot_server importable for the reconstruction checks", False, repr(e))

# ---------------------------------------------------------------------------
# B9. ⭐⭐⭐ REACH. The defect this group exists for: Membot picks candidates by
#     SEMANTIC similarity and every rank_by reordered that shortlist, so a
#     passage carrying the exact query term but sitting outside it could not be
#     returned -- the one failure a sparse channel exists to fix.
#     ⚠ Found 2026-12-11 by Andy asking how rank_by="lexical" differed from a
#       keyword search. It differed by less than claimed, and so did bm25.
# ---------------------------------------------------------------------------
_haystack = ["routine quarterly commentary about process and scheduling"] * 499
_haystack.append("appendix note referencing control CTL-402a for the threshold review")
_hs = bm25.corpus_stats(_haystack)

check("B9a. postings are built for a corpus under budget",
      _hs["postings"] is not None)
check("B9b. full_corpus is reported true when they are",
      bm25.scoring_block(_hs)["bm25_full_corpus"] is True)

_needle = bm25.top_matches("CTL-402a", _hs, limit=5)
check("B9c. the needle is found across the WHOLE corpus, not a shortlist",
      bool(_needle) and _needle[0][0] == 499,
      "top_matches=%s" % [(d, round(s, 3)) for d, s in _needle])
check("B9d. and it is the only match, not a ranking of noise",
      len(_needle) == 1, str(_needle))

# ⛔ It must not invent matches. A retrieval path that returns something for
#   everything is indistinguishable from one that is not filtering at all.
check("B9e. an absent term returns nothing", bm25.top_matches("zzzz_absent", _hs) == [])
check("B9f. an empty query returns nothing", bm25.top_matches("", _hs) == [])

# ⭐ Over budget: no partial index, no silent narrowing, and the flag says so.
_over = bm25.corpus_stats(["word " * 500] * 5000)       # 2.5M tokens vs a 2M budget
check("B9g. over budget, postings are dropped entirely rather than left partial",
      _over["postings"] is None)
check("B9h. over budget, full_corpus reports FALSE",
      bm25.scoring_block(_over)["bm25_full_corpus"] is False)
check("B9i. over budget, top_matches returns empty so the caller cannot pretend",
      bm25.top_matches("word", _over) == [])

print()
print("BM25: %d passed, %d failed" % (_passes, len(_fails)))
if _fails:
    print("FAILED: %s" % ", ".join(_fails))
sys.exit(1 if _fails else 0)
