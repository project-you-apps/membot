"""BM25 as a REPORTED SIGNAL, not as a change to ranking. 2026-12-11.

Andy Grossberg and Claude (Opus 5), Waving Cat Learning Systems.

WHAT THIS IS FOR, in one sentence: today a control ID scores the same as the word
"the", because the only sparse signal we have is `min(hits * 0.03, 0.12)` -- a
capped hit count with no term weighting and no length normalization. That is the
actual complaint, and IDF is the fix for it.

WHAT IT DELIBERATELY DOES NOT DO
--------------------------------
- ⛔ It does not touch `score`. The ranking a caller sees today is the ranking they
  see after this lands. `signals.bm25` is reported; `rank_by="bm25"` is opt-in.
  ⇒ Changing how ranking behaves in the week before somebody's demo is the wrong
    risk, and that reasoning did not stop being true.
- ⛔ It does not build an inverted index. An index is a CART FORMAT change, and a
  format change means re-sealing every cart. Tiers 1 and 2 (IDF, then full BM25
  with length normalization) need nothing in the format: they are a pass over text
  that is already in RAM. The index buys speed at corpus scale and nothing else.
- ⛔ It does not get stored in the cart. Every number here is DERIVABLE FROM THE
  PASSAGES, so storing it would attest a derivation rather than a fact. Provenance
  belongs sealed; a derived index does not belong sealed at all.

THE REPRODUCIBILITY CONTRACT -- read this before changing anything below
-----------------------------------------------------------------------
⭐⭐ A signal you cannot check against the thing it describes is decoration. That
rule is already written into `_signals_for` and into the `scoring` block, and it
applies with more force here than to cosine: `bm25` does NOT participate in
`score`, so the arithmetic that justifies the other signals cannot justify this
one. Its warrant is that a second party can RECOMPUTE it.

⇒ Three consequences, and each one is a constraint rather than a preference:

1. ⭐⭐⭐ THE TOKENIZER IS PART OF THE PUBLISHED CONTRACT, not an implementation
   detail. A verifier who tokenizes differently gets a different number and cannot
   tell our bug from their own. So `TOKENIZER_VERSION` is reported in `scoring`,
   and ⛔ changing `tokenize()` without bumping it is a silent breaking change to
   a published signal.

2. ⭐⭐⭐ IDF IS COMPUTED OVER THE CART, NEVER OVER THE MOUNT. Document frequency
   depends on which documents are in the corpus. If the corpus were "whatever is
   mounted right now", the same passage would score differently on a split cart, a
   subset, or a multi-cart mount -- and a verifier recomputing from the sealed cart
   would disagree with us. ⇒ Callers pass the cart's own texts. On a multi-cart
   mount, stats are per cart.

3. `k1`, `b`, `avgdl` and `N` are reported in `scoring`. Without them the per-result
   number cannot be checked, which is the same reason `hamming_blend` is reported.

4. ⛔⛔ THE SCORED STRING HAS TO BE NAMED, because it is not the one the response
   carries. We score the cart's STORED passage; the response carries `full_text`,
   a rendered view, and `text`, a snippet. Measured on a live passage: 1138 vs
   1055 vs 316 characters, and the rendered form scores 6.735255 where the stored
   form scores 6.694615. ⇒ `bm25_over` says which. Without it a verifier
   reproduces the wrong string and gets a NEAR-MISS, which is worse than a clear
   mismatch: it reads as a rounding error and sends them looking for a bug in
   floating point rather than in their input.
   ⭐ This was found by actually reproducing a live number rather than asserting
     that it could be reproduced. The arithmetic had been right all along; the
     claim about it was the thing that was wrong.

⚠ ONE HONEST LIMIT. On a SPLIT cart only snippets are resident, not full text, so
  the stats and the scores are computed over snippets there. That is fine for the
  compliance carts, where full text is in RAM, and imperfect for arXiv-style split
  carts. ⇒ `truncated` in the stats says which case you are in, so a caller is
  never guessing.
"""

from __future__ import annotations

import math
import re

# ---------------------------------------------------------------------------
# Published constants. Changing any of these changes a signal other people read.
# ---------------------------------------------------------------------------

#: Standard BM25 term-frequency saturation. 1.2 is the conventional default and we
#: have no corpus-specific reason to depart from it. Reported in `scoring`.
K1 = 1.2

#: Standard BM25 length normalization. 0.75 is the conventional default. b=0 would
#: disable length normalization entirely, which is tier 1 (IDF only); b=0.75 is
#: tier 2. Reported in `scoring`.
B = 0.75

#: ⛔ BUMP THIS IF `tokenize()` CHANGES AT ALL. See constraint 1 in the module
#: docstring. A verifier pins their tokenizer to this string.
TOKENIZER_VERSION = "wc-bm25-tok-1"

#: Unicode-aware word characters, so a control ID like `CTL-402a` tokenizes the
#: same way for us and for anyone reproducing us. Deliberately simple: every rule
#: added here is a rule a verifier has to replicate exactly.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens. PART OF THE PUBLISHED CONTRACT -- see constraint 1.

    The rules, in full, so they can be reimplemented without reading this code:
      1. case-fold with `str.lower()`;
      2. take maximal runs of word characters, where a word character is anything
         that is neither `\\W` nor an underscore under Python's Unicode rules;
      3. keep them in order, keep duplicates, discard everything else.

    ⇒ `"CTL-402a: review the Q3 threshold_check"` becomes
       `["ctl", "402a", "review", "the", "q3", "threshold", "check"]`.

    ⚠ No stemming, no stopword list. Both would improve retrieval and both would
      add rules a verifier must match exactly. ⭐ A smaller contract is worth more
      here than a better one, because this number's whole value is that somebody
      else can arrive at it.
    """
    return _TOKEN_RE.findall((text or "").lower())


#: ⭐ Above this many tokens we do NOT keep per-document term counts, and
#: `rank_by="bm25"` falls back to reordering the semantic shortlist. Chosen so a
#: document-sized cartridge is always covered and a long-form capture cartridge is
#: not: measured 2026-12-11, a 116-passage cartridge holds ~31k tokens and a
#: 7,283-passage capture cartridge holds 5.6M.
#: ⚠ A budget, not a law. Raise it when someone measures the memory rather than
#:   when someone wants the feature.
POSTINGS_TOKEN_BUDGET = 2_000_000


def corpus_stats(texts, truncated: bool = False) -> dict:
    """Document frequencies and lengths for ONE CART's texts. See constraint 2.

    Returns a dict that is safe to report verbatim under `scoring` minus the `df`
    table, which is per-term and belongs nowhere near a response:

        {"df": {term: int}, "doclen": [int], "avgdl": float, "N": int,
         "truncated": bool}

    ⭐ `N` is the number of documents the IDF was computed over, and it is reported
      precisely so a verifier knows what corpus we meant. ⛔ A caller who recomputes
      with a different `N` gets a different answer and has no way to know why.

    ⚠ `truncated=True` records that these texts are snippets rather than full
      passages, which happens on a split cart. It changes nothing in the arithmetic
      and is reported so the caller is not guessing about it.
    """
    df: dict[str, int] = {}
    doclen: list[int] = []
    # ⭐⭐ POSTINGS: term -> {doc_id: term frequency}, built from the SAME pass that
    #   builds `df`, so it costs memory and no extra time. It is what lets
    #   `top_matches` score the whole corpus instead of reordering a semantic
    #   shortlist -- see that function for why that distinction is the feature.
    # ⛔ THIS IS AN INVERTED INDEX, IN RAM, AND THAT IS NOT THE THING WE REFUSED.
    #   What was refused was an index STORED IN THE CARTRIDGE, because that is a
    #   format change and a format change re-seals every cartridge. Built at mount
    #   and thrown away at unmount, it changes no format and seals nothing.
    #   ⚠ Those two were conflated in the 2026-11-14 note and again by me on
    #     2026-12-11, which cost `rank_by="bm25"` its reach for most of a morning.
    postings: dict[str, dict[int, int]] | None = {}
    total = 0
    for i, t in enumerate(texts or []):
        toks = tokenize(t)
        doclen.append(len(toks))
        total += len(toks)
        if postings is not None and total > POSTINGS_TOKEN_BUDGET:
            # ⚠ Over budget: drop what was built rather than keep a PARTIAL index.
            #   A postings table covering the first half of a cartridge would make
            #   `top_matches` silently blind to the second half, which is worse
            #   than not having it -- the results would look complete.
            postings = None
        counts: dict[str, int] = {}
        for term in toks:
            counts[term] = counts.get(term, 0) + 1
        # ⭐ `counts` keys, not `toks`: document FREQUENCY counts documents, not
        #   occurrences. Counting occurrences here is the classic off-by-a-corpus
        #   error and it silently flattens IDF toward uniform.
        for term, c in counts.items():
            df[term] = df.get(term, 0) + 1
            if postings is not None:
                postings.setdefault(term, {})[i] = c
    n = len(doclen)
    return {
        "df": df,
        "doclen": doclen,
        "avgdl": (sum(doclen) / n) if n else 0.0,
        "N": n,
        "truncated": bool(truncated),
        # None when the corpus was too large to index in memory.
        "postings": postings,
    }


def top_matches(query: str, stats: dict, limit: int = 50,
                k1: float = K1, b: float = B) -> list[tuple[int, float]]:
    """The best BM25 matches ACROSS THE WHOLE CORPUS, as (doc_id, score).

    ⭐⭐⭐ THIS IS THE FUNCTION THAT MAKES `rank_by="bm25"` MEAN WHAT IT SAYS, and
      its absence was a real defect rather than a missing nicety. Membot picks
      candidates by SEMANTIC similarity -- `argsort(scores)[-candidate_k:]`, about
      twenty passages -- and every ranking option then reorders that shortlist.
      ⇒ So without this, asking for BM25 ordering gave you BM25 over the twenty
        passages the embedder already liked. A passage carrying your exact
        identifier but sitting outside that shortlist COULD NOT BE RETURNED, which
        is precisely the failure a sparse channel exists to fix.
      ⚠ Found 2026-12-11 by Andy asking how `rank_by="lexical"` differed from a
        keyword search. It differed by less than I had claimed, and so did mine.

    ⛔ Returns [] when `postings` is None, i.e. the corpus exceeded the budget. The
      caller must then say so rather than quietly serving shortlist-only results:
      a narrowed answer that looks like a complete one is the failure this whole
      file keeps circling.

    ⭐ Only documents containing at least one query term are scored. Every other
      document scores exactly zero by construction, so skipping them is not an
      approximation -- it is the same answer, reached without touching them.
    """
    postings = stats.get("postings")
    if postings is None:
        return []
    q_terms = set(tokenize(query))
    if not q_terms:
        return []
    avgdl = stats.get("avgdl") or 0.0
    doclen = stats.get("doclen") or []

    acc: dict[int, float] = {}
    for t in q_terms:
        plist = postings.get(t)
        if not plist:
            continue
        w = idf(t, stats)
        if w <= 0.0:
            # ⚠ A term in every document contributes nothing. Skipping it is an
            #   arithmetic identity, not a heuristic, and it keeps a stopword-like
            #   term from walking the entire corpus for zero effect.
            continue
        for doc_id, f in plist.items():
            dl = doclen[doc_id] if doc_id < len(doclen) else 0
            if dl == 0:
                continue
            norm_dl = (dl / avgdl) if avgdl > 0 else 1.0
            acc[doc_id] = acc.get(doc_id, 0.0) + (
                w * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * norm_dl)))

    return sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:limit]


def idf(term: str, stats: dict) -> float:
    """Robertson-Sparck-Jones IDF with the +0.5 smoothing, floored at zero.

        idf = max(0, ln(1 + (N - df + 0.5) / (df + 0.5)))

    ⭐ The `1 +` inside the log is what keeps this non-negative for a term that
      appears in most documents. Without it, a term in more than half the corpus
      gets a NEGATIVE weight and its presence would push a passage DOWN -- which
      reads as a bug to anyone checking, and is a real one at corpus sizes where a
      common term is in 60% of passages.
    ⚠ The outer `max(0, ...)` is therefore belt as well as braces, and is kept
      because it is the form most references print.
    """
    n = stats.get("N") or 0
    d = (stats.get("df") or {}).get(term, 0)
    if n <= 0:
        return 0.0
    return max(0.0, math.log(1.0 + (n - d + 0.5) / (d + 0.5)))


def score_text(query: str, text: str, stats: dict,
               k1: float = K1, b: float = B) -> float:
    """BM25 for one query against one text. Tier 2: IDF plus length normalization.

        sum over query terms of
            idf(t) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))

    where `f` is the term's frequency in THIS text and `dl` is this text's token
    count. ⭐ Computed from the text rather than from `stats["doclen"]` so the
    function is usable on a passage that is not in the corpus the stats came from
    -- which is what makes it testable against hand-worked examples.

    ⚠ Returns a raw, UNBOUNDED, NON-NORMALIZED BM25 score, on purpose. It is not
      comparable across queries and must never be presented as if it were. The
      existing `lexical` signal has the same property and says so; this one is at
      least weighted, which is the whole point.
    """
    q_terms = tokenize(query)
    if not q_terms:
        return 0.0
    toks = tokenize(text)
    dl = len(toks)
    if dl == 0:
        return 0.0
    avgdl = stats.get("avgdl") or 0.0
    # ⚠ avgdl == 0 means an empty corpus. Fall back to this document's own length,
    #   which makes the normalization term exactly 1.0 rather than a ZeroDivision.
    norm_dl = (dl / avgdl) if avgdl > 0 else 1.0

    freq: dict[str, int] = {}
    for t in toks:
        freq[t] = freq.get(t, 0) + 1

    total = 0.0
    # ⭐ `set(q_terms)`: a query that repeats a word should not count it twice.
    #   BM25 weights the DOCUMENT's term frequency, not the query's.
    for t in set(q_terms):
        f = freq.get(t, 0)
        if f == 0:
            continue
        total += idf(t, stats) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * norm_dl))
    return total


def scoring_block(stats: dict, k1: float = K1, b: float = B) -> dict:
    """The constants a caller needs to recompute `signals.bm25` themselves.

    ⛔ Deliberately excludes the `df` table. It is per-term and the size of the
      vocabulary; a response is not the place for it. A verifier recomputes `df`
      from the passages, which is exactly the point of constraint 2 -- the corpus
      is identified, so the table is derivable rather than needing transport.
    """
    return {
        "bm25_k1": k1,
        "bm25_b": b,
        "bm25_avgdl": round(float(stats.get("avgdl") or 0.0), 6),
        "bm25_N": int(stats.get("N") or 0),
        "bm25_tokenizer": TOKENIZER_VERSION,
        # ⚠ True when the corpus was snippets rather than full passages.
        "bm25_over_snippets": bool(stats.get("truncated")),
        # ⛔⛔ WHICH STRING WAS SCORED, and it is NOT one the response carries.
        #   FOUND BY ACTUALLY TRYING TO REPRODUCE A LIVE NUMBER, 2026-12-11:
        #   the server scores `state["texts"][i]`, the cart's STORED passage. The
        #   response carries `full_text`, a RENDERED view of it, and `text`, a
        #   snippet. On a real heartbeat passage those were 1138, 1055 and 316
        #   characters, and scoring the rendered form gave 6.735255 where the
        #   server reported 6.694615.
        #   ⇒ Both numbers are arithmetically correct. They are of different
        #     strings. Without this field a verifier reproduces the wrong one,
        #     gets a near-miss, and cannot tell a rendering difference from a bug
        #     in either implementation -- which is the worst kind of
        #     disagreement, because it looks like a rounding error.
        #   ⚠ The stored text is reachable by whoever holds the cart, which is
        #     the position the people checking this are in. ⭐ Naming the string
        #     is what makes the claim true; returning it would double the payload
        #     to restate something the cart already holds.
        "bm25_over": "stored_passage_text",
        # ⭐⭐ WHETHER rank_by="bm25" SAW THE WHOLE CARTRIDGE OR ONLY THE SEMANTIC
        #   SHORTLIST. True means every passage was eligible. False means the
        #   corpus exceeded the in-memory index budget, so BM25 reordered the
        #   passages the dense search already surfaced -- useful, but it cannot
        #   retrieve an exact term the embedder missed.
        #   ⛔ Reported rather than assumed, because the two behave identically
        #     on an easy query and differ exactly when it matters.
        "bm25_full_corpus": stats.get("postings") is not None,
    }
