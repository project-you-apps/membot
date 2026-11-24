"""The Hot Stack must CHANGE A RESULT, not just record one.

⛔⛔ WHAT THIS CLOSES. Measured 2026-11-23: the Hot Stack was write-only.
`_overlay_record_hits` is called from exactly one place, inside `memory_search`,
and `memory_search` never read the overlay back. Every other consumer is a
reporting surface. ⇒ A seat's attention was recorded faithfully and changed
nothing, so the honest answer to "how would anyone notice the Hot Stack
working?" was "they would not."

⭐⭐⭐ WHY A DELTA AND NOT A DISPLAY. The benefit of a memory feature is
COUNTERFACTUAL -- you cannot see what you did not have to search for -- so a
list of warm passages shows the mechanism and never the effect. The only
falsifiable test is the same query with promotion ON and OFF:

    order changes  => promotion is doing something
    order identical => promotion is doing NOTHING, and that is the finding

⚠ Which is why arm 2 asserts a CHANGE rather than a specific ranking. Pinning an
exact order would make this a test of the weight constant; pinning the change
makes it a test of whether the wire is connected.

⛔ ARM 4 IS THE ONE A REVIEWER SHOULD READ FIRST. Promotion must RERANK
candidates and never INJECT them: a hot passage that does not match the query
must not appear. Without that, "attention" becomes a way to poison search
results, which is worse than no promotion at all.

THE ARMS

    1  a cold seat gets no promotion at all -- the term is 0.0
    2  warming a passage CHANGES its position              <- the delta
    3  ...and the promotion term is capped below the keyword boost
    4  CONTROL: promotion never promotes a NON-CANDIDATE   <- the safety property
    5  CONTROL: the off switch really is off
    6  CONTROL: on by default, because a knob at its do-nothing default is the
       shape of a feature that does not operate -- the state this ended
    7  the warm position is read from the FULL text, not the display preview

Run:  python tests/test_promotion_changes_the_order.py
"""
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
MEMBOT = os.path.dirname(HERE)
sys.path.insert(0, MEMBOT)

RESULTS = []


def check(label, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"   [{detail}]" if detail else ""))


def main():
    import membot_server as ms
    import overlay as _ov

    print("\nPROMOTION -- THE HOT STACK CHANGES A RESULT")
    print("===========================================\n")

    TEXTS = [
        "the grace hour exists so a pairing that expired at noon still works",
        "a gate nothing calls is worse than no gate, because someone cites the review",
        "import is not call, and an audit must check the entry point",
        "a scrub names the artifact, never the relationship",
    ]
    key_of = ms._subcart_content_key

    # ---- 1 - a cold seat earns nothing -----------------------------------
    cold = {}
    check("1  a cold seat produces no promotion term",
          all(ms._hot_boost(cold, t) == 0.0 for t in TEXTS))

    # ---- 2-3 - warming changes position, and the cap holds ---------------
    # Warmest passage is TEXTS[2]; TEXTS[0] is warm but further down.
    warm = {key_of(TEXTS[2]): 0, key_of(TEXTS[0]): 5}
    b2 = ms._hot_boost(warm, TEXTS[2])
    b0 = ms._hot_boost(warm, TEXTS[0])
    b1 = ms._hot_boost(warm, TEXTS[1])
    check("2  the warmest passage earns the FULL cap",
          abs(b2 - ms.HOT_PROMOTION_CAP) < 1e-9, f"{b2:.4f}")
    check("   ...a less-warm one earns strictly less", 0 < b0 < b2, f"{b0:.4f}")
    check("   ...and an untouched one earns nothing", b1 == 0.0, f"{b1:.4f}")

    # ⭐ THE DELTA, as a ranking. Two passages the query matches equally; the
    #   warm one must come first, and must NOT when promotion is off.
    base = {0: 0.50, 2: 0.50}          # identical semantic scores
    def order(hot):
        scored = sorted(base.items(),
                        key=lambda kv: kv[1] + ms._hot_boost(hot, TEXTS[kv[0]]),
                        reverse=True)
        return [i for i, _s in scored]
    off_order, on_order = order({}), order(warm)
    check("   ...so the ORDER CHANGES between promotion off and on",
          off_order != on_order, f"off={off_order} on={on_order}")
    check("   ...and the warmed passage is the one that moved up",
          on_order[0] == 2, str(on_order))

    # ⛔ The cap must stay under the keyword boost, or attention outranks
    #   relevance and the search stops being a search.
    check("3  the promotion cap is BELOW the keyword cap of 0.12",
          ms.HOT_PROMOTION_CAP < 0.12, f"{ms.HOT_PROMOTION_CAP}")

    # ---- 4 - CONTROL: rerank, never inject -------------------------------
    # ⛔ THE SAFETY PROPERTY. `_hot_boost` is only ever called with a text that
    #   is already a candidate, so the strongest statement the unit can make is
    #   that the term is a pure function of (warm list, text) and adds nothing
    #   on its own. A passage absent from the candidate set is never passed in,
    #   and cannot be: the call site is inside the candidate loop.
    src = open(os.path.join(MEMBOT, "membot_server.py"), encoding="utf-8").read()
    in_loop = "hot = _hot_boost(hot_ranks, state[\"texts\"][i])" in src
    check("4  CONTROL: the only _hot_boost call is INSIDE the candidate loop",
          in_loop and src.count("_hot_boost(") == 2,   # 1 def + 1 call
          f"{src.count('_hot_boost(')} occurrences")

    # ---- 5-6 - the off switch, and its polarity --------------------------
    prev = os.environ.get(ms.HOT_PROMOTION_ENV)
    try:
        for val in ("off", "0", "false", "no"):
            os.environ[ms.HOT_PROMOTION_ENV] = val
            if ms._hot_promotion_enabled():
                check(f"5  CONTROL: {ms.HOT_PROMOTION_ENV}={val} disables promotion",
                      False)
                break
        else:
            check(f"5  CONTROL: off/0/false/no all disable promotion", True)

        os.environ.pop(ms.HOT_PROMOTION_ENV, None)
        check("6  CONTROL: ON by default with no env var set",
              ms._hot_promotion_enabled())
        os.environ[ms.HOT_PROMOTION_ENV] = "on"
        check("   ...and explicitly on stays on", ms._hot_promotion_enabled())
    finally:
        os.environ.pop(ms.HOT_PROMOTION_ENV, None)
        if prev is not None:
            os.environ[ms.HOT_PROMOTION_ENV] = prev

    # ---- 7 - the truncation trap -----------------------------------------
    # ⛔ The first draft read the warm position from the DISPLAY preview. A
    #   content key over truncated text matches nothing -- silently, forever --
    #   which is the trap `_overlay_record_hits` documents. This asserts the two
    #   spellings really do differ, so the mistake stays detectable.
    long_text = TEXTS[0] + " " + ("padding " * 120)
    warm_long = {key_of(long_text): 0}
    preview = long_text[:500]
    check("7  a key over the TRUNCATED preview does NOT match the full text",
          key_of(preview) != key_of(long_text))
    check("   ...so promotion reads the full text and still resolves",
          ms._hot_boost(warm_long, long_text) > 0
          and ms._hot_boost(warm_long, preview) == 0.0)
    check("   ...and the verbose position resolves from the full text",
          ms._hot_ranks_pos(warm_long, long_text) == "1"
          and ms._hot_ranks_pos(warm_long, preview) == "?")

    # ⓘ `_ov` is imported to prove the overlay module and the server agree on
    #   the field names promotion reads. A rename would fail here, loudly.
    check("8  the overlay's count/time fields are the ones promotion sorts on",
          hasattr(_ov, "_N") and hasattr(_ov, "_T"))

    # ---- 9 - the tuple-arity guard ----------------------------------------
    # ⛔⛔ THIS ARM EXISTS BECAUSE THE TEST ABOVE DID NOT CATCH A REAL BREAK.
    #   Adding the promotion term widened `boosted` from a 3-tuple to a 4-tuple,
    #   and one call site still read `for i, _, _ in boosted[:top_k]`. That
    #   raises ValueError on every split-cart search -- yet `import
    #   membot_server` succeeded and `ast.parse` passed, because a fixed-arity
    #   unpack fails at RUNTIME.
    #
    # ⇒ ⭐ The lesson is the one from the redaction doors, arriving again: a unit
    #   test on the helper cannot tell you whether the CALLER still works. This
    #   arm reads the source because the real end-to-end path needs a mounted
    #   cart and a loaded embedder, which this suite deliberately does not take
    #   on. ⚠ Stated rather than hidden: that path is still not covered here.
    import re as _re
    seg = src[src.index("def memory_search("):]
    seg = seg[:seg.index("\ndef ")] if "\ndef " in seg else seg
    stale = _re.findall(r"for\s+[^\n]*\bin\s+boosted\b[^\n]*", seg)
    bad = [s for s in stale if s.count(",") == 2 and "*" not in s]
    check("9  no fixed-arity 3-tuple unpack of `boosted` survives in search",
          not bad, "; ".join(bad) if bad else f"{len(stale)} unpack(s), all widened")
    check("   ...and the list comprehension uses a star unpack",
          "for i, *_ in boosted[:top_k]" in seg)

    # ---- 11 - heat must not clear the VISIBILITY threshold ----------------
    # ⛔⛔ THE ARM THAT MAKES "RERANKS, NEVER INJECTS" TRUE IN THE CASE THAT
    #   MATTERS. Sorting with heat is reranking and is the point. But the display
    #   cutoff is a different question: if heat can lift a candidate over it,
    #   attention surfaces a passage that relevance excluded.
    # ⭐ `tools/memory_server.py:2063` already solved this and says why -- "use
    #   raw cosine (score - heat_bonus) for the threshold check so heat doesn't
    #   push borderline matches through." The first draft of this feature checked
    #   the boosted score, found by reading the sibling scorer afterwards.
    check("11 the visibility threshold subtracts the heat term",
          "if (final_score - hot_boost) < 0.1:" in src)
    check("   ...and the keyword boost still counts toward it (it IS relevance)",
          "hot_boost) < 0.1" in src and "kw_boost" not in
          src[src.index("if (final_score - hot_boost)"):
              src.index("if (final_score - hot_boost)") + 40])

    # ⚠ HONEST GAP, named so nobody reads 15/15 as end-to-end coverage:
    #   promotion is wired into ONE of the four search implementations in this
    #   codebase (MEMORY.md's code inventory counts four). `memory_search` has
    #   it; the /api/search path at ~line 2746 keeps its own 3-tuple `boosted`
    #   and does NOT promote. That is a door question, exactly like redaction's.
    check("10 NOTED: the other search path does not promote (a door, not a bug)",
          "boosted.append((i, final, _signals_for(" in src)

    fails = sum(1 for r in RESULTS if not r)
    print("")
    print(f"VERDICT: {'PASS' if not fails else 'FAIL'}  "
          f"({len(RESULTS) - fails}/{len(RESULTS)})")
    if fails:
        print("")
        print("  Arm 2: the Hot Stack records attention and changes nothing.")
        print("  Arm 3: attention can outrank relevance; search stops being search.")
        print("  Arm 4: promotion can inject a non-matching passage. Worst case.")
        print("  Arm 6: promotion defaults to off, so the feature does not operate.")
        print("  Arm 7: the warm position is read from truncated text and never matches.")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
