"""Every search reply carries a coverage line, and it tells apart
"did not look" from "looked and found nothing".

WHY THIS EXISTS, in the words of the person who asked for it
(Dennis Palatov, MetaLINXX, 2026-12-03):

    "structured results (id, score, cartridge), a coverage line with every
     search ('searched N memories in cartridge X') so 'no hit' can be told
     apart from 'didn't look', and mount failures as errors rather than text."

and the cost of its absence: an unnoticed mount failure can lose a whole
session's writes, because every one of them reports success.

WHAT WAS ACTUALLY WRONG, measured 2026-12-05: the coverage line was not
missing, it was HALF BUILT. The no-match paths reported a count but never named
the cartridge; the success path named the cartridge but reported "N results", a
different N that reads like a coverage count; and the four paths that mean
"did not look" reported neither.

THIS FILE'S OWN HISTORY IS A LESSON. The first version of this suite, and the
feature it tests, were written against ARC-SAGE/membot/membot_server.py -- a
STALE VENDORED COPY. There are five membot_server.py on this machine and
`find | head -1` returned the wrong one. Both had to be redone here, against
the canonical tree. See memory/feedback_find_the_canonical_copy_before_working.

ARM 0 IS A SUCCESS CONTROL AND IS NOT OPTIONAL.
A suite that only asserts refusals passes perfectly against a server where
search is completely dead. On 2026-12-01 exactly that happened here: a helper
inserted between a decorator and its function killed /api/save, and three of
five arms stayed green because they only checked that failures failed.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import membot_server as mb


PREFIX = mb.SEARCH_META_PREFIX

# @mcp.tool() returns a FunctionTool under fastmcp 2.14.5, and
# callable(mb.memory_search) is False. Measured 2026-12-05, when this suite
# first ran and every live arm raised TypeError. The same discovery showed
# membot_rest_bridge.py and tests/fleet/ had been calling tools that way, so
# both had been broken since the dependency bump rather than since an edit.
# Resolve the same way the bridge now does, or this suite tests a different
# entry point from the one real callers use.
_search = getattr(mb.memory_search, "fn", mb.memory_search)


def meta_of(reply):
    """The parsed meta line, or None. Mirrors what a real consumer must do."""
    if not reply:
        return None
    first = reply.split("\n", 1)[0]
    if not first.startswith(PREFIX):
        return None
    try:
        return json.loads(first[len(PREFIX):])
    except ValueError:
        return None


class TestCoverageLineShape(unittest.TestCase):
    """The helper itself, with no server state involved."""

    def test_0_CONTROL_a_normal_result_line_is_produced(self):
        """SUCCESS CONTROL. If the helper is dead, every other arm here still
        passes, because they all assert that something is reported. This arm
        fails when nothing is produced at all."""
        line = mb._search_meta("ok", cartridge="brain", searched=4213,
                               returned=3, ms=41.4, mode="hamming+embedding",
                               results=[{"id": 912, "score": 0.7312, "cart": "brain"}])
        self.assertTrue(line.startswith(PREFIX),
                        f"no meta prefix produced at all: {line[:80]!r}")
        m = meta_of(line)
        self.assertIsNotNone(m, f"meta line did not parse: {line[:200]!r}")
        self.assertEqual(m["status"], "ok")
        self.assertIs(m["looked"], True)
        self.assertEqual(m["searched"], 4213)
        self.assertEqual(m["returned"], 3)
        self.assertEqual(m["cartridge"], "brain")
        self.assertEqual(m["results"][0]["id"], 912)

    def test_1_is_exactly_one_line(self):
        """A consumer reads the first line and stops; a wrapped line breaks it."""
        line = mb._search_meta("ok", cartridge="b", searched=1, returned=1,
                               results=[{"id": 1, "score": 0.5, "cart": "b"}],
                               note="a note with\nan embedded newline")
        self.assertNotIn("\n", line.rstrip("\n"),
                         "the meta line must be a single line; an embedded "
                         "newline in a note must not break out")

    def test_2_is_pure_ascii(self):
        """The console is cp1252. A marker glyph here raises UnicodeEncodeError
        at the one moment someone is reading output to debug something."""
        line = mb._search_meta("ok", cartridge="café-cart", searched=2,
                               returned=1, note="naïve ⭐ glyph")
        line.encode("cp1252")   # raises if a glyph survived
        self.assertTrue(all(ord(c) < 128 for c in line),
                        "meta line is not pure ASCII")

    def test_3_NO_BRACKETED_DECIMAL_or_the_top_k_test_breaks(self):
        """MEASURED CONSTRAINT, not style.

        tests/fleet/test_mcp_stdio_tools.py::test_search_respects_top_k counts
        results with re.findall(r'\\[\\d+\\.\\d+\\]', result). A '[0.731]'
        anywhere in the meta line is counted as an extra result, and that test
        then fails for a reason that has nothing to do with top_k.
        """
        import re
        line = mb._search_meta(
            "ok", cartridge="brain", searched=10, returned=3, ms=12.5,
            results=[{"id": i, "score": 0.731, "cart": "brain", "heat": 0.25}
                     for i in range(3)])
        self.assertEqual(re.findall(r"\[\d+\.\d+\]", line), [],
                         f"meta line contains a bracketed decimal: {line}")

    def test_4_unknown_status_becomes_error_not_silence(self):
        """A typo must not reach a consumer looking like a value it handles."""
        m = meta_of(mb._search_meta("definitely-not-a-status", searched=0))
        self.assertEqual(m["status"], "error")
        self.assertIn("unknown status", m.get("note", ""))

    def test_5_searched_None_is_null_not_zero(self):
        """0 is the strongest claim in this protocol: nothing was examined.
        A backend that does not report coverage must not be rendered as 0, or
        it asserts the lost-writes condition by accident."""
        m = meta_of(mb._search_meta("ok", cartridge="b", searched=None, returned=1))
        self.assertIsNone(m["searched"], "unknown coverage must be null, never 0")
        self.assertEqual(meta_of(mb._search_meta("not_mounted", searched=0))["searched"], 0)

    def test_6_every_status_round_trips_and_sets_looked_correctly(self):
        """The enum is the contract. `looked` must agree with it on every value,
        because a consumer may switch on either."""
        for status in mb.SEARCH_STATUS:
            with self.subTest(status=status):
                m = meta_of(mb._search_meta(status, searched=0))
                self.assertEqual(m["status"], status)
                self.assertEqual(m["looked"], status not in mb.SEARCH_DID_NOT_LOOK)

    def test_7_the_did_not_look_set_is_exactly_what_we_think(self):
        """Pinned deliberately. If a status is added, this fails and forces a
        decision about which side of the line it falls on, rather than letting
        it default to 'looked' and quietly become unreportable."""
        self.assertEqual(set(mb.SEARCH_DID_NOT_LOOK),
                         {"not_mounted", "empty_cart", "bad_query", "busy"})
        self.assertTrue(set(mb.SEARCH_DID_NOT_LOOK).issubset(set(mb.SEARCH_STATUS)))


class TestDidNotLookIsDistinguishable(unittest.TestCase):
    """The whole point: states that used to look alike."""

    def test_8_not_mounted_vs_no_match_differ_in_status_AND_count(self):
        did_not_look = meta_of(mb._search_meta("not_mounted", searched=0))
        looked_found_nothing = meta_of(
            mb._search_meta("no_match", cartridge="brain", searched=4213,
                            returned=0, ms=38.0, mode="embedding"))
        self.assertNotEqual(did_not_look["status"], looked_found_nothing["status"])
        self.assertIs(did_not_look["looked"], False)
        self.assertIs(looked_found_nothing["looked"], True)
        self.assertEqual(did_not_look["searched"], 0)
        self.assertGreater(looked_found_nothing["searched"], 0)
        # And the harder half: BOTH report zero results. Before this change
        # that was the only visible signal, which is why they were confusable.
        self.assertEqual(did_not_look["returned"], looked_found_nothing["returned"])

    def test_9_hidden_by_seat_is_its_own_status(self):
        """This file already knew the distinction and only ever said it in
        English: "'Nothing found' and 'everything found was hidden by you' are
        very different facts". Now a machine can act on it."""
        m = meta_of(mb._search_meta("no_visible_match", cartridge="brain",
                                    searched=500, returned=0,
                                    extra={"hidden": 9, "seat": "seat-a"}))
        self.assertEqual(m["status"], "no_visible_match")
        self.assertIs(m["looked"], True)      # we DID look
        self.assertEqual(m["returned"], 0)    # but showed nothing
        self.assertEqual(m["hidden"], 9)      # because nine were hidden

    def test_10_busy_is_a_retryable_refusal_not_an_empty_result(self):
        """SearchBusy happens under load, when the caller is busy too. Without
        a status, a retry-worthy refusal looks exactly like 'nothing there'."""
        m = meta_of(mb._search_meta("busy", cartridge="brain", searched=0,
                                    note="no search slot"))
        self.assertEqual(m["status"], "busy")
        self.assertIs(m["looked"], False)
        self.assertEqual(m["searched"], 0)

    def test_11_live_search_without_a_mount_says_not_mounted(self):
        """End to end through the real tool, on a session with nothing mounted."""
        reply = _search(query="anything at all", top_k=1,
                        session_id="coverage-test-no-mount")
        m = meta_of(reply)
        self.assertIsNotNone(m, f"no meta line on an unmounted search: {reply[:200]!r}")
        self.assertEqual(m["status"], "not_mounted")
        self.assertEqual(m["searched"], 0)
        self.assertIs(m["looked"], False)
        # The prose below the line is unchanged, and the fleet suite asserts on
        # it. Both must stay true.
        self.assertIn("mount", reply.lower())

    def test_12_live_search_with_an_overlong_query_says_bad_query(self):
        reply = _search(query="x" * (mb.MAX_QUERY_LENGTH + 10),
                        session_id="coverage-test-long")
        m = meta_of(reply)
        self.assertIsNotNone(m, f"no meta line on a refused query: {reply[:200]!r}")
        self.assertEqual(m["status"], "bad_query")
        self.assertEqual(m["searched"], 0)
        self.assertIn("Query too long", reply)

    def test_25_stale_mount_prose_warns_before_it_advises_remount(self):
        """Dennis Palatov, 2026-12-06: "a remount reloads from disk and would
        drop stores that haven't been saved yet." Verified -- mount_cartridge
        overwrites session state with no unsaved-changes guard. The first
        version of this message said "Remount it" with no warning, so a status
        built to prevent a wrong conclusion was advising data loss.
        ⛔ If someone shortens this message, this arm fails."""
        src = open(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "membot_server.py"), encoding="utf-8").read()
        i = src.find("is behind the file on disk")
        self.assertGreater(i, 0, "the stale_mount prose moved; re-point this test")
        window = src[i:i + 1200]
        self.assertIn("DISCARDS", window,
                      "the remount advice lost its data-loss warning")
        self.assertIn("refused", window,
                      "lost the note that a save is also refused while stale")


class TestRestBridgeStopsFailingOpen(unittest.TestCase):
    """/search answered {'ok': True} unconditionally until 2026-12-05."""

    def test_13_parser_reads_the_meta_line(self):
        import membot_rest_bridge as br
        reply = mb._search_meta("no_match", cartridge="brain", searched=99,
                                returned=0) + "No relevant matches for 'x'"
        m = br._parse_search_meta(reply)
        self.assertIsNotNone(m)
        self.assertEqual(m["status"], "no_match")
        self.assertEqual(m["searched"], 99)

    def test_14_a_reply_with_no_meta_line_is_None_not_empty_dict(self):
        """Silence is not success. An older server or an unwired path returns
        prose only, and the caller must be able to tell."""
        import membot_rest_bridge as br
        self.assertIsNone(br._parse_search_meta("Search [embedding]: 2 results"))
        self.assertIsNone(br._parse_search_meta(""))
        self.assertIsNone(br._parse_search_meta(PREFIX + "{not json"))

    def test_15_tool_resolver_returns_something_callable(self):
        """The bridge was dead for every endpoint until this existed."""
        import membot_rest_bridge as br
        for name in ("memory_search", "memory_store", "mount_cartridge",
                     "save_cartridge", "get_status"):
            with self.subTest(tool=name):
                self.assertTrue(callable(br._tool(name)),
                                f"_tool({name!r}) did not return a callable")

    def test_16_ok_is_true_only_for_statuses_that_actually_looked(self):
        """Mirrors the bridge's rule: sniff for success, default to failure.
        If a status is added to the server and not here, this fails rather than
        quietly leaving the new state unclassified."""
        # stale_mount is False although `looked` is True, and that is the one
        # entry worth arguing about. no_match is a CORRECT empty answer;
        # stale_mount is a POSSIBLY-WRONG one. A caller told `ok` would act on
        # it rather than remounting.
        ok_for = {"ok": True, "no_match": True, "no_visible_match": True,
                  "stale_mount": False,
                  "not_mounted": False, "empty_cart": False, "bad_query": False,
                  "busy": False, "error": False}
        self.assertEqual(set(ok_for), set(mb.SEARCH_STATUS),
                         "SEARCH_STATUS changed; decide whether the new status "
                         "means the search actually ran, then update this map "
                         "and the bridge together")
        for status, expected in ok_for.items():
            with self.subTest(status=status):
                self.assertEqual(
                    status in ("ok", "no_match", "no_visible_match"), expected)


class TestHttpSurfacesCarryCoverageToo(unittest.TestCase):
    """The /api and /v1 routes do NOT go through memory_search.

    Found 2026-12-05 by testing the live server rather than trusting the edit:
    the MCP tools had the coverage line and `/api/search` did not, because both
    HTTP routes funnel into `_search_impl`, a separate implementation. Dennis's
    ask was "a coverage line with EVERY search"; three tools out of five
    surfaces is not every.

    And the worse half: `_empty_search` returned {"status":"ok", ...,
    "error":"No cartridge mounted"} -- a refusal to look, reported as ok in a
    field a machine reads, on the surface an external contract is written
    against.
    """

    def test_17_coverage_helper_mirrors_the_meta_vocabulary(self):
        """Two renderings, one vocabulary. If these drift, a consumer that
        learns one surface cannot read the other."""
        c = mb._coverage("not_mounted", cartridge=None, searched=0, returned=0)
        self.assertEqual(c["search_status"], "not_mounted")
        self.assertIs(c["looked"], False)
        self.assertEqual(c["searched"], 0)
        for status in mb.SEARCH_STATUS:
            with self.subTest(status=status):
                self.assertEqual(mb._coverage(status)["looked"],
                                 status not in mb.SEARCH_DID_NOT_LOOK)

    def test_18_empty_search_marks_a_refusal_as_not_looked(self):
        """The bug this closes: status ok on a did-not-look."""
        import json as _json
        r = mb._empty_search("v1", error="No cartridge mounted",
                             search_status="not_mounted", searched=0)
        body = _json.loads(bytes(r.body).decode("utf-8"))
        self.assertEqual(body["search_status"], "not_mounted")
        self.assertIs(body["looked"], False)
        self.assertEqual(body["matches"], [])
        # The v1 envelope keeps its shape: matches, not results.
        self.assertNotIn("results", body)
        # And the compatibility wart is asserted rather than hidden, so nobody
        # "fixes" it by accident and breaks the contract.
        self.assertEqual(body["status"], "ok")

    def test_19_api_envelope_keeps_results_not_matches(self):
        import json as _json
        body = _json.loads(bytes(mb._empty_search("api",
                                                  search_status="no_match",
                                                  cartridge="brain",
                                                  searched=4213).body).decode("utf-8"))
        self.assertIn("results", body)
        self.assertNotIn("matches", body)
        self.assertIs(body["looked"], True)
        self.assertEqual(body["searched"], 4213)

    def test_20_CONTROL_the_two_refusals_are_distinguishable_over_http(self):
        """The whole point, on the JSON surface: these two used to be the same
        object apart from a free-text error string."""
        import json as _json
        did_not_look = _json.loads(bytes(mb._empty_search(
            "v1", error="No cartridge mounted",
            search_status="not_mounted", searched=0).body).decode("utf-8"))
        looked_empty = _json.loads(bytes(mb._empty_search(
            "v1", search_status="no_match", cartridge="brain",
            searched=4213, elapsed_ms=12.0).body).decode("utf-8"))
        self.assertNotEqual(did_not_look["search_status"],
                            looked_empty["search_status"])
        self.assertNotEqual(did_not_look["looked"], looked_empty["looked"])
        self.assertEqual(did_not_look["matches"], looked_empty["matches"])  # both empty


class TestStaleMountIsNotAnEmptyCart(unittest.TestCase):
    """A view behind the file must not claim the cart is empty.

    Found 2026-12-05 by gemini-4-neon on the first cross-vendor test: a Membox
    imprint had written to the cart, and memory_search on the default mount
    answered `empty_cart` -- a DID-NOT-LOOK status -- for a cart that was not
    empty. The status was accurate about the MOUNT and wrong about the CART.
    """

    def test_21_stale_mount_is_NOT_a_did_not_look(self):
        """The placement IS the fix. If someone adds it to SEARCH_DID_NOT_LOOK
        the bug comes back wearing a new name."""
        self.assertIn("stale_mount", mb.SEARCH_STATUS)
        self.assertNotIn("stale_mount", mb.SEARCH_DID_NOT_LOOK)
        m = meta_of(mb._search_meta("stale_mount", cartridge="brain", searched=0))
        self.assertIs(m["looked"], True)

    def test_22_it_carries_what_the_caller_needs_to_act(self):
        """A status that says 'something is wrong' without saying how far
        behind, or who moved it, is a shrug with a field name."""
        m = meta_of(mb._search_meta(
            "stale_mount", cartridge="brain", searched=0, note="behind by 1 save",
            extra={"stale": {"behind": 1, "current": 2, "loaded": 1,
                             "out_of_band": False, "updated_by": "membox"}}))
        self.assertEqual(m["stale"]["behind"], 1)
        self.assertEqual(m["stale"]["current"], 2)
        self.assertEqual(m["stale"]["loaded"], 1)
        self.assertIn("behind", m["note"])

    def test_23_CONTROL_a_genuinely_empty_current_cart_still_says_empty_cart(self):
        """The control. Without it this change could have replaced one wrong
        answer with another -- reporting stale_mount for every empty cart,
        which would be just as misleading in the other direction."""
        m = meta_of(mb._search_meta("empty_cart", cartridge="brain", searched=0))
        self.assertEqual(m["status"], "empty_cart")
        self.assertIs(m["looked"], False)
        self.assertIn("empty_cart", mb.SEARCH_DID_NOT_LOOK)

    def test_24_check_stale_is_the_same_machinery_the_save_guard_uses(self):
        """Chosen over 'is a Membox mount open' because generation catches ANY
        out-of-band write, and because the server already consults it to refuse
        a stale SAVE. The read path simply never asked."""
        import cart_generation as cg
        self.assertTrue(hasattr(cg, "check_stale"))
        self.assertTrue(hasattr(cg, "assert_writable"))
        self.assertTrue(hasattr(cg, "describe_stale"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
