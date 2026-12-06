"""A stale mount holding unsaved work has a clean action, and it is honest.

WHY THIS EXISTS. Until 2026-12-06 the corner had no way out that kept the work:

  - `save_cartridge` back over the mounted path is REFUSED while the view is
    stale (cart_generation.assert_writable), and that refusal is correct.
  - `mount_cartridge` assigns state["texts"] unconditionally, with no
    unsaved-changes guard, so a remount DISCARDS the work.

So the advice both paths gave -- "remount, then reapply your changes" -- named
the one action that destroys the changes being reapplied. Dennis Palatov caught
the first half of this on 2026-12-06 ("a remount reloads from disk and would
drop stores that haven't been saved yet"); Andy Grossberg asked for the clean
action the same morning.

WHAT THE ARMS ACTUALLY DEFEND. A rescue is easy to write and easy to write
DISHONESTLY, in four specific ways, and most of this file is about those:

  arm 3  -- a preview that quietly writes anyway
  arm 6  -- a "rescue" that repoints the session at the copy, so the staleness
            disappears without the conflict ever being resolved. `save_cartridge`
            under a new name does exactly this, which is why rescue is separate.
  arm 7  -- a rescue that touches the original file
  arm 9  -- a rescue that drops hippocampus / pattern0 / per_pattern_meta. The
            save path did this silently for months and the regenerated manifest
            then attested the damaged cart, so it VERIFIED CLEAN.
  arm 10 -- a rescue cart that steals the original's name on a later mount

ARM 2 IS THE CONTROL AND IS NOT OPTIONAL. A rescue tool that always finds
something to write is indistinguishable from one that never looks at `modified`.
Arm 11 is the control on the suite itself.
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cart_io
import cart_generation
import membot_server as mb


# @mcp.tool() returns a FunctionTool under fastmcp 2.14.5 and is not callable.
# Resolve the same way membot_rest_bridge does, or this suite exercises a
# different entry point from the one real callers use.
def tool(name):
    t = getattr(mb, name)
    return getattr(t, "fn", t)


DIM = 768


def fake_cart(n):
    """Embeddings and texts of a shape the real loader accepts."""
    rng = np.random.default_rng(1234)
    emb = rng.standard_normal((n, DIM)).astype(np.float32)
    texts = [f"passage {i} about ovens and mise en place" for i in range(n)]
    return emb, texts


class RescueCase(unittest.TestCase):
    """Each test gets its own cartridge directory, patched into both modules.

    ⚠ `membot_server` does `from cart_io import CARTRIDGE_DIRS`, so it holds a
      SEPARATE binding -- patching only cart_io's would leave find_cartridges
      scanning the real one. Both are set, and `cart_io.is_trusted_directory`
      reads its module global at call time, which is what lets the loader open
      a cart in the sandbox at all.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="membot-rescue-test-")
        self.carts = os.path.join(self.tmp, "cartridges")
        os.makedirs(self.carts, exist_ok=True)

        self._saved = (mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS)
        mb.BASE_DIR = self.tmp
        mb.CARTRIDGE_DIRS = [self.carts]
        cart_io.CARTRIDGE_DIRS = [self.carts]

        # ⚠ SHORT ON PURPOSE. `_resolve_seat` truncates a session id to 64
        #   characters silently, so a long id used here would make
        #   `_get_session(self.sid)` hand back a DIFFERENT, empty state from the
        #   one the tool just mounted into -- the mount reports success and the
        #   assertions read an unmounted session. Measured 2026-12-06, first run
        #   of this file: 7 of 11 arms failed that way with "Mounted 'testbrain'"
        #   in the failure message.
        self.sid = f"rsc{os.getpid()}-{self.id().rsplit('_', 1)[0][-6:]}"
        self.name = "testbrain"
        self.path = os.path.join(self.carts, f"{self.name}.cart.npz")

    def tearDown(self):
        mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS = self._saved
        try:
            tool("unmount")(session_id=self.sid)
        except Exception:
            pass
        mb._sessions.pop(self.sid, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- fixture helpers ---------------------------------------------------

    def write_cart(self, n=4, with_extras=False):
        emb, texts = fake_cart(n)
        kw = {}
        if with_extras:
            # The four arrays the save path used to drop. `per_pattern_meta` is
            # where /v1/search reads source_file and locator.page; hippocampus
            # carries the tombstone flag that hides a passage from every search.
            kw["pattern0"] = np.array(["CART-HEADER-FOR-TEST"], dtype=object)
            kw["per_pattern_meta"] = np.array(
                [{"v": 1, "source": "fixture", "chunk": i} for i in range(n)],
                dtype=object)
        mb.save_as_npz(self.path, emb, texts, **kw)
        mb.save_manifest(self.path, emb, len(texts), texts=texts)
        return emb, texts

    def mount(self):
        reply = tool("mount_cartridge")(self.name, session_id=self.sid)
        self.assertNotIn("not found", reply, f"fixture did not mount: {reply}")
        self.assertNotIn("SECURITY", reply, f"fixture failed integrity: {reply}")
        state = mb._get_session(self.sid)
        self.assertEqual(state["cartridge_name"], self.name, reply)
        return state

    def dirty(self, state, text="a passage stored in this session only"):
        """What memory_store does to state, without loading the encoder."""
        rng = np.random.default_rng(99)
        row = rng.standard_normal((1, DIM)).astype(np.float32)
        state["texts"] = list(state["texts"]) + [text]
        state["embeddings"] = np.vstack([state["embeddings"], row])
        state["modified"] = True
        return state

    def make_stale(self, seat="another-seat"):
        """Someone else saved since we mounted. Bumps the file, not our view."""
        cart_generation.bump_generation(self.path, seat=seat)

    def rescues_on_disk(self):
        return sorted(f for f in os.listdir(self.carts) if mb.RESCUE_SUFFIX in f)

    # -- arms --------------------------------------------------------------

    def test_01_nothing_mounted_is_refused_and_says_why(self):
        reply = tool("rescue_unsaved")(session_id=self.sid)
        self.assertIn("Nothing mounted", reply)
        # ⭐ It must not imply it can recover an already-unmounted cart. The
        #   arrays are freed on unmount and nothing in the process keeps a copy.
        self.assertIn("already been unmounted", reply)
        self.assertEqual(self.rescues_on_disk(), [])

    def test_02_CONTROL_a_clean_mount_has_nothing_to_rescue(self):
        """THE CONTROL. Without this, a tool that ignores `modified` entirely
        and always writes a file would pass every other arm in this file."""
        self.write_cart()
        self.mount()
        reply = tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        self.assertIn("No unsaved changes", reply)
        self.assertIn("remount is safe", reply)
        self.assertEqual(self.rescues_on_disk(), [],
                         "wrote a rescue cart for a session with no unsaved work")

    def test_03_preview_writes_nothing(self):
        """confirm defaults to False and the default must be inert."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        self.make_stale()
        reply = tool("rescue_unsaved")(session_id=self.sid)
        self.assertIn("PREVIEW", reply)
        self.assertIn("nothing has been written", reply)
        self.assertIn("confirm=True", reply, "the preview does not say how to proceed")
        self.assertEqual(self.rescues_on_disk(), [],
                         "the PREVIEW created a file")

    def test_04_preview_on_a_stale_view_names_both_hazards(self):
        """The whole reason the status exists: a save is refused AND a remount
        discards. A preview that names neither leaves the caller guessing."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        self.make_stale()
        reply = tool("rescue_unsaved")(session_id=self.sid)
        self.assertIn("STALE", reply)
        self.assertIn("REFUSED", reply)
        self.assertIn("DISCARD", reply)

    def test_05_confirmed_rescue_writes_a_cart_that_reads_back(self):
        """"Your work is safe" is a claim about a FILE, so the file is opened.
        A manifest computed over the in-memory arrays attests the arrays."""
        self.write_cart(n=4)
        state = self.mount()
        self.dirty(state, "the one passage that must survive")
        self.make_stale()

        reply = tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        self.assertIn("RESCUED", reply)
        self.assertIn("reading the file back", reply)

        found = self.rescues_on_disk()
        rescued = [f for f in found if f.endswith(".cart.npz")]
        self.assertEqual(len(rescued), 1, f"expected one rescue cart, got {found}")

        back = cart_io.load_cartridge_safe(os.path.join(self.carts, rescued[0]))
        self.assertEqual(len(back["texts"]), 5,
                         "the rescue cart lost the unsaved passage")
        self.assertIn("the one passage that must survive", back["texts"])
        self.assertEqual(back["embeddings"].shape, (5, DIM))

    def test_06_a_rescue_does_not_repoint_the_session_or_clear_the_flags(self):
        """⭐ THE ARM THAT MAKES THIS A RESCUE AND NOT A SAVE-AS.

        `save_cartridge` under a new name rebinds state["cartridge_path"] and
        bumps the new file's generation, so the session stops being stale by
        changing what it is stale AGAINST -- the conflict is laundered, not
        resolved, and the newer content on the original is then never merged.
        A rescue must leave all three fields alone: the work is still unsaved
        with respect to the original, and clearing `modified` would also make
        unmount's warning vanish and get_status report a lie.
        """
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        self.make_stale()

        before = (state["cartridge_path"], state["cart_generation"],
                  state["modified"], state["cartridge_name"])
        tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        after = (state["cartridge_path"], state["cart_generation"],
                 state["modified"], state["cartridge_name"])

        self.assertEqual(before, after,
                         "the rescue mutated session state; it must only write a file")
        still = cart_generation.check_stale(state["cartridge_path"],
                                            state["cart_generation"])
        self.assertTrue(still["stale"],
                        "the rescue made the view look current -- the conflict was "
                        "laundered rather than recorded")

    def test_07_the_original_file_is_untouched(self):
        """Byte-for-byte, and its generation too. A rescue that bumped the
        original would make every OTHER seat believe it is behind something
        that never happened."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        self.make_stale()

        with open(self.path, "rb") as fh:
            before_bytes = fh.read()
        before_gen = cart_generation.read_generation(self.path)["generation"]

        tool("rescue_unsaved")(session_id=self.sid, confirm=True)

        with open(self.path, "rb") as fh:
            self.assertEqual(before_bytes, fh.read(),
                             "the rescue wrote to the original cartridge")
        self.assertEqual(before_gen,
                         cart_generation.read_generation(self.path)["generation"],
                         "the rescue bumped the original's generation")

    def test_08_the_cap_refuses_and_lists_what_is_already_there(self):
        """⚠ A ceiling, not a safety property -- an agent in a retry loop would
        otherwise fill the disk one whole cart at a time."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        self.make_stale()

        # Stand in for prior rescues without waiting out the per-second stamp.
        for i in range(mb.RESCUE_MAX_PER_CART):
            open(os.path.join(
                self.carts,
                f"{self.name}{mb.RESCUE_SUFFIX}2026120{i}-000000.cart.npz"),
                "wb").close()

        reply = tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        self.assertIn("CAP REACHED", reply)
        self.assertIn("MEMBOT_RESCUE_MAX_PER_CART", reply,
                      "the cap refusal does not say how to raise it")
        self.assertIn(f"{self.name}{mb.RESCUE_SUFFIX}20261200-000000", reply,
                      "the refusal does not name the rescues already held")
        # ⭐ And it must not leave the caller thinking the work is now safe.
        self.assertIn("do not remount", reply.lower())

    def test_09_the_rescue_carries_the_arrays_the_save_path_once_dropped(self):
        """hippocampus / pattern0 / per_pattern_meta. The single-cart save wrote
        none of them until 2026-11-19 and the regenerated manifest then attested
        the stripped cart, so the loss VERIFIED CLEAN. A rescue is the one save
        where a silent drop is least recoverable."""
        self.write_cart(n=4, with_extras=True)
        state = self.mount()
        self.assertIsNotNone(state.get("pattern0"),
                             "fixture did not carry pattern0 through the mount")
        self.dirty(state)
        self.make_stale()

        tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        rescued = [f for f in self.rescues_on_disk() if f.endswith(".cart.npz")]
        back = cart_io.load_cartridge_safe(os.path.join(self.carts, rescued[0]))

        self.assertIsNotNone(back.get("pattern0"), "rescue dropped pattern0")
        ppm = back.get("per_pattern_meta")
        self.assertIsNotNone(ppm, "rescue dropped per_pattern_meta")
        self.assertGreaterEqual(len(ppm), 4)

    def test_10_the_rescue_cannot_steal_the_original_name_on_a_later_mount(self):
        """The rescue lives in the same directory and is listed beside the
        original, so the name it takes matters. mount_cartridge prefers an
        EXACT match and refuses an ambiguous substring rather than guessing --
        this arm pins that the suffix does not break either property."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        self.make_stale()
        tool("rescue_unsaved")(session_id=self.sid, confirm=True)

        tool("unmount")(session_id=self.sid)
        reply = tool("mount_cartridge")(self.name, session_id=self.sid)
        state = mb._get_session(self.sid)
        self.assertEqual(state["cartridge_name"], self.name,
                         f"mounting the exact original name got something else: {reply}")
        self.assertNotIn(mb.RESCUE_SUFFIX, state["cartridge_name"])

        rescued = [f[:-len(".cart.npz")] for f in self.rescues_on_disk()
                   if f.endswith(".cart.npz")]
        tool("unmount")(session_id=self.sid)
        reply = tool("mount_cartridge")(rescued[0], session_id=self.sid)
        state = mb._get_session(self.sid)
        self.assertEqual(state["cartridge_name"], rescued[0],
                         f"the rescue cart is not mountable by its own name: {reply}")

    def test_12_padded_meta_is_marked_unrecorded_not_invented(self):
        """A passage appended in-session has no provenance, and the padding has
        to SAY so. /v1/search reads source_file and locator.page from these
        records; filler that looked like a real source would be a fabricated
        citation, which is worse than an absent one."""
        self.write_cart(n=4, with_extras=True)
        state = self.mount()
        self.dirty(state)
        self.make_stale()
        tool("rescue_unsaved")(session_id=self.sid, confirm=True)

        rescued = [f for f in self.rescues_on_disk() if f.endswith(".cart.npz")]
        back = cart_io.load_cartridge_safe(os.path.join(self.carts, rescued[0]))
        ppm = list(back["per_pattern_meta"])
        self.assertEqual(len(ppm), 5, "meta was not reconciled to the passage count")
        self.assertEqual(ppm[0].get("source"), "fixture",
                         "padding overwrote a record that already existed")
        self.assertEqual(ppm[4].get("source"), "unrecorded",
                         "the padded record does not declare that it is padding")
        self.assertIn("not recorded", (ppm[4].get("description") or ""))

    def test_13_a_refused_full_write_still_rescues_the_passages(self):
        """⭐ THE TIER THAT MATTERS MOST, and the one hardest to reach by
        accident. A rescue is the last copy of work that exists nowhere else,
        so an inconsistency in the session must cost provenance, never the
        passages. This forces the full write to fail and checks two things: the
        passages landed, and the reply does NOT read as a clean rescue."""
        self.write_cart(n=4, with_extras=True)
        state = self.mount()
        self.dirty(state)
        self.make_stale()

        real_save = mb.save_as_npz
        calls = {"n": 0}

        def flaky(path, emb, texts, **kw):
            calls["n"] += 1
            if kw.get("per_pattern_meta") is not None or kw.get("hippocampus") is not None:
                raise ValueError("synthetic refusal of the full-fidelity write")
            return real_save(path, emb, texts, **kw)

        mb.save_as_npz = flaky
        try:
            reply = tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        finally:
            mb.save_as_npz = real_save

        self.assertGreaterEqual(calls["n"], 2, "the second tier was never attempted")
        self.assertIn("RESCUED", reply)
        self.assertIn("INCOMPLETE", reply,
                      "a degraded rescue reported itself as a clean one")
        self.assertIn("synthetic refusal", reply,
                      "the reply hides why the full write failed")

        rescued = [f for f in self.rescues_on_disk() if f.endswith(".cart.npz")]
        self.assertEqual(len(rescued), 1, f"expected one rescue cart, got {rescued}")
        back = cart_io.load_cartridge_safe(os.path.join(self.carts, rescued[0]))
        self.assertEqual(len(back["texts"]), 5,
                         "the fallback tier lost passages, which is the one thing "
                         "it exists to keep")

    # -- the auto-rescue, 2026-12-06 ------------------------------------------
    #
    # ⭐⭐ Andy's ruling: mount_cartridge and unmount take a rescue BEFORE they
    #   destroy a dirty view, rather than refusing. Refusing is the safest
    #   behaviour and would break every caller that remounts over a dirty
    #   session and succeeds today, including integrations outside this repo.
    #   ⇒ These arms pin the three properties that make that safe: it happens,
    #     it never blocks, and it does not fire when there is nothing to save.

    def test_14_unmount_rescues_instead_of_reporting_the_loss(self):
        """It used to append "unsaved changes were discarded" -- past tense,
        after the arrays were freed. A receipt, not a guard."""
        self.write_cart()
        state = self.mount()
        self.dirty(state, "must survive an unmount")

        reply = tool("unmount")(session_id=self.sid)
        self.assertIn("Unmounted", reply)
        self.assertIn("copied to", reply, "the unmount did not report a rescue")
        self.assertNotIn("were discarded", reply,
                         "the old past-tense receipt is still being printed")

        rescued = [f for f in self.rescues_on_disk() if f.endswith(".cart.npz")]
        self.assertEqual(len(rescued), 1, f"expected one rescue cart, got {rescued}")
        back = cart_io.load_cartridge_safe(os.path.join(self.carts, rescued[0]))
        self.assertIn("must survive an unmount", back["texts"])

    def test_15_remount_over_a_dirty_view_rescues_first(self):
        """The case Dennis Palatov named: a remount reloads from disk and would
        drop stores that have not been saved. The remount still happens -- it
        just no longer costs the work."""
        self.write_cart()
        state = self.mount()
        self.dirty(state, "must survive a remount")

        reply = tool("mount_cartridge")(self.name, session_id=self.sid)
        self.assertIn("copied to", reply, "the remount did not report a rescue")
        self.assertIn("Mounted", reply, "the remount itself did not happen")
        # ⭐ The note must come FIRST. A caller that reads one line should read
        #   the one saying work was moved.
        self.assertLess(reply.index("copied to"), reply.index("Mounted"),
                        "the success line is printed ahead of the rescue note")

        state = mb._get_session(self.sid)
        self.assertEqual(len(state["texts"]), 4,
                         "the remount did not actually reload from disk")
        self.assertFalse(state["modified"])

        rescued = [f for f in self.rescues_on_disk() if f.endswith(".cart.npz")]
        back = cart_io.load_cartridge_safe(os.path.join(self.carts, rescued[0]))
        self.assertIn("must survive a remount", back["texts"])

    def test_16_CONTROL_a_clean_unmount_and_remount_write_nothing(self):
        """THE CONTROL ON THE AUTO-RESCUE. Without it, a guard that ignored
        `modified` and rescued on every mount and unmount would pass arms 14
        and 15 perfectly."""
        self.write_cart()
        self.mount()
        reply = tool("unmount")(session_id=self.sid)
        self.assertNotIn("copied to", reply)
        tool("mount_cartridge")(self.name, session_id=self.sid)
        reply = tool("mount_cartridge")(self.name, session_id=self.sid)
        self.assertNotIn("copied to", reply)
        self.assertEqual(self.rescues_on_disk(), [],
                         "rescued a clean view -- every mount would leave a cart")

    def test_17_a_failed_auto_rescue_does_not_block_the_operation(self):
        """⛔ THE ONE THAT KEEPS THIS FROM BEING A NEW FAILURE MODE. A mount
        that refused because its own courtesy backup failed would trade a data
        bug for an availability bug, which is not an improvement. The caller
        still gets what it asked for, and the reply says the work was lost."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)

        def always_fails(path, emb, texts, **kw):
            raise OSError("synthetic disk failure")

        real = mb.save_as_npz
        mb.save_as_npz = always_fails
        try:
            reply = tool("unmount")(session_id=self.sid)
        finally:
            mb.save_as_npz = real

        self.assertIn("Unmounted", reply, "a failed rescue blocked the unmount")
        self.assertIn("DISCARDED", reply,
                      "the loss was not reported when the rescue failed")
        self.assertIn("synthetic disk failure", reply,
                      "the reply does not say why the rescue failed")
        self.assertEqual(mb._get_session(self.sid)["cartridge_name"], None,
                         "the unmount did not complete")

    def test_18_the_cap_does_not_block_an_unmount_either(self):
        """At the ceiling the work genuinely cannot be saved. The unmount still
        proceeds -- refusing would strand the session -- and the reply says
        plainly that the work is gone and how to make room."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        for i in range(mb.RESCUE_MAX_PER_CART):
            open(os.path.join(
                self.carts,
                f"{self.name}{mb.RESCUE_SUFFIX}2026120{i}-000000.cart.npz"),
                "wb").close()

        reply = tool("unmount")(session_id=self.sid)
        self.assertIn("Unmounted", reply)
        self.assertIn("DISCARDED", reply)
        self.assertIn("MEMBOT_RESCUE_MAX_PER_CART", reply)

    def test_19_a_rescue_marker_does_not_survive_into_another_cartridge(self):
        """The 'an earlier rescue is also on disk' note names a cart. If the
        marker outlived a remount it would point at a cart holding a different
        cartridge's work."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        tool("rescue_unsaved")(session_id=self.sid, confirm=True)
        self.assertIsNotNone(state.get("_rescue_last"))
        tool("mount_cartridge")(self.name, session_id=self.sid)
        self.assertIsNone(mb._get_session(self.sid).get("_rescue_last"),
                          "the rescue marker survived a remount")

    def test_11_CONTROL_the_suite_can_fail(self):
        """Proves the fixture really mounts and really goes dirty, so a green
        run above means the arms ran rather than that the setup no-opped."""
        self.write_cart()
        state = self.mount()
        self.assertFalse(state["modified"])
        self.dirty(state)
        self.assertTrue(state["modified"])
        self.assertEqual(len(state["texts"]), 5)
        with self.assertRaises(AssertionError):
            self.assertIn("RESCUED", tool("rescue_unsaved")(session_id=self.sid))


if __name__ == "__main__":
    unittest.main(verbosity=2)
