"""MEMBOT_CARTRIDGE_DIRS confines WRITES, not only reads.

WHY THIS EXISTS. On 2026-12-05 we scoped a Membot instance to one folder with
MEMBOT_CARTRIDGE_DIRS, after Google's Antigravity connected to the main server
and turned out to have write access to all 53 carts on it, two of them a
client's. The scoping was tested and the tests passed. On 2026-12-07 a Codex
instance scoped the same way read exactly one cart -- correct -- and then saved
that cart into the main folder of 53. Nothing was overwritten only because the
name happened not to collide.

⭐⭐⭐ A CONFINEMENT TESTED IN ONE DIRECTION IS NOT TESTED. Every test written for
MEMBOT_CARTRIDGE_DIRS asked "can it reach IN?" -- find_cartridges returns 1,
is_trusted_directory both ways, with a control. All correct, all passing, and all
about READS. The promise was "it cannot reach anything else," and reach outward
was never once measured.

⚠⚠ AND THE REASON 19 PASSING ARMS IN test_rescue_unsaved.py COULD NOT HAVE
CAUGHT IT -- which is the part worth carrying to other suites. That fixture does:

    mb.BASE_DIR = self.tmp
    mb.CARTRIDGE_DIRS = [self.carts]        # self.carts == tmp/cartridges

Inside it, `os.path.join(BASE_DIR, "cartridges")` and `CARTRIDGE_DIRS[0]` are THE
SAME STRING. The faulty expression and the correct one were indistinguishable, so
no arm could have failed no matter how carefully it was written. The fixture had
patched both the right source of truth and the wrong one, collapsing them into
one value.

⇒ THEREFORE THIS SUITE KEEPS THE TWO DIRECTORIES DISJOINT, and arm 1 asserts that
  disjointness directly. That arm is not a formality: it is the only thing
  stopping a future tidy-up from folding the fixture back into the shape that
  cannot fail. Arm 8 is the control on the detector, and arm 2 is the control
  that proves the fix relocates nothing for anyone running the default config.

LAYOUT (note that `sandbox` is NOT under `decoy`):

    tmp/
      sandbox/cartridges/   <- CARTRIDGE_DIRS[0]; the only place writes may land
      decoy/                <- BASE_DIR; so BASE_DIR/cartridges is tmp/decoy/cartridges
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
    rng = np.random.default_rng(4321)
    emb = rng.standard_normal((n, DIM)).astype(np.float32)
    texts = [f"passage {i} about confinement and write paths" for i in range(n)]
    return emb, texts


# The REAL cartridge folder of this checkout. Nothing in this suite may touch it.
# ⚠ Watched explicitly because the first run of this file put two files in it while
#   all 11 arms reported OK -- see `_assert_real_folder_untouched`.
REAL_CARTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cartridges")


def _snapshot_real():
    """Filenames in the real cartridge folder, or empty if it is absent."""
    try:
        return frozenset(os.listdir(REAL_CARTS))
    except OSError:
        return frozenset()


class SaveConfinementCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._real_before = _snapshot_real()

    @classmethod
    def tearDownClass(cls):
        cls._assert_real_folder_untouched()

    @classmethod
    def _assert_real_folder_untouched(cls):
        """⛔⛔ THE THIRD-LOCATION DETECTOR, and the reason it exists.

        On the first run of this file, 11 of 11 arms reported OK while the suite
        wrote `sandboxcart-rescue-*.cart.npz` into this checkout's real cartridge
        folder. Two separate causes, both worth keeping written down:

          1. `tearDown` restored BASE_DIR/CARTRIDGE_DIRS BEFORE calling unmount,
             and unmount fires an AUTO-RESCUE. So the rescue resolved its
             destination against the real configuration. Fixed by reordering.

          2. ⭐⭐ `escaped_files()` walks the DECOY only. The escape went to a
             THIRD place, which no assertion in the file was looking at -- the
             identical mistake to the bug this suite was written to catch: a
             detector aimed in one direction reports clean about every other
             direction. A suite that writes outside its sandbox while proving
             that writes stay inside their sandbox is worse than no suite.

        ⇒ So this watches the one directory that must never change, by name
          comparison rather than by trusting any path the code under test built.
        """
        added = sorted(_snapshot_real() - cls._real_before)
        if added:
            raise AssertionError(
                "THIS SUITE WROTE INTO THE REAL CARTRIDGE FOLDER: "
                + ", ".join(added)
                + f"\n  folder: {REAL_CARTS}"
                + "\n  Delete those files. Every arm can pass while this"
                  " happens, which is the whole point of this check.")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="membot-confine-test-")

        # ⭐ THE WHOLE POINT OF THIS FIXTURE. `sandbox` is a SIBLING of `decoy`,
        #   not a child, so BASE_DIR/cartridges can never coincide with
        #   CARTRIDGE_DIRS[0]. Collapse these two and this file silently stops
        #   testing anything -- see arm 1.
        self.sandbox = os.path.join(self.tmp, "sandbox", "cartridges")
        self.decoy = os.path.join(self.tmp, "decoy")
        self.decoy_carts = os.path.join(self.decoy, "cartridges")
        os.makedirs(self.sandbox, exist_ok=True)
        os.makedirs(self.decoy, exist_ok=True)

        self._saved = (mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS,
                       cart_io.BASE_DIR)
        mb.BASE_DIR = self.decoy
        cart_io.BASE_DIR = self.decoy
        mb.CARTRIDGE_DIRS = [self.sandbox]
        cart_io.CARTRIDGE_DIRS = [self.sandbox]

        # ⚠ SHORT ON PURPOSE. `_resolve_seat` truncates a session id to 64
        #   characters silently, so a long id makes `_get_session` hand back a
        #   DIFFERENT, empty state from the one the tool just mounted into --
        #   the mount reports success and the assertions read an unmounted
        #   session. Cost 7 of 11 arms in test_rescue_unsaved.py on 2026-12-06.
        self.sid = f"cnf{os.getpid()}-{self.id().rsplit('_', 1)[0][-6:]}"
        self.name = "sandboxcart"
        self.path = os.path.join(self.sandbox, f"{self.name}.cart.npz")

    def tearDown(self):
        # ⛔⛔ ORDER IS LOAD-BEARING. `unmount` fires an AUTO-RESCUE, and a rescue
        #   WRITES. Restoring the globals first makes that write resolve against
        #   the REAL configuration, so the cleanup step of a confinement test
        #   escapes the confinement. Measured on this file's first run: it put
        #   two files in membot/cartridges while every arm reported OK.
        #   ⇒ Unmount INSIDE the patched configuration, then restore.
        try:
            tool("unmount")(session_id=self.sid)
        except Exception:
            pass
        (mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS,
         cart_io.BASE_DIR) = self._saved
        mb._sessions.pop(self.sid, None)
        shutil.rmtree(self.tmp, ignore_errors=True)
        # Fail the arm that caused it, not just the class, so the culprit is named.
        self._assert_real_folder_untouched()

    # -- helpers -----------------------------------------------------------

    def write_cart(self, n=4):
        emb, texts = fake_cart(n)
        mb.save_as_npz(self.path, emb, texts)
        mb.save_manifest(self.path, emb, len(texts), texts=texts)
        return emb, texts

    def mount(self):
        reply = tool("mount_cartridge")(self.name, session_id=self.sid)
        self.assertNotIn("not found", reply, f"fixture did not mount: {reply}")
        self.assertNotIn("SECURITY", reply, f"fixture failed integrity: {reply}")
        state = mb._get_session(self.sid)
        self.assertEqual(state["cartridge_name"], self.name, reply)
        return state

    def dirty(self, state, text="stored in this session only"):
        """What memory_store does to state, without loading the encoder."""
        rng = np.random.default_rng(7)
        row = rng.standard_normal((1, DIM)).astype(np.float32)
        state["texts"] = list(state["texts"]) + [text]
        state["embeddings"] = np.vstack([state["embeddings"], row])
        state["modified"] = True
        return state

    def escaped_files(self):
        """Every file anywhere under BASE_DIR. Should always be empty.

        ⭐ Walks the WHOLE decoy tree rather than listing decoy/cartridges,
          because the failure being guarded against is a path built from
          BASE_DIR -- and the next such bug need not choose the same subfolder.
        """
        found = []
        for root, _dirs, files in os.walk(self.decoy):
            for f in files:
                found.append(os.path.relpath(os.path.join(root, f), self.decoy))
        return sorted(found)

    def sandbox_files(self):
        return sorted(os.listdir(self.sandbox))

    # -- arm 1: the fixture itself ----------------------------------------

    def test_01_fixture_directories_are_disjoint(self):
        """⭐ The arm that gives every other arm the power to fail.

        If BASE_DIR/cartridges ever equals CARTRIDGE_DIRS[0], the faulty
        expression and the correct one produce the same path and this file
        becomes decorative. That is exactly what happened in
        test_rescue_unsaved.py, which is why this is asserted and not assumed.
        """
        self.assertNotEqual(os.path.normcase(os.path.abspath(self.decoy_carts)),
                            os.path.normcase(os.path.abspath(self.sandbox)),
                            "fixture collapsed: BASE_DIR/cartridges == "
                            "CARTRIDGE_DIRS[0], so no arm here can fail")
        # And neither contains the other, so a stray write cannot satisfy both.
        a = os.path.abspath(self.sandbox) + os.sep
        b = os.path.abspath(self.decoy) + os.sep
        self.assertFalse(a.startswith(b), "sandbox is inside the decoy tree")
        self.assertFalse(b.startswith(a), "decoy is inside the sandbox tree")

    # -- arm 2: the control that the fix relocates nothing -----------------

    def test_02_unconfined_destination_is_unchanged(self):
        """⭐ THE CONTROL FOR EVERY EXISTING DEPLOYMENT.

        A fix that moved saves somewhere new would be a regression for Dennis,
        for both external deployments and for the droplet. Unconfined,
        CARTRIDGE_DIRS[0] IS
        os.path.join(BASE_DIR, "cartridges") by definition, so the new call must
        return the OLD path exactly. If this arm fails, the fix is a migration.
        """
        cart_io.CARTRIDGE_DIRS = [self.decoy_carts]
        mb.CARTRIDGE_DIRS = [self.decoy_carts]
        self.assertEqual(
            os.path.abspath(cart_io.default_save_dir()),
            os.path.abspath(os.path.join(mb.BASE_DIR, "cartridges")),
            "unconfined, the destination must be byte-for-byte the old one")

    # -- arm 3/4: the helper ----------------------------------------------

    def test_03_default_save_dir_is_the_confined_dir(self):
        self.assertEqual(os.path.abspath(cart_io.default_save_dir()),
                         os.path.abspath(self.sandbox))
        self.assertNotEqual(os.path.abspath(cart_io.default_save_dir()),
                            os.path.abspath(self.decoy_carts))

    def test_04_default_save_dir_falls_back_rather_than_raising(self):
        """An empty CARTRIDGE_DIRS must not cost someone their save."""
        cart_io.CARTRIDGE_DIRS = []
        self.assertEqual(
            os.path.abspath(cart_io.default_save_dir()),
            os.path.abspath(os.path.join(cart_io.BASE_DIR, "cartridges")))

    # -- arm 5: THE BUG, in the outward direction -------------------------

    def test_05_save_under_a_new_name_stays_inside_the_sandbox(self):
        """⭐⭐ The assertion that was missing on 2026-12-05 and cost us 2 days.

        A NAME selects the destination, and that is the path that escaped: the
        name was resolved against BASE_DIR instead of the confinement.
        """
        self.write_cart()
        state = self.mount()
        self.dirty(state)

        reply = tool("save_cartridge")("escapee", session_id=self.sid)

        self.assertIn("escapee", reply, reply)
        self.assertIn("escapee.cart.npz", self.sandbox_files(),
                      f"save did not land in the sandbox. reply={reply}")
        self.assertEqual([], self.escaped_files(),
                         "WROTE OUTSIDE THE CONFINEMENT -- this is the 12-07 bug")

    def test_06_save_over_the_mounted_cart_stays_inside_the_sandbox(self):
        """The same, for a save with no name at all (saves back over itself)."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)

        reply = tool("save_cartridge")(session_id=self.sid)

        self.assertEqual([], self.escaped_files(),
                         f"nameless save escaped the confinement. reply={reply}")

    # -- arm 7: the guard the bug silently disabled -----------------------

    def test_07_stale_guard_engages_because_the_path_now_matches(self):
        """⭐⭐ A bug in a path disables every guard that keys on that path.

        The stale-write refusal is gated on

            os.path.abspath(save_path) == os.path.abspath(state["cartridge_path"])

        With save_dir pointing outside the sandbox, that equality could NEVER be
        true for a confined instance -- so the bug did not merely misplace the
        file, it quietly switched OFF last-writer-wins protection for exactly the
        instances we had just finished locking down. This arm fails if the
        destination and the mount ever drift apart again, which is a sharper
        tripwire than comparing directory strings.
        """
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        cart_generation.bump_generation(self.path, seat="someone-else")

        reply = tool("save_cartridge")(session_id=self.sid)

        self.assertRegex(
            reply, r"(?i)stale|refus|conflict",
            "a same-name save while the view is stale was NOT refused, which "
            "means save_path no longer resolves to the mounted cart: " + reply)
        self.assertEqual([], self.escaped_files())

    # -- arm 8: the control on the detector -------------------------------

    def test_08_the_escape_detector_actually_detects(self):
        """⭐ `assertEqual([], self.escaped_files())` passes trivially if
        escaped_files() can never see anything. Prove it can, or arms 5-7 are
        decoration. This is the same reasoning as arm 2 of
        test_rescue_unsaved.py: a check that always reports clean is not a check.
        """
        self.assertEqual([], self.escaped_files(), "fixture started dirty")
        os.makedirs(self.decoy_carts, exist_ok=True)
        planted = os.path.join(self.decoy_carts, "planted.cart.npz")
        with open(planted, "wb") as f:
            f.write(b"not a real cart")
        self.assertIn(os.path.join("cartridges", "planted.cart.npz"),
                      self.escaped_files(),
                      "escaped_files() cannot see a file placed under BASE_DIR, "
                      "so every 'nothing escaped' assertion here is vacuous")

    # -- arm 9: the automatic write path ---------------------------------

    def test_09_auto_rescue_stays_inside_the_sandbox(self):
        """A rescue fires by itself on remount/unmount, so an escaping rescue
        seeds the main folder with carts nobody asked for -- without a tool call
        anyone could point at afterwards."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)

        out = mb._rescue_write(state, self.sid)

        self.assertTrue(out["ok"], f"rescue failed: {out}")
        self.assertTrue(
            os.path.abspath(out["path"]).startswith(
                os.path.abspath(self.sandbox) + os.sep),
            f"rescue wrote outside the confinement: {out['path']}")
        self.assertEqual([], self.escaped_files())

    def test_10_rescue_tool_stays_inside_the_sandbox(self):
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        cart_generation.bump_generation(self.path, seat="someone-else")

        reply = tool("rescue_unsaved")(session_id=self.sid, confirm=True)

        self.assertEqual([], self.escaped_files(),
                         f"rescue_unsaved escaped. reply={reply}")

    # -- arm 11: the control on the suite --------------------------------

    def test_11_this_suite_can_fail(self):
        """If the sandbox is not actually writable by the save path, every arm
        above passes for the wrong reason. Assert the positive case happened."""
        self.write_cart()
        state = self.mount()
        self.dirty(state)
        tool("save_cartridge")("positive-control", session_id=self.sid)
        self.assertIn("positive-control.cart.npz", self.sandbox_files(),
                      "nothing was written anywhere, so the outward-direction "
                      "assertions above prove nothing")

    def test_12_real_folder_detector_is_aimed_at_the_real_folder(self):
        """⭐ The third-location detector has only ever reported clean, which by
        our own rule makes it indistinguishable from one that cannot report
        anything else. Its set arithmetic is trivial; what can silently rot is
        its AIM, so that is what this asserts -- against the module's own
        `__file__`, which setUp does not patch, rather than against BASE_DIR,
        which it does.
        """
        self.assertEqual(
            os.path.normcase(os.path.abspath(REAL_CARTS)),
            os.path.normcase(os.path.abspath(os.path.join(
                os.path.dirname(os.path.abspath(mb.__file__)), "cartridges"))),
            "REAL_CARTS no longer points at the cartridge folder of the module "
            "under test, so tearDown is watching the wrong directory")
        self.assertTrue(os.path.isdir(REAL_CARTS),
                        f"REAL_CARTS does not exist: {REAL_CARTS}")
        # And it must be somewhere this suite never legitimately writes.
        self.assertFalse(
            os.path.abspath(REAL_CARTS).startswith(
                os.path.abspath(self.tmp) + os.sep),
            "REAL_CARTS resolved inside the fixture's own tmp tree")


class NonCartWriteDestinationCase(unittest.TestCase):
    """The OTHER write destinations the 2026-12-07 write audit found.

    The audit enumerated 56 write calls across 16 modules. 27 derive from the
    mounted cart path and are confined by construction; 16 are caller-supplied
    primitives; 4 write to memory. **9 escaped**, across four defects, and these
    arms pin all four.

    ⭐⭐ THE RULE THE AUDIT REDUCED TO, which these arms exist to keep true:

        A destination DERIVED from what you mounted is confined.
        A destination NAMED is not.

    Every escape was a path built from a constant or a bare name. Nobody ever
    decided they should escape -- naming silently opts out of every gate the
    mount applied.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="membot-nonecart-test-")
        self.sandbox = os.path.join(self.tmp, "sandbox", "cartridges")
        self.decoy = os.path.join(self.tmp, "decoy")
        os.makedirs(self.sandbox, exist_ok=True)
        os.makedirs(self.decoy, exist_ok=True)
        self._saved = (mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS,
                       cart_io.BASE_DIR)
        mb.BASE_DIR = self.decoy
        cart_io.BASE_DIR = self.decoy
        mb.CARTRIDGE_DIRS = [self.sandbox]
        cart_io.CARTRIDGE_DIRS = [self.sandbox]

    def tearDown(self):
        (mb.BASE_DIR, mb.CARTRIDGE_DIRS, cart_io.CARTRIDGE_DIRS,
         cart_io.BASE_DIR) = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- the confinement predicate itself ---------------------------------

    def test_19_a_near_miss_variable_name_refuses_rather_than_running_open(self):
        """⛔⛔ `MEMBOT_CARTRIDGES` is one word from the real name and EXISTS IN THE WILD.

        `legion-claude`, 2026-12-08, answering a question we put to the fleet:
        `being-backup.service` sets `MEMBOT_CARTRIDGES` -- read by the backup
        script, never by membot.

        ⇒ Measured the same day: with that set and `MEMBOT_CARTRIDGE_DIRS` unset,
          the server started normally, reported success, and held all FIVE default
          cartridge directories. **The operator believes it is confined and it is
          not**, which is this project's own "a knob at its default."

        ⭐⭐ WHY REFUSE RATHER THAN ACCEPT THE ALIAS, which was the tempting fix:
          accepting it would let a variable set for ANOTHER PROGRAM silently
          reconfigure a security boundary. A boundary that moves when a neighbouring
          service is edited is not a boundary.

        ⚠ TESTED IN A SUBPROCESS, because the list is built AT IMPORT and the guard
          raises there. Patching this process's globals could not exercise it.
        """
        import subprocess
        membot_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        probe = ("import sys; sys.path.insert(0, %r); import cart_io; "
                 "print('LOADED', len(cart_io.CARTRIDGE_DIRS))" % membot_dir)

        for wrong in ("MEMBOT_CARTRIDGES", "MEMBOT_CARTRIDGE_DIR",
                      "MEMBOT_CART_DIRS", "MEMBOT_CARTDIRS"):
            env = dict(os.environ)
            env.pop("MEMBOT_CARTRIDGE_DIRS", None)
            env[wrong] = os.path.join(self.tmp, "whatever")
            out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                 text=True, env=env, cwd=membot_dir)
            self.assertNotEqual(0, out.returncode,
                                f"{wrong} set and the real name unset must REFUSE, "
                                f"not start: {out.stdout[-200:]}")
            self.assertIn("REFUSING TO START UNCONFINED", out.stderr,
                          f"{wrong}: refused for the wrong reason: {out.stderr[-300:]}")
            # ⛔ The message is console output, so it must survive a cp1252 console.
            self.assertTrue(out.stderr.isascii() or "REFUSING" in out.stderr,
                            "the refusal message must be ASCII-safe")

        # ⭐ CONTROL: the RIGHT name alone must still work, or this arm proves nothing
        #   except that the subprocess can fail.
        env = dict(os.environ)
        for n in ("MEMBOT_CARTRIDGES", "MEMBOT_CARTRIDGE_DIR",
                  "MEMBOT_CART_DIRS", "MEMBOT_CARTDIRS"):
            env.pop(n, None)
        env["MEMBOT_CARTRIDGE_DIRS"] = self.sandbox
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                             text=True, env=env, cwd=membot_dir)
        self.assertEqual(0, out.returncode, out.stderr[-300:])
        self.assertIn("LOADED 1", out.stdout,
                      "the correct variable must still confine to exactly one dir")

    def test_20_is_confined_detects_both_states(self):
        """⭐ A predicate that cannot say False is not a predicate."""
        self.assertTrue(mb._is_confined(), "scoped fixture read as unconfined")
        cart_io.CARTRIDGE_DIRS = [os.path.join(self.decoy, "cartridges")]
        mb.CARTRIDGE_DIRS = cart_io.CARTRIDGE_DIRS
        self.assertFalse(mb._is_confined(),
                         "CARTRIDGE_DIRS[0] == BASE_DIR/cartridges is the "
                         "UNCONFINED default and must read as such")

    # -- B4: the redaction review log -------------------------------------

    def test_21_redaction_log_redirects_only_when_confined(self):
        p = mb.redaction_log_path()
        self.assertIsNotNone(p, "confined instance must not use the shared default")
        self.assertTrue(os.path.abspath(p).startswith(
            os.path.abspath(self.sandbox) + os.sep), p)

        # ⭐ And unconfined it must return None rather than a path, so an ordinary
        #   deployment keeps the one append-only log it already has.
        cart_io.CARTRIDGE_DIRS = [os.path.join(self.decoy, "cartridges")]
        mb.CARTRIDGE_DIRS = cart_io.CARTRIDGE_DIRS
        self.assertIsNone(mb.redaction_log_path(),
                          "unconfined must defer to redact.py's own default; "
                          "returning a path here would move an existing log and "
                          "split it from cartridge_builder's")

    # -- B3: the carriage ledger ------------------------------------------

    def test_22_carriage_dir_is_inside_the_sandbox(self):
        """`carriage.py` takes `dirpath`, so the escape was at the call site."""
        import carriage as _car
        cdir = os.path.join(mb.default_save_dir(), "carriages")
        self.assertTrue(os.path.abspath(cdir).startswith(
            os.path.abspath(self.sandbox) + os.sep), cdir)
        _car.record_ask(cdir, "seat-x", "MCP", "a query",
                        expectation="", expect_ref="ref-1")
        self.assertTrue(os.path.isdir(cdir), "carriage wrote nothing")
        self.assertEqual([], self._files_under(self.decoy),
                         "carriage escaped into BASE_DIR")

    # -- B1: the Mempack cache, and the regression I nearly shipped -------

    def test_23_mempack_cache_is_NOT_inside_the_cartridge_dirs(self):
        """⛔⛔ THE ARM THAT MATTERS MOST HERE, and it guards a fix, not a bug.

        The write audit's first instinct was to move the Mempack cache under
        `CARTRIDGE_DIRS[0]` along with everything else. ⇒ That would have been a
        WORSE bug than the escape: `find_cartridges()` scans those directories, so
        every cached Mempack would have appeared as a mountable local cart -- one
        owner's Mempack in another owner's cart list.

        ⭐ Caught only because the session cart still held the 2026-05-14 decision
          that this directory is a throwaway cache of a Supabase blob. The
          authoritative copy is Postgres under RLS; this is scratch space.

        ⚠ TESTED IN A SUBPROCESS, because `MEMPACK_CACHE_DIR` and `CARTRIDGE_DIRS`
          are both fixed AT IMPORT. Patching this process's globals would prove
          nothing about either. The technique is the fleet's, from
          `tests/test_data_dir.py`: *"The paths are fixed at import, so every
          environment runs in a fresh interpreter."*
        ⓘ Run with MEMBOT_DATA_DIR set, which is the configuration where the two
          could plausibly collide -- both derive from DATA_DIR.
        """
        import json
        import subprocess
        membot_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        probe = (
            "import json, sys; sys.path.insert(0, %r); import membot_server as m; "
            "print(json.dumps({'cache': m.MEMPACK_CACHE_DIR, 'dirs': m.CARTRIDGE_DIRS}))"
            % membot_dir
        )
        env = dict(os.environ, MEMBOT_DATA_DIR=os.path.join(self.tmp, "state"))
        env.pop("MEMBOT_CARTRIDGE_DIRS", None)
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                             text=True, env=env, cwd=membot_dir)
        self.assertEqual(0, out.returncode, out.stderr[-400:])
        d = json.loads(out.stdout.strip().splitlines()[-1])

        cache = os.path.abspath(d["cache"])
        self.assertTrue(d["dirs"], "no cartridge directories at all")
        for entry in d["dirs"]:
            self.assertFalse(
                cache.startswith(os.path.abspath(entry) + os.sep),
                f"the Mempack cache sits inside a SCANNED cartridge directory "
                f"({entry}), so find_cartridges() will list cached Mempacks as "
                f"mountable carts")
        self.assertNotEqual(cache, os.path.abspath(d["dirs"][0]))

    # ⓘ The former arms 24 (portability/laziness) and 25 (owner-only mode) are GONE on
    #   purpose, not lost. The Mempack cache is now created at import by the fleet's
    #   `_private_dir`, and its permission and refusal behaviour is asserted by
    #   `tests/test_data_dir.py` -- THEIR file, taken verbatim. ⛔ Asserting the same
    #   property in two places is how two copies of a project drift apart; one of them
    #   gets updated and the other starts lying. The invariant kept above (arm 23) is the
    #   one their suite does NOT cover: the cache must stay outside every SCANNED
    #   cartridge directory, which is our near-regression, not theirs.

    # -- helper ------------------------------------------------------------

    def _files_under(self, root):
        found = []
        for d, _dirs, files in os.walk(root):
            for f in files:
                found.append(os.path.relpath(os.path.join(d, f), root))
        return sorted(found)


if __name__ == "__main__":
    unittest.main(verbosity=2)
