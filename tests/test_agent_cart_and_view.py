"""An agent owns a cart, and a PERSON can see what it has been warm on.

⭐ WHAT THIS LOCKS IN. The 2026-11-24 spike measured that three of the four
pieces already worked -- create, own overlay, own Hot Stack, promotion on its
own attention -- and that what was missing was CONVENTION and a VIEW. These two
modules close that, and this suite is the acceptance test the spike became.

⛔⛔ THE ARM A REVIEWER SHOULD READ FIRST IS 9: THE VIEWER MUST NOT WRITE.
The Hot Stack was wrong for seven months because a reader (the 15s scanner) was
also a writer, so the measuring apparatus ended up voting for a picture of
itself. ⇒ A viewer that bumped what it displayed would rebuild that loop in a
new place, and it would look like a feature.

⚠ AND ARM 10 EXISTS TO STOP A FALSE CLAIM, not a false behaviour. A separate
cart separates STORAGE, never AUTHORITY -- world_perms is still never gated on
and the MCP seat is still self-asserted. The module header has to say so, and
the test asserts the header says so, because the promise is the dangerous part.

THE ARMS

     1  the naming convention is `agents_<id>.cart.npz`
     2  a reserved seat prefix is REFUSED, not silently rewritten
     3  a hostile id is sanitized or refused -- never a path escape
     4  ensure_agent_cart creates once and is idempotent
     5  ...and the seed passage says what the cart IS
     6  the embedder is INJECTED, so the module picks no model for anyone
     7  the view lists seats, and renders one seat's warm list
     8  ...resolving content keys to real passage text
     9  CONTROL: rendering the view CHANGES NOTHING on disk     <- the loop guard
    10  CONTROL: the modules state plainly that this is not isolation

Run:  python tests/test_agent_cart_and_view.py
"""
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
MEMBOT = os.path.dirname(HERE)
sys.path.insert(0, MEMBOT)

import numpy as np                    # noqa: E402
import agent_cart as ac               # noqa: E402
import overlay_view as ov_view        # noqa: E402

RESULTS = []
DIM = 768


def check(label, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"   [{detail}]" if detail else ""))


def fake_embed(texts):
    """A stub, which is the point of arm 6: the module takes the embedder."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        out[i, i % DIM] = 1.0
        out[i, (len(t) % DIM)] = 0.5
    return out


def tree_fingerprint(root):
    """Hash every file's path + bytes, so arm 9 can prove nothing moved."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            h.update(os.path.relpath(p, root).encode("utf-8"))
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def main():
    d = tempfile.mkdtemp(prefix="agent-cart-test-")
    try:
        print("\nAN AGENT'S OWN CART, AND A VIEW OF IT")
        print("=====================================\n")

        # ---- 1-3 - naming -------------------------------------------------
        check("1  the convention is agents_<id>.cart.npz",
              ac.agent_cart_name("Scout") == "agents_scout.cart.npz",
              ac.agent_cart_name("Scout"))
        check("   ...and is_agent_cart / agent_id_of round-trip",
              ac.is_agent_cart("agents_scout.cart.npz")
              and ac.agent_id_of("/x/y/agents_scout.cart.npz") == "scout"
              and not ac.is_agent_cart("session.cart.npz"))

        for bad, why in (("user_123", "reserved"), ("anon_tab", "reserved"),
                         ("", "empty"), ("   ", "blank"), ("///", "no usable chars")):
            try:
                ac.agent_cart_name(bad)
                check(f"2  refuses {bad!r} ({why})", False, "it was accepted")
                break
            except ac.InvalidAgentId:
                pass
        else:
            check("2  reserved / empty / unusable ids are REFUSED", True)

        # ⛔ Path escape is the one that would be a vulnerability, not a typo.
        nasty = ac.agent_cart_name("../../etc/passwd")
        check("3  a path-escape id cannot produce a traversing name",
              "/" not in nasty and "\\" not in nasty and ".." not in nasty, nasty)

        # ---- 4-6 - bootstrap ----------------------------------------------
        path, created = ac.ensure_agent_cart(d, "Scout", fake_embed)
        check("4  ensure_agent_cart CREATES on first call",
              created and os.path.exists(path), os.path.basename(path))
        path2, created2 = ac.ensure_agent_cart(d, "Scout", fake_embed)
        check("   ...and is idempotent on the second",
              path2 == path and created2 is False)

        with np.load(path, allow_pickle=True) as z:
            seed = str(z["passages"][0])
        check("5  the seed passage names the agent and what the cart is",
              "scout" in seed.lower() and "hot stack" in seed.lower(), seed[:70])
        # ⭐ The seed must also carry the honest caveat, because it is the first
        #   thing any reader of this cart sees.
        check("   ...and says plainly that it does not restrict access",
              "does not restrict access" in seed.lower())

        calls = {"n": 0}
        def counting_embed(texts):
            calls["n"] += 1
            return fake_embed(texts)
        ac.ensure_agent_cart(d, "Ranger", counting_embed)
        check("6  the embedder is INJECTED, not imported by the module",
              calls["n"] == 1, f"called {calls['n']}x")

        # ---- 6b - THE COMINGLING GUARD -------------------------------------
        # ⛔⛔ OverlayStore.path_for() keys on SEAT + DIRECTORY, never on cart.
        #   `parent_cart` is written INSIDE the overlay JSON but not into the
        #   filename, and `new_overlay` only fires when the file is absent. So
        #   N carts in ONE folder share ONE overlays/ dir, and seat `scout` gets
        #   one scout.overlay.json spanning all of them -- keeping the FIRST
        #   cart's parent_cart label while accumulating everyone's entries.
        # ⇒ Directory layout IS the isolation primitive, so the safe layout must
        #   be the DEFAULT and the flat one must cost an argument.
        p_scout = ac.agent_cart_path(d, "scout")
        p_ranger = ac.agent_cart_path(d, "ranger")
        check("6b each agent cart gets its OWN directory by default",
              os.path.dirname(p_scout) != os.path.dirname(p_ranger),
              f"{os.path.basename(os.path.dirname(p_scout))} vs "
              f"{os.path.basename(os.path.dirname(p_ranger))}")
        check("   ...so their overlays/ cannot be the same directory",
              ov_view.overlay_dir_for(p_scout) != ov_view.overlay_dir_for(p_ranger))
        check("   ...and isolate=False still offers the flat layout, explicitly",
              os.path.dirname(ac.agent_cart_path(d, "scout", isolate=False))
              == os.path.dirname(ac.agent_cart_path(d, "ranger", isolate=False)))
        # ⭐ CONTROL: several SEATS on ONE cart was never the problem and must
        #   keep working -- that is the shared-working-cart case.
        sh = ac.shared_cart_path(d, "team")
        check("   CONTROL: a shared cart lives in its own dir (N seats, 1 cart)",
              os.path.dirname(sh) not in
              (os.path.dirname(p_scout), os.path.dirname(p_ranger)),
              os.path.basename(os.path.dirname(sh)))

        # ---- 7-8 - the view ------------------------------------------------
        from overlay_store import OverlayStore
        from subcart import content_key
        # ⭐ Ask the viewer where overlays belong rather than hardcoding a
        #   layout. An earlier draft wrote them to `<root>/overlays` and broke
        #   the moment each agent got its own directory -- which is the test
        #   fixture encoding an assumption the code had just stopped making.
        store = OverlayStore(ov_view.overlay_dir_for(path),
                             parent_cart=os.path.basename(path))
        store.touch_many("scout-seat", [content_key(seed)])
        store.touch("scout-seat", content_key(seed))
        store.touch("scout-seat", content_key("a passage in a different cart"))
        store.flush(force=True)

        seats = ov_view.seats_for_cart(path)
        check("7  the view lists seats that have attention here",
              seats == ["scout-seat"], str(seats))
        listing = ov_view.render(path)
        check("   ...and renders a seat listing without a seat argument",
              "scout-seat" in listing and "seat(s)" in listing)

        rows = ov_view.warm_list(path, "scout-seat")
        resolved = [r for r in rows if r["resolved"]]
        check("8  content keys resolve to real passage text",
              bool(resolved) and "scout" in resolved[0]["text"].lower(),
              f"{len(resolved)}/{len(rows)} resolved")
        detail = ov_view.render(path, "scout-seat")
        check("   ...and an UNRESOLVED key is reported, never dropped",
              "not present in this cart" in detail, f"{len(rows)} rows")

        # ---- 9 - THE LOOP GUARD --------------------------------------------
        # ⛔⛔ The Hot Stack was wrong for seven months because a reader was also
        #   a writer. A viewer that bumped what it showed would rebuild that in a
        #   new place -- and it would look like a feature.
        before = tree_fingerprint(d)
        for _ in range(3):
            ov_view.render(path)
            ov_view.render(path, "scout-seat")
            ov_view.warm_list(path, "scout-seat")
            ov_view.seats_for_cart(path)
        after = tree_fingerprint(d)
        check("9  CONTROL: viewing changes NOTHING on disk",
              before == after, "byte-identical tree after 12 reads")

        # ---- 10 - the claim, not the behaviour -----------------------------
        # ⚠ The dangerous part of this feature is what it lets someone SAY. A
        #   separate cart separates storage, never authority: world_perms is
        #   still never gated on and the MCP seat is still self-asserted.
        ac_src = open(os.path.join(MEMBOT, "agent_cart.py"), encoding="utf-8").read()
        vw_src = open(os.path.join(MEMBOT, "overlay_view.py"), encoding="utf-8").read()
        check("10 CONTROL: agent_cart states it is NOT a privacy boundary",
              "NOT A PRIVACY BOUNDARY" in ac_src.upper()
              and "self-asserted" in ac_src.lower())
        check("   ...and the view states it grants no access",
              "grants nothing" in vw_src.lower()
              or "not an access control" in vw_src.lower())

        fails = sum(1 for r in RESULTS if not r)
        print("")
        print(f"VERDICT: {'PASS' if not fails else 'FAIL'}  "
              f"({len(RESULTS) - fails}/{len(RESULTS)})")
        if fails:
            print("")
            print("  Arm 3:  an agent id can escape its directory.")
            print("  Arm 6:  the module picks a model on the caller's behalf.")
            print("  Arm 9:  the viewer writes -- the scanner loop, rebuilt.")
            print("  Arm 10: the code implies isolation it does not provide.")
        return 0 if not fails else 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
