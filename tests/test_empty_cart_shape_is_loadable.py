"""An empty cart must be writable AND loadable, and a malformed one must not pass as empty.

⛔⛔ THE SHAPE, measured 2026-12-01. `np.savez` serializes `None` as a ZERO-DIMENSIONAL
object array. So a save whose `embeddings` were `None` produced a file whose
`embeddings.ndim == 0`, and every later mount of it died on `len() of unsized object`.
That is the exact wreckage left by the save bug fixed on 2026-12-01: an empty session
written over a named cart.

⇒ TWO HALVES, and both are needed, because they answer different questions:

  `save_as_npz`        refuses the impossible case (passages with no embeddings) and
                       normalizes the legitimate one (nothing stored yet). ⇒ PREVENTION:
                       a bad shape cannot reach a new file.
  `load_npz_cartridge` normalizes the exact legacy shape on read. ⇒ Because carts in that
                       shape ALREADY EXIST on disk and must still open. Prevention at
                       write time does nothing for a file written last week.

⭐ Both ported from the fleet (dp-web4, 33d2e14, "Normalize legacy empty cartridge
embeddings").

⚠ ARM 4 IS THE ONE THAT KEEPS THE FIX HONEST. The normalizer is deliberately narrow: it
fires only when there are NO texts. A wider version would turn any cart with unreadable
embeddings into a silently empty one -- which is this subsystem's recurring failure, a
repair that destroys the evidence that something was wrong. ⇒ So we assert that a
malformed NON-empty cart is NOT quietly presented as empty.

THE ARMS

    1  save_as_npz(None, [])          -> writes, and loads back with 0 embeddings
    2  save_as_npz(None, ["text"])    -> raises ValueError. ⛔ Passages without embeddings
                                        are not an empty cart, they are a broken one
    3  ⭐ the LEGACY 0-d file          -> loads back with 0 embeddings instead of raising
    4  ⭐ CONTROL: 0-d embeddings WITH texts is NOT normalized to empty
    5  control: an ordinary non-empty cart still round-trips untouched

Run:  python tests/test_empty_cart_shape_is_loadable.py
"""

import io
import os
import sys
import tempfile

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

MEMBOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MEMBOT)

RESULTS = []


def check(label, ok, detail=""):
    RESULTS.append((label, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"   [{detail}]" if detail else ""))


def main():
    from cart_io import load_npz_cartridge
    import membot_server as ms

    with tempfile.TemporaryDirectory() as tmp:
        # ------------------------------------------- 1 · an empty save is writable/loadable
        p1 = os.path.join(tmp, "empty.cart.npz")
        try:
            ms.save_as_npz(p1, None, [])
            loaded = load_npz_cartridge(p1)
            n = len(loaded["embeddings"])
            check("1 · save_as_npz(None, []) writes and loads back with 0 embeddings",
                  os.path.exists(p1) and n == 0,
                  f"exists={os.path.exists(p1)} len={n}")
        except Exception as e:                                      # noqa: BLE001
            check("1 · save_as_npz(None, []) writes and loads back with 0 embeddings",
                  False, f"{type(e).__name__}: {e}")

        # ------------------------------------------ 2 · passages with no embeddings refused
        p2 = os.path.join(tmp, "broken.cart.npz")
        try:
            ms.save_as_npz(p2, None, ["has text"])
            check("2 · save_as_npz(None, ['text']) raises ValueError", False,
                  "it returned instead of raising")
        except ValueError as e:
            check("2 · save_as_npz(None, ['text']) raises ValueError", True, str(e)[:50])
        except Exception as e:                                      # noqa: BLE001
            check("2 · save_as_npz(None, ['text']) raises ValueError", False,
                  f"raised {type(e).__name__} instead: {e}")
        check("2b · ... and wrote nothing", not os.path.exists(p2),
              f"exists={os.path.exists(p2)}")

        # ----------------------------------------------- 3 · the legacy shape still opens
        # Recreate exactly what np.savez wrote when embeddings was None.
        p3 = os.path.join(tmp, "legacy.cart.npz")
        np.savez_compressed(p3, embeddings=None, passages=np.array([], dtype=object),
                            version="mcp-v3")
        raw = np.load(p3, allow_pickle=True)["embeddings"]
        try:
            loaded = load_npz_cartridge(p3)
            n = len(loaded["embeddings"])
            check("3 · ⭐ the legacy 0-d file loads back with 0 embeddings",
                  n == 0, f"on disk ndim={raw.ndim}, after load len={n}")
        except Exception as e:                                      # noqa: BLE001
            check("3 · ⭐ the legacy 0-d file loads back with 0 embeddings", False,
                  f"{type(e).__name__}: {e}")

        # ------------------------- 4 · CONTROL: a malformed NON-empty cart is not concealed
        p4 = os.path.join(tmp, "malformed.cart.npz")
        np.savez_compressed(p4, embeddings=None,
                            passages=np.array(["a real passage"], dtype=object),
                            version="mcp-v3")
        try:
            loaded = load_npz_cartridge(p4)
            emb = loaded["embeddings"]
            texts = loaded["texts"]
            concealed = isinstance(emb, np.ndarray) and emb.ndim == 2 and emb.shape == (0, 0)
            check("4 · ⭐ CONTROL: 0-d embeddings WITH texts is NOT normalized to empty",
                  not concealed and len(texts) == 1,
                  f"texts={len(texts)} emb.ndim={getattr(emb, 'ndim', '?')} "
                  f"shape={getattr(emb, 'shape', '?')}")
        except Exception as e:                                      # noqa: BLE001
            # Raising here is ACCEPTABLE: it means the malformed cart was not silently
            # presented as an empty one, which is the property under test.
            check("4 · ⭐ CONTROL: 0-d embeddings WITH texts is NOT normalized to empty",
                  True, f"refused with {type(e).__name__} (acceptable)")

        # ------------------------------------------------- 5 · an ordinary cart is untouched
        p5 = os.path.join(tmp, "normal.cart.npz")
        embs = np.array([[0.1] * 768, [0.2] * 768], dtype=np.float32)
        try:
            ms.save_as_npz(p5, embs, ["one", "two"])
            loaded = load_npz_cartridge(p5)
            check("5 · control: an ordinary non-empty cart still round-trips",
                  len(loaded["embeddings"]) == 2 and len(loaded["texts"]) == 2,
                  f"emb={len(loaded['embeddings'])} texts={len(loaded['texts'])}")
        except Exception as e:                                      # noqa: BLE001
            check("5 · control: an ordinary non-empty cart still round-trips", False,
                  f"{type(e).__name__}: {e}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{'=' * 64}\n{passed}/{len(RESULTS)} passed")
    if passed != len(RESULTS):
        print("\nFAILED:")
        for label, ok, detail in RESULTS:
            if not ok:
                print(f"  - {label}   [{detail}]")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
