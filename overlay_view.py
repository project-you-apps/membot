"""Let a PERSON see what a seat has been warm on. The seed of a future product.

⛔⛔ WHY THIS EXISTS. Audited 2026-11-23: *"nobody but the agent"* can see a
seat's Hot Stack. `seat_hot_stack` is an MCP tool the AGENT calls about ITSELF.
There was no surface where a human could look at what their agent had been
working on -- which made the Hot Stack unobservable, and an unobservable feature
is indistinguishable from an absent one.

⇒ Andy, 2026-11-24: *"How will anyone notice the Hot Stack even working though?
Unless they know it's in the carts?"* ⭐ This is the smallest honest answer, and
the first real data source for our upcoming dashboard: the dashboard becomes a VIEW
OF SOMETHING REAL rather than a claim with a chart on it.

⭐⭐ IT READS; IT NEVER WRITES. Opening this must not change what it reports.
That is not fastidiousness -- the whole reason the Hot Stack was wrong until
today is that a reader (the 15s scanner) was also a writer, and the measuring
apparatus ended up voting for a picture of itself. ⇒ A viewer that bumped what
it displayed would recreate that loop in a new place.

⚠ WHAT IT CANNOT TELL YOU, stated here rather than discovered later:

  - It is a FILE reader. It shows what the overlay on disk says, so an agent
    whose overlay has not been flushed yet looks colder than it is.
  - It is NOT an access control. Being able to read another seat's overlay is
    exactly as possible as it was before this module -- see agent_cart.py's
    header. This makes a visible thing visible; it grants nothing.
  - `access_count` from before 2026-11-24 is inflated by the scanner loop, so a
    large count on an old passage may mean "resembled a transcript tail" rather
    than "someone wanted this".
"""
from __future__ import annotations

import json
import os

__all__ = ["seats_for_cart", "overlay_dir_for", "warm_list", "render"]

OVERLAY_DIRNAME = "overlays"
OVERLAY_SUFFIX = ".overlay.json"


def overlay_dir_for(cart_path: str) -> str:
    """Overlays live in `overlays/` BESIDE the cart -- `membot_server.py:997`."""
    return os.path.join(os.path.dirname(os.path.abspath(cart_path)), OVERLAY_DIRNAME)


def seats_for_cart(cart_path: str) -> list:
    """Every seat that has an overlay beside this cart. Sorted, never raises."""
    d = overlay_dir_for(cart_path)
    try:
        names = os.listdir(d)
    except OSError:
        return []
    return sorted(n[:-len(OVERLAY_SUFFIX)] for n in names
                  if n.endswith(OVERLAY_SUFFIX))


def _load_overlay(cart_path: str, seat: str) -> dict:
    p = os.path.join(overlay_dir_for(cart_path), f"{seat}{OVERLAY_SUFFIX}")
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh) or {}
    except (OSError, ValueError):
        return {}


def _cart_texts(cart_path: str) -> list:
    """Passage bodies, for resolving content keys to something readable.

    ⚠ `allow_pickle=True` is required because our own writer stores `passages`
    as an object array -- which is gate A10's finding, restated. Carts this
    viewer opens are the user's own, so this is the same trust the rest of the
    product already extends; it is called out because a reader should know a
    pickle is executing.
    """
    try:
        import numpy as np
        with np.load(cart_path, allow_pickle=True) as z:
            if "passages" not in z.files:
                return []
            return [str(t) for t in z["passages"]]
    except Exception:
        return []


def warm_list(cart_path: str, seat: str, top_k: int = 20) -> list:
    """[{rank, key, access_count, accessed_at, marks, agency, text, resolved}]

    Ordered exactly as `seat_hot_stack` orders it -- `(access_count,
    accessed_at)`, descending. ⭐ Deliberately the SAME ordering rather than a
    second one: a view that ranked differently from the thing it views would be
    a third opinion about what is hot, and we already paid for having two.
    """
    import overlay as _ov

    ov = _load_overlay(cart_path, seat)
    entries = (ov or {}).get("entries") or {}
    warm = sorted(((k, e) for k, e in entries.items() if e.get(_ov._N, 0) > 0),
                  key=lambda kv: (kv[1].get(_ov._N, 0), kv[1].get(_ov._T, 0.0)),
                  reverse=True)[:top_k]

    index = {}
    try:
        from subcart import content_key
        for t in _cart_texts(cart_path):
            index.setdefault(content_key(t), t)
    except Exception:
        index = {}

    out = []
    for rank, (key, e) in enumerate(warm, 1):
        text = index.get(key)
        out.append({
            "rank": rank,
            "key": key,
            "access_count": e.get(_ov._N, 0),
            "accessed_at": e.get(_ov._T, 0.0),
            "marks": list(e.get(_ov._K, []) or []),
            "agency": e.get(_ov._A) or "",
            "text": text or "",
            # ⭐ Reported, never silently dropped. An unresolved key means the
            #   attention is real but the passage is not in THIS cart -- a
            #   different mount, or tombstoned. Hiding it would make the view
            #   quietly disagree with the overlay it is reading.
            "resolved": text is not None,
        })
    return out


def render(cart_path: str, seat: str = "", top_k: int = 20) -> str:
    """Human-readable. With no seat, lists the seats that have overlays."""
    cart = os.path.basename(cart_path)
    seats = seats_for_cart(cart_path)

    if not seat:
        if not seats:
            return (f"{cart}: no overlays beside this cart yet.\n"
                    f"  (nothing has been searched or stored against it, or the "
                    f"overlay has not been flushed)")
        lines = [f"{cart}: {len(seats)} seat(s) with attention here"]
        for s in seats:
            rows = warm_list(cart_path, s, top_k=1000)
            total = sum(r["access_count"] for r in rows)
            lines.append(f"  {s:28s} {len(rows):4d} passage(s), "
                         f"{total} recorded access(es)")
        lines.append("  => pass a seat name to see what it has been warm on.")
        return "\n".join(lines)

    rows = warm_list(cart_path, seat, top_k=top_k)
    if not rows:
        return (f"{cart} / seat '{seat}': nothing warm."
                + ("" if seat in seats else
                   f"\n  ⚠ no overlay file for this seat. Known seats: "
                   f"{', '.join(seats) if seats else '(none)'}"))

    lines = [f"{cart} / seat '{seat}' -- top {len(rows)} by this seat's attention:"]
    unresolved = 0
    for r in rows:
        if not r["resolved"]:
            unresolved += 1
        marks = "".join(f" [{m}]" for m in r["marks"])
        agency = f" ({r['agency']})" if r["agency"] else ""
        body = " ".join((r["text"] or "<not in this cart>").split())
        preview = body[:150] + ("..." if len(body) > 150 else "")
        lines.append(f"  #{r['rank']} n={r['access_count']}{agency}{marks}  {preview}")
    if unresolved:
        lines.append(f"  ({unresolved} touched passage(s) not present in this cart "
                     f"-- a different mount, or tombstoned)")
    return "\n".join(lines)


if __name__ == "__main__":   # pragma: no cover
    import sys
    if len(sys.argv) < 2:
        print("usage: python overlay_view.py <cart.npz> [seat] [top_k]")
        raise SystemExit(2)
    _cart = sys.argv[1]
    _seat = sys.argv[2] if len(sys.argv) > 2 else ""
    _k = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    print(render(_cart, _seat, _k))
