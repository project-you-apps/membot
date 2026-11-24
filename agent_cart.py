"""An agent's own cart: the naming convention, and a bootstrap that needs no mount.

⭐ WHY THIS EXISTS. Measured 2026-11-24 by walking the whole flow: an agent can
already own a cart, get its own overlay beside that cart, and have promotion
rerank on its own attention. Three of the four pieces were already there.

⇒ What was missing was not machinery, it was CONVENTION and a VIEW:

    - nothing knew that `agents_*` meant anything
    - `save_cartridge` needs embeddings AND texts up front, and `memory_store`
      needs something already MOUNTED, so an agent could not bootstrap from zero

This module closes the first gap and half of the second. `overlay_view.py`
closes the other half.

⛔⛔ WHAT THIS IS NOT, AND READ THIS BEFORE BUILDING ON IT.

**A SEPARATE CART IS NOT A PRIVACY BOUNDARY.** Giving two agents two carts
separates their STORAGE; it does not separate their AUTHORITY. Measured the same
day:

    cart file on disk    any process that can read the file can read the cart.
                         A password INSIDE the file cannot help -- the holder
                         edits both the data and the rule about the data. Same
                         lesson as CC_why_encryption_cannot_help_on_a_shared_drive.
    world_perms/owner_perms  written to the manifest, loaded on mount, reported
                         in /status -- and NEVER GATED ON. Flagged as a verified
                         phantom on 2026-08-09 and still one.
    seat over REST       REAL when a JWT is present (`user_<uuid>`); falls back
                         to a tab header or a body value when anonymous.
    seat over MCP/stdio  SELF-ASSERTED. The caller supplies `session_id`.

⇒ So on one box today, two agents CAN read and write each other's carts. The
decided architecture (2026-08-09) is "the cart says what it is; the server says
who you are": a coarse, advisory default travels in the cart, and the enforced
exceptions live where the bytes are served. ⚠ Until that is built, this module
must never be described as isolation. It is organisation.

⭐ DEPENDENCIES ARE A GIVEN AND STATED UP FRONT, not treated as a limitation:
`sentence-transformers>=2.2.0` is already in requirements.txt, and a cart cannot
exist without embeddings. `ensure_agent_cart` therefore takes an `embed` callable
so a caller can pass the real embedder, a cached one, or a stub in a test --
rather than this module reaching for a model and deciding for everyone.
"""
from __future__ import annotations

import os
import re

__all__ = [
    "AGENT_CART_PREFIX", "SEED_TEXT", "agent_cart_name", "agent_cart_path",
    "is_agent_cart", "agent_id_of", "ensure_agent_cart", "InvalidAgentId",
]

AGENT_CART_PREFIX = "agents_"
CART_SUFFIX = ".cart.npz"

# ⛔ `user_` and `anon_` are reserved seat namespaces (seat_identity.py:76) and a
#   claim inside one is treated as impersonation of a signed-in seat. An agent id
#   that produced such a seat would be refused at the door, so it is refused here
#   instead -- at naming time, where the error can say why.
RESERVED_PREFIXES = ("user_", "anon_")

# ⭐ A cart cannot be created empty: `save_cartridge` needs at least one text and
#   one embedding row. So the seed is a real passage that says what the cart IS.
#   ⇒ It is also the first thing a reader sees, which is why it is written as
#     orientation rather than as filler.
SEED_TEXT = (
    "This cart belongs to agent '{agent_id}'. It holds what this agent chose to "
    "remember, written one passage at a time rather than scraped from a "
    "transcript. Its Hot Stack lives in the overlays/ directory beside this "
    "file. NOTE: a separate cart organises memory; it does not restrict access "
    "to it."
)


class InvalidAgentId(ValueError):
    """Raised when an agent id cannot become a safe cart name or seat."""


def _sanitize(agent_id: str) -> str:
    """Lowercase, keep [a-z0-9._-], collapse runs, and refuse the rest.

    ⛔ REFUSES rather than silently rewriting past the point of recognition. An
    id that quietly became something else would produce a cart nobody can find
    by the name they used, which is worse than an error at creation.
    """
    if not isinstance(agent_id, str) or not agent_id.strip():
        raise InvalidAgentId("agent_id must be a non-empty string")
    raw = agent_id.strip()
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip("-.").lower()
    clean = re.sub(r"-{2,}", "-", clean)
    if not clean:
        raise InvalidAgentId(
            f"agent_id {raw!r} has no usable characters for a filename")
    if len(clean) > 64:
        raise InvalidAgentId(
            f"agent_id {raw!r} is too long ({len(clean)} chars after cleaning; max 64)")
    for p in RESERVED_PREFIXES:
        if clean.startswith(p):
            raise InvalidAgentId(
                f"agent_id {raw!r} starts with the reserved seat prefix {p!r}. "
                f"Those namespaces mean 'a verified signed-in seat', and a claim "
                f"inside one is treated as impersonation.")
    return clean


def agent_cart_name(agent_id: str) -> str:
    """`agents_<id>.cart.npz` -- the convention from the 2026-07-14 design."""
    return f"{AGENT_CART_PREFIX}{_sanitize(agent_id)}{CART_SUFFIX}"


def agent_cart_path(root: str, agent_id: str, isolate: bool = True) -> str:
    """Where this agent's cart lives.

    ⛔⛔ `isolate=True` GIVES EACH AGENT ITS OWN DIRECTORY, AND THAT IS THE WHOLE
    POINT. Measured 2026-11-24: `OverlayStore.path_for()` is

        return self.dir / f"{safe}.overlay.json"

    -- keyed by SEAT and DIRECTORY, never by cart. `parent_cart` is stored INSIDE
    the overlay JSON but is not part of the filename, and `new_overlay` only
    fires when the file is absent.

    ⇒ So five agent carts in ONE folder share ONE `overlays/` directory, seat
      `scout` gets ONE `scout.overlay.json` spanning every cart in it, and that
      file keeps the FIRST cart's `parent_cart` label while accumulating entries
      from all of them. ⚠ Not a clean collision -- a silently false record of
      which cart the attention belongs to.

    ⭐⭐ DIRECTORY LAYOUT IS THE ISOLATION PRIMITIVE TODAY. Not a permission, not
      a setting -- a folder. So the safe layout is the default and the flat one
      requires an argument.

    ⚠ This separates HOT STACKS. It does not separate ACCESS -- see the module
      header. Any process that can read the parent directory can read every
      agent's cart underneath it.
    """
    if isolate:
        return os.path.join(root, _sanitize(agent_id), agent_cart_name(agent_id))
    return os.path.join(root, agent_cart_name(agent_id))


def is_agent_cart(path_or_name: str) -> bool:
    """True when a path names an agent cart by convention.

    ⚠ This is a NAME check, not an inspection. It says what the file claims to
    be, which is all a convention can say.
    """
    base = os.path.basename(str(path_or_name))
    return base.startswith(AGENT_CART_PREFIX) and base.endswith(CART_SUFFIX)


def agent_id_of(path_or_name: str):
    """The agent id a cart name encodes, or None when it is not an agent cart."""
    if not is_agent_cart(path_or_name):
        return None
    base = os.path.basename(str(path_or_name))
    return base[len(AGENT_CART_PREFIX):-len(CART_SUFFIX)] or None


def shared_cart_path(root: str, name: str = "shared") -> str:
    """A working cart several agents share, in its own directory.

    ⭐ THIS CASE ALREADY WORKS CORRECTLY, and it is worth saying so: one cart in
    one directory gives one `overlays/` holding one file per seat. Five agents
    on a shared cart get five overlays and five distinct Hot Stacks over the
    same passages -- which is exactly the design. The comingling problem is
    several CARTS in one directory, never several SEATS on one cart.
    """
    safe = _sanitize(name)
    return os.path.join(root, f"_shared_{safe}", f"{safe}{CART_SUFFIX}")


def ensure_agent_cart(root: str, agent_id: str, embed, overwrite: bool = False,
                      isolate: bool = True):
    """Return the path to this agent's cart, creating it with a seed if absent.

    `embed(texts) -> np.ndarray` of shape (len(texts), dim). ⭐ Injected rather
    than imported so the caller owns the model choice -- the real embedder, a
    cached one, or a stub in a test. `sentence-transformers` is already a
    declared dependency; passing it in is about ownership, not availability.

    Returns (path, created) so a caller can tell "found" from "made", which
    matters for anything that wants to greet a brand-new agent differently.

    ⛔ IDEMPOTENT AND NON-DESTRUCTIVE. An existing cart is returned untouched.
    `overwrite=True` is a deliberate act and still refuses to touch a file that
    is not an agent cart by name.
    """
    import numpy as np

    path = agent_cart_path(root, agent_id, isolate=isolate)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)

    if os.path.exists(path) and not overwrite:
        return path, False
    if os.path.exists(path) and overwrite and not is_agent_cart(path):
        raise InvalidAgentId(f"refusing to overwrite a non-agent cart: {path}")

    seed = SEED_TEXT.format(agent_id=_sanitize(agent_id))
    emb = np.asarray(embed([seed]), dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != 1:
        raise ValueError(
            f"embed() must return one row per text; got shape {emb.shape} for 1 text")

    # ⓘ Imported here, not at module import, so the naming helpers above stay
    #   usable without numpy/torch loaded -- `is_agent_cart` is a string check
    #   and should not cost a model import.
    import cartridge_builder as cb
    name = agent_cart_name(agent_id)[:-len(CART_SUFFIX)]
    cb.save_cartridge(directory, name, emb, [seed])
    return path, True
