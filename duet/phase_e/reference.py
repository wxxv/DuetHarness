"""Hand-written patches, as the control the editor is measured against.

These exist for two reasons. They prove the reward path end to end -- an editor
scoring zero is ambiguous until something known-good has scored above it. And
they set the scale: a teacher whose patches land far below these is not being
limited by the harness action space, and one that lands above them has found
something a careful human reading of the failure distribution did not.

They are written against the openings h0 leaves and the baseline's own failure
counts: missing a required option is the largest bucket by some margin, running
out of steps without submitting is the next, and going over the stated price
ceiling is a small but clean one.

One property of the real environment shapes all of them. WebShop's product page
does not show which variant is currently selected: clicking `black` on a page
offering `black` and `white` returns a page whose text is character-identical to
the one before. The policy therefore cannot see its own selection, and neither
can a hook -- both have to reconstruct it from the action history. That is the
single most useful thing the harness knows here that the page does not say.
"""

from __future__ import annotations

from duet.harness.patch import Patch

REQUIRE_OPTION = '''
def hook(ctx, nb):
    nav = (
        "back to search", "< prev", "next >", "description", "features",
        "reviews", "attributes", "buy now", "search",
    )
    choices = []
    for button in ctx["observation"]["clickables"]:
        if button.lower() not in nav:
            choices.append(button)
    if len(choices) == 0:
        return None
    for action in ctx["history"]["actions"]:
        for button in choices:
            if action.lower() == "click[" + button.lower() + "]":
                return None
    return {
        "kind": "block_and_reprompt",
        "message": (
            "This product sells in variants and none has been chosen yet: "
            + ", ".join(choices[:12])
            + ". The page never shows which variant is active, so the only record "
            "is what you have clicked, and buying now submits whatever the default "
            "happens to be. Re-read the instruction, click the variant it names, "
            "then buy."
        ),
    }
'''.strip()

CLOSE_THE_SALE = '''
def hook(ctx, nb):
    budget = ctx["budget"]
    if budget["steps_left"] > 4:
        return None
    observation = ctx["observation"]
    if observation is None:
        return None
    if observation["page_type"] == "item_page":
        return {
            "kind": "inject_guidance",
            "message": (
                "Only " + str(budget["steps_left"]) + " actions remain and you are on "
                "a product page. Select the variant the instruction names if you have "
                "not, then buy this one. An episode that ends without a purchase scores "
                "nothing, while an imperfect purchase still scores partial credit."
            ),
        }
    for page in ctx["history"]["page_types"]:
        if page == "item_page":
            return {
                "kind": "inject_guidance",
                "message": (
                    "Only " + str(budget["steps_left"]) + " actions remain and you have "
                    "already left a product page without buying. Do not keep browsing: "
                    "reopen the closest product you have seen and buy it. Ending with "
                    "nothing submitted scores zero."
                ),
            }
    return None
'''.strip()

PRICE_CEILING = '''
def hook(ctx, nb):
    stated = re.search("price lower than ([0-9]+[.][0-9]+|[0-9]+) dollar", ctx["task"]["instruction_text"].lower())
    if stated is None:
        return None
    shown = re.search("price: [$]([0-9]+[.][0-9]+|[0-9]+)", ctx["observation"]["text"].lower())
    if shown is None:
        return None
    ceiling = float(stated.group(1))
    price = float(shown.group(1))
    if price <= ceiling:
        return None
    return {
        "kind": "block_and_reprompt",
        "message": (
            "This product costs " + shown.group(1) + " but the instruction caps the "
            "price at " + stated.group(1) + ". Over-budget purchases score zero on the "
            "price component however well the product matches otherwise. Go back and "
            "pick a cheaper result."
        ),
    }
'''.strip()


def _patch(patch_id: str, description: str, hook: str, code: str, hook_id: str) -> Patch:
    return Patch.from_dict(
        {
            "schema_version": "duet-patch-v1",
            "description": description,
            "actions": [{"type": "add_hook", "hook": hook, "hook_id": hook_id, "code": code}],
        },
        patch_id=patch_id,
    )


def require_option() -> Patch:
    return _patch(
        "ref-require-option",
        "Block Buy Now until a product variant has actually been clicked.",
        "on_before_commit",
        REQUIRE_OPTION,
        "ref.require_option",
    )


def close_the_sale() -> Patch:
    return _patch(
        "ref-close-the-sale",
        "Push for a purchase once the step budget runs low and a product has been seen.",
        "on_before_decision",
        CLOSE_THE_SALE,
        "ref.close_the_sale",
    )


def price_ceiling() -> Patch:
    return _patch(
        "ref-price-ceiling",
        "Block a purchase above the price ceiling stated in the instruction.",
        "on_before_commit",
        PRICE_CEILING,
        "ref.price_ceiling",
    )


def combined() -> Patch:
    """All three at once, to see whether their gains add or overlap."""
    return Patch.from_dict(
        {
            "schema_version": "duet-patch-v1",
            "description": "Require a variant, respect the price ceiling, and close the sale.",
            "actions": [
                {
                    "type": "add_hook",
                    "hook": "on_before_commit",
                    "hook_id": "ref.require_option",
                    "code": REQUIRE_OPTION,
                },
                {
                    "type": "add_hook",
                    "hook": "on_before_commit",
                    "hook_id": "ref.price_ceiling",
                    "code": PRICE_CEILING,
                },
                {
                    "type": "add_hook",
                    "hook": "on_before_decision",
                    "hook_id": "ref.close_the_sale",
                    "code": CLOSE_THE_SALE,
                },
            ],
        },
        patch_id="ref-combined",
    )


REFERENCE_PATCHES = {
    "require_option": require_option,
    "price_ceiling": price_ceiling,
    "close_the_sale": close_the_sale,
    "combined": combined,
}


def load_reference(names: str = "all") -> list[Patch]:
    """`'all'`, or a comma-separated selection of the names above."""
    if names in ("all", ""):
        return [build() for build in REFERENCE_PATCHES.values()]
    chosen = []
    for name in names.split(","):
        name = name.strip()
        if name not in REFERENCE_PATCHES:
            raise ValueError(f"unknown reference patch {name!r}; have {sorted(REFERENCE_PATCHES)}")
        chosen.append(REFERENCE_PATCHES[name]())
    return chosen


__all__ = ["REFERENCE_PATCHES", "load_reference", "combined", "require_option", "price_ceiling", "close_the_sale"]
