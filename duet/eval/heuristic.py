"""A keyword-search shopper: the non-LLM floor for $J$.

Two uses. It exercises the whole measurement chain -- hooks, HTTP env, verifier,
score aggregation -- for free, so a bug in the reporting path gets caught before
any Tinker credit is spent. And it fixes a reference point: WebShop's shaped
reward gives partial credit for buying *something* vaguely related, so a policy
that barely beats this has not demonstrated shopping ability.

It deliberately never picks product options, which caps it well below success:
the verifier scores options, so `r_option` is zero by construction. That is the
floor's job -- to be beatable.

State is read back out of the prompt rather than kept, because a batch shares one
sampler across concurrent episodes.
"""

from __future__ import annotations

import re

from duet.rollout.sampler import CallbackSampler

Message = dict[str, object]

#: WebShop product ids, as they appear in page text. The clickable map is
#: lowercased, so a click has to be too.
_ASIN_RE = re.compile(r"\bB0[0-9A-Z]{8}\b")

_INSTRUCTION_RE = re.compile(r"Customer instruction:\s*(.+?)(?:\n\n|$)", re.DOTALL)

#: Instruction boilerplate. The price clause goes too: WebShop's index has no
#: notion of price, so those words only dilute the query.
_STOPWORDS = frozenset(
    """
    i am looking for a an the and or with of to in on at is are be that this these those
    it its as by from me my need want would like find buy get some any something
    """.split()
)


def keywords(instruction: str, *, limit: int = 8) -> str:
    """Content words from an instruction, in order, deduplicated."""
    without_price = re.sub(r"\bprice\b.*$", "", instruction, flags=re.IGNORECASE | re.DOTALL)
    picked: list[str] = []
    for word in re.findall(r"[a-zA-Z][a-zA-Z\-]+", without_price.lower()):
        if word in _STOPWORDS or word in picked:
            continue
        picked.append(word)
        if len(picked) >= limit:
            break
    return " ".join(picked) or "product"


def _text(message: Message) -> str:
    return str(message.get("content", ""))


def shopper_decision(messages: list[Message], *, page_limit: int = 1) -> str:
    """Search the instruction, open the first unseen result, buy it.

    `page_limit` bounds how many result pages it walks before settling for a
    product it has already opened.
    """
    last = _text(messages[-1])
    replies = [_text(m) for m in messages if m.get("role") == "assistant"]
    past = " ".join(replies).lower()
    opened = {asin.lower() for reply in replies for asin in _ASIN_RE.findall(reply.upper())}

    if "buy now" in last.lower():
        return "click[buy now]"

    asins = [asin.lower() for asin in _ASIN_RE.findall(last)]
    unopened = [asin for asin in asins if asin not in opened]
    if unopened:
        return f"click[{unopened[0]}]"
    if asins:
        if past.count("click[next >]") < page_limit:
            return "click[next >]"
        return f"click[{asins[0]}]"

    if "back to search" in last.lower() and "search[" in past:
        return "click[back to search]"
    whole_prompt = "\n\n".join(_text(m) for m in messages)
    found = _INSTRUCTION_RE.search(whole_prompt)
    return f"search[{keywords(found.group(1).strip() if found else '')}]"


def naive_shopper(*, page_limit: int = 1) -> CallbackSampler:
    return CallbackSampler(lambda messages: shopper_decision(messages, page_limit=page_limit))


__all__ = ["keywords", "naive_shopper", "shopper_decision"]
