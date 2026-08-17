"""
Reference knowledge used to ground the early-warning agent's prompt.

These are general, publicly known categories of early cognitive/behavioral change in
older adults, paraphrased in our own words from public health-education sources
(National Institute on Aging, CDC) for context grounding only. This is NOT clinical
guidance, NOT a diagnostic checklist, and is not quoted verbatim from any source —
it exists purely so the agent has a general vocabulary for the *categories* of change
staff might want a second look at. Real deployment would have this reviewed and
maintained by qualified clinical staff, not hardcoded in a POC.
"""

REFERENCE_CATEGORIES = """
General categories of change in older adults that care staff commonly watch for
(for context only — this is not a diagnostic tool):

1. Memory/repetition changes — asking the same question repeatedly in a short window,
   forgetting very recent conversations or events more than usual for that person.
2. Disorientation — confusion about time, place, or familiar surroundings; getting lost
   in normally familiar areas.
3. Word-finding / language difficulty — noticeably more trouble finding words or
   following conversation than is typical for that person.
4. Misplacing items or trouble retracing steps — losing track of belongings in unusual
   places, or difficulty reconstructing what they did earlier.
5. Withdrawal or mood/personality change — new irritability, apathy, anxiety, or
   pulling back from activities the person normally enjoys.
6. Difficulty with familiar tasks — needing more step-by-step help than usual with
   routine activities (dressing, games, meals) that were previously independent.
7. Physical changes worth noting — new unsteadiness/falls, appetite or sleep pattern
   shifts, since these can co-occur with or contribute to the changes above.

A single instance of any of these is usually not significant — normal aging includes
occasional forgetfulness. What matters is a *pattern* — the same category recurring,
or a noticeable change from that specific person's baseline — which is exactly the
kind of pattern-across-multiple-notes signal a human reviewing one note at a time
might miss, but which a system looking at the full history could surface for review.
"""
