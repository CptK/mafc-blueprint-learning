"""Learning to search: recover the URLs professional fact-checkers cited, and use
them as retrieval targets for a query-construction policy.

The supervision signal is the outbound link set of the fact-check article that
adjudicated each claim. `links` turns article markdown into classified links,
`models` holds the per-claim target record, and `dataset` assembles the corpus.
"""
