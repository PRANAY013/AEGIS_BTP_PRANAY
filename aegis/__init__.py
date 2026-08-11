"""AEGIS — Agent Efficiency, Graph-Intelligence & Scoring.

A local-first platform that makes LLM agents cheaper and more reliable, with
essentially zero LLM cost at its own runtime. See DESIGN.md for the full design.

Public contract (stable across modules):
  - aegis.schema      : Trace/Span/Edge/Decision data model + constants
  - aegis.config      : AegisConfig loader
  - aegis.normalize   : canonical request keys + semantic text
  - aegis.embeddings  : pluggable local embedder (hashing default)
  - aegis.ann         : approximate-nearest-neighbour index (brute-force default)
  - aegis.providers   : LLMProvider interface + deterministic MockProvider
  - aegis.store       : SQLite trace + decision store (M1)
"""

__version__ = "0.1.0"
