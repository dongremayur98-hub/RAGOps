"""Agentic RAG (P7): a LangGraph workflow for comparison and multi-hop questions.

Simple questions keep the single-pass pipeline; the router sends only complex ones here. The
graph's nodes receive their parts (search, the model, the answer step) as arguments, so they
never touch the database or the index themselves, and every search runs in the caller's
authorized scope.
"""
