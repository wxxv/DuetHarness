"""Marks the suite as a regular package.

pyserini 0.17.0's wheel installs its own `tests/` package at the top level of
site-packages. A regular package always beats a namespace package, so without an
`__init__.py` here that stray copy shadows this directory and `tests.fake_env`
resolves to nothing.
"""
