"""auxalign — searching for an auxiliary task whose gradient aligns with the main task.

Deliberately free of eager submodule imports: `import auxalign` must stay cheap and must not
drag in torch or rdkit. Import the submodule you need (``from auxalign.measure import alignment``).
"""

__version__ = "0.1.0"
