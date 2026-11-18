"""
Data Loaders

Loaders for exporting graph data to various backends.
"""

# Lazy import to avoid RuntimeWarning when running as module
def __getattr__(name):
    if name == "Neo4jLoader":
        from cti_pipeline.loaders.neo4j_loader import Neo4jLoader
        return Neo4jLoader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["Neo4jLoader"]
