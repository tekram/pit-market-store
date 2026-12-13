"""pitstore: a local, point-in-time market-data store for backtests.

One folder on disk (``PITSTORE_DIR``, default ``~/market-data``). Read with ``from pitstore import api``;
fill with ``python -m pitstore <command>``. Every read takes ``as_of``."""
