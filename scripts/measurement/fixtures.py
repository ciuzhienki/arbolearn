"""Small catalogs for the tests, packed by the shared tools into a cache of their own."""

import json
from unittest.mock import patch

from .catalog import datasets, digest
from .shared import archive


def use_cache(test, folder):
    """Keep the cache of the checkout out of a test."""
    change = patch.object(archive, "CACHE", folder)
    change.start()
    test.addCleanup(change.stop)


def encode(groups, repository=None):
    body = {"schema": 1, "repository": repository, "groups": groups}
    return json.dumps(body).encode()


def pack(repository, records, plan):
    """Return the catalog of one group, and the group as the readers see it."""
    group = {"topic": "search/test", "reproduce": ["true"], **plan}
    source = group["source"]
    source = {**source, "sha256": digest(repository / source["inventory"])}
    frozen = {
        name: digest(repository / name)
        for name in group["protocols"]
        if name.endswith("protocol.md")
    }
    group.update(source=source, project={"frozen": frozen})
    archive.pack(group, records)
    data = encode([group])
    return data, datasets(data)[group["id"]]
