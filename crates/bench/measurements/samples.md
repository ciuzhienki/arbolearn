# Test Data

Ordinary builds and tests generate their own inputs and need no measurement downloads. To check an earlier result, use the `tests` package of the [research snapshot](README.md#release-and-privacy). It contains regression inputs, seeds, selection records, and result tables. The `test-data` group of the [catalog](../../../data/catalog.json) and [checksum list](samples.sha256) identify every file by its original path and SHA-256 digest. The [hardware table](hardware.md) defines the test configurations.

## Offline Use

Run from the repository root. The first command fetches `tests` and stores verified data by digest under `archives/lab/data/`. The second checks the cached copy offline.

```sh
python3 -EsB scripts/data fetch --package tests
python3 -EsB scripts/data verify --package tests
```

To work entirely offline, put a copy of `tests.tar.gz` in `dist/snapshot/` and import it instead.

```sh
python3 -EsB scripts/data fetch --from dist/snapshot --package tests
python3 -EsB scripts/data verify --package tests
```

The [measurement tools](README.md#import-and-use-records-offline) restore these inputs in a temporary review tree. With the verified source reconstructions in this package, historical exports also work in a fresh clone. The archive keeps the original `bench/` paths used by the readers and checksums. To inspect those files separately, choose a new output directory.

```sh
python3 -EsB scripts/data extract --package tests archives/lab/test-data
```

## Check a Study

Raw observations have their own [index](index.md). A study can require additional groups even when `tests` is present. For example, after fetching `tests`, rebuild the Othello comparison with the following commands.

```sh
python3 -EsB scripts/data fetch --group othello --requires
mise run review:study
```

Revision 2 of the Othello provenance file corrects the digest for the benchmark that uses a hardware ID. The original input digests and scores are unchanged. `python3 -BS scripts/measurements.py receipt` compares the public receipt with the files from both groups. Use a fresh destination if you unpacked an earlier version.

## Publish Test Data

Review the inputs and remove private machine details before packaging. Follow the [snapshot publication steps](README.md#publish-attachments) to build and publish all four packages together. Keep the verified data outside Git and back it up independently.
