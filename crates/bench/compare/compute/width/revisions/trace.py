"""Call only the original scheduling and collection functions in an isolated interpreter."""
# usage: called by diagnose.py from a verified study directory

import sys
from pathlib import Path


def main(study, worker, records):
    sys.path.insert(0, str(Path.cwd()))
    if study == "barriers":
        import failure

        failure.audit.configure()
        failure.review.verify_sources()
        records.mkdir()
        failure.review.collect(worker, {"selection": failure.jobs()}, records, 1)
        return
    import review

    review.sources()
    schedule = dict(review.plans(review.HERE / "reveals.json"))
    if study == "backups":
        review.collect(worker, records, schedule)
    elif study == "siblings":
        records.mkdir()
        for name, batch in schedule.items():
            review.collect(records / (name + ".tsv.gz"), worker, batch)
    else:
        raise ValueError("unexpected collector")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
