"""Stream paired frozen actions and cluster anchors to aggregation --packet-fork."""

from itertools import product

from review import VERSIONS, experiment, load, require


def main():
    roots = load(None)
    records = experiment.read()
    for panel, task, block, view, width in product(
        experiment.PANELS, experiment.TASKS, experiment.BLOCKS, experiment.VIEWS, (2, 4)
    ):
        _, old, new = records[task, view, width, panel, block]
        pair = [roots[panel, v, task, block, view, width] for v in VERSIONS]
        anchors = []
        actions = []
        for a, b, x, y in zip(*pair, old["actions"], new["actions"], strict=True):
            require(a.feature == b.feature, "different cluster anchors")
            require((a.play, b.play) == (x, y), "different recommendations")
            anchors.append(str(a.feature))
            actions.append(f"{x} {y}")
        print(panel, task, block, view, width, " ".join(anchors), *actions, sep=",")


if __name__ == "__main__":
    main()
