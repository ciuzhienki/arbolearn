"""A persistent analysis process. Keep training weights and logs outside Git."""

import json
import os
import re
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path
from selectors import EVENT_READ, EVENT_WRITE, DefaultSelector
from time import monotonic, perf_counter_ns

from positions import MODEL, checksum, decode, encode, expect, inquiry

CONFIG = """homeDataDir = data
numSearchThreads = 1
logToStderr = true
openclUseFP16 = false
nnMaxBatchSize = {batch}
nnCacheSizePowerOfTwo = -1
nnMutexPoolSizePowerOfTwo = 6
nnForcedSymmetry = 0
nnRandomize = false
numAnalysisThreads = {threads}
ignorePreRootHistory = false
wideRootNoise = 0
conservativePass = false
rootNoiseEnabled = false
reportAnalysisWinratesAs = WHITE
analysisPVLen = 1
"""


def counters(text, expected, gpu, warm):
    """Check evaluated rows independently of the requested visit count."""
    expect("WARNING" not in text and "ERROR" not in text, "engine error or warning")
    expect("FP16Storage false FP16Compute false" in text, "precision")
    expect("OpenCL" in text and "All cleaned up" in text, "backend or shutdown")
    expect("KataGo v1.14.1\n" in text, "engine version")
    expect("Using OpenCL Device 0: " + gpu + " (" in text, "device mismatch")
    if not warm:
        expect(
            "Loaded tuning parameters from:" in text
            and "Performing autotuning" not in text,
            "repeated device tuning",
        )
    result = {}
    for key in ("rows", "batches"):
        hits = re.findall(rf"NN {key}: (\d+)$", text, re.MULTILINE)
        expect(len(hits) == 1, "missing or duplicate " + key)
        result[key] = int(hits[0])
    expect(0 < result["batches"] <= result["rows"] == 2 * expected, "row budget")
    return result


def tuner(work):
    paths = sorted((work / "data/opencltuning").glob("*.txt"))
    expect(len(paths) == 1, "first prepare one device configuration")
    return checksum(paths[0])


class Engine:
    """Use one endpoint per panel and reject partial or unsolicited results."""

    def __init__(self, binary, model, work, *, threads, batch, warm=False):
        self.binary = Path(binary).resolve(strict=True)
        self.model = Path(model).resolve(strict=True)
        expect(checksum(self.model) == MODEL, "model digest")
        self.work = Path(work).resolve(strict=True)
        self.threads, self.batch, self.warm = threads, batch, warm
        self.count = 0
        self.ledger = []
        self.stats = None

    def __enter__(self):
        start = perf_counter_ns()
        cfg = self.work / "engine.cfg"
        cfg.write_text(
            CONFIG.format(threads=self.threads, batch=self.batch), encoding="ascii"
        )
        (self.gpu,) = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).splitlines()
        self.tuning = None if self.warm else tuner(self.work)
        self.private = Path(tempfile.mkdtemp(prefix="attempt-", dir=self.work))
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        env["HOME"] = str(self.work / "home")
        env["CUDA_CACHE_PATH"] = str(self.work / "jit")
        env["XDG_CACHE_HOME"] = str(self.work / "cache")
        for folder in ("data", "home", "jit", "cache"):
            (self.work / folder).mkdir(exist_ok=True)
        self.log = (self.private / "engine.log").open("x+b")
        self.last = b""
        args = [self.binary, "analysis", "-model", self.model, "-config", cfg]
        try:
            self.child = subprocess.Popen(
                args,
                cwd=self.work,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                bufsize=0,
            )
        except BaseException:
            self.log.close()
            raise
        self.launch_ns = perf_counter_ns() - start
        return self

    def __exit__(self, error, *unused):
        proc = self.child
        try:
            if error:
                proc.kill()
            try:
                extra, _ = proc.communicate(timeout=30)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            if not error:
                expect(proc.returncode == 0 and not extra, "unclean engine exit")
                self.log.seek(0)
                self.stats = counters(
                    self.log.read().decode(), self.count, self.gpu, self.warm
                )
                if self.tuning:
                    expect(self.tuning == tuner(self.work), "device tuning changed")
        finally:
            self.log.close()
            if self.stats is None:
                (self.private / "waves.json").write_bytes(encode(self.ledger))
                (self.private / "last.bin").write_bytes(self.last)

    def ask(self, histories, *, policy, timeout=120):
        """Submit one logical batch and wait for all final replies in input order."""
        start = perf_counter_ns()
        n = len(histories)
        expect(0 < n <= 16 * 362, "packet")
        requests = b"".join(
            encode(inquiry(self.count + i, history, policy))
            for i, history in enumerate(histories)
        )
        prepared = perf_counter_ns()
        stream = memoryview(requests)
        buf = b""
        outputs = {}
        received = 0
        deadline = monotonic() + timeout
        reader, writer = self.child.stdout, self.child.stdin
        with DefaultSelector() as selector:
            selector.register(reader, EVENT_READ)
            selector.register(writer, EVENT_WRITE)
            while len(outputs) < n:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("analysis wave")
                for key, event in selector.select(remaining):
                    if event == EVENT_WRITE:
                        # Limit a blocking write to the atomic size on Linux.
                        count = os.write(key.fd, stream[:4096])
                        expect(count > 0, "closed input pipe")
                        stream = stream[count:]
                        if not stream:
                            selector.unregister(writer)
                        continue
                    piece = os.read(key.fd, 65536)
                    expect(piece, "engine terminated")
                    received += len(piece)
                    buf += piece
                    *lines, buf = buf.split(b"\n")
                    expect(len(buf) < 1 << 18, "oversized reply")
                    for line in lines:
                        self.last = line
                        obj = json.loads(line, parse_float=Decimal)
                        token = obj["id"]
                        i = int(token) - self.count
                        expect(
                            str(i + self.count) == token
                            and 0 <= i < n
                            and i not in outputs,
                            "unexpected id",
                        )
                        outputs[i] = decode(obj, len(histories[i]), policy)
        expect(not buf and not stream, "partial packet")
        self.ledger.append(
            {
                "first": self.count,
                "count": n,
                "policy": policy,
                "encoded": len(requests),
                "received": received,
                "prepare_ns": prepared - start,
                "response_ns": perf_counter_ns() - prepared,
            }
        )
        self.count += n
        return [outputs[i] for i in range(n)]
