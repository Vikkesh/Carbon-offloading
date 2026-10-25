"""Job types: scale a job's data to a target CCR (docs/SCOPE.md sections 4.3 and 5.4).

CCR = average sending time of the job's arrows on the user's upload (data / 15 Mbps, size part only)
divided by the average compute time of its steps (work / server core speed). One factor scales all of
a job's data (arrows, input and output), so differences between its steps are kept.
"""
import numpy as np

from ..parameters import DEVICE_UPLINK_BYTES_PER_S, SERVER_OPS_PER_S
from .job import Job

JOB_TYPES = {"compute-heavy": 0.1, "balanced": 1.0, "data-heavy": 10.0}


def ccr(job: Job) -> float:
    send_s = np.mean([size for _, _, size in job.edges]) / DEVICE_UPLINK_BYTES_PER_S
    compute_s = np.mean(job.work) / SERVER_OPS_PER_S
    return float(send_s / compute_s)


def scale_to_ccr(job: Job, target: float) -> Job:
    factor = target / ccr(job)
    return Job(work=job.work, input_bytes=job.input_bytes * factor, output_bytes=job.output_bytes * factor,
               edges=tuple((parent, child, size * factor) for parent, child, size in job.edges),
               pairs=job.pairs)
