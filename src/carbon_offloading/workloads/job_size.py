"""The job-size multiplier: one factor scaling every job's work and data (docs/SCOPE.md 5.3 and 5.4)."""
from .job import Job


def scale(job: Job, k: float) -> Job:
    """The job with its work and all of its data (arrows, input, output) multiplied by k."""
    return Job(work=job.work * k, input_bytes=job.input_bytes * k, output_bytes=job.output_bytes * k,
               edges=tuple((parent, child, size * k) for parent, child, size in job.edges), pairs=job.pairs)
