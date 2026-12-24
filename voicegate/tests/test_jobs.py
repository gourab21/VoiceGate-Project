from voicegate.attacks.jobs import CLIP_LENS, CLONERS, build_jobs
from voicegate.config import project_root


def test_job_counts_and_unique_ids():
    jobs = build_jobs(project_root())
    for cloner in CLONERS:
        ids = [j["job_id"] for j in jobs[cloner]]
        assert len(ids) == len(set(ids))
    # 110 owners x 60 items per clip length; F5 has no 30 s condition (reference over its 12 s limit)
    assert len(jobs["xtts"]) == 110 * 60 * len(CLIP_LENS)
    assert len(jobs["f5"]) == 110 * 60 * 2
    assert all(j["clip_len"] != 30 for j in jobs["f5"])
