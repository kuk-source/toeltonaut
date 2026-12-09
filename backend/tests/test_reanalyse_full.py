"""Volle Neuanalyse nur mit erneut hochgeladenem Originalvideo."""
import io
from unittest.mock import patch

from app.models import JobState
from app.routers import jobs as jobs_router

JID = "11111111-2222-3333-4444-555555555555"


async def _no_owner(*a, **k):
    return None


def _job(status="done"):
    async def _get(db, job_id):
        return JobState(job_id=JID, status=status, output_path=f"/o/{JID}.mp4", input_path="")
    return _get


def _video(name="clip.mov", data=b"x" * 1000):
    return {"file": (name, io.BytesIO(data), "video/quicktime")}


def test_old_full_mode_requires_upload(client):
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job()):
        res = client.post(f"/api/job/{JID}/reanalyse", json={"mode": "full"})
    assert res.status_code == 422
    assert "Originalvideo" in res.json()["detail"]


def test_full_reanalyse_enqueues_with_new_upload(client):
    enq = []
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job("expired")), \
         patch.object(jobs_router, "_probe_video", lambda p: (60.0, 600)), \
         patch.object(jobs_router, "_enqueue", enq.append):
        res = client.post(f"/api/job/{JID}/reanalyse-full", files=_video())
    assert res.status_code == 200, res.text
    assert res.json() == {"job_id": JID, "mode": "full", "status": "queued"}
    assert enq == [JID]
    saved = jobs_router.UPLOADS_DIR / f"{JID}.mov"
    assert saved.read_bytes() == b"x" * 1000
    assert not list(jobs_router.UPLOADS_DIR.glob(f"{JID}*.tmp.*"))
    saved.unlink()


def test_full_reanalyse_rejects_wrong_format(client):
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job()):
        res = client.post(f"/api/job/{JID}/reanalyse-full",
                          files={"file": ("a.txt", io.BytesIO(b"x"), "text/plain")})
    assert res.status_code == 400


def test_full_reanalyse_rejects_running_job(client):
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job("processing")):
        res = client.post(f"/api/job/{JID}/reanalyse-full", files=_video())
    assert res.status_code == 409


def test_full_reanalyse_rejects_unreadable_video(client):
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job()), \
         patch.object(jobs_router, "_probe_video", lambda p: (0.0, 0)), \
         patch.object(jobs_router, "_enqueue", lambda j: None):
        res = client.post(f"/api/job/{JID}/reanalyse-full", files=_video())
    assert res.status_code == 422
    assert not list(jobs_router.UPLOADS_DIR.glob(f"{JID}*"))


def test_full_reanalyse_rejects_other_fps(client):
    """Anderes Video (andere Bildrate) → 409, damit Annotationen nicht auf fremde Bilder zeigen."""
    from tests.conftest import _mock_result
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job()), \
         patch.object(jobs_router, "_probe_video", lambda p: (30.0, 600)), \
         patch.object(jobs_router, "_enqueue", lambda j: None), \
         patch.object(_mock_result.scalar_one_or_none, "return_value", 60.0):
        res = client.post(f"/api/job/{JID}/reanalyse-full", files=_video())
    assert res.status_code == 409
    assert "fps" in res.json()["detail"]
    assert not list(jobs_router.UPLOADS_DIR.glob(f"{JID}*"))


def test_full_reanalyse_too_large(client, monkeypatch):
    monkeypatch.setattr(jobs_router, "MAX_UPLOAD_MB", 0)
    with patch.object(jobs_router, "_require_owner", _no_owner), \
         patch.object(jobs_router, "get_job", _job()):
        res = client.post(f"/api/job/{JID}/reanalyse-full", files=_video())
    assert res.status_code == 413
    assert not list(jobs_router.UPLOADS_DIR.glob(f"{JID}*"))
