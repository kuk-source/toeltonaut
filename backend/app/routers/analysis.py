import csv
import io
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from fastapi import Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..db_models import Frame, Keypoint, Video
from ..models import (
    GaitSegment, RennpassErrorModel, RennpassScoreResponse,
    TaktTimelineResponse, TaktTrackPoint, ToltErrorModel, ToltScoreResponse,
)
from ..rennpass_scorer import RennpassScorer
from ..side_view import oblique_frames
from ..timeseries import build_hoof_series
from ..tolt_scorer import ToltScorer
from fastapi import APIRouter
from ..job_store import get_job
from ..core import _require_job_id, require_job_access

router = APIRouter()


_HOOF_MAP = {
    "Nearfrontfetlock": "VL",
    "Offfrontfetlock":  "VR",
    "Nearhindfetlock":  "HL",
    "Offhindfetlock":   "HR",
}


@dataclass
class _HoofData:
    """Huf-Trajektorien eines Jobs aus der DB – gemeinsame Basis für Timeline und Scorer."""
    frames: list
    tracks: dict[str, list]
    frame_times: dict[int, Optional[float]]
    fps: float
    """Video-Framerate bezogen auf frame_nr (Original-Frames, nicht Samples)."""
    non_side_view: set[int]
    gait_label: Optional[str] = None
    """Vom Nutzer beim Upload angegebene Gangart."""
    use_box: bool = False
    """Hufhöhe relativ zur Pferde-Box (sonst bildnormiert) – gleiche Regel für Annotationen."""
    competition_round: Optional[str] = None


def _has_box(frame) -> bool:
    y1, y2 = getattr(frame, "bbox_y1", None), getattr(frame, "bbox_y2", None)
    return y1 is not None and y2 is not None and y2 - y1 > 1e-3


def _hoof_y(y: float, frame, use_box: bool) -> float:
    """Hufhöhe: bildnormiert oder – wenn vorhanden – relativ zur Pferde-Box (0 = Oberkante)."""
    if use_box:
        return (y - frame.bbox_y1) / (frame.bbox_y2 - frame.bbox_y1)
    return y


async def _load_hoof_data(job_id: str, db: AsyncSession) -> _HoofData:
    frames_result = await db.execute(
        select(Frame).where(Frame.video_id == job_id).order_by(Frame.frame_nr)
    )
    frames = list(frames_result.scalars().all())
    if not frames:
        raise HTTPException(404, "Keine Frame-Daten in der Datenbank.")

    kp_result = await db.execute(
        select(Keypoint).where(Keypoint.frame_id.in_([f.id for f in frames]))
    )
    kp_by_frame: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        kp_by_frame.setdefault(kp.frame_id, []).extend(
            kp.data if isinstance(kp.data, list) else []
        )

    # Hufhöhe relativ zur Pferde-Box (gleicht Kamera-Nicken/Zoom aus) – nur wenn alle Frames
    # mit Keypoints eine Box haben; ältere Jobs ohne Box bleiben bildnormiert (nie mischen).
    with_kp = [f for f in frames if kp_by_frame.get(f.id)]
    use_box = bool(with_kp) and all(_has_box(f) for f in with_kp)

    tracks: dict[str, list] = {"VL": [], "VR": [], "HL": [], "HR": []}
    for f in frames:
        for entry in kp_by_frame.get(f.id, []):
            leg = _HOOF_MAP.get(entry.get("name", ""))
            if leg is not None:
                tracks[leg].append(TaktTrackPoint(frame=f.frame_nr, y_norm=_hoof_y(entry["y"], f, use_box)))

    # fps aus Frame-Nummern-Spanne / Zeitspanne – NICHT aus der Sample-Anzahl,
    # sonst ist bei vid_stride > 1 jede ms-Angabe um den Stride-Faktor falsch.
    fps = 25.0
    timed = [f for f in frames if f.timestamp_ms is not None]
    if len(timed) >= 2:
        span_ms = timed[-1].timestamp_ms - timed[0].timestamp_ms
        span_frames = timed[-1].frame_nr - timed[0].frame_nr
        if span_ms > 0 and span_frames > 0:
            fps = span_frames * 1000.0 / span_ms

    video = (await db.execute(select(Video).where(Video.job_id == job_id))).scalar_one_or_none()

    # Schräge Ansichten, die der Bbox-Test durchgelassen hat, aus den Keypoints erkennen
    # Ältere Jobs ohne gespeichertes Seitenverhältnis: 16:9 (Standard-Querformat)
    stored = getattr(video, "frame_aspect", None)
    aspect = float(stored) if isinstance(stored, (int, float)) and stored > 0 else 16 / 9
    oblique = oblique_frames(
        [(f.frame_nr, f.timestamp_ms, kp_by_frame.get(f.id, [])) for f in frames
         if f.is_side_view is not False],
        aspect=aspect,
    )

    return _HoofData(
        gait_label=getattr(video, "gait_label", None),
        use_box=use_box,
        competition_round=getattr(video, "competition_round", None),
        frames=frames,
        tracks=tracks,
        frame_times={f.frame_nr: f.timestamp_ms for f in frames},
        fps=fps,
        non_side_view={f.frame_nr for f in frames if f.is_side_view is False} | oblique,
    )


def _gait_scope(data: _HoofData, gait: str) -> tuple[set[int], str]:
    """Welche Frames bewertet werden.

    1. Nutzer-Label == Gangart → alle Seitenansicht-Frames (menschliches Label schlägt
       die Live-Erkennung, die bei Reiter-Okklusion oft danebenliegt).
    2. Sonst: von der Live-Erkennung als diese Gangart markierte Frames.
    3. Sonst: ganzes Video.
    """
    if data.gait_label == gait:
        return set(data.non_side_view), "user_label"
    in_gait = {f.frame_nr for f in data.frames if f.gait == gait}
    if not in_gait:
        return set(data.non_side_view), "whole_video"
    others = {f.frame_nr for f in data.frames if f.frame_nr not in in_gait}
    return others | data.non_side_view, "toelt_segments" if gait == "Tölt" else "gait_segments"


@router.get("/api/takt-timeline/{job_id}", response_model=TaktTimelineResponse, dependencies=[Depends(require_job_access)])
async def get_takt_timeline(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> TaktTimelineResponse:
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")
    if job.status not in ("done", "processing"):
        raise HTTPException(409, "Keypoints noch nicht verfügbar.")

    data = await _load_hoof_data(job_id, db)
    series = build_hoof_series(data.tracks, frame_times=data.frame_times, fps=data.fps,
                               exclude_frames=data.non_side_view)
    idx = {int(f): i for i, f in enumerate(series.frame_nr)}
    tracks: dict[str, list] = {}
    for leg, pts in data.tracks.items():
        out = []
        for p in pts:
            i = idx.get(p.frame)
            c = series.contact[leg][i] if i is not None else np.nan
            out.append(TaktTrackPoint(
                frame=p.frame, y_norm=p.y_norm,
                contact=None if np.isnan(c) else bool(c),
                t_ms=float(series.t_ms[i]) if i is not None else None,
            ))
        tracks[leg] = out

    return TaktTimelineResponse(
        job_id=job_id,
        fps=round(data.fps, 2),
        total_frames=max(f.frame_nr for f in data.frames) + 1,
        tracks=tracks,
        non_side_view_frames=sorted(data.non_side_view),
        sample_interval_ms=series.sample_interval_ms,
    )


@router.get("/api/gait-segments/{job_id}", response_model=List[GaitSegment], dependencies=[Depends(require_job_access)])
async def get_gait_segments(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[GaitSegment]:
    """Gangarten-Segmente: zeitliche Abschnitte mit jeweils einer erkannten Gangart."""
    _require_job_id(job_id)
    frames_result = await db.execute(
        select(Frame.frame_nr, Frame.timestamp_ms, Frame.gait)
        .where(Frame.video_id == job_id, Frame.gait.isnot(None))
        .order_by(Frame.frame_nr)
    )
    rows = frames_result.all()

    if not rows:
        raise HTTPException(404, "Keine Gangarten-Daten verfügbar.")

    segments: list[GaitSegment] = []
    curr_gait = rows[0][2]
    curr_start_frame = rows[0][0]
    curr_start_ms = float(rows[0][1] or 0.0)
    curr_count = 1

    for frame_nr, timestamp_ms, gait in rows[1:]:
        if gait != curr_gait:
            segments.append(GaitSegment(
                gait=curr_gait,
                start_frame=curr_start_frame,
                end_frame=frame_nr - 1,
                start_ms=curr_start_ms,
                end_ms=float(timestamp_ms or 0.0),
                frame_count=curr_count,
            ))
            curr_gait = gait
            curr_start_frame = frame_nr
            curr_start_ms = float(timestamp_ms or 0.0)
            curr_count = 1
        else:
            curr_count += 1

    segments.append(GaitSegment(
        gait=curr_gait,
        start_frame=curr_start_frame,
        end_frame=rows[-1][0],
        start_ms=curr_start_ms,
        end_ms=float(rows[-1][1] or 0.0),
        frame_count=curr_count,
    ))
    return segments


@router.get("/api/toelt-score/{job_id}", response_model=ToltScoreResponse, dependencies=[Depends(require_job_access)])
async def get_toelt_score(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> ToltScoreResponse:
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")

    data = await _load_hoof_data(job_id, db)
    exclude, scope = _gait_scope(data, "Tölt")
    result = ToltScorer().score(data.tracks, fps=data.fps, frame_times=data.frame_times,
                                exclude_frames=exclude, competition_round=job.competition_round)
    return ToltScoreResponse(
        job_id=job_id,
        score=result.score,
        feif_grade=result.feif_grade,
        errors=[
            ToltErrorModel(
                type=e.type,
                severity=e.severity,
                frame_range=list(e.frame_range),
                description=e.description,
            )
            for e in result.errors
        ],
        takt_regularity=result.takt_regularity,
        beat_count=len(result.beat_intervals),
        disclaimer=result.disclaimer,
        lap=result.lap,
        df=result.df,
        subclassification=result.subclassification,
        score_breakdown=result.score_breakdown,
        data_coverage=result.data_coverage,
        confidence=result.data_coverage,  # veralteter Alias
        rider_hint=None,
        lap_uncertainty=result.lap_uncertainty,
        subclassification_certain=result.subclassification_certain,
        subclassification_candidates=result.subclassification_candidates,
        stride_count=result.stride_count,
        implausible_strides=result.implausible_strides,
        non_lateral_strides=result.non_lateral_strides,
        beat_deviation_median=result.beat_deviation_median,
        beat_deviation_p90=result.beat_deviation_p90,
        beat_deviation_range=result.beat_deviation_range,
        einlage_share=result.einlage_share,
        score_range=result.score_range,
        lap_range=result.lap_range,
        bootstrap_samples=result.bootstrap_samples,
        passes=result.passes,
        takt_systematic=result.takt_systematic,
        sample_interval_ms=result.sample_interval_ms,
        analysed_scope=scope,
        suspension_ratio=result.suspension_ratio,
        lap_reference=result.lap_reference,
        discipline=job.discipline,
        competition_round=job.competition_round,
        out_of_gait=result.out_of_gait,
        galopp_strides=result.galopp_strides,
        score_cap=result.score_cap,
        score_cap_reason=result.score_cap_reason,
        lap_tempo=result.lap_tempo,
        stance=result.stance,
    )


@router.get("/api/rennpass-score/{job_id}", response_model=RennpassScoreResponse, dependencies=[Depends(require_job_access)])
async def get_rennpass_score(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> RennpassScoreResponse:
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")

    data = await _load_hoof_data(job_id, db)
    exclude, scope = _gait_scope(data, "Rennpass")
    result = RennpassScorer().score(data.tracks, fps=data.fps, frame_times=data.frame_times,
                                    exclude_frames=exclude)
    return RennpassScoreResponse(
        job_id=job_id,
        score=result.score,
        feif_grade=result.feif_grade,
        errors=[
            RennpassErrorModel(
                type=e.type,
                severity=e.severity,
                frame_range=list(e.frame_range),
                description=e.description,
            )
            for e in result.errors
        ],
        lateral_sync=result.lateral_sync,
        suspension_detected=result.suspension_detected,
        stride_count=result.stride_count,
        disclaimer=result.disclaimer,
        score_breakdown=result.score_breakdown,
        data_coverage=result.data_coverage,
        confidence=result.data_coverage,  # veralteter Alias
        rider_hint=result.rider_hint,
        offset_measurable=result.offset_measurable,
        lateral_offset_ms_median=result.lateral_offset_ms_median,
        suspension_ratio=result.suspension_ratio,
        sample_interval_ms=result.sample_interval_ms,
        analysed_scope=scope,
        pass_detected=result.pass_detected,
        pass_share=result.pass_share,
        lap=result.lap,
        implausible_strides=result.implausible_strides,
    )


@router.get("/api/metrics/{job_id}", dependencies=[Depends(require_job_access)])
async def export_metrics_csv(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Metriken-CSV-Export: frame_nr, timestamp_ms, gait, is_side_view pro Frame."""
    _require_job_id(job_id)
    rows_result = await db.execute(
        select(Frame.frame_nr, Frame.timestamp_ms, Frame.gait, Frame.is_side_view)
        .where(Frame.video_id == job_id)
        .order_by(Frame.frame_nr)
    )
    rows = rows_result.all()
    if not rows:
        raise HTTPException(404, "Keine Frame-Daten verfügbar.")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["frame_nr", "timestamp_ms", "gait", "is_side_view"])
    for frame_nr, timestamp_ms, gait, is_side_view in rows:
        if is_side_view is None:
            sv_str = ""
        else:
            sv_str = "true" if is_side_view else "false"
        writer.writerow([frame_nr, timestamp_ms, gait or "", sv_str])

    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="metrics_{job_id[:8]}.csv"'},
    )
