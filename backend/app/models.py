from datetime import datetime, timezone
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

from .versioning import scorer_version


class JobState(BaseModel):
    job_id: str
    input_path: str
    output_path: str
    filename: str = ""
    horse_name: Optional[str] = None
    gait_label: Optional[str] = None
    camera_angle: Optional[str] = None
    status: str = "queued"
    progress: int = 0
    message: str = "Warte auf Verarbeitung..."
    gait_detected: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    user_id: Optional[int] = None
    is_training_contribution: bool = False
    training_consent: bool = False
    stockmass_cm: Optional[int] = None
    speed_ms: Optional[float] = None
    output_fps: Optional[float] = None
    discipline: Optional[str] = None
    competition_round: Optional[str] = None
    keep_original: bool = False
    """Original nach der Verarbeitung behalten (Huf-Validierung auf dem Analyse-Raster)."""
    pose_model: Optional[str] = None
    pose_model_sha256: Optional[str] = None

    model_config = {"arbitrary_types_allowed": True}


class UploadResponse(BaseModel):
    job_id: str
    filename: str


class JobStatus(BaseModel):
    job_id: str
    status: str
    progress: int
    message: str
    gait_detected: Optional[str] = None
    horse_name: Optional[str] = None
    gait_label: Optional[str] = None
    camera_angle: Optional[str] = None
    stockmass_cm: Optional[int] = None
    speed_ms: Optional[float] = None
    output_fps: Optional[float] = None
    discipline: Optional[str] = None
    competition_round: Optional[str] = None
    pose_model: Optional[str] = None
    pose_model_sha256: Optional[str] = None
    scorer_version: str = Field(default_factory=scorer_version)
    speed_note: Optional[str] = None
    """Hinweis zu speed_ms: Schätzung aus Boxhöhe/Stockmaß, nicht validiert."""


class VideoListItem(BaseModel):
    job_id: str
    filename: str
    horse_name: Optional[str] = None
    gait_label: Optional[str] = None
    camera_angle: Optional[str] = None
    status: str
    gait_detected: Optional[str] = None
    progress: int
    message: str
    created_at: str
    is_training_contribution: bool = False
    training_consent: bool = False
    is_annotated: bool = False
    stockmass_cm: Optional[int] = None
    speed_ms: Optional[float] = None
    output_fps: Optional[float] = None
    discipline: Optional[str] = None
    competition_round: Optional[str] = None
    pose_model: Optional[str] = None
    pose_model_sha256: Optional[str] = None
    scorer_version: str = Field(default_factory=scorer_version)
    speed_note: Optional[str] = None


class TaktTrackPoint(BaseModel):
    frame: int
    y_norm: float
    contact: Optional[bool] = None
    """Bodenkontakt laut Huf-Zeitreihe (adaptive Bodenlinie); None = unbekannt."""
    t_ms: Optional[float] = None


class TaktTimelineResponse(BaseModel):
    job_id: str
    fps: float
    total_frames: int
    tracks: Dict[str, List[TaktTrackPoint]]
    non_side_view_frames: List[int] = []
    sample_interval_ms: Optional[float] = None


class ToltErrorModel(BaseModel):
    type: str
    severity: str
    frame_range: List[int]
    description: str


class OutOfGaitEpisode(BaseModel):
    """R4.1: ≥2 direkt aufeinanderfolgende Zyklen mit Trab-, Pass- oder Galopp-Fußfolge."""
    kind: str
    """'trab' | 'pass' | 'galopp'"""
    lead: Optional[str] = None
    """Nur bei Galopp: 'rechts' | 'links' (Führbein)."""
    frame_start: int
    frame_end: int
    t_start_ms: float
    duration_ms: float
    strides: int


class LapTempoPoint(BaseModel):
    frame: int
    t_ms: float
    stride_ms: float
    lap: float


class LapTempo(BaseModel):
    """R4.2: LAP je Zyklus über der Schrittfrequenz (Tempo-Näherung)."""
    points: List[LapTempoPoint]
    trend: Optional[str] = None
    """'passiger' | 'trabiger' | 'kein_trend' | None (nicht auswertbar, siehe reason)"""
    reason: Optional[str] = None
    """'too_few_strides' | 'tempo_constant'"""
    tempo_spread: Optional[float] = None
    slope_per_hz: Optional[float] = None
    slope_ci: Optional[float] = None
    lap_slow: Optional[float] = None
    lap_fast: Optional[float] = None
    freq_slow_hz: Optional[float] = None
    freq_fast_hz: Optional[float] = None


class StanceBalance(BaseModel):
    """R4.3: Standphasenanteil Hinterhand vs. Vorhand (langsamstes Drittel der Zyklen)."""
    hind: float
    front: float
    diff: float
    uncertainty: float
    scope: str
    strides: int
    hind_longer: Optional[bool] = None


class ToltPass(BaseModel):
    """W8: ein Durchgang = zusammenhängender ausgewerteter Abschnitt (Lücken > 1 s trennen)."""
    frame_start: int
    frame_end: int
    t_start_ms: float
    duration_ms: float
    strides: int
    lap: Optional[float] = None
    beat_deviation_median: Optional[float] = None
    einlagen: int = 0
    einlage_share: Optional[float] = None
    non_lateral: int = 0


class ToltTaktSystematic(BaseModel):
    """Ein Beat-Intervall weicht konstant auf einer Körperseite ab (evtl. Okklusions-Artefakt)."""
    interval: str
    """z. B. 'VR→HL'"""
    median_share: float
    asymmetry: float
    consistent_strides: int
    strides: int
    removed_from_grade: bool = True


class ToltScoreResponse(BaseModel):
    job_id: str
    scorer_version: str = Field(default_factory=scorer_version)  # Code-Stand der Berechnung (W5)
    score: float
    feif_grade: str
    errors: List[ToltErrorModel]
    takt_regularity: float
    beat_count: int
    disclaimer: str
    lap: Optional[float] = None
    df: Optional[float] = None
    subclassification: Optional[str] = None
    score_breakdown: Optional[Dict[str, float]] = None
    """Transparenter Breakdown des Richtwerts: {'basis': 7.0, 'takt': +0.4, 'trabeinlagen_abzug': -1.0, ...}"""
    data_coverage: float = 0.0
    """Datenabdeckung (0-1): bekannte Samples × Zyklenzahl × Zeitauflösung × Anteil bewerteter
    Zyklen. Kein Maß für die Messgüte der Keypoints."""
    confidence: float = 0.0
    """VERALTET – gleicher Wert wie data_coverage (Rückwärtskompatibilität)."""
    rider_hint: Optional[str] = None
    """VERALTET – immer null (Reiter-Korrektur des DF entfernt)."""
    lap_uncertainty: Optional[float] = None
    """± LAP-Unsicherheit (Anteil) aus Zeitauflösung / Schrittdauer."""
    subclassification_certain: Optional[bool] = None
    subclassification_candidates: List[str] = []
    """LAP-Klassen, die der Unsicherheitsbereich berührt (bei sicherer Klasse genau eine)."""
    stride_count: int = 0
    implausible_strides: int = 0
    """Verworfene Zyklen mit physikalisch unmöglicher Fußfolge (vermutlich Keypoint-Verwechslung)."""
    non_lateral_strides: int = 0
    """Zyklen mit Diagonal-Fußfolge (LAP außerhalb 0–50 %) – mögliche Bein-Verwechslung, nicht bewertet."""
    sample_interval_ms: Optional[float] = None
    analysed_scope: Optional[str] = None
    """'user_label' = Upload-Gangart, 'toelt_segments' = erkannte Tölt-Abschnitte, 'whole_video' = ganzes Video."""
    beat_deviation_median: Optional[float] = None
    """Median über die Tölt-Zyklen der größten Beat-Abweichung vom Viertakt (Anteil des Zyklus)."""
    beat_deviation_p90: Optional[float] = None
    beat_deviation_range: Optional[List[float]] = None
    """[p5, p95] des Medians (Bootstrap über die Zyklen)."""
    einlage_share: Optional[float] = None
    """Anteil Zyklen mit Trab-, Pass- oder Galopp-Fußfolge."""
    score_range: Optional[List[float]] = None
    """[p5, p95] des Richtwerts (Bootstrap über die Zyklen)."""
    lap_range: Optional[List[float]] = None
    """[p5, p95] der LAP (Bootstrap über die Zyklen)."""
    bootstrap_samples: int = 0
    passes: List[ToltPass] = []
    """Kennzahlen je Durchgang (zusammenhängender ausgewerteter Abschnitt)."""
    takt_systematic: Optional[ToltTaktSystematic] = None
    """Systematische L/R-Asymmetrie eines Beat-Intervalls – Hinweis, kein Notenabzug."""
    suspension_ratio: Optional[float] = None
    lap_reference: Optional[str] = None
    discipline: Optional[str] = None
    competition_round: Optional[str] = None
    out_of_gait: List[OutOfGaitEpisode] = []
    galopp_strides: int = 0
    """Zyklen in Galopp-Episoden (R4.1) – zählen nicht zu implausible_strides."""
    score_cap: Optional[float] = None
    score_cap_reason: Optional[str] = None
    lap_tempo: Optional[LapTempo] = None
    stance: Optional[StanceBalance] = None


class RennpassErrorModel(BaseModel):
    type: str
    severity: str
    frame_range: List[int]
    description: str


class RennpassScoreResponse(BaseModel):
    job_id: str
    scorer_version: str = Field(default_factory=scorer_version)  # Code-Stand der Berechnung (W5)
    score: float
    feif_grade: str
    errors: List[RennpassErrorModel]
    lateral_sync: float
    suspension_detected: bool
    stride_count: int
    disclaimer: str
    score_breakdown: Optional[Dict[str, float]] = None
    """Transparenter Score-Breakdown: {'basis': 7.0, 'sync_bonus': +2.0, ...}"""
    data_coverage: float = 0.0
    """Datenabdeckung (0-1), analog ToltScoreResponse. Kein Maß für die Messgüte."""
    confidence: float = 0.0
    """VERALTET – gleicher Wert wie data_coverage (Rückwärtskompatibilität)."""
    rider_hint: Optional[str] = None
    """Bedingter Hinweis (keine Schwebephase erkannt: Zeitauflösung bzw. Reitergewicht)."""
    offset_measurable: Optional[bool] = None
    """False = Zeitauflösung gröber als Versatz-Schwelle → lateraler Versatz nicht messbar."""
    lateral_offset_ms_median: Optional[float] = None
    suspension_ratio: Optional[float] = None
    sample_interval_ms: Optional[float] = None
    analysed_scope: Optional[str] = None
    pass_detected: Optional[bool] = None
    """False = Fußfolge ist kein Rennpass (z. B. Tölt/Trab) → keine Note."""
    pass_share: Optional[float] = None
    """Anteil der Zyklen mit gemeinsam fußenden lateralen Paaren."""
    lap: Optional[float] = None
    implausible_strides: int = 0


class RegisterRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserMe(BaseModel):
    id: int
    email: str
    created_at: datetime
    is_admin: bool = False


class LoginResponse(UserMe):
    """Benutzer + Token (Token zusätzlich für Skripte; der Browser nutzt das Cookie)."""
    access_token: str
    token_type: str = "bearer"


class AuthStatus(BaseModel):
    needs_setup: bool
    auth_required: bool
    user: Optional[UserMe] = None


class PasswordChangeRequest(BaseModel):
    old_password: str
    new_password: str


class AdminUserCreate(BaseModel):
    email: str
    password: str
    is_admin: bool = False


class AdminUserUpdate(BaseModel):
    is_admin: Optional[bool] = None
    is_active: Optional[bool] = None
    password: Optional[str] = None


class AdminUserItem(UserMe):
    is_active: bool
    video_count: int = 0


class AppStats(BaseModel):
    total_videos: int
    done_videos: int
    training_contributions: int
    gait_distribution: Dict[str, int]
    avg_toelt_score: Optional[float] = None


class LearningStatus(BaseModel):
    model_version: str
    """Aktives Pose-Modell (seit dem Aufräumen Dez 2026 immer SuperAnimal)."""
    total_videos: int
    training_videos: int
    total_frames: int
    annotated_frames: int
    gait_distribution: Dict[str, int]


class KeypointEntry(BaseModel):
    name: str
    x: float
    y: float
    confidence: float


class FrameKeypoints(BaseModel):
    keypoints: List[KeypointEntry]
    frame_nr: Optional[int] = None
    timestamp_ms: Optional[float] = None
    gait: Optional[str] = None
    speed_ms: Optional[float] = None


class GaitSegment(BaseModel):
    gait: str
    start_frame: int
    end_frame: int
    start_ms: float
    end_ms: float
    frame_count: int


class VideoMetadataUpdate(BaseModel):
    horse_name: Optional[str] = None
    gait_label: Optional[str] = None
    camera_angle: Optional[str] = None
    training_consent: Optional[bool] = None
    discipline: Optional[str] = None
    """FEIF-Kürzel (T1 …); leerer String entfernt die Angabe."""
    competition_round: Optional[str] = None
    """'vorlauf' | 'finale'; leerer String entfernt die Angabe."""


class DatasetImportRequest(BaseModel):
    source: str = "wikimedia"
    category: str = "Tolting Icelandic horses"
    max_images: int = 20


class DatasetImportResponse(BaseModel):
    import_job_id: str
    status: str
    message: str

