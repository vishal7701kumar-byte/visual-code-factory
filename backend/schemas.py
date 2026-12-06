"""Pydantic v2 request and response schemas for Visual Code Factory Web API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

TaskCategory = Literal[
    "object_identification",
    "counting",
    "spatial_reasoning",
    "text_recognition",
    "scene_understanding",
    "chart_interpretation",
    "visual_comparison",
    "multi_step_reasoning",
]

DifficultyLevel = Literal["easy", "medium", "hard"]


class QualityAssessment(BaseModel):
    clarity: Literal["high", "medium", "low", "unreadable"]
    issues: list[str] = Field(default_factory=list)
    can_analyze: bool


class VisualElement(BaseModel):
    name: str
    category: str
    details: str
    location_hint: str


class SeriesPoint(BaseModel):
    label: str
    value: str


class ChartDiagramInfo(BaseModel):
    detected: bool
    chart_or_diagram_type: str
    title: Optional[str] = None
    axes_or_units: Optional[str] = None
    extracted_values: list[SeriesPoint] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)


class ImageAnalysisPayload(BaseModel):
    """Structured Gemini schema for multimodal image, chart, and diagram understanding."""

    summary: str
    image_type: Literal["chart", "diagram", "photo", "document", "ui_screenshot", "mixed", "unclear"]
    quality_assessment: QualityAssessment
    objects_and_elements: list[VisualElement] = Field(default_factory=list)
    extracted_text: list[str] = Field(default_factory=list)
    chart_or_diagram: Optional[ChartDiagramInfo] = None
    uncertainties: list[str] = Field(default_factory=list)


class ImageUploadResponse(BaseModel):
    image_id: str
    filename: str
    mime_type: str
    width: int
    height: int
    size_bytes: int
    quality_hints: list[str] = Field(default_factory=list)
    preview_url: str
    created_at: str


class AnalyzeImageRequest(BaseModel):
    image_id: str


class AnalyzeImageResponse(BaseModel):
    image_id: str
    model_used: str
    latency_sec: float
    analysis: ImageAnalysisPayload


class GenerateTasksRequest(BaseModel):
    image_id: str
    count: int = Field(default=4, ge=1, le=8)
    difficulty: Literal["mixed", "easy", "medium", "hard"] = "mixed"
    categories: list[TaskCategory] = Field(default_factory=list)


class VisualTaskItem(BaseModel):
    task_id: str
    category: TaskCategory
    difficulty: DifficultyLevel
    question: str
    expected_answer: str
    answer_type: Literal["short_text", "number", "multiple_choice", "yes_no"]
    choices: list[str] = Field(default_factory=list)
    grounding_evidence: str
    confidence: Literal["high", "medium", "low"]
    ambiguity_note: Optional[str] = None


class GeneratedTasksPayload(BaseModel):
    """Structured Gemini schema for image-grounded visual evaluation tasks."""

    image_context: str
    tasks: list[VisualTaskItem] = Field(default_factory=list)


class GenerateTasksResponse(BaseModel):
    image_id: str
    model_used: str
    latency_sec: float
    image_context: str
    tasks: list[VisualTaskItem]


class VQARequest(BaseModel):
    image_id: str
    question: str = Field(..., min_length=2, max_length=1000)


class VQAPayload(BaseModel):
    """Structured Gemini schema for grounded visual question answering."""

    answer: str
    reasoning_steps: list[str] = Field(default_factory=list)
    evidence_from_image: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low", "insufficient_visual_evidence"]
    is_ambiguous: bool
    limitations: Optional[str] = None


class VQAResponse(BaseModel):
    image_id: str
    question: str
    model_used: str
    latency_sec: float
    result: VQAPayload


class EvaluateAnswerRequest(BaseModel):
    image_id: str
    question: str = Field(..., min_length=2, max_length=1000)
    expected_answer: str = Field(..., min_length=1, max_length=1000)
    model_response: Optional[str] = Field(default=None, max_length=2000)
    use_ai_answer: bool = False


class EvaluationPayload(BaseModel):
    """Structured Gemini schema for answer verification and grounded scoring."""

    evaluation_result: Literal["correct", "partially_correct", "incorrect", "unverifiable"]
    score: float = Field(..., ge=0.0, le=1.0)
    explanation: str
    missing_details: list[str] = Field(default_factory=list)
    evidence_from_image: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]


class EvaluationRecord(BaseModel):
    id: str
    image_id: str
    image_filename: str
    preview_url: str
    question: str
    expected_answer: str
    model_response: str
    evaluation_result: Literal["correct", "partially_correct", "incorrect", "unverifiable"]
    score: float
    explanation: str
    missing_details: list[str] = Field(default_factory=list)
    evidence_from_image: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]
    model_used: str
    latency_sec: float
    created_at: str


class HistoryResponse(BaseModel):
    total: int
    average_score: float
    counts: dict[str, int]
    items: list[EvaluationRecord]


class HealthResponse(BaseModel):
    status: str
    api_key_configured: bool
    model: str
    requested_model: str
    model_substituted: bool
    supported_models: list[str]
    warnings: list[str]
    max_upload_bytes: int
    allowed_mime_types: list[str]
    live_probe_ok: Optional[bool] = None
    live_probe_message: Optional[str] = None
