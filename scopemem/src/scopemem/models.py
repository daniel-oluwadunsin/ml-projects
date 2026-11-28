"""Validated data records shared by the application and evaluator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TopicRelationship = Literal["continue", "switch", "return"]
TaskRelationship = Literal["continue", "new", "resume"]
ScopeType = Literal["global", "topic", "task", "cross_topic"]
ValidityStatus = Literal["active", "superseded", "revoked", "expired"]
TaskStatus = Literal["active", "interrupted", "completed"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class MessageRecord(Record):
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    turn_index: int = Field(ge=0)
    topic_id: str | None = None
    task_id: str | None = None


class TopicRecord(Record):
    topic_id: str
    name: str
    description: str = ""
    related_message_ids: list[str] = Field(default_factory=list)
    related_task_ids: list[str] = Field(default_factory=list)
    parent_topic_id: str | None = None
    creation_turn: int = Field(ge=0)
    last_active_turn: int = Field(ge=0)


class TaskRecord(Record):
    task_id: str
    topic_id: str
    name: str
    description: str = ""
    related_message_ids: list[str] = Field(default_factory=list)
    creation_turn: int = Field(ge=0)
    last_active_turn: int = Field(ge=0)
    status: TaskStatus = "active"


class ApplicabilityCondition(Record):
    field: Literal["topic_name", "task_name", "task_id", "trigger_text"]
    operator: Literal["contains", "equals"] = "contains"
    value: str


class InstructionRecord(Record):
    instruction_id: str
    content: str
    source_message_id: str
    source_turn: int = Field(ge=0)
    originating_topic_id: str | None = None
    scope_type: ScopeType
    applicable_topic_ids: list[str] = Field(default_factory=list)
    applicable_task_ids: list[str] = Field(default_factory=list)
    conditions: list[ApplicabilityCondition] = Field(default_factory=list)
    validity_status: ValidityStatus = "active"
    category: str = "other"
    conflict_key: str | None = None
    creation_turn: int = Field(ge=0)
    update_turn: int = Field(ge=0)
    overrides_instruction_id: str | None = None
    supersedes_instruction_id: str | None = None

    @model_validator(mode="after")
    def validate_scope_targets(self) -> InstructionRecord:
        if self.scope_type == "topic" and not self.applicable_topic_ids:
            raise ValueError("Topic-scoped instructions require an applicable topic ID.")
        if self.scope_type == "task" and not self.applicable_task_ids:
            raise ValueError("Task-scoped instructions require an applicable task ID.")
        return self


class ApplicabilityContext(Record):
    topic_id: str | None = None
    topic_name: str = ""
    task_id: str | None = None
    task_name: str = ""
    trigger_text: str = ""


class InstructionResolution(Record):
    applicable: list[InstructionRecord] = Field(default_factory=list)
    conflicts: list[list[str]] = Field(default_factory=list)


class StateOperation(Record):
    operation: Literal["create", "preserve", "temporary_override", "revise", "revoke"]
    instruction_id: str | None = None
    referenced_instruction_id: str | None = None
    rationale: str = ""


class InstructionCandidate(Record):
    instruction_id: str
    content: str
    source_message_id: str
    scope_type: ScopeType
    applicable_topic_ids: list[str] = Field(default_factory=list)
    applicable_task_ids: list[str] = Field(default_factory=list)
    conditions: list[ApplicabilityCondition] = Field(default_factory=list)
    category: str = "other"
    conflict_key: str | None = None
    quoted_or_document_text: bool = False
    overrides_instruction_id: str | None = None
    supersedes_instruction_id: str | None = None


class StateAnalysis(Record):
    topic_relationship: TopicRelationship
    topic_id: str | None = None
    topic_name: str | None = None
    task_relationship: TaskRelationship
    task_id: str | None = None
    task_name: str | None = None
    instructions: list[InstructionCandidate] = Field(default_factory=list)
    operations: list[StateOperation] = Field(default_factory=list)
    referenced_message_ids: list[str] = Field(default_factory=list)
    clarification_needed: bool = False
    clarification_question: str | None = None
    analysis_note: str = ""


class Constraint(Record):
    kind: Literal[
        "paragraph_count",
        "bullet_count",
        "max_words",
        "required_phrase",
        "required_keyword",
        "prohibited_keyword",
        "format",
        "contains_answer",
    ]
    value: str | int


class EvaluationAnnotation(Record):
    request_message_id: str
    evaluate_response: bool = False
    expected_topic_id: str | None = None
    expected_task_id: str | None = None
    relevant_message_ids: list[str] = Field(default_factory=list)
    applicable_instruction_ids: list[str] = Field(default_factory=list)
    inapplicable_instruction_ids: list[str] = Field(default_factory=list)
    invalid_instruction_ids: list[str] = Field(default_factory=list)
    applicable_instruction_source_message_ids: list[str] = Field(default_factory=list)
    inapplicable_instruction_source_message_ids: list[str] = Field(default_factory=list)
    expected_operations: list[str] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    expected_answer_terms: list[str] = Field(default_factory=list)
    clarification_needed: bool = False


class ConversationRecord(Record):
    conversation_id: str
    category: str
    title: str
    messages: list[MessageRecord]
    annotations: list[EvaluationAnnotation] = Field(default_factory=list)
    gold_instruction_catalog: list[InstructionRecord] = Field(default_factory=list)
    gold_rule_constraints: dict[str, Constraint] = Field(default_factory=dict)
    gold_message_topic_ids: dict[str, str] = Field(default_factory=dict)
    gold_message_task_ids: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_references(self) -> ConversationRecord:
        message_ids = {message.message_id for message in self.messages}
        if len(message_ids) != len(self.messages):
            raise ValueError("Message IDs must be unique within a conversation.")
        for annotation in self.annotations:
            if annotation.request_message_id not in message_ids:
                raise ValueError("Annotation refers to a message that does not exist.")
            unknown = set(annotation.relevant_message_ids) - message_ids
            if unknown:
                raise ValueError(f"Annotation contains unknown message IDs: {sorted(unknown)}")
            source_ids = set(annotation.applicable_instruction_source_message_ids) | set(
                annotation.inapplicable_instruction_source_message_ids
            )
            if source_ids - message_ids:
                raise ValueError("Annotation contains an unknown instruction source message.")
        if set(self.gold_message_topic_ids) - message_ids:
            raise ValueError("Gold topic map contains an unknown message ID.")
        if set(self.gold_message_task_ids) - message_ids:
            raise ValueError("Gold task map contains an unknown message ID.")
        instruction_ids = {item.instruction_id for item in self.gold_instruction_catalog}
        if len(instruction_ids) != len(self.gold_instruction_catalog):
            raise ValueError("Gold instruction IDs must be unique.")
        for annotation in self.annotations:
            expected_ids = set(annotation.applicable_instruction_ids)
            expected_ids |= set(annotation.inapplicable_instruction_ids)
            expected_ids |= set(annotation.invalid_instruction_ids)
            if expected_ids - instruction_ids:
                raise ValueError("Annotation contains an unknown gold instruction ID.")
        if set(self.gold_rule_constraints) - instruction_ids:
            raise ValueError("Gold response constraint refers to an unknown instruction.")
        return self


class EvaluationResult(Record):
    run_id: str
    conversation_id: str
    category: str
    request_message_id: str
    turn_index: int = Field(default=0, ge=0)
    method: str
    provider: str
    model: str
    response: str | None = None
    selected_message_ids: list[str] = Field(default_factory=list)
    selected_instruction_ids: list[str] = Field(default_factory=list)
    instruction_source_message_ids: dict[str, str] = Field(default_factory=dict)
    predicted_topic_id: str | None = None
    predicted_task_id: str | None = None
    predicted_operations: list[str] = Field(default_factory=list)
    predicted_scope_types: dict[str, ScopeType] = Field(default_factory=dict)
    predicted_validity: dict[str, ValidityStatus] = Field(default_factory=dict)
    clarification_needed: bool = False
    constraints_passed: int = 0
    constraints_total: int = 0
    request_relevant: bool | None = None
    latency_seconds: float | None = None
    token_count: int | None = None
    error: str | None = None
    is_mock: bool = False
