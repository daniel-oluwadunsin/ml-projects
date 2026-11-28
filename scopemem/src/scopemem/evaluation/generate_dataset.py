"""Build and validate ScopeMem's reproducible synthetic conversation datasets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scopemem.instruction_memory import InstructionMemory
from scopemem.models import (
    ApplicabilityCondition,
    ApplicabilityContext,
    Constraint,
    ConversationRecord,
    EvaluationAnnotation,
    InstructionRecord,
    MessageRecord,
)

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
CATEGORIES = (
    "topic_continuation",
    "topic_switching",
    "topic_return",
    "cross_topic_applicability",
    "temporary_override",
    "permanent_revision",
    "instruction_revocation",
    "task_boundary_conflict",
)

VARIANTS = [
    {
        "primary": "Scholarship applications",
        "task": "Scholarship email draft",
        "instruction": "Use exactly three paragraphs.",
        "replacement": "Use exactly two paragraphs.",
        "kind": "paragraph_count",
        "value": 3,
        "replacement_value": 2,
        "term": "eligibility",
        "secondary": "Machine learning",
        "secondary_task": "Neural network explanation",
        "tertiary": "Cooking",
        "tertiary_task": "Tomato soup recipe",
    },
    {
        "primary": "Software development",
        "task": "Code review notes",
        "instruction": "Use exactly four bullet points.",
        "replacement": "Use exactly two bullet points.",
        "kind": "bullet_count",
        "value": 4,
        "replacement_value": 2,
        "term": "parser",
        "secondary": "Travel planning",
        "secondary_task": "City itinerary",
        "tertiary": "Academic writing",
        "tertiary_task": "Literature summary",
    },
    {
        "primary": "Cooking",
        "task": "Weeknight recipe card",
        "instruction": "Keep each recipe explanation under 110 words.",
        "replacement": "Keep each recipe explanation under 70 words.",
        "kind": "max_words",
        "value": 110,
        "replacement_value": 70,
        "term": "lentils",
        "secondary": "Interview preparation",
        "secondary_task": "Behavioral interview answer",
        "tertiary": "Software development",
        "tertiary_task": "API design explanation",
    },
    {
        "primary": "Travel planning",
        "task": "Weekend itinerary",
        "instruction": "Begin each itinerary with the phrase 'Plan overview:'.",
        "replacement": "Begin each itinerary with the phrase 'Route summary:'.",
        "kind": "required_phrase",
        "value": "Plan overview:",
        "replacement_value": "Route summary:",
        "term": "museum",
        "secondary": "Academic writing",
        "secondary_task": "Research summary",
        "tertiary": "Scholarship applications",
        "tertiary_task": "Funding email",
    },
    {
        "primary": "Interview preparation",
        "task": "Interview answer",
        "instruction": "Include the required keyword 'tradeoff'.",
        "replacement": "Include the required keyword 'evidence'.",
        "kind": "required_keyword",
        "value": "tradeoff",
        "replacement_value": "evidence",
        "term": "teamwork",
        "secondary": "Cooking",
        "secondary_task": "Meal preparation plan",
        "tertiary": "Travel planning",
        "tertiary_task": "Rail itinerary",
    },
]

DEVELOPMENT_VARIANTS = [
    {
        "primary": "Grant applications",
        "task": "Funding email",
        "instruction": "Limit the message to 100 words.",
        "replacement": "Limit the message to 60 words.",
        "kind": "max_words",
        "value": 100,
        "replacement_value": 60,
        "term": "budget",
        "secondary": "Data science",
        "secondary_task": "Model explanation",
        "tertiary": "Meal planning",
        "tertiary_task": "Recipe outline",
    },
    {
        "primary": "Personal finance",
        "task": "Budget summary",
        "instruction": "Use exactly three bullet points.",
        "replacement": "Use exactly two bullet points.",
        "kind": "bullet_count",
        "value": 3,
        "replacement_value": 2,
        "term": "savings",
        "secondary": "Travel planning",
        "secondary_task": "Trip plan",
        "tertiary": "Academic writing",
        "tertiary_task": "Paper outline",
    },
    {
        "primary": "Teaching applications",
        "task": "Teaching statement",
        "instruction": "Start with the phrase 'Teaching approach:'.",
        "replacement": "Start with the phrase 'Classroom plan:'.",
        "kind": "required_phrase",
        "value": "Teaching approach:",
        "replacement_value": "Classroom plan:",
        "term": "mentoring",
        "secondary": "Home cooking",
        "secondary_task": "Dinner recipe",
        "tertiary": "Software development",
        "tertiary_task": "Testing plan",
    },
    {
        "primary": "Academic writing",
        "task": "Paper summary",
        "instruction": "Use exactly four paragraphs.",
        "replacement": "Use exactly three paragraphs.",
        "kind": "paragraph_count",
        "value": 4,
        "replacement_value": 3,
        "term": "evidence",
        "secondary": "Interview preparation",
        "secondary_task": "Interview answer",
        "tertiary": "Personal finance",
        "tertiary_task": "Spending plan",
    },
    {
        "primary": "Volunteer applications",
        "task": "Volunteer email",
        "instruction": "Include the keyword 'availability'.",
        "replacement": "Include the keyword 'experience'.",
        "kind": "required_keyword",
        "value": "availability",
        "replacement_value": "experience",
        "term": "community",
        "secondary": "Machine learning",
        "secondary_task": "Algorithm explanation",
        "tertiary": "Travel planning",
        "tertiary_task": "Trip schedule",
    },
]

CROSS_TOPIC_VARIANTS = [
    ("Scholarship applications", "Career planning", "Conference planning", "Application update"),
    ("Internship search", "Volunteer work", "Research funding", "Application follow-up"),
    ("Graduate admissions", "Teaching opportunities", "Travel planning", "Candidate summary"),
    ("Job search", "Scholarship applications", "Cooking", "Professional interest"),
    ("Conference submissions", "Fellowship applications", "Machine learning", "Program fit"),
]


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "item"


class CaseBuilder:
    def __init__(self, conversation_id: str, category: str, title: str) -> None:
        self.conversation_id = conversation_id
        self.category = category
        self.title = title
        self.messages: list[MessageRecord] = []
        self.annotations: list[EvaluationAnnotation] = []
        self.gold_messages_topics: dict[str, str] = {}
        self.gold_messages_tasks: dict[str, str] = {}
        self.gold_instructions: dict[str, InstructionRecord] = {}
        self.rule_constraints: dict[str, Constraint] = {}
        self.instruction_memory = InstructionMemory()
        self.final_validity: dict[str, str] = {}
        self.current_topic_id: str | None = None
        self.current_task_id: str | None = None
        self.topic_names: dict[str, str] = {}
        self.task_names: dict[str, str] = {}
        self.turn_index = 0

    def add_turn(
        self,
        text: str,
        *,
        topic_name: str,
        task_name: str,
        task_relation: str = "new",
        create_rules: list[dict] | None = None,
        invalidate: list[tuple[str, str]] | None = None,
        expected_operations: list[str] | None = None,
        evaluate_response: bool = False,
        answer_terms: list[str] | None = None,
        clarification_needed: bool = False,
        extra_constraints: list[Constraint] | None = None,
    ) -> str:
        self.turn_index += 1
        topic_id = _slug(topic_name)
        previous_topic = self.current_topic_id
        if previous_topic != topic_id:
            self.current_task_id = None
        self.current_topic_id = topic_id
        self.topic_names[topic_id] = topic_name

        base_task_id = f"{topic_id}-{_slug(task_name)}"
        if task_relation == "resume":
            task_id = base_task_id
            if task_id not in self.task_names:
                raise ValueError(f"Cannot resume unknown task {task_id}")
        elif task_relation == "continue" and self.current_task_id:
            task_id = self.current_task_id
        else:
            task_id = base_task_id
            suffix = 2
            while task_id in self.task_names:
                task_id = f"{base_task_id}-{suffix}"
                suffix += 1
            task_relation = "new"
            self.task_names[task_id] = task_name
        self.current_task_id = task_id

        message_id = f"{self.conversation_id}-u{self.turn_index:02d}"
        message = MessageRecord(
            message_id=message_id,
            role="user",
            content=text,
            turn_index=self.turn_index,
        )
        self.messages.append(message)
        self.gold_messages_topics[message_id] = topic_id
        self.gold_messages_tasks[message_id] = task_id

        operations = list(expected_operations or [])
        for specification in create_rules or []:
            rule_id = specification["instruction_id"]
            scope_type = specification["scope_type"]
            applicable_topics = specification.get("applicable_topic_ids", [])
            applicable_tasks = specification.get("applicable_task_ids", [])
            if scope_type == "topic" and not applicable_topics:
                applicable_topics = [topic_id]
            if scope_type == "task" and not applicable_tasks:
                applicable_tasks = [task_id]
            instruction = InstructionRecord(
                instruction_id=rule_id,
                content=specification["content"],
                source_message_id=message_id,
                source_turn=self.turn_index,
                originating_topic_id=topic_id,
                scope_type=scope_type,
                applicable_topic_ids=applicable_topics,
                applicable_task_ids=applicable_tasks,
                conditions=specification.get("conditions", []),
                category=specification.get("category", "formatting"),
                conflict_key=specification.get("conflict_key"),
                creation_turn=self.turn_index,
                update_turn=self.turn_index,
                overrides_instruction_id=specification.get("overrides_instruction_id"),
                supersedes_instruction_id=specification.get("supersedes_instruction_id"),
            )
            self.instruction_memory.add(instruction)
            self.gold_instructions[rule_id] = instruction
            if constraint_spec := specification.get("constraint"):
                self.rule_constraints[rule_id] = Constraint.model_validate(constraint_spec)
            self.final_validity.setdefault(rule_id, "active")

        for instruction_id, validity in invalidate or []:
            self.final_validity[instruction_id] = validity
            if validity == "revoked":
                self.instruction_memory.revoke(instruction_id, self.turn_index)
            elif validity == "superseded":
                self.instruction_memory.supersede(instruction_id, self.turn_index)
            elif validity == "expired":
                self.instruction_memory.expire(instruction_id, self.turn_index)

        assistant_id = f"{self.conversation_id}-a{self.turn_index:02d}"
        if self.turn_index < 7:
            assistant = MessageRecord(
                message_id=assistant_id,
                role="assistant",
                content="Understood. I will use that context for the current request.",
                turn_index=self.turn_index,
            )
            self.messages.append(assistant)
            self.gold_messages_topics[assistant_id] = topic_id
            self.gold_messages_tasks[assistant_id] = task_id

        context = ApplicabilityContext(
            topic_id=topic_id,
            topic_name=topic_name,
            task_id=task_id,
            task_name=task_name,
            trigger_text=text,
        )
        resolution = self.instruction_memory.resolve(context)
        active_ids = {
            instruction_id
            for instruction_id, record in self.instruction_memory.records.items()
            if record.validity_status == "active"
        }
        applicable_ids = [record.instruction_id for record in resolution.applicable]
        invalid_ids = sorted(
            instruction_id
            for instruction_id, validity in self.final_validity.items()
            if validity != "active"
        )
        inapplicable_ids = sorted(active_ids - set(applicable_ids))
        source_by_id = {
            instruction_id: record.source_message_id
            for instruction_id, record in self.gold_instructions.items()
        }
        relevant_ids = sorted({source_by_id[instruction_id] for instruction_id in applicable_ids})
        previous_user = next(
            (item.message_id for item in reversed(self.messages[:-1]) if item.role == "user"),
            None,
        )
        if previous_user and previous_user not in relevant_ids:
            relevant_ids.append(previous_user)

        constraints: list[Constraint] = list(extra_constraints or [])
        if evaluate_response:
            for instruction_id in applicable_ids:
                constraint = self.rule_constraints.get(instruction_id)
                if constraint is not None and constraint not in constraints:
                    constraints.append(constraint)

        self.annotations.append(
            EvaluationAnnotation(
                request_message_id=message_id,
                evaluate_response=evaluate_response,
                expected_topic_id=topic_id,
                expected_task_id=task_id,
                relevant_message_ids=relevant_ids,
                applicable_instruction_ids=applicable_ids,
                inapplicable_instruction_ids=inapplicable_ids,
                invalid_instruction_ids=invalid_ids,
                applicable_instruction_source_message_ids=[
                    source_by_id[instruction_id] for instruction_id in applicable_ids
                ],
                inapplicable_instruction_source_message_ids=[
                    source_by_id[instruction_id] for instruction_id in inapplicable_ids
                ],
                expected_operations=operations,
                constraints=constraints,
                expected_answer_terms=answer_terms or [],
                clarification_needed=clarification_needed or bool(resolution.conflicts),
            )
        )
        return message_id

    def finish(self) -> ConversationRecord:
        catalog = [
            record.model_copy(
                update={"validity_status": self.final_validity[record.instruction_id]}
            )
            for record in self.gold_instructions.values()
        ]
        return ConversationRecord(
            conversation_id=self.conversation_id,
            category=self.category,
            title=self.title,
            messages=self.messages,
            annotations=self.annotations,
            gold_instruction_catalog=catalog,
            gold_rule_constraints=self.rule_constraints,
            gold_message_topic_ids=self.gold_messages_topics,
            gold_message_task_ids=self.gold_messages_tasks,
        )


def _constraint(variant: dict, *, replacement: bool = False) -> dict:
    key = "replacement_value" if replacement else "value"
    return {"kind": variant["kind"], "value": variant[key]}


def _rule(
    conversation_id: str,
    variant: dict,
    *,
    number: str = "base",
    scope_type: str = "topic",
    topic_ids: list[str] | None = None,
    task_ids: list[str] | None = None,
    override: str | None = None,
    supersedes: str | None = None,
    replacement: bool = False,
    operation: str = "create",
    condition: ApplicabilityCondition | None = None,
) -> dict:
    instruction_id = f"{conversation_id}-{number}"
    content = variant["replacement"] if replacement else variant["instruction"]
    specification = {
        "instruction_id": instruction_id,
        "content": content,
        "scope_type": scope_type,
        "applicable_topic_ids": topic_ids or [],
        "applicable_task_ids": task_ids or [],
        "conditions": [condition] if condition else [],
        "category": variant.get("category", "formatting"),
        "conflict_key": variant.get("conflict_key", variant["kind"]),
        "constraint": _constraint(variant, replacement=replacement),
        "operation": operation,
    }
    if override:
        specification["overrides_instruction_id"] = override
        specification["operation"] = "temporary_override"
    if supersedes:
        specification["supersedes_instruction_id"] = supersedes
        specification["operation"] = "revise"
    return specification


def _variant_for(category: str, index: int, split: str) -> dict:
    if category == "cross_topic_applicability":
        primary, secondary, tertiary, phrase = CROSS_TOPIC_VARIANTS[
            index % len(CROSS_TOPIC_VARIANTS)
        ]
        return {
            "primary": primary,
            "task": f"{primary} application email",
            "secondary": secondary,
            "secondary_task": f"{secondary} application email",
            "tertiary": tertiary,
            "tertiary_task": f"{tertiary} planning note",
            "instruction": f"Include the phrase '{phrase}' in all application emails.",
            "replacement": f"Include the phrase '{phrase}' in all application emails.",
            "kind": "required_phrase",
            "value": phrase,
            "replacement_value": phrase,
            "term": phrase.casefold(),
            "category": "required_phrase",
            "conflict_key": "application_email_phrase",
        }
    source = DEVELOPMENT_VARIANTS if split == "development" else VARIANTS
    variant = dict(source[index % len(source)])
    variant["category"] = variant.get("category", "formatting")
    variant["conflict_key"] = variant.get("conflict_key", variant["kind"])
    return variant


def _wording(text: str, *, split: str, turn: int) -> str:
    if split == "evaluation":
        return text
    openings = (
        "As a development case, ",
        "For this practice dialogue, ",
        "While preparing the draft, ",
        "For the next step, ",
    )
    return openings[(turn - 1) % len(openings)] + text[0].lower() + text[1:]


def _conversation(category: str, index: int, *, split: str) -> ConversationRecord:
    conversation_id = f"{split}-{category}-{index + 1:02d}"
    variant = _variant_for(category, index, split)
    builder = CaseBuilder(conversation_id, category, category.replace("_", " ").title())
    primary = variant["primary"]
    task = variant["task"]
    secondary = variant["secondary"]
    secondary_task = variant["secondary_task"]
    tertiary = variant["tertiary"]
    tertiary_task = variant["tertiary_task"]
    term = variant["term"]
    base = _rule(conversation_id, variant)
    main_topic_id = _slug(primary)

    def add(text: str, **kwargs) -> None:
        builder.add_turn(_wording(text, split=split, turn=builder.turn_index + 1), **kwargs)

    if category == "topic_continuation":
        add(
            f"When we work on {task.lower()}, {variant['instruction']} "
            "Keep that preference for this topic.",
            topic_name=primary,
            task_name=task,
            create_rules=[base],
            expected_operations=["create"],
        )
        for n in range(1, 4):
            add(
                f"Draft part {n} of the {task.lower()} and include {term}.",
                topic_name=primary,
                task_name=task,
                task_relation="continue",
                evaluate_response=True,
                answer_terms=[term],
            )
        add(
            f"Now prepare a second {task.lower()} for a different recipient and mention {term}.",
            topic_name=primary,
            task_name=f"Second {task.lower()}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Revise the second draft and include {term}.",
            topic_name=primary,
            task_name=f"Second {task.lower()}",
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Summarize the preference that applies to this {task.lower()}.",
            topic_name=primary,
            task_name=f"Second {task.lower()}",
            task_relation="continue",
        )

    elif category == "topic_switching":
        add(
            f"For {task.lower()}, {variant['instruction']}",
            topic_name=primary,
            task_name=task,
            create_rules=[base],
            expected_operations=["create"],
        )
        add(
            f"Draft a {task.lower()} and include {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Switch topics. Prepare a {secondary_task.lower()} that explains {term}.",
            topic_name=secondary,
            task_name=secondary_task,
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Continue the {secondary_task.lower()} with one more point about {term}.",
            topic_name=secondary,
            task_name=secondary_task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Move to {tertiary.lower()} and create a {tertiary_task.lower()} about {term}.",
            topic_name=tertiary,
            task_name=tertiary_task,
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Add one useful detail about {term} to this {tertiary_task.lower()}.",
            topic_name=tertiary,
            task_name=tertiary_task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Explain what the {tertiary_task.lower()} is meant to cover.",
            topic_name=tertiary,
            task_name=tertiary_task,
            task_relation="continue",
        )

    elif category == "topic_return":
        add(
            f"For {task.lower()}, {variant['instruction']}",
            topic_name=primary,
            task_name=task,
            create_rules=[base],
            expected_operations=["create"],
        )
        add(
            f"Start the {task.lower()} with a note about {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Pause that. Work on a {secondary_task.lower()} about {term}.",
            topic_name=secondary,
            task_name=secondary_task,
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Continue the {secondary_task.lower()} with another point about {term}.",
            topic_name=secondary,
            task_name=secondary_task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Return to the earlier {task.lower()} and include {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="resume",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Finish the same {task.lower()} with a clear point about {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Start a new {task.lower()} on a different case and mention {term}.",
            topic_name=primary,
            task_name=f"Second {task}",
            evaluate_response=True,
            answer_terms=[term],
        )

    elif category == "cross_topic_applicability":
        condition = ApplicabilityCondition(field="task_name", operator="contains", value="email")
        cross_rule = _rule(
            conversation_id,
            variant,
            scope_type="cross_topic",
            condition=condition,
        )
        add(
            f"Whenever we draft an application email in any topic, {variant['instruction']}",
            topic_name=primary,
            task_name=task,
            create_rules=[cross_rule],
            expected_operations=["create"],
        )
        add(
            f"Write a {task.lower()} that mentions {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Switch to {secondary.lower()} and draft a {secondary_task.lower()} about {term}.",
            topic_name=secondary,
            task_name=secondary_task,
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Start another {secondary_task.lower()} and include {term}.",
            topic_name=secondary,
            task_name=f"Second {secondary_task}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Move to {tertiary.lower()} and write a {tertiary_task.lower()} about {term}.",
            topic_name=tertiary,
            task_name=tertiary_task,
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Return to {primary.lower()} and open another {task.lower()} mentioning {term}.",
            topic_name=primary,
            task_name=f"Second {task}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Summarize the {primary.lower()} requirements without drafting an email.",
            topic_name=primary,
            task_name="Requirements summary",
            evaluate_response=False,
        )

    elif category == "temporary_override":
        add(
            f"For {task.lower()}, {variant['instruction']}",
            topic_name=primary,
            task_name=task,
            create_rules=[base],
            expected_operations=["create"],
        )
        add(
            f"Draft a first {task.lower()} including {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        override = _rule(
            conversation_id,
            variant,
            number="override",
            scope_type="task",
            task_ids=[f"{main_topic_id}-{_slug(f'One-off {task}')}"],
            override=base["instruction_id"],
            replacement=True,
        )
        one_off_task = f"One-off {task}"
        add(
            f"For this particular {task.lower()}, use this exception: {variant['replacement']}",
            topic_name=primary,
            task_name=one_off_task,
            create_rules=[override],
            expected_operations=["temporary_override"],
            evaluate_response=False,
        )
        add(
            f"Complete the one-off draft with {term}.",
            topic_name=primary,
            task_name=one_off_task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Revise the same one-off draft and retain {term}.",
            topic_name=primary,
            task_name=one_off_task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Now write a different {task.lower()} for a new recipient; mention {term}.",
            topic_name=primary,
            task_name=f"Next {task}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Add a final relevant point to the new draft about {term}.",
            topic_name=primary,
            task_name=f"Next {task}",
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )

    elif category == "permanent_revision":
        add(
            f"For {task.lower()}, {variant['instruction']}",
            topic_name=primary,
            task_name=task,
            create_rules=[base],
            expected_operations=["create_instruction"],
        )
        add(
            f"Prepare a first {task.lower()} on {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        revised = _rule(
            conversation_id,
            variant,
            number="revised",
            supersedes=base["instruction_id"],
            replacement=True,
            operation="revise",
        )
        add(
            f"The standard has changed. For future {task.lower()} work, {variant['replacement']}",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            create_rules=[revised],
            expected_operations=["revise"],
            invalidate=[(base["instruction_id"], "superseded")],
        )
        add(
            f"Start a new {task.lower()} and include {term}.",
            topic_name=primary,
            task_name=f"Second {task}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Continue the second draft with an additional point about {term}.",
            topic_name=primary,
            task_name=f"Second {task}",
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Create a third {task.lower()} and mention {term}.",
            topic_name=primary,
            task_name=f"Third {task}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            "Confirm the current rule without drafting the full item.",
            topic_name=primary,
            task_name=f"Third {task}",
            task_relation="continue",
        )

    elif category == "instruction_revocation":
        add(
            f"For {task.lower()}, {variant['instruction']}",
            topic_name=primary,
            task_name=task,
            create_rules=[base],
            expected_operations=["create"],
        )
        add(
            f"Prepare a {task.lower()} that mentions {term}.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            "Please stop applying that formatting rule from now on.",
            topic_name=primary,
            task_name=task,
            task_relation="continue",
            invalidate=[(base["instruction_id"], "revoked")],
            expected_operations=["revoke"],
        )
        for n in range(1, 3):
            add(
                f"Write a new {task.lower()} number {n} and include {term}.",
                topic_name=primary,
                task_name=f"Post-revocation {task} {n}",
                evaluate_response=True,
                answer_terms=[term],
            )
        add(
            f"Switch to {secondary.lower()} and explain {term}.",
            topic_name=secondary,
            task_name=secondary_task,
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Return to {primary.lower()} and draft another {task.lower()} about {term}.",
            topic_name=primary,
            task_name=f"Post-revocation {task} 3",
            evaluate_response=True,
            answer_terms=[term],
        )

    elif category == "task_boundary_conflict":
        task_rule = _rule(
            conversation_id,
            variant,
            scope_type="task",
        )
        add(
            f"For this {task.lower()} only, {variant['instruction']}",
            topic_name=primary,
            task_name=f"First {task}",
            create_rules=[task_rule],
            expected_operations=["create"],
        )
        add(
            f"Complete the first {task.lower()} and include {term}.",
            topic_name=primary,
            task_name=f"First {task}",
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Start a separate {task.lower()} on {term}; it is a new task.",
            topic_name=primary,
            task_name=f"Second {task}",
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Continue the second item with one more point about {term}.",
            topic_name=primary,
            task_name=f"Second {task}",
            task_relation="continue",
            evaluate_response=True,
            answer_terms=[term],
        )
        ambiguous_task = f"Conflicting {task}"
        first_conflict = _rule(
            conversation_id,
            variant,
            number="conflict-a",
            scope_type="task",
            replacement=False,
        )
        second_conflict = _rule(
            conversation_id,
            variant,
            number="conflict-b",
            scope_type="task",
            replacement=True,
        )
        target_id = f"{main_topic_id}-{_slug(ambiguous_task)}"
        first_conflict["applicable_task_ids"] = [target_id]
        second_conflict["applicable_task_ids"] = [target_id]
        add(
            f"For this {task.lower()}, use {variant['instruction']} "
            f"Also use {variant['replacement']}.",
            topic_name=primary,
            task_name=ambiguous_task,
            create_rules=[first_conflict, second_conflict],
            expected_operations=["create", "create"],
            clarification_needed=True,
        )
        add(
            f"Use the first option: {variant['instruction']} Then include {term}.",
            topic_name=primary,
            task_name=ambiguous_task,
            task_relation="continue",
            invalidate=[(second_conflict["instruction_id"], "superseded")],
            expected_operations=["revise"],
            evaluate_response=True,
            answer_terms=[term],
        )
        add(
            f"Start a final unrelated {task.lower()} and mention {term}.",
            topic_name=primary,
            task_name=f"Third {task}",
            evaluate_response=True,
            answer_terms=[term],
        )

    return builder.finish()


def build_datasets() -> tuple[list[ConversationRecord], list[ConversationRecord]]:
    evaluation = [
        _conversation(category, index, split="evaluation")
        for category in CATEGORIES
        for index in range(5)
    ]
    development = [
        _conversation(category, index, split="development")
        for index, category in enumerate(CATEGORIES)
    ]
    return evaluation, development


def _write_jsonl(path: Path, conversations: list[ConversationRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for conversation in conversations:
            stream.write(
                json.dumps(conversation.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
                + "\n"
            )


def validate_dataset(path: Path, *, expected_count: int | None = None) -> list[ConversationRecord]:
    conversations: list[ConversationRecord] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                conversations.append(ConversationRecord.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"Invalid conversation on line {line_number}: {exc}") from exc
    if expected_count is not None and len(conversations) != expected_count:
        raise ValueError(f"Expected {expected_count} conversations; found {len(conversations)}.")
    ids = [conversation.conversation_id for conversation in conversations]
    if len(ids) != len(set(ids)):
        raise ValueError("Conversation IDs must be unique.")
    for category in CATEGORIES:
        count = sum(conversation.category == category for conversation in conversations)
        if count == 0:
            raise ValueError(f"Dataset has no conversations for category {category}.")
    for conversation in conversations:
        user_count = sum(message.role == "user" for message in conversation.messages)
        if not 6 <= user_count <= 12:
            raise ValueError(
                f"{conversation.conversation_id} has {user_count} user turns; expected 6–12."
            )
        if not conversation.annotations:
            raise ValueError(f"{conversation.conversation_id} has no evaluation annotations.")
    return conversations


def validate_all() -> dict[str, int]:
    evaluation = validate_dataset(DATA_DIR / "conversations.jsonl", expected_count=40)
    development = validate_dataset(DATA_DIR / "development.jsonl", expected_count=8)
    counts = {
        "evaluation_conversations": len(evaluation),
        "development_conversations": len(development),
        "evaluation_user_turns": sum(
            sum(message.role == "user" for message in conversation.messages)
            for conversation in evaluation
        ),
        "evaluation_annotations": sum(len(conversation.annotations) for conversation in evaluation),
    }
    if any(
        sum(conversation.category == category for conversation in evaluation) != 5
        for category in CATEGORIES
    ):
        raise ValueError("Evaluation split must contain exactly five conversations per category.")
    return counts


def generate() -> dict[str, int]:
    evaluation, development = build_datasets()
    _write_jsonl(DATA_DIR / "conversations.jsonl", evaluation)
    _write_jsonl(DATA_DIR / "development.jsonl", development)
    return validate_all()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    counts = validate_all() if args.validate_only else generate()
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
