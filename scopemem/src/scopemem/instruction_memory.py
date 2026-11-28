"""Instruction lifecycle, applicability filtering, and precedence rules."""

from __future__ import annotations

from scopemem.models import (
    ApplicabilityCondition,
    ApplicabilityContext,
    InstructionRecord,
    InstructionResolution,
)

SCOPE_PRECEDENCE = {"task": 4, "topic": 3, "cross_topic": 2, "global": 1}


class InstructionMemory:
    """Store scoped instructions and resolve the currently applicable set."""

    def __init__(self) -> None:
        self.records: dict[str, InstructionRecord] = {}

    def add(self, instruction: InstructionRecord) -> InstructionRecord:
        if instruction.instruction_id in self.records:
            raise ValueError(f"Instruction ID already exists: {instruction.instruction_id}")
        reference = instruction.supersedes_instruction_id or instruction.overrides_instruction_id
        if reference and reference not in self.records:
            raise KeyError(f"Unknown instruction reference: {reference}")
        if instruction.supersedes_instruction_id:
            self.supersede(instruction.supersedes_instruction_id, instruction.update_turn)
        self.records[instruction.instruction_id] = instruction
        return instruction

    def revoke(self, instruction_id: str, turn_index: int) -> InstructionRecord:
        return self._set_validity(instruction_id, "revoked", turn_index)

    def expire(self, instruction_id: str, turn_index: int) -> InstructionRecord:
        return self._set_validity(instruction_id, "expired", turn_index)

    def supersede(self, instruction_id: str, turn_index: int) -> InstructionRecord:
        return self._set_validity(instruction_id, "superseded", turn_index)

    def resolve(
        self,
        context: ApplicabilityContext,
        *,
        apply_scope: bool = True,
        apply_validity: bool = True,
    ) -> InstructionResolution:
        applicable = [
            record
            for record in self.records.values()
            if (not apply_validity or record.validity_status == "active")
            and self._conditions_match(record, context)
            and (not apply_scope or self._scope_matches(record, context))
        ]
        active_overrides = {
            record.overrides_instruction_id
            for record in applicable
            if record.overrides_instruction_id
        }
        applicable = [
            record for record in applicable if record.instruction_id not in active_overrides
        ]
        conflicts: list[list[str]] = []
        by_conflict_key: dict[str, list[InstructionRecord]] = {}
        for record in applicable:
            if record.conflict_key:
                by_conflict_key.setdefault(record.conflict_key, []).append(record)

        suppressed_ids: set[str] = set()
        for records in by_conflict_key.values():
            top_priority = max(
                (SCOPE_PRECEDENCE[record.scope_type], record.update_turn) for record in records
            )
            top_records = [
                record
                for record in records
                if (SCOPE_PRECEDENCE[record.scope_type], record.update_turn) == top_priority
            ]
            suppressed_ids.update(
                record.instruction_id for record in records if record not in top_records
            )
            if len(top_records) > 1 and len({record.content for record in top_records}) > 1:
                conflicts.append(sorted(record.instruction_id for record in top_records))

        applicable = [
            record for record in applicable if record.instruction_id not in suppressed_ids
        ]
        applicable.sort(
            key=lambda record: (
                SCOPE_PRECEDENCE[record.scope_type],
                record.update_turn,
                record.creation_turn,
                record.instruction_id,
            ),
            reverse=True,
        )

        return InstructionResolution(applicable=applicable, conflicts=conflicts)

    @staticmethod
    def _scope_matches(instruction: InstructionRecord, context: ApplicabilityContext) -> bool:
        if instruction.scope_type == "topic":
            if context.topic_id not in instruction.applicable_topic_ids:
                return False
        elif instruction.scope_type == "task":
            if context.task_id not in instruction.applicable_task_ids:
                return False
        return True

    def _conditions_match(
        self, instruction: InstructionRecord, context: ApplicabilityContext
    ) -> bool:
        for condition in instruction.conditions:
            if not self._condition_matches(condition, context):
                return False
        return True

    @staticmethod
    def _condition_matches(
        condition: ApplicabilityCondition, context: ApplicabilityContext
    ) -> bool:
        actual = getattr(context, condition.field)
        expected = condition.value
        if condition.operator == "equals":
            return actual.casefold() == expected.casefold()
        return expected.casefold() in actual.casefold()

    def _set_validity(
        self,
        instruction_id: str,
        status: str,
        turn_index: int,
    ) -> InstructionRecord:
        if instruction_id not in self.records:
            raise KeyError(f"Unknown instruction: {instruction_id}")
        record = self.records[instruction_id].model_copy(
            update={"validity_status": status, "update_turn": turn_index}
        )
        self.records[instruction_id] = record
        return record
