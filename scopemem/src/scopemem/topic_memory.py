"""Dictionary-backed topic and task records for a single conversation."""

from __future__ import annotations

import re

from scopemem.models import MessageRecord, TaskRecord, TopicRecord


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "topic"


class TopicMemory:
    """Track messages, topics, tasks, and the currently active work item."""

    def __init__(self) -> None:
        self.topics: dict[str, TopicRecord] = {}
        self.tasks: dict[str, TaskRecord] = {}
        self.messages: dict[str, MessageRecord] = {}
        self.current_topic_id: str | None = None
        self.current_task_id: str | None = None

    def create_topic(
        self,
        name: str,
        turn_index: int,
        *,
        description: str = "",
        parent_topic_id: str | None = None,
        topic_id: str | None = None,
    ) -> TopicRecord:
        if parent_topic_id is not None and parent_topic_id not in self.topics:
            raise KeyError(f"Unknown parent topic: {parent_topic_id}")
        base_id = topic_id or _slug(name)
        resolved_id = base_id
        suffix = 2
        while resolved_id in self.topics:
            resolved_id = f"{base_id}-{suffix}"
            suffix += 1
        record = TopicRecord(
            topic_id=resolved_id,
            name=name.strip(),
            description=description.strip(),
            parent_topic_id=parent_topic_id,
            creation_turn=turn_index,
            last_active_turn=turn_index,
        )
        self.topics[resolved_id] = record
        return record

    def create_task(
        self,
        topic_id: str,
        name: str,
        turn_index: int,
        *,
        description: str = "",
        task_id: str | None = None,
    ) -> TaskRecord:
        if topic_id not in self.topics:
            raise KeyError(f"Unknown topic: {topic_id}")
        if self.current_task_id in self.tasks:
            previous = self.tasks[self.current_task_id]
            if previous.status == "active":
                self.tasks[previous.task_id] = previous.model_copy(
                    update={"status": "interrupted", "last_active_turn": turn_index}
                )
        base_id = task_id or f"{topic_id}-{_slug(name)}"
        resolved_id = base_id
        suffix = 2
        while resolved_id in self.tasks:
            resolved_id = f"{base_id}-{suffix}"
            suffix += 1
        task = TaskRecord(
            task_id=resolved_id,
            topic_id=topic_id,
            name=name.strip(),
            description=description.strip(),
            creation_turn=turn_index,
            last_active_turn=turn_index,
        )
        self.tasks[resolved_id] = task
        topic = self.topics[topic_id]
        self.topics[topic_id] = topic.model_copy(
            update={
                "related_task_ids": [*topic.related_task_ids, resolved_id],
                "last_active_turn": turn_index,
            }
        )
        self.current_topic_id = topic_id
        self.current_task_id = resolved_id
        return task

    def activate_topic(self, topic_id: str, turn_index: int) -> TopicRecord:
        if topic_id not in self.topics:
            raise KeyError(f"Unknown topic: {topic_id}")
        if self.current_topic_id != topic_id:
            self._interrupt_current_task(turn_index)
            self.current_task_id = None
        self.current_topic_id = topic_id
        topic = self.topics[topic_id].model_copy(update={"last_active_turn": turn_index})
        self.topics[topic_id] = topic
        return topic

    def activate_task(self, task_id: str, turn_index: int) -> TaskRecord:
        if task_id not in self.tasks:
            raise KeyError(f"Unknown task: {task_id}")
        task = self.tasks[task_id]
        if task.status == "completed":
            raise ValueError(f"Completed task cannot be resumed: {task_id}")
        if self.current_task_id != task_id:
            self._interrupt_current_task(turn_index)
        self.current_topic_id = task.topic_id
        self.current_task_id = task_id
        task = task.model_copy(update={"status": "active", "last_active_turn": turn_index})
        self.tasks[task_id] = task
        self.topics[task.topic_id] = self.topics[task.topic_id].model_copy(
            update={"last_active_turn": turn_index}
        )
        return task

    def complete_task(self, task_id: str, turn_index: int) -> TaskRecord:
        if task_id not in self.tasks:
            raise KeyError(f"Unknown task: {task_id}")
        task = self.tasks[task_id].model_copy(
            update={"status": "completed", "last_active_turn": turn_index}
        )
        self.tasks[task_id] = task
        if self.current_task_id == task_id:
            self.current_task_id = None
        return task

    def add_message(self, message: MessageRecord) -> None:
        if message.message_id in self.messages:
            raise ValueError(f"Message ID already exists: {message.message_id}")
        if message.topic_id is not None and message.topic_id not in self.topics:
            raise KeyError(f"Unknown topic on message: {message.topic_id}")
        if message.task_id is not None:
            if message.task_id not in self.tasks:
                raise KeyError(f"Unknown task on message: {message.task_id}")
            if message.topic_id != self.tasks[message.task_id].topic_id:
                raise ValueError("Message topic and task topic do not match.")
        self.messages[message.message_id] = message
        if message.topic_id is not None:
            topic = self.topics[message.topic_id]
            if message.message_id not in topic.related_message_ids:
                self.topics[message.topic_id] = topic.model_copy(
                    update={
                        "related_message_ids": [*topic.related_message_ids, message.message_id],
                        "last_active_turn": message.turn_index,
                    }
                )
        if message.task_id is not None:
            task = self.tasks[message.task_id]
            if message.message_id not in task.related_message_ids:
                self.tasks[message.task_id] = task.model_copy(
                    update={
                        "related_message_ids": [*task.related_message_ids, message.message_id],
                        "last_active_turn": message.turn_index,
                    }
                )

    def messages_for_topic(self, topic_id: str) -> list[MessageRecord]:
        if topic_id not in self.topics:
            raise KeyError(f"Unknown topic: {topic_id}")
        return [self.messages[mid] for mid in self.topics[topic_id].related_message_ids]

    def _interrupt_current_task(self, turn_index: int) -> None:
        if self.current_task_id is None:
            return
        task = self.tasks.get(self.current_task_id)
        if task is not None and task.status == "active":
            self.tasks[task.task_id] = task.model_copy(
                update={"status": "interrupted", "last_active_turn": turn_index}
            )
