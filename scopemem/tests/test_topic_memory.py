from __future__ import annotations

import pytest

from scopemem.models import MessageRecord
from scopemem.topic_memory import TopicMemory


def test_topic_creation_switch_and_return_preserve_relationships() -> None:
    memory = TopicMemory()
    scholarship = memory.create_topic("Scholarship applications", 0)
    essay = memory.create_task(scholarship.topic_id, "First email", 1)
    memory.add_message(
        MessageRecord(
            message_id="m1",
            role="user",
            content="Write to the scholarship committee.",
            turn_index=1,
            topic_id=scholarship.topic_id,
            task_id=essay.task_id,
        )
    )

    code = memory.create_topic("Software development", 2)
    memory.activate_topic(code.topic_id, 2)
    code_task = memory.create_task(code.topic_id, "Debug parser", 3)
    memory.activate_topic(scholarship.topic_id, 4)
    memory.activate_task(essay.task_id, 5)

    assert memory.current_topic_id == scholarship.topic_id
    assert memory.current_task_id == essay.task_id
    assert memory.tasks[code_task.task_id].status == "interrupted"
    assert memory.messages_for_topic(scholarship.topic_id)[0].message_id == "m1"


def test_new_task_interrupts_previous_task_in_same_topic() -> None:
    memory = TopicMemory()
    topic = memory.create_topic("Academic writing", 0)
    first = memory.create_task(topic.topic_id, "Paper outline", 1)

    second = memory.create_task(topic.topic_id, "Literature summary", 2)

    assert memory.tasks[first.task_id].status == "interrupted"
    assert memory.tasks[second.task_id].status == "active"
    assert memory.topics[topic.topic_id].related_task_ids == [first.task_id, second.task_id]


def test_completed_task_cannot_be_resumed() -> None:
    memory = TopicMemory()
    topic = memory.create_topic("Travel planning", 0)
    task = memory.create_task(topic.topic_id, "Weekend itinerary", 1)
    memory.complete_task(task.task_id, 2)

    with pytest.raises(ValueError, match="Completed task"):
        memory.activate_task(task.task_id, 3)


def test_duplicate_message_id_is_rejected() -> None:
    memory = TopicMemory()
    topic = memory.create_topic("Cooking", 0)
    message = MessageRecord(
        message_id="m1", role="user", content="Make soup.", turn_index=1, topic_id=topic.topic_id
    )
    memory.add_message(message)

    with pytest.raises(ValueError, match="already exists"):
        memory.add_message(message)
