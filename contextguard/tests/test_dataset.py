from contextguard.dataset.generator import generate_dataset
from contextguard.dataset.validation import validate_scenarios, validate_split_separation


def test_default_datasets_have_expected_sizes_and_balanced_categories():
    benchmark = generate_dataset(dataset_name="benchmark", seed=42, scenario_count=100)
    development = generate_dataset(dataset_name="development", seed=2027, scenario_count=20)

    assert len(benchmark.scenarios) == 100
    assert len(development.scenarios) == 20
    assert not validate_scenarios(benchmark.scenarios, expected_count=100)
    assert not validate_scenarios(development.scenarios, expected_count=20)
    assert not validate_split_separation(development.scenarios, benchmark.scenarios)


def test_dataset_generation_is_deterministic_for_a_fixed_seed():
    first = generate_dataset(dataset_name="development", seed=2027, scenario_count=10)
    second = generate_dataset(dataset_name="development", seed=2027, scenario_count=10)
    assert [case.model_dump(mode="json") for case in first.scenarios] == [
        case.model_dump(mode="json") for case in second.scenarios
    ]


def test_benchmark_labels_are_separate_from_conversation_events():
    dataset = generate_dataset(dataset_name="development", seed=2027, scenario_count=10)
    scenario = dataset.scenarios[0]
    probe = scenario.probes[0]

    assert not hasattr(scenario.events[0], "expected_answer_values")
    assert probe.expected_answer_values
    assert all(value not in probe.current_query for value in probe.expected_answer_values)


def test_every_probe_uses_only_events_that_precede_it():
    dataset = generate_dataset(dataset_name="benchmark", seed=42, scenario_count=10)
    for scenario in dataset.scenarios:
        for probe in scenario.probes:
            assert 0 <= probe.event_count_before_probe <= len(scenario.events)
            assert scenario.events == sorted(scenario.events, key=lambda event: event.timestamp)
