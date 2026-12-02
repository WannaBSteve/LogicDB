from logicdb.openops import (
    ActionFamily,
    OperationContract,
    OperationMode,
    default_registry,
)


def test_registry_projects_typed_contracts_by_role_and_capability() -> None:
    registry = default_registry()

    serving = registry.project(OperationMode.SERVE, {"schema", "query"})
    evolution = registry.project(
        OperationMode.EVOLVE,
        {"private_realization", "layout", "index", "reusable_computation"},
    )

    assert serving.operation_names() == ["execute", "inspect", "schema_link", "validate"]
    assert evolution.operation_names() == [
        "build_index",
        "create_artifact",
        "drop_artifact",
        "drop_index",
        "ingest",
        "reorganize_layout",
    ]
    assert serving.contracts["execute"].validate_arguments({"sql": "SELECT 1"}) == ()
    assert serving.contracts["execute"].validate_arguments({}) == ("one_of:program,sql",)
    assert serving.contracts["execute"].validate_arguments(
        {"program": {"operation": "query", "sql": "SELECT 1"}},
        serving.capabilities,
    ) == ("capability:program:program",)
    execute_schema = next(
        item for item in serving.model_schema() if item["operation"] == "execute"
    )
    assert "program" not in execute_schema["arguments"]


def test_registry_accepts_additional_backend_contracts_without_changing_defaults() -> None:
    custom = OperationContract(
        operation="sample_rows",
        family=ActionFamily.MANIPULATION,
        modes=frozenset({OperationMode.SERVE}),
        required_capabilities=frozenset({"sampling"}),
        argument_schema={"table": "str", "limit": "int"},
        required_arguments=frozenset({"table", "limit"}),
        scope_schema={"read": ("table",)},
        observation_schema={"columns": "list[str]", "rows": "list"},
        effect="read_sample",
        guard="bounded_result",
    )
    base = default_registry()
    extended = base.extend((custom,))

    assert "sample_rows" not in base.project(
        OperationMode.SERVE, {"schema", "query", "sampling"}
    ).contracts
    surface = extended.project(
        OperationMode.SERVE, {"schema", "query", "sampling"}
    )
    assert "sample_rows" in surface.contracts
    assert custom.validate_arguments({"table": "orders", "limit": 20}) == ()
    assert custom.project_scope({"table": "orders", "limit": 20}) == {
        "read": ("orders",)
    }
    schema = {item["operation"]: item for item in surface.model_schema()}
    assert schema["sample_rows"]["effect"] == "read_sample"
    assert schema["sample_rows"]["guard"] == "bounded_result"
