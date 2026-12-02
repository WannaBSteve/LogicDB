from logicdb.evolution.realization import (
    SELECTIVE_PRIVATE_COPY,
    TRANSACTIONAL_INCREMENTAL_TARGET,
    TRANSACTIONAL_TARGET,
    PrivateRealizationCapabilities,
    PrivateRealizationRequest,
    choose_private_realization,
    duckdb_private_realization_capabilities,
)


def test_duckdb_uses_zero_copy_transaction_for_one_index() -> None:
    plan = choose_private_realization(
        duckdb_private_realization_capabilities("1.4.4"),
        PrivateRealizationRequest.from_families(["index"]),
    )
    assert plan.strategy == TRANSACTIONAL_TARGET
    assert plan.zero_extra_relation_copy is True
    assert plan.real_measurement is True
    assert (
        plan.measurement_protocol
        == "prestage_reference_poststage_candidate"
    )


def test_duckdb_uses_incremental_transaction_for_catalog_target() -> None:
    plan = choose_private_realization(
        duckdb_private_realization_capabilities("1.4.4"),
        PrivateRealizationRequest.from_families(
            ["reusable_computation", "index", "index"]
        ),
    )
    assert plan.strategy == TRANSACTIONAL_INCREMENTAL_TARGET
    assert plan.zero_extra_relation_copy is True
    assert (
        duckdb_private_realization_capabilities("1.4.4")
        .uncommitted_physical_index_leaks_across_connections
        is True
    )


def test_external_layout_uses_selective_private_incarnation() -> None:
    plan = choose_private_realization(
        duckdb_private_realization_capabilities("1.4.4"),
        PrivateRealizationRequest.from_families(
            ["layout", "index"], external_state=True
        ),
    )
    assert plan.strategy == SELECTIVE_PRIVATE_COPY
    assert plan.zero_extra_relation_copy is False
    assert plan.reason == "external_state_requires_private_incarnation"


def test_backend_without_private_ddl_uses_fallback() -> None:
    capabilities = PrivateRealizationCapabilities(
        backend="minimal",
        version="1",
        private_transactional_ddl=False,
        in_transaction_drop=False,
        durable_transactional_catalog=False,
    )
    plan = choose_private_realization(
        capabilities,
        PrivateRealizationRequest.from_families(["index", "reusable_computation"]),
    )
    assert plan.strategy == SELECTIVE_PRIVATE_COPY
    assert plan.reason == "backend_lacks_private_transactional_ddl"


def test_unverified_older_duckdb_version_is_conservative() -> None:
    plan = choose_private_realization(
        duckdb_private_realization_capabilities("0.10.3"),
        PrivateRealizationRequest.from_families(["index"]),
    )
    assert plan.strategy == SELECTIVE_PRIVATE_COPY
