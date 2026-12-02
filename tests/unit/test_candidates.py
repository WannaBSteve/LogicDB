from logicdb.evolution.candidates import ModelCandidateAdvisor
from logicdb.evolution.workload import DataAccessFootprint
from logicdb.openops import ActionFamily


class CandidateModel:
    def generate(self, task, payload):
        return {
            "candidates": [
                {
                    "id": "valid",
                    "operation": "build_index",
                    "target": "orders",
                    "arguments": {
                        "name": "orders_idx",
                        "table": "orders",
                        "columns": ["id"],
                    },
                    "supporting_units": ["u1"],
                },
                {
                    "id": "wrong-family",
                    "operation": "create_artifact",
                    "arguments": {"name": "x", "sql": "SELECT 1"},
                    "supporting_units": ["u1"],
                },
                {
                    "id": "unknown-support",
                    "operation": "build_index",
                    "arguments": {
                        "name": "other_idx",
                        "table": "orders",
                        "columns": ["id"],
                    },
                    "supporting_units": ["missing"],
                },
            ]
        }


def test_model_advisor_keeps_only_family_operations_with_observed_support() -> None:
    advisor = ModelCandidateAdvisor(ActionFamily.INDEX, CandidateModel(), {})
    footprint = DataAccessFootprint(
        unit_id="u1",
        request_key="q1",
        database="db",
        execution_mode="sql",
        accesses=(),
        operation_shape=("read",),
        result_grain="row",
    )

    candidates = advisor.propose((footprint,))

    assert [candidate.action_id for candidate in candidates] == ["valid"]
