import pytest

from logicdb.evaluation import VARIANTS, cooptimization_variant


def test_variants_have_distinct_executable_semantics() -> None:
    assert set(VARIANTS) == {
        "without-both",
        "without-evolution",
        "without-serving",
        "without-coupling",
        "without-evolution-to-serving",
        "without-serving-to-evolution",
        "logicdb",
    }
    assert VARIANTS["without-both"].flags == (False, False, False, False)
    assert VARIANTS["without-evolution"].flags == (True, False, False, False)
    assert VARIANTS["without-serving"].flags == (False, True, False, True)
    assert VARIANTS["without-coupling"].flags == (True, True, False, False)
    assert VARIANTS["without-evolution-to-serving"].flags == (True, True, True, False)
    assert VARIANTS["without-serving-to-evolution"].flags == (True, True, False, True)
    assert VARIANTS["logicdb"].flags == (True, True, True, True)


def test_variant_lookup_rejects_unknown_names() -> None:
    assert cooptimization_variant("logicdb") is VARIANTS["logicdb"]
    with pytest.raises(ValueError, match="unknown co-optimization variant"):
        cooptimization_variant("unknown")
