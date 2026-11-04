"""A count in a reason reads as a person writes it, not as "machine(s)"."""

from daemon.utils.plural import counted, listed


def test_one_is_singular_and_every_other_count_is_plural() -> None:
    assert counted(1, "machine") == "1 machine"
    assert counted(2, "Tier 1 machine") == "2 Tier 1 machines"
    assert counted(0, "group") == "0 groups"


def test_a_list_names_its_noun_once() -> None:
    assert listed("group", [1]) == "group 1"
    assert listed("group", [0, 2]) == "groups 0, 2"
    assert listed("stage", ["lab-a"]) == "stage lab-a"
