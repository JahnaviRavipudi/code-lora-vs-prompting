from codetune.execution import run_program
from codetune.humaneval import Problem, build_program

PROBLEM = Problem(
    task_id="Demo/0",
    prompt='def add(a, b):\n    """Return a + b."""\n',
    entry_point="add",
    test="def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
)


def test_correct_completion_passes():
    assert run_program(build_program(PROBLEM, "    return a + b\n")).passed


def test_wrong_completion_fails_with_the_error():
    result = run_program(build_program(PROBLEM, "    return a - b\n"))
    assert not result.passed and result.status == "failed"
    assert "AssertionError" in result.detail


def test_syntax_error_fails():
    assert run_program(build_program(PROBLEM, "    return a +\n")).status == "failed"


def test_infinite_loop_times_out():
    result = run_program(build_program(PROBLEM, "    while True:\n        pass\n"), timeout=2)
    assert result.status == "timeout"


def test_programs_run_in_a_fresh_temporary_directory(tmp_path):
    program = "import os\nassert not os.path.exists('program_marker')\nopen('program_marker', 'w').close()\n"
    assert run_program(program).passed
    assert run_program(program).passed  # the file from the first run is gone
