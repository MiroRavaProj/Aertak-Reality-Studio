"""pytest -p tests.again --again=N: the alignment tests run N times over, after everything else that was asked for,
in one process (#151: they fail inside the whole suite and pass alone)."""


def pytest_addoption(parser):
    parser.addoption("--again", type=int, default=5)


def pytest_collection_modifyitems(config, items):
    again = [item for item in items if item.path.name.startswith(("test_sfm_", "test_set_"))]
    rest = [item for item in items if item not in again]
    items[:] = rest + again * config.getoption("--again")
