"""Smoke test: the package is correctly installed on a fresh machine."""

from importlib.metadata import entry_points


def test_command_is_installed_and_loads():
    (command,) = entry_points(group="console_scripts", name="mini-inference")

    main = command.load()

    assert callable(main)
