def pytest_configure(config):
    explicit = config.option.markexpr or config.option.keyword or "-m" in config.invocation_params.args
    if not explicit and not any("::" in arg for arg in config.args):
        config.option.markexpr = "not server"
