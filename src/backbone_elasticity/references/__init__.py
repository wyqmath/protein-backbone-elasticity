"""CPU reference methods; published data and native runtime are explicit opt-ins."""
from importlib import import_module

__all__ = ["fb5", "torus", "lifson_roig", "runtime", "evaluation"]


def __getattr__(name):
    if name in __all__:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(name)
