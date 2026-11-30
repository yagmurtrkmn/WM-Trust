"""Benchmark evaluators. Imports are lazy so optional deps (e.g. tarski) are not required for gridworld/ithor."""

_LAZY_IMPORTS = {
    'GSM8KEvaluator': ('.gsm8k', 'GSM8KEvaluator'),
    'BWEvaluator': ('.blocksworld', 'BWEvaluator'),
    'ProntoQAEvaluatorFinal': ('.prontoqa', 'ProntoQAEvaluatorFinal'),
    'AQuAEvaluator': ('.aqua', 'AQuAEvaluator'),
    'data_reader': ('.aqua', 'data_reader'),
    'GWEvaluator': ('.gridworld', 'GWEvaluator'),
    'ITHOREvaluator': ('.ithor', 'ITHOREvaluator'),
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module_name, attr_name = _LAZY_IMPORTS[name]
    from importlib import import_module
    module = import_module(module_name, __name__)
    return getattr(module, attr_name)
