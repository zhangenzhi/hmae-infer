from model.hvit import hvit_b, hvit_l, hvit_xl

_model_factory = {
    "hvit_b": hvit_b,
    "hvit_l": hvit_l,
    "hvit_xl": hvit_xl,
}


def create_model(model_type, **kwargs):
    if model_type not in _model_factory:
        available = ", ".join(_model_factory.keys())
        raise ValueError(f"Unsupported model type: {model_type}. Available: {available}")
    return _model_factory[model_type](**kwargs)
