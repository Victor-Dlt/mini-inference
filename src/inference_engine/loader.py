from safetensors.torch import load_file

from inference_engine.config import load_config
from inference_engine.model import Model


def load_model(model_dir: str) -> Model:
    config = load_config(f"{model_dir}/config.json")
    model = Model(config)
    weights = load_file(f"{model_dir}/model.safetensors")
    weights = {i.removeprefix("model."): weights[i] for i in weights}
    model.load_state_dict(weights)
    return model
