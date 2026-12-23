"""Model download specifications."""
MODELS = {
    'qwen': [('mlx-community/Qwen3-ASR-1.7B-4bit', 'Qwen3-ASR-1.7B-4bit', 'model.safetensors'),
             ('Qwen/Qwen3-ForcedAligner-0.6B', 'Qwen3-ForcedAligner-0.6B', 'model.safetensors')],
    'aligner': [('Qwen/Qwen3-ForcedAligner-0.6B', 'Qwen3-ForcedAligner-0.6B', 'model.safetensors')],
}


def install(base, directory, key, call, model_status, backup_path):
    from .common import install_weights
    install_weights(base, directory, MODELS[key], call, model_status, backup_path)
