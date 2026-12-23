"""Model download specifications."""
MODELS = {'whisper': [('mlx-community/whisper-large-v3-turbo-q4', 'whisper-large-v3-turbo-q4', 'weights.npz')]}


def install(base, directory, key, call, model_status, backup_path):
    from .common import install_weights
    install_weights(base, directory, MODELS[key], call, model_status, backup_path)
