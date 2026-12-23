"""Model download specifications."""
MODELS = {'alvanlii': [('alvanlii/whisper-small-cantonese', 'alvanlii-whisper-small-cantonese', 'weights.npz')]}


def install(base, directory, key, call, model_status, backup_path):
    from .common import install_weights
    from pathlib import Path
    install_weights(base, directory, MODELS[key], call, model_status, backup_path,
                    extra_download=('--include', 'ggml-model.bin'),
                    convert=Path(__file__).with_name('convert_alvan.py'),
                    cleanup=('ggml-model.bin',))
