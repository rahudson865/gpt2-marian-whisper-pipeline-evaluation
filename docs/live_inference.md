# Optional live inference

The standard audit uses only archived data. It does not need PyTorch, Transformers, a GPU, or FFmpeg.

## Live generation

Install `requirements-live.txt`, then run `python run_live.py generation`. GPT-2 Medium downloads its weights on first use. The default mode uses CPU to avoid assuming a particular GPU. A compatible CUDA runtime may be selected with `--device cuda`.

## Translation

Run `python run_live.py translation`. The model cache holds bilingual MarianMT models for all three language pairs. This can use substantially more disk space and memory than the offline audit.

## Full audio chain

Install `requirements-audio.txt`, and ensure the FFmpeg executable is on PATH. Confirm it using `ffmpeg -version`. If local installation is not compatible, use a suitable Colab runtime rather than changing a working project environment.

Running `python run_live.py chain` downloads the requisite generation, translation, and Whisper models, uses the network-dependent gTTS service, and saves audio files plus intermediate text stages.

New runs are stored in `runs/` by default, which is excluded from Git. To rerun any task, choose a distinct directory with `--output`. Optional inference has not been executed in this packaging environment, so API, model availability, hardware, and dependency compatibility should be checked at runtime.
