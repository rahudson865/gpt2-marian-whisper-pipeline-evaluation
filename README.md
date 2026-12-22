# GPT-2, MarianMT & Whisper — Generative AI Pipeline Evaluation

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, Hugging Face Transformers, GPT-2, MarianMT, gTTS, Whisper, Matplotlib

## Project overview

This project investigates how information changes as it moves through a sequence of generative AI models. The original experiment combines text generation, bidirectional machine translation, text-to-speech conversion, and automatic speech recognition. The analysis examines how differences in model output accumulate across tasks and how individual components can introduce changes in wording, structure, and meaning.

The original experiment was completed as undergraduate Applied AI coursework at the University of Tennessee, Knoxville. This repository preserves recorded outputs from the classroom notebook and adds a reproducible lexical audit, machine-readable comparisons, and optional live inference workflows.

## Model pipeline

![End-to-end generative AI pipeline](figures/pipeline.png)

| Component | Model or tool | Task |
|---|---|---|
| Text generation | GPT-2 Medium | Generate a continuation from an English prompt |
| Machine translation | Helsinki-NLP MarianMT | Translate English into French, German, or Spanish, then back into English |
| Speech synthesis | gTTS | Convert English text to MP3 audio |
| Speech recognition | Whisper Base | Transcribe synthetic audio into English |

The original notebook imported a diffusion pipeline but did not perform a saved image-generation experiment. This repository focuses on the text and audio experiments actually recorded.

## Data

Rather than using a large external dataset, the experiment uses a small collection of controlled prompts, generated text continuations, translation outputs, and transcriptions. The saved results are extracted from the original notebook and provided in `data/recorded_experiments.json`. The original synthetic speech-control recording is included in `data/recorded_speech_control.mp3`.

The generated historical passage is model-generated, unverified prose and must not be treated as a factual description of the printing press. The notebook contains no historical verification.

## Methodology

1. Inspect GPT-2 tokenization on a simple English sentence.
2. Generate multiple continuations from the same initial text.
3. Translate a fixed English idiom into three languages and then back into English.
4. Convert a controlled sentence to speech and transcribe it using Whisper.
5. Pass generated text through English–French translation, French–English translation, speech synthesis, and transcription.
6. Audit the recorded outputs using word-level edit distance, lexical diversity, and repeated bigram occurrences.

Word-level comparisons normalize case and punctuation, and explicitly normalize “you're” to “you are” for the controlled idiom. The edit rate is the minimum number of word insertions, deletions, and substitutions divided by the normalized reference word count. This measures surface-form changes, not semantic equivalence or factual accuracy.

## Recorded results

### Text generation

The original notebook generated three displayed continuations from the same prompt using a temperature of 0.8. The lexical audit removes the shared prompt before measuring unique word share and repeated two-word sequences.

![Lexical diversity of the archived generated continuations](figures/generation_diversity.png)

The original code also called the generator at temperatures 0.3 and 1.2. However, those generated outputs were not printed in the archived notebook. Their qualitative discussion remains available, but the repository does not invent numeric differences between temperature settings. Optional new inference can generate and save comparable samples at all three temperatures.

### Machine translation and transcription

The round-trip translation task used the idiom “You are barking up the wrong tree” in three language pairs. Results were evaluated against the initial English text.

| Experiment | Word edits | Reference words | Normalized edit rate |
|---|---:|---:|---:|
| English → French → English | 3 | 7 | 42.86% |
| English → German → English | 0 | 7 | 0.00% |
| English → Spanish → English | 1 | 7 | 14.29% |
| Speech synthesis → transcription control | 0 | 11 | 0.00% |
| Full generation → translation → speech pipeline | 17 | 53 | 32.08% |

![Observed word-level changes in archived outputs](figures/lexical_changes.png)

The French round trip omitted or altered several words, while the German round trip returned the original idiom under the stated contraction normalization. The Spanish round trip omitted “up.” These are individual examples, not statistically supported comparisons of translation quality across languages.

The speech control returned the original sentence exactly under normalization. The full pipeline, however, showed 17 minimum word edits compared with the generated English passage. Its French and back-translated intermediate texts were not saved, so those edits cannot be attributed separately to translation, synthesis, or speech recognition. They also do not constitute an isolated Whisper word error rate.

## Reproducible offline audit

The standard workflow requires no model downloads, GPU, API key, or network connection after dependency installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py
python -m unittest discover -s tests
```

The audit produces:

- `results/lexical_comparison.csv`: word edits, counts, and normalized edit rates.
- `results/generation_statistics.csv`: continuation length, unique words, and repeated bigrams.
- `results/audit_summary.json`: complete numerical summary.
- `figures/`: three regenerated charts and pipeline diagrams.

Eight unit tests verify text normalization, edit-distance calculations, repeated-bigram counts, and empty-input behavior.

## Optional model inference

The recorded-results audit is sufficient to reproduce the quantitative analysis. If suitable hardware and dependencies are available, new model inference runs can be performed separately.

```bash
python -m pip install -r requirements-live.txt
python run_live.py generation
```

This downloads GPT-2 Medium and generates three new continuations at each temperature (0.3, 0.8, and 1.2). The same seed schedule is used for the three temperature settings. Use `--samples 1` for a shorter test.

```bash
python run_live.py translation
```

This downloads six language-direction translation models. These downloads are much larger than the offline audit and may take considerable time. They do not require model training.

To run the full text-to-speech and transcription chain, install the optional audio requirements and make FFmpeg available on your system or use a compatible cloud notebook:

```bash
python -m pip install -r requirements-audio.txt
python run_live.py chain
```

The audio workflow uses gTTS, which sends controlled sample text to an external service. Do not use sensitive, confidential, or employer text. New runs save results in local `runs/` directories excluded from Git. The new chain also saves intermediate translations, allowing future analysis of translation-stage and speech-stage edits separately.

See [optional execution details](docs/live_inference.md). The live inference commands have not been executed as part of this packaging workflow, and their results should not be conflated with original recorded data.

## Applications and limitations

Multi-model systems can support text transformation, multilingual communications, accessibility, and document workflows. However, combining models introduces additional opportunities for information loss and unintended changes. An accurate transcription of generated text does not verify whether that text is factually correct.

This experiment uses a very small number of samples, does not include human semantic scoring, and does not establish comparative model accuracy. Lexical diversity can vary with response length, and surface text changes can preserve meaning. A more comprehensive evaluation would use broader representative samples, human review, intermediate outputs, and separate task-specific benchmarks.

## Repository structure

```text
.
├── data/
│   ├── recorded_experiments.json
│   └── recorded_speech_control.mp3
├── docs/
│   ├── data_dictionary.md
│   ├── live_inference.md
│   └── model_card.md
├── figures/
├── notebooks/original_generative_ai.ipynb
├── results/
├── tests/test_metrics.py
├── audit.py
├── metrics.py
├── run_live.py
└── requirements*.txt
```

Original coursework: Applied AI, University of Tennessee, Knoxville, Fall 2026. Some notebook materials were adapted from the NVIDIA and Dartmouth Generative AI Teaching Kit (CC BY-NC 4.0); the original attribution and course objectives are retained.

Model resources: [Hugging Face text generation documentation](https://huggingface.co/docs/transformers/llm_tutorial), [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium), [Helsinki-NLP](https://huggingface.co/Helsinki-NLP), and [OpenAI Whisper](https://github.com/openai/whisper).
