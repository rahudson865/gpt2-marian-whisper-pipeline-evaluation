# Model card — multi-model text and speech workflow

**Author:** Reese (Reezy) Hudson

## Models

- GPT-2 Medium: autoregressive English text continuation.
- Helsinki-NLP MarianMT: bilingual translation models for English/French, English/German, and English/Spanish.
- gTTS: text-to-speech service wrapper, producing MP3.
- Whisper Base: automatic speech recognition.

No model was trained or fine-tuned by the new repository workflow. It evaluates recorded classroom outputs and supports optional live inference.

## Intended use

Educational study of transformations and error propagation across generative AI components. Potential applications include prototyping content workflows, translation, and accessibility, but any substantive content requires independent review.

## Evaluation data and limitations

The archive includes three language round trips, three printed generated continuations from temperature 0.8, one speech control, and one complete pipeline comparison. It is a small illustrative dataset rather than a validated benchmark. The exact word-edit metrics quantify surface changes and do not measure semantic agreement, creativity, safety, or factual accuracy.

The original final pipeline does not preserve intermediate translations, so errors cannot be isolated to one model. The optional live chain records those missing stages separately. New results may vary because of sampling, model versions, device, and speech service changes.

## Risks

Generated text can contain inaccurate or misleading information, and language translation can alter meaning. The archived historical narrative is not a source about printing history. gTTS relies on an external service; private or proprietary text should not be submitted. The pipeline is not intended for high-stakes decisions.
