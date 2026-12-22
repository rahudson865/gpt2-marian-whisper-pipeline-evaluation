"""Optional new inference runs using the original model families.

The default offline audit does not need any of these models.
"""
import argparse
import json
from pathlib import Path
import shutil
from metrics import generation_stats, edit_metrics

GPT2 = "openai-community/gpt2-medium"
PROMPT = "The black cat ran up the marble stairs of the palace."
IDIOM = "You are barking up the wrong tree"
CONTROL = "This is an example of text to speech in Google Colab."


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("generation","translation","chain"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--samples",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.samples<1:
        p.error("--samples must be positive")
    if args.task=="chain" and not shutil.which("ffmpeg"):
        p.error("The optional chain requires FFmpeg on PATH. Use a compatible runtime.")
    out=args.output or Path("runs")/args.task
    if out.exists() and any(out.iterdir()):
        p.error("Choose an unused --output directory.")
    out.mkdir(parents=True,exist_ok=True)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, MarianMTModel, MarianTokenizer
    if args.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available.")
    translators={}
    generator=None

    def generate(prompt,temperature=0.8,seed=42,max_new_tokens=70):
        nonlocal generator
        if generator is None:
            tokenizer=AutoTokenizer.from_pretrained(GPT2)
            model=AutoModelForCausalLM.from_pretrained(GPT2).to(args.device).eval()
            generator=(tokenizer,model)
        tokenizer,model=generator
        torch.manual_seed(seed)
        inputs=tokenizer(prompt,return_tensors="pt").to(args.device)
        with torch.inference_mode():
            seq=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=True,
                               temperature=temperature,pad_token_id=tokenizer.eos_token_id)
        fragment=tokenizer.decode(seq[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        return fragment

    def translate(text,source,target):
        name=f"Helsinki-NLP/opus-mt-{source}-{target}"
        if name not in translators:
            tokenizer=MarianTokenizer.from_pretrained(name)
            model=MarianMTModel.from_pretrained(name).to(args.device).eval()
            translators[name]=(tokenizer,model)
        tokenizer,model=translators[name]
        inputs=tokenizer(text,return_tensors="pt",padding=True,truncation=True).to(args.device)
        with torch.inference_mode():
            output=model.generate(**inputs,max_new_tokens=256)
        return tokenizer.decode(output[0],skip_special_tokens=True)

    result={"task":args.task,"seed":args.seed,"device":args.device,
            "torch_version":torch.__version__,"transformers_version":transformers.__version__,
            "source":"New optional model inference; distinct from archived results"}
    if args.task=="generation":
        rows=[]
        for temp in (0.3,0.8,1.2):
            for i in range(args.samples):
                text=generate(PROMPT,temp,args.seed+i)
                rows.append({"temperature":temp,"sample":i+1,"prompt":PROMPT,
                             "continuation":text,**generation_stats(text)})
        result["generation_samples"]=rows
    elif args.task=="translation":
        rows=[]
        for language in ("fr","de","es"):
            translated=translate(IDIOM,"en",language)
            returned=translate(translated,language,"en")
            rows.append({"language":language,"source":IDIOM,"translation":translated,
                         "back_translation":returned,"lexical_metrics":edit_metrics(IDIOM,returned)})
        result["round_trips"]=rows
    else:
        from gtts import gTTS
        import whisper
        audio_model=whisper.load_model("base",device=args.device)
        def synthesize_and_transcribe(text,name):
            # gTTS sends text to an external service; only controlled example text.
            path=out/name
            gTTS(text=text,lang="en").save(str(path))
            return audio_model.transcribe(str(path),language="en",fp16=args.device=="cuda")["text"].strip()
        prompt="The history of the printing press begins"
        generated=prompt+generate(prompt,0.8,args.seed,50)
        french=translate(generated,"en","fr")
        returned=translate(french,"fr","en")
        transcript=synthesize_and_transcribe(returned,"chain.mp3")
        control=synthesize_and_transcribe(CONTROL,"control.mp3")
        result["speech_control"]={"source":CONTROL,"transcription":control,
                                  "metrics":edit_metrics(CONTROL,control)}
        result["end_to_end"]={"prompt":prompt,"generated_text":generated,"french":french,
                              "back_translation":returned,"transcription":transcript,
                              "translation_edits":edit_metrics(generated,returned),
                              "speech_stage_edits":edit_metrics(returned,transcript),
                              "combined_edits":edit_metrics(generated,transcript),
                              "warning":"Generated prose is unverified and may contain fabricated facts."}
    (out/"live_results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("Optional inference outputs saved to",out.resolve())


if __name__=="__main__":
    run()
