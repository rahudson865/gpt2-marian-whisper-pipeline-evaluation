"""Evaluate archived text outputs without loading any AI model."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from metrics import edit_metrics,generation_stats

ROOT=Path(__file__).resolve().parent


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pipeline_chart(path):
    fig,ax=plt.subplots(figsize=(11,3.7))
    ax.set_xlim(0,11);ax.set_ylim(0,3.7);ax.axis("off")
    nodes=[("GPT-2","Generate"),("MarianMT","EN → FR"),("MarianMT","FR → EN"),("gTTS","Text → MP3"),("Whisper","MP3 → text")]
    for i,(header,sub) in enumerate(nodes):
        x=.25+2.1*i
        ax.add_patch(FancyBboxPatch((x,1.2),1.79,1.38,boxstyle="round,pad=0.08",
                    facecolor="#e7edf3" if i%2==0 else "#f0e3e8",edgecolor="#9aaabc",linewidth=1))
        ax.text(x+.895,2.08,header,ha="center",fontsize=12,fontweight="bold",color="#183750")
        ax.text(x+.895,1.62,sub,ha="center",fontsize=10,color="#3d5569")
        if i<4:
            ax.annotate("",xy=(x+2.10,1.89),xytext=(x+1.84,1.89),arrowprops={"arrowstyle":"->","color":"#6d7f91"})
    ax.text(.23,3.3,"End-to-end generative AI pipeline",fontsize=17,fontweight="bold",color="#183750")
    ax.text(.23,.57,"Evaluation: compare generated English with final transcription; intermediate outputs were not archived.",fontsize=10,color="#42586c")
    fig.tight_layout()
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=Path,default=ROOT/"data/recorded_experiments.json")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--figures",type=Path,default=ROOT/"figures")
    args=parser.parse_args()
    records=json.loads(args.records.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True,exist_ok=True)
    args.figures.mkdir(parents=True,exist_ok=True)
    comparisons=[]
    for row in records["round_trips"]:
        comparisons.append({"experiment":"translation_round_trip","label":row["language"].upper(),
                            **edit_metrics(row["source"],row["back_translation"])})
    if "speech_control" in records:
        c=records["speech_control"]
        comparisons.append({"experiment":"speech_control","label":"Speech control",
                            **edit_metrics(c["source"],c["transcription"])})
    if "end_to_end" in records:
        c=records["end_to_end"]
        comparisons.append({"experiment":"full_pipeline","label":"Full pipeline",
                            **edit_metrics(c["generated_text"],c["transcription"])})
    write_csv(args.output/"lexical_comparison.csv",comparisons)
    stats=[{"id":r["id"],"temperature":r["temperature"],**generation_stats(r["continuation"])}
           for r in records["generation_samples"]]
    write_csv(args.output/"generation_statistics.csv",stats)
    (args.output/"audit_summary.json").write_text(json.dumps(
        {"source":records["source"],"comparisons":comparisons,"generation_stats":stats},indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8.8,4.7))
    pairs=[r for r in comparisons if r["normalized_word_edit_rate"] is not None]
    bars=ax.barh([r["label"] for r in pairs],[100*r["normalized_word_edit_rate"] for r in pairs],
                 color=["#244c72" if r["experiment"]=="translation_round_trip" else "#893954" for r in pairs])
    ax.bar_label(bars,labels=[f"{r['edit_distance']} edits / {r['reference_words']} words" for r in pairs],padding=4)
    ax.invert_yaxis()
    ax.set(xlabel="Normalized word edit rate (%)",title="Lexical changes across recorded experiments")
    ax.set_xlim(0,max(35,max(100*r["normalized_word_edit_rate"] for r in pairs)*1.55))
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.figures/"lexical_changes.png",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,4.4))
    colors=["#244c72","#668b9b","#893954"]
    labels=[r["id"].replace("_"," ").title()+f" (T={r['temperature']})" for r in stats]
    bars=ax.barh(labels,[100*r["type_token_ratio"] for r in stats],color=[colors[i%3] for i in range(len(stats))])
    ax.bar_label(bars,labels=[f"{r['unique_words']}/{r['word_count']} unique" for r in stats],padding=4)
    ax.set(xlabel="Unique word share (%)",title="Lexical diversity of generated continuations")
    ax.set_xlim(0,115);ax.invert_yaxis();ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.figures/"generation_diversity.png",dpi=180)
    plt.close(fig)
    pipeline_chart(args.figures/"pipeline.png")
    for r in comparisons:print(r["label"],r["edit_distance"],r["normalized_word_edit_rate"])
    print("Audit outputs saved to",args.output.resolve())


if __name__=="__main__":
    main()
