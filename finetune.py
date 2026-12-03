"""Fine-tuning LoRA avec Unsloth, puis import du résultat dans Ollama.

Lancé par app.py dans un processus séparé (nécessite un GPU NVIDIA + CUDA).
Étapes : entraînement LoRA -> export GGUF (q4_k_m) -> `ollama create`.
"""
import argparse
import glob
import json
import os
import subprocess
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="JSONL {'messages': [...]}")
    ap.add_argument("--base-model", required=True, help="Modèle Hugging Face")
    ap.add_argument("--output", required=True, help="Dossier de sortie")
    ap.add_argument("--ollama-name", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    return ap.parse_args()


def find_gguf(output):
    candidates = glob.glob(os.path.join(output, "**", "*.gguf"), recursive=True)
    candidates += glob.glob(os.path.join(output + "_gguf", "**", "*.gguf"), recursive=True)
    if not candidates:
        sys.exit("Aucun fichier GGUF produit")
    preferred = [c for c in candidates if "q4_k_m" in os.path.basename(c).lower()]
    return max(preferred or candidates, key=os.path.getmtime)


def main():
    a = parse_args()

    # unsloth doit être importé avant trl / transformers
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    print(f"Chargement de {a.base_model} (4 bits)…", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=a.base_model, max_seq_length=a.max_seq_length, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=a.rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=a.rank,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    with open(a.dataset, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    texts = [{"text": tokenizer.apply_chat_template(r["messages"], tokenize=False)} for r in rows]
    print(f"{len(texts)} exemples d'entraînement", flush=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=Dataset.from_list(texts),
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=a.max_seq_length,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=a.epochs,
            learning_rate=a.lr,
            warmup_steps=5,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=os.path.join(a.output, "checkpoints"),
            report_to="none",
        ),
    )
    trainer.train()

    print("Export GGUF (q4_k_m)…", flush=True)
    model.save_pretrained_gguf(os.path.join(a.output, "gguf"), tokenizer,
                               quantization_method="q4_k_m")

    gguf = find_gguf(a.output)
    gguf_dir = os.path.dirname(gguf)
    modelfile = os.path.join(gguf_dir, "Modelfile")
    if not os.path.exists(modelfile):
        modelfile = os.path.join(a.output, "Modelfile")
        with open(modelfile, "w", encoding="utf-8") as f:
            f.write("FROM " + gguf.replace("\\", "/") + "\n")
    print(f"Import dans Ollama : {a.ollama_name}", flush=True)
    subprocess.run(["ollama", "create", a.ollama_name, "-f", modelfile],
                   cwd=os.path.dirname(modelfile), check=True)
    print("TERMINÉ", flush=True)


if __name__ == "__main__":
    main()
