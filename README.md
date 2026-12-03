# ModelTrainer

Application web locale pour personnaliser des modèles [Ollama](https://ollama.com).

> Ollama ne réentraîne pas les poids. L'« entraînement » crée un nouveau modèle à partir
> d'un modèle de base avec un **prompt système**, des **exemples few-shot** et des **paramètres**
> (équivalent d'un `Modelfile`). Pour un vrai fine-tuning (LoRA), voir la section Unsloth ci-dessous.

## Utilisation

```powershell
pip install -r requirements.txt
ollama pull llama3.2        # au moins un modèle de base
python app.py
```

Ouvrir http://127.0.0.1:5000

1. Créer un projet (le nom devient le nom du modèle Ollama).
2. Choisir le modèle de base, écrire le prompt système, ajouter des exemples.
3. **Entraîner** : crée le modèle (`ollama run <nom>`).
4. Tester dans le chat intégré.

Import/export JSONL : une ligne par exemple, `{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}`.

## Fine-tuning LoRA avec Unsloth (optionnel)

Un vrai fine-tuning des poids (LoRA 4 bits) est disponible via [Unsloth](https://github.com/unslothai/unsloth),
dans la section « Fine-tuning LoRA » d'un projet. Le script [`finetune.py`](finetune.py) tourne dans un
processus séparé : entraînement → export GGUF `q4_k_m` → `ollama create <projet>-lora`.
Le modèle obtenu apparaît ensuite dans la liste du chat, pour le comparer au modèle de base.

Prérequis : un GPU **NVIDIA (CUDA)** ou **AMD (ROCm)** reconnu par PyTorch. Unsloth indique prendre en charge
les Radeon RX 7000 et 9000 (donc la RX 9070 XT), sous Windows et Linux
([guide AMD](https://unsloth.ai/docs/get-started/install/amd)).

**NVIDIA**
```powershell
# 1. PyTorch avec CUDA : https://pytorch.org/get-started/locally/
# 2. Unsloth
pip install -r requirements-finetune.txt
```

**AMD** — le plus simple est l'installateur officiel, qui installe aussi la version Windows de PyTorch pour AMD :
```powershell
irm https://unsloth.ai/install.ps1 | iex
```
Il faut ensuite lancer `python app.py` **avec l'environnement Python créé par cet installateur**, car l'application
détecte le GPU et lance `finetune.py` avec le Python qui l'exécute. N'installez pas Unsloth avec un simple
`pip install -U unsloth` : cela peut remplacer PyTorch ROCm par la version CUDA.

Le modèle de base à indiquer est un identifiant **Hugging Face** (ex. `unsloth/Llama-3.2-3B-Instruct`),
pas un modèle Ollama. Il est téléchargé au premier lancement. Sans GPU NVIDIA ou sans Unsloth,
la section s'affiche en lecture seule avec la raison.

## Configuration

- `OLLAMA_URL` (défaut `http://127.0.0.1:11434`)
- Le serveur écoute uniquement sur `127.0.0.1`. Les projets sont stockés dans `data/projects.json`.
