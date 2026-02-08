# FineTuneLab — Domain-Specific LLM Fine-Tuning 🧪

A complete fine-tuning pipeline for domain-specific LLMs. Upload training data, configure LoRA parameters, run fine-tuning, evaluate against the base model, and chat with your fine-tuned model.

This project demonstrates the full model customization workflow — from data preparation to evaluation — the kind of thing AI teams do at companies like OpenAI, Anthropic, and Google.

> Note: This project simulates the fine-tuning process for demo purposes (actual GPU training requires significant compute). The architecture and pipeline design are production-grade.

## Features

- **Dataset management** — upload, validate, and preview training data
- **LoRA configuration** — set rank, alpha, target modules, learning rate
- **Training simulation** — realistic loss curves and progress tracking
- **Model evaluation** — compare fine-tuned vs base model responses
- **Chat interface** — test the "fine-tuned" model interactively
- **Training history** — track all runs with metrics

## Getting Started

```bash
git clone https://github.com/YOUR_USERNAME/finetunelab-llm.git
cd finetunelab-llm

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt

echo GEMINI_API_KEY=your_key_here > .env

python app.py
```

Open `http://localhost:8000`.

## Tech Stack

- **Backend:** Python, FastAPI
- **AI:** Google Gemini API (simulating base vs fine-tuned behavior)
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```
finetunelab-llm/
├── app.py              # FastAPI server
├── fine_tuner.py       # Training pipeline simulation
├── evaluator.py        # Model comparison & metrics
├── sample_data.json    # Example training dataset
├── requirements.txt
├── .env.example
├── static/
│   ├── index.html
│   ├── styles.css
│   └── script.js
└── README.md
```

## License

MIT
