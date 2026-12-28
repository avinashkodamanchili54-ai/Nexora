"""Interactive CLI to test the Clinical NLP model with custom text input."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference import ClinicalNLPPipeline


def main():
    ckpt = ROOT / "models" / "checkpoints" / "best_clinical_nlp_model"
    print(f"Loading model from: {ckpt} ...")
    pipe = ClinicalNLPPipeline(ckpt)
    print("Model ready! Type/paste clinical text and press Enter (type 'exit' to quit).\n")

    while True:
        try:
            text = input("Clinical Note > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "q"):
            break

        result = pipe.extract(text)
        print("\n--- Extracted Structured Output ---")
        print(result.model_dump_json(indent=2))
        print("-" * 40 + "\n")


if __name__ == "__main__":
    main()
