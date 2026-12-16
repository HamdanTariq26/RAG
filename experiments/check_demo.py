"""Start the Gradio demo locally, submit a held-out question, then close it."""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import json
from pathlib import Path
from gradio_client import Client
from .data import ROOT
from .demo import build
from src.rag.natural_questions import write_json

def main():
    source = ROOT / "squad" / "questions.json"
    row = json.loads(source.read_text(encoding="utf8"))["dev"][0]
    app = build("squad")
    try:
        _, url, _ = app.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True, quiet=True)
        client = Client(url, verbose=False)
        answer, evidence, candidates = client.predict(row["question"], api_name="/predict")
        if isinstance(evidence, str):
            evidence=json.loads(evidence)
        if isinstance(candidates, str):
            candidates=json.loads(candidates)
        assert len(evidence)==5 and candidates and answer==candidates[0]["text"]
        write_json(ROOT/"demo-check.json",dict(question_id=row["id"],question=row["question"],
                   answer=answer,evidence=evidence,candidates=candidates,endpoint="/predict"))
    finally:
        app.close()

if __name__=="__main__":
    main()
