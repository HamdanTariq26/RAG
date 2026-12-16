"""Local Gradio question answering with retrieved evidence and candidate scores."""

import argparse
import gradio as gr
import torch
from .data import ROOT, load_data
from src.rag.generation import BartGenerator
from src.rag.sequence import answer_question


def build(dataset):
    rows, r = load_data(dataset, torch.device("cuda"))
    g = BartGenerator(r.device)
    state = torch.load(
        ROOT / dataset / "fit/weights.pt", map_location="cpu", weights_only=True
    )
    g.model.load_state_dict(state["bart"])
    r.question_encoder.encoder.load_state_dict(state["query"])

    def predict(question):
        if not question.strip():
            raise gr.Error("Enter a question.")
        result = answer_question(question, r, g, 5)
        return result["answer"], result["passages"], result["candidates"]

    return gr.Interface(
        predict,
        gr.Textbox(label="Question"),
        [
            gr.Textbox(label="Answer"),
            gr.JSON(label="Retrieved passages and probabilities"),
            gr.JSON(label="Candidate scores"),
        ],
        examples=[[row["question"]] for row in rows["dev"][:3]],
        title="RAG-Sequence on " + dataset.upper(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("nq", "squad"), default="squad", nargs="?")
    build(parser.parse_args().dataset).launch(share=False)
