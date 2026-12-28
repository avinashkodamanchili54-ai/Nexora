"""Bio_ClinicalBERT / BioBERT Token Classification Wrapper."""

from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer


def build_tokenizer_and_model(
    model_name: str,
    labels: list[str],
    cache_dir: str | None = None,
):
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        cache_dir=cache_dir,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        config=config,
        cache_dir=cache_dir,
    )
    return tokenizer, model, label2id, id2label
