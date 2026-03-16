from transformers import DistilBertForSequenceClassification, DistilBertConfig

def build_model(num_labels: int = 2, dropout: float = 0.1):
    config = DistilBertConfig.from_pretrained(
        "distilbert-base-uncased",
        num_labels=num_labels,
        seq_classif_dropout=dropout,
        dropout=dropout,
    )
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        config=config,
    )
    return model
