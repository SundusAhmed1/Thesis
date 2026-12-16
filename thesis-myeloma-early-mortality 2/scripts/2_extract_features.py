import pandas as pd
import numpy as np
import torch
import gensim.downloader as api
from transformers import AutoTokenizer, AutoModel

DATA_FILE = "data_with_mortality_label.csv"   # output of 1_prep_data.py
TEXT_COL = "combined_text"
BATCH_SIZE = 16


def get_gensim_embeddings(model, text_series):
    """Represent each text as the mean of its word vectors (GloVe, Word2Vec).
    The text is lowercased and split on whitespace; unknown words are skipped,
    and a text without any known word gets a vector of zeros."""
    vector_size = model.vector_size

    def vec(text):
        words = str(text).lower().split()
        vs = [model[w] for w in words if w in model]
        return np.mean(vs, axis=0) if vs else np.zeros(vector_size)

    return np.vstack(text_series.apply(vec))


def get_transformer_embeddings(tokenizer, model, text_series, device, batch_size=BATCH_SIZE):
    """Represent each text by the first-token embedding of the last layer
    (ClinicalBERT, MedRoBERTa.nl). The input is truncated at 128 tokens."""
    embeddings = []
    text_list = text_series.tolist()
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=128,
                            return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        cls_emb = out.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(cls_emb)
    return np.vstack(embeddings)


def run():
    print("--- Part 2: Extracting embeddings ---")
    # The models are frozen and the outcome label is not used, so the embeddings can be
    # computed once for all patients without data leakage (TF-IDF is fitted per fold later).
    df = pd.read_csv(DATA_FILE)
    text = df[TEXT_COL].fillna("")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("\n--- GloVe ---")
    glove_model = api.load("glove-wiki-gigaword-100")
    X_glove = get_gensim_embeddings(glove_model, text)
    np.save("X_glove.npy", X_glove)
    print(f"Saved X_glove.npy {X_glove.shape}")

    print("\n--- Word2Vec ---")
    try:
        w2v_model = api.load("word2vec-google-news-300")
        X_w2v = get_gensim_embeddings(w2v_model, text)
        np.save("X_w2v.npy", X_w2v)
        print(f"Saved X_w2v.npy {X_w2v.shape}")
    except Exception as e:
        print(f"Skipping Word2Vec (download failed or too slow): {e}")

    print("\n--- ClinicalBERT ---")
    cbert_tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    cbert_model = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT").to(device)
    X_cbert = get_transformer_embeddings(cbert_tokenizer, cbert_model, text, device)
    np.save("X_cbert.npy", X_cbert)
    print(f"Saved X_cbert.npy {X_cbert.shape}")

    print("\n--- MedRoBERTa.nl ---")
    try:
        roberta_tokenizer = AutoTokenizer.from_pretrained("CLTL/MedRoBERTa.nl")
        roberta_model = AutoModel.from_pretrained("CLTL/MedRoBERTa.nl").to(device)
        X_roberta = get_transformer_embeddings(roberta_tokenizer, roberta_model, text, device)
        np.save("X_medroberta_nl.npy", X_roberta)
        print(f"Saved X_medroberta_nl.npy {X_roberta.shape}")
    except Exception as e:
        print(f"Skipping MedRoBERTa.nl (load failed): {e}")

    # The embeddings are saved in the same row order as the data file, so the model
    # scripts can select the training and validation rows of each fold by row_index.
    print("\nDone. Every embedding array is saved in the SAME row order as "
          f"{DATA_FILE} -- index by row_index from repeated_cv_fold_assignments.csv "
          "to slice train/val subsets per fold in the modeling step.")


if __name__ == "__main__":
    run()
