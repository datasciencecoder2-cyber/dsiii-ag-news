"""Carga de AG News, partición estratificada y vectorización sin fuga de datos."""
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Dataset

CLASSES = ("World", "Sports", "Business", "Sci/Tech")
URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
SHA256 = "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_ag_news(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        try:
            with urlopen(URL, timeout=120) as response, temporary.open("wb") as file:
                copyfileobj(response, file)
            if sha256(temporary) != SHA256:
                raise ValueError("La descarga no coincide con el SHA-256 esperado de AG News.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256(path) != SHA256:
        raise ValueError(f"CSV no coincide con la versión canónica: {path}. Revisar data/README.md.")
    texts, labels = [], []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            if len(row) != 3 or row[0] not in {"1", "2", "3", "4"}:
                raise ValueError("Fila inválida en AG News")
            labels.append(int(row[0]) - 1)
            texts.append(f"{row[1]} {row[2]}".strip())
    y = np.asarray(labels, dtype=np.int64)
    if len(texts) != 120000 or not np.array_equal(np.bincount(y), [30000]*4):
        raise ValueError("Tamaño o distribución inesperados de AG News")
    return texts, y


def synthetic_news():
    """Solo para QA offline: frases artificiales, NO son noticias de AG News."""
    topics = ["diplomacy treaty government election", "football tennis team match",
              "markets stocks bank company", "software science computer research"]
    texts, labels = [], []
    for label, words in enumerate(topics):
        for i in range(100):
            texts.append(f"{words} report update article reference {i}")
            labels.append(label)
    return texts, np.asarray(labels, dtype=np.int64)


class SparseRows(Dataset):
    def __init__(self, matrix, labels):
        self.matrix = matrix.tocsr()
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # Solo se densifica una fila cada vez, no el corpus completo.
        return torch.from_numpy(self.matrix[index].toarray().ravel()), int(self.labels[index])


def prepare_data(texts, labels, seed, max_features, batch_size):
    train_ids, val_ids = train_test_split(np.arange(len(labels)), test_size=0.2,
                                         stratify=labels, random_state=seed)
    vectorizer = TfidfVectorizer(max_features=max_features, dtype=np.float32)
    x_train = vectorizer.fit_transform([texts[i] for i in train_ids])
    x_val = vectorizer.transform([texts[i] for i in val_ids])
    train = DataLoader(SparseRows(x_train, labels[train_ids]), batch_size=batch_size,
                       shuffle=True, generator=torch.Generator().manual_seed(seed))
    val = DataLoader(SparseRows(x_val, labels[val_ids]), batch_size=batch_size, shuffle=False)
    return train, val, vectorizer, train_ids, val_ids
