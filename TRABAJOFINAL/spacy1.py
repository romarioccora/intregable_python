import pandas as pd
import spacy
from spacy.util import minibatch, compounding
import random

df = pd.read_csv("opinioness.csv")

train_data = []
for _, row in df.iterrows():
    cats = {"positivo": 0, "neutral": 0, "negativo": 0}
    cats[row["sentimiento"]] = 1
    train_data.append((row["opinion_inversionista"], {"cats": cats}))

nlp = spacy.load("es_core_news_sm")

if "textcat" not in nlp.pipe_names:
    textcat = nlp.add_pipe("textcat", last=True)
else:
    textcat = nlp.get_pipe("textcat")

textcat.add_label("positivo")
textcat.add_label("neutral")
textcat.add_label("negativo")

optimizer = nlp.begin_training()
n_iter = 20

for i in range(n_iter):
    random.shuffle(train_data)
    losses = {}
    batches = minibatch(train_data, size=compounding(2.0, 16.0, 1.5))
    for batch in batches:
        texts, annotations = zip(*batch)
        nlp.update(texts, annotations, sgd=optimizer, losses=losses)
    print(f"Iteración {i+1}, Losses: {losses}")

nlp.to_disk("modelo_sentimiento_bancos")

test_texts = [
    "El banco tuvo un crecimiento excelente este mes",
    "El mercado está en caída y preocupante",
    "Resultados estables, sin cambios significativos"
]

for text in test_texts:
    doc = nlp(text)
    print(f"\nTexto: {text}")
    print(f"Predicción: {doc.cats}")