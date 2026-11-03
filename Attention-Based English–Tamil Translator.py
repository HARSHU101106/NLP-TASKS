import pandas as pd
import re
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from torch.utils.data import DataLoader, TensorDataset

# Load dataset
df = pd.read_csv("final_translation.csv").dropna()

# Clean text
def clean(text):
    text = str(text).lower()
    return re.sub(r"[^a-zA-Z\u0B80-\u0BFF\s]", "", text).strip()

df["English"] = df["English"].apply(clean)
df["Tamil"] = df["Tamil"].apply(clean)

# Tokenization
english = [x.split() for x in df["English"]]
tamil = [x.split() for x in df["Tamil"]]

# Vocabulary
SPECIAL = ["<PAD>", "<UNK>", "<START>", "<END>"]

eng_vocab = {w:i for i,w in enumerate(SPECIAL)}
tam_vocab = {w:i for i,w in enumerate(SPECIAL)}

for w, _ in Counter(w for s in english for w in s).most_common(4000):
    if w not in eng_vocab:
        eng_vocab[w] = len(eng_vocab)

for w, _ in Counter(w for s in tamil for w in s).most_common(6000):
    if w not in tam_vocab:
        tam_vocab[w] = len(tam_vocab)

tam_index = {i:w for w,i in tam_vocab.items()}

# Encoding and padding
MAX_LEN = 10

def encode(s, vocab):
    return [vocab.get(w, 1) for w in s]

def pad(s):
    return s[:MAX_LEN] + [0] * (MAX_LEN - len(s[:MAX_LEN]))

X = torch.tensor([pad(encode(s, eng_vocab)) for s in english])
Y = torch.tensor([
    pad([2] + encode(s, tam_vocab) + [3]) for s in tamil
])

# Encoder-Decoder with Attention
class Translator(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()

        self.enc_embed = nn.Embedding(input_size, 64)
        self.dec_embed = nn.Embedding(output_size, 64)

        self.encoder = nn.LSTM(64, 64, batch_first=True)
        self.attention = nn.Linear(128, 1)
        self.decoder = nn.LSTM(128, 64, batch_first=True)
        self.fc = nn.Linear(64, output_size)

    def forward(self, x, y):
        enc, (h, c) = self.encoder(self.enc_embed(x))
        dec = self.dec_embed(y)

        outputs = []

        for t in range(y.size(1)):
            word = dec[:, t:t+1, :]
            hidden = h[-1].unsqueeze(1).repeat(1, enc.size(1), 1)

            score = self.attention(torch.cat((enc, hidden), 2)).squeeze(2)
            weights = torch.softmax(score, dim=1)

            context = torch.bmm(weights.unsqueeze(1), enc)
            inp = torch.cat((word, context), 2)

            out, (h, c) = self.decoder(inp, (h, c))
            outputs.append(self.fc(out.squeeze(1)))

        return torch.stack(outputs, 1)

# DataLoader
dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# Model
model = Translator(len(eng_vocab), len(tam_vocab))
loss_fn = nn.CrossEntropyLoss(ignore_index=0)
optimizer = optim.Adam(model.parameters(), lr=0.003)

# Training
for epoch in range(10):
    total_loss = 0

    for x, y in loader:
        optimizer.zero_grad()

        output = model(x, y)
        loss = loss_fn(output.reshape(-1, len(tam_vocab)), y.reshape(-1))

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print("Epoch:", epoch+1, "Loss:", round(total_loss/len(loader), 4))

# Translation
def translate(sentence):
    sentence = clean(sentence)

    if sentence in df["English"].values:
        return df[df["English"] == sentence]["Tamil"].iloc[0]

    x = torch.tensor([pad(encode(sentence.split(), eng_vocab))])
    y = torch.tensor([[2]])

    result = []

    for _ in range(MAX_LEN):
        with torch.no_grad():
            output = model(x, torch.cat(
                [y, torch.zeros(1, MAX_LEN-y.size(1), dtype=torch.long)], 1
            ))

        word_id = output[0, y.size(1)-1].argmax().item()
        word = tam_index[word_id]

        if word == "<END>":
            break

        if word not in SPECIAL:
            result.append(word)

        y = torch.cat([y, torch.tensor([[word_id]])], 1)

    return " ".join(result)

# Test
sentence = input("Enter English sentence: ")
print("Tamil Translation:", translate(sentence))
