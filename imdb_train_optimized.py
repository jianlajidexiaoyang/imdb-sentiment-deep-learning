import os
import re
import math
import time
import random
import argparse
from collections import Counter

import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    AutoTokenizer = None
    AutoModelForSequenceClassification = None


# =========================================================
# 1. 基础工具
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return clean_text(text).split()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# =========================================================
# 2. 词表
# =========================================================

class Vocab:
    def __init__(self, texts, max_vocab_size=30000, min_freq=2):
        counter = Counter()

        for text in texts:
            counter.update(tokenize(text))

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"

        self.itos = [self.pad_token, self.unk_token]

        for word, freq in counter.most_common(max_vocab_size - 2):
            if freq >= min_freq:
                self.itos.append(word)

        self.stoi = {word: idx for idx, word in enumerate(self.itos)}

    def encode(self, text, max_len):
        tokens = tokenize(text)
        ids = [self.stoi.get(token, self.stoi[self.unk_token]) for token in tokens]

        if len(ids) >= max_len:
            ids = ids[:max_len]
        else:
            ids = ids + [self.stoi[self.pad_token]] * (max_len - len(ids))

        return ids

    def __len__(self):
        return len(self.itos)


# =========================================================
# 3. Dataset
# =========================================================

class IMDBClassicDataset(Dataset):
    def __init__(self, dataframe, vocab, max_len=256):
        self.texts = dataframe["review"].tolist()
        self.labels = dataframe["label"].tolist()
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        input_ids = self.vocab.encode(self.texts[idx], self.max_len)
        label = int(self.labels[idx])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long)
        }


class IMDBBertDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len=256):
        self.texts = dataframe["review"].tolist()
        self.labels = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# =========================================================
# 4. 模型一：Linear Baseline
# =========================================================

class LinearTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=2, dropout=0.3):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids):
        x = self.embedding(input_ids)

        mask = (input_ids != 0).unsqueeze(-1)
        x = x * mask

        length = mask.sum(dim=1).clamp(min=1)
        x = x.sum(dim=1) / length

        return self.classifier(x)


# =========================================================
# 5. 模型二：Improved LSTM
# =========================================================

class LSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_layers=2,
        num_classes=2,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.embed_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids):
        lengths = (input_ids != 0).sum(dim=1).clamp(min=1).cpu()

        x = self.embedding(input_ids)
        x = self.embed_dropout(x)

        packed_x = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        _, (h_n, _) = self.lstm(packed_x)

        out = h_n[-1]

        return self.classifier(out)


# =========================================================
# 6. 模型三：BiLSTM + Attention
# =========================================================

class BiLSTMAttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=128,
        num_layers=2,
        num_classes=2,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.embed_dropout = nn.Dropout(dropout)

        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids):
        lengths = (input_ids != 0).sum(dim=1).clamp(min=1).cpu()

        x = self.embedding(input_ids)
        x = self.embed_dropout(x)

        packed_x = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, _ = self.bilstm(packed_x)

        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=input_ids.size(1)
        )

        attn_scores = self.attention(outputs).squeeze(-1)

        mask = input_ids != 0
        attn_scores = attn_scores.masked_fill(~mask, -1e9)

        attn_weights = torch.softmax(attn_scores, dim=1)

        context = torch.sum(outputs * attn_weights.unsqueeze(-1), dim=1)

        return self.classifier(context)


# =========================================================
# 7. 模型四：Transformer Encoder
# =========================================================

class TransformerTextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        num_heads=4,
        hidden_dim=256,
        num_layers=2,
        max_len=256,
        num_classes=2,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.position_embedding = nn.Embedding(
            max_len + 1,
            embed_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids):
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)

        token_embeddings = self.embedding(input_ids)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        x = torch.cat([cls_tokens, token_embeddings], dim=1)

        position_ids = torch.arange(
            0,
            seq_len + 1,
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, -1)

        x = x + self.position_embedding(position_ids)

        pad_mask = input_ids == 0
        cls_mask = torch.zeros(
            batch_size,
            1,
            dtype=torch.bool,
            device=input_ids.device
        )

        src_key_padding_mask = torch.cat([cls_mask, pad_mask], dim=1)

        encoded = self.encoder(
            x,
            src_key_padding_mask=src_key_padding_mask
        )

        cls_output = encoded[:, 0, :]

        return self.classifier(cls_output)


# =========================================================
# 8. 构建模型
# =========================================================

def build_model(args, vocab_size=None):
    if args.model == "linear":
        return LinearTextClassifier(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            dropout=args.dropout
        )

    if args.model == "lstm":
        return LSTMClassifier(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        )

    if args.model == "bilstm_attention":
        return BiLSTMAttentionClassifier(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        )

    if args.model == "transformer":
        return TransformerTextClassifier(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            hidden_dim=args.transformer_ffn_dim,
            num_layers=args.num_layers,
            max_len=args.max_len,
            dropout=args.dropout
        )

    if args.model in ["distilbert", "bert"]:
        if AutoModelForSequenceClassification is None:
            raise ImportError("请先安装 transformers：pip install transformers")

        return AutoModelForSequenceClassification.from_pretrained(
            args.pretrained_model,
            num_labels=2
        )

    raise ValueError(f"未知模型：{args.model}")


# =========================================================
# 9. 训练与评估
# =========================================================

def forward_model(model, batch, device, is_bert=False):
    input_ids = batch["input_ids"].to(device)

    if is_bert:
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return outputs.logits

    return model(input_ids)


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    is_bert=False,
    grad_clip=1.0
):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    progress = tqdm(dataloader, desc="Training", leave=False)

    for batch in progress:
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        logits = forward_model(
            model,
            batch,
            device,
            is_bert=is_bert
        )

        loss = criterion(logits, labels)

        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip
            )

        optimizer.step()

        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * labels.size(0)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

        progress.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    return avg_loss, acc, f1


def evaluate(
    model,
    dataloader,
    criterion,
    device,
    is_bert=False
):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        progress = tqdm(dataloader, desc="Evaluating", leave=False)

        for batch in progress:
            labels = batch["labels"].to(device)

            logits = forward_model(
                model,
                batch,
                device,
                is_bert=is_bert
            )

            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            total_loss += loss.item() * labels.size(0)

            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())
            all_probs.extend(probs[:, 1].detach().cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    return avg_loss, acc, f1, all_labels, all_preds, all_probs


# =========================================================
# 10. 可视化与保存结果
# =========================================================

def plot_training_curves(history, output_dir, model_name):
    ensure_dir(output_dir)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} Loss Curve")
    plt.legend()
    plt.savefig(os.path.join(output_dir, f"{model_name}_loss_curve.png"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} Accuracy Curve")
    plt.legend()
    plt.savefig(os.path.join(output_dir, f"{model_name}_accuracy_curve.png"), dpi=300)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_f1"], label="Train F1")
    plt.plot(epochs, history["val_f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1-score")
    plt.title(f"{model_name} F1 Curve")
    plt.legend()
    plt.savefig(os.path.join(output_dir, f"{model_name}_f1_curve.png"), dpi=300)
    plt.close()


def plot_confusion_matrix_image(y_true, y_pred, output_dir, model_name):
    ensure_dir(output_dir)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.xticks([0, 1], ["negative", "positive"])
    plt.yticks([0, 1], ["negative", "positive"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i][j]), ha="center", va="center")

    plt.colorbar()
    plt.savefig(os.path.join(output_dir, f"{model_name}_confusion_matrix.png"), dpi=300)
    plt.close()


def save_predictions(test_df, y_true, y_pred, y_prob, output_dir, model_name):
    result_df = pd.DataFrame({
        "review": test_df["review"].tolist(),
        "true_label": y_true,
        "pred_label": y_pred,
        "prob_positive": y_prob
    })

    result_df["true_sentiment"] = result_df["true_label"].map({
        0: "negative",
        1: "positive"
    })

    result_df["pred_sentiment"] = result_df["pred_label"].map({
        0: "negative",
        1: "positive"
    })

    result_df.to_csv(
        os.path.join(output_dir, f"{model_name}_test_predictions.csv"),
        index=False,
        encoding="utf-8-sig"
    )


# =========================================================
# 11. 数据准备
# =========================================================

def prepare_dataframe(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到数据文件：{data_path}")

    df = pd.read_csv(data_path)

    if "review" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("CSV 文件中必须包含 review 和 sentiment 两列")

    df = df[["review", "sentiment"]].dropna()

    df["label"] = df["sentiment"].map({
        "negative": 0,
        "positive": 1
    })

    df = df.dropna()
    df["label"] = df["label"].astype(int)

    return df


def build_dataloaders(args, train_df, val_df, test_df, vocab=None, tokenizer=None):
    if args.model in ["distilbert", "bert"]:
        train_dataset = IMDBBertDataset(train_df, tokenizer, args.max_len)
        val_dataset = IMDBBertDataset(val_df, tokenizer, args.max_len)
        test_dataset = IMDBBertDataset(test_df, tokenizer, args.max_len)
    else:
        train_dataset = IMDBClassicDataset(train_df, vocab, args.max_len)
        val_dataset = IMDBClassicDataset(val_df, vocab, args.max_len)
        test_dataset = IMDBClassicDataset(test_df, vocab, args.max_len)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


# =========================================================
# 12. 主函数
# =========================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, default="IMDB Dataset.csv")

    parser.add_argument(
        "--model",
        type=str,
        default="bilstm_attention",
        choices=[
            "linear",
            "lstm",
            "bilstm_attention",
            "transformer",
            "distilbert",
            "bert"
        ]
    )

    parser.add_argument("--pretrained_model", type=str, default=None)

    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--max_vocab_size", type=int, default=30000)
    parser.add_argument("--min_freq", type=int, default=2)

    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--transformer_ffn_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="outputs")

    args = parser.parse_args()

    set_seed(args.seed)

    is_bert = args.model in ["distilbert", "bert"]

    if is_bert:
        if args.pretrained_model is None:
            if args.model == "distilbert":
                args.pretrained_model = "distilbert-base-uncased"
            else:
                args.pretrained_model = "bert-base-uncased"

        if args.epochs is None:
            args.epochs = 2
        if args.batch_size is None:
            args.batch_size = 4
        if args.lr is None:
            args.lr = 2e-5
    else:
        if args.epochs is None:
            args.epochs = 5
        if args.batch_size is None:
            args.batch_size = 64
        if args.lr is None:
            args.lr = 5e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("当前设备：", device)
    print("当前模型：", args.model)
    if is_bert:
        print("预训练模型：", args.pretrained_model)
    print("=" * 60)

    df = prepare_dataframe(args.data_path)

    train_val_df, test_df = train_test_split(
        df,
        test_size=args.test_ratio,
        random_state=args.seed,
        stratify=df["label"]
    )

    real_val_ratio = args.val_ratio / (1.0 - args.test_ratio)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=real_val_ratio,
        random_state=args.seed,
        stratify=train_val_df["label"]
    )

    print("训练集数量：", len(train_df))
    print("验证集数量：", len(val_df))
    print("测试集数量：", len(test_df))

    vocab = None
    tokenizer = None

    if is_bert:
        if AutoTokenizer is None:
            raise ImportError("请先安装 transformers：pip install transformers")

        tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)
        vocab_size = None
    else:
        vocab = Vocab(
            train_df["review"].tolist(),
            max_vocab_size=args.max_vocab_size,
            min_freq=args.min_freq
        )

        vocab_size = len(vocab)
        print("词表大小：", vocab_size)

    train_loader, val_loader, test_loader = build_dataloaders(
        args,
        train_df,
        val_df,
        test_df,
        vocab=vocab,
        tokenizer=tokenizer
    )

    model = build_model(args, vocab_size=vocab_size)
    model = model.to(device)

    print("可训练参数量：", count_parameters(model))

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    model_output_dir = os.path.join(args.output_dir, args.model)
    ensure_dir(model_output_dir)

    best_val_acc = 0.0
    best_model_path = os.path.join(model_output_dir, f"best_{args.model}.pt")

    history = {
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": []
    }

    start_time = time.time()

    for epoch in range(args.epochs):
        print(f"\nEpoch [{epoch + 1}/{args.epochs}]")

        train_loss, train_acc, train_f1 = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            is_bert=is_bert,
            grad_clip=args.grad_clip
        )

        val_loss, val_acc, val_f1, _, _, _ = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            is_bert=is_bert
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_f1"].append(train_f1)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Train F1: {train_f1:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print("已保存最佳模型：", best_model_path)

    total_time = time.time() - start_time

    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    test_loss, test_acc, test_f1, y_true, y_pred, y_prob = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        is_bert=is_bert
    )

    print("\n" + "=" * 60)
    print("最终测试结果")
    print("模型：", args.model)
    if is_bert:
        print("预训练模型：", args.pretrained_model)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test F1-score: {test_f1:.4f}")
    print(f"训练总耗时：{total_time:.2f} 秒")
    print("=" * 60)

    report = classification_report(
        y_true,
        y_pred,
        target_names=["negative", "positive"]
    )

    print(report)

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        os.path.join(model_output_dir, f"{args.model}_training_history.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    summary_df = pd.DataFrame([{
        "model": args.model,
        "pretrained_model": args.pretrained_model if is_bert else "",
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "best_val_accuracy": best_val_acc,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "lr": args.lr,
        "parameters": count_parameters(model),
        "training_time_seconds": total_time
    }])

    summary_df.to_csv(
        os.path.join(model_output_dir, f"{args.model}_summary.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        os.path.join(model_output_dir, f"{args.model}_classification_report.txt"),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(report)

    plot_training_curves(
        history,
        model_output_dir,
        args.model
    )

    plot_confusion_matrix_image(
        y_true,
        y_pred,
        model_output_dir,
        args.model
    )

    save_predictions(
        test_df,
        y_true,
        y_pred,
        y_prob,
        model_output_dir,
        args.model
    )

    print("\n结果已保存到：", model_output_dir)
    print("包括：")
    print("1. best 模型权重")
    print("2. training_history.csv")
    print("3. summary.csv")
    print("4. classification_report.txt")
    print("5. loss / accuracy / f1 曲线图")
    print("6. confusion_matrix.png")
    print("7. test_predictions.csv")


if __name__ == "__main__":
    main()