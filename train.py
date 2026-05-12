import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import GPT2Tokenizer
import matplotlib.pyplot as plt
from collections import Counter
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from model import VQAModel


# ==================================================
# 1. VOCABULARY
# ==================================================
class Vocab:
    def __init__(self):
        self.vocab = None
        self.vocab_size = None
        self.word2idx = None
        self.idx2word = None
        self.pad = '<pad>'
        self.bos = '<bos>'
        self.eos = '<eos>'
        self.unk = '<unk>'

    def build_vocab(self, df, min_freq=2):
        counter = Counter()
        for ans in df['answer']:
            tokens = word_tokenize(str(ans).lower())
            counter.update(tokens)
        vocab = sorted([w for w, f in counter.items() if f >= min_freq])
        vocab = [self.pad, self.bos, self.eos, self.unk] + vocab
        self.word2idx = {w: i for i, w in enumerate(vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.pad_token_id = self.word2idx['<pad>']
        self.bos_token_id = self.word2idx['<bos>']
        self.eos_token_id = self.word2idx['<eos>']
        self.unk_token_id = self.word2idx['<unk>']

    def encoder(self, text, max_len):
        tokens = word_tokenize(str(text).lower())
        ids = [self.word2idx.get(t, self.unk_token_id) for t in tokens]
        ids = [self.bos_token_id] + ids + [self.eos_token_id]
        if len(ids) < max_len:
            ids += [self.pad_token_id] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
        return ids

    def decoder(self, token_ids):
        tokens = []
        for idx in token_ids:
            if idx == self.eos_token_id:
                break
            if idx in (self.pad_token_id, self.bos_token_id):
                continue
            tokens.append(self.idx2word.get(idx, '<unk>'))
        return ' '.join(tokens).strip()


# ==================================================
# 2. DATASET
# ==================================================
class VQADataset(Dataset):
    def __init__(self, df, img_dir, question_tokenizer, text_processor,
                 clip_processor, question_max_len=16, answer_max_len=10):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.question_tokenizer = question_tokenizer
        self.text_processor = text_processor
        self.clip_processor = clip_processor
        self.question_max_len = question_max_len
        self.answer_max_len = answer_max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image_path'])
        image = Image.open(img_path).convert('RGB')

        question_tokenized = self.question_tokenizer(
            str(row['question']),
            padding='max_length',
            truncation=True,
            max_length=self.question_max_len,
            return_tensors='pt'
        )
        answer_ids = self.text_processor.encoder(row['answer'], max_len=self.answer_max_len)
        image = self.clip_processor(image)

        return {
            'image_path': img_path,
            'image': image,
            'question_ids': question_tokenized['input_ids'].squeeze(0),
            'question_mask': question_tokenized['attention_mask'].squeeze(0),
            'answer_ids': torch.tensor(answer_ids, dtype=torch.long)
        }


# ==================================================
# 3. UTILITIES
# ==================================================
def save_checkpoint(model, optimizer, epoch, vocab, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'vocab': vocab.vocab,
        'word2idx': vocab.word2idx,
        'idx2word': vocab.idx2word,
        'pad_token_id': vocab.pad_token_id,
        'bos_token_id': vocab.bos_token_id,
        'eos_token_id': vocab.eos_token_id,
        'unk_token_id': vocab.unk_token_id,
        'question_max_len': model.question_max_len,
        'answer_max_len': model.answer_max_len
    }, path)
    print(f"  Checkpoint saved -> {path}")


def plot_losses(train_losses, val_losses, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.plot(val_losses, label='Val Loss', marker='o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train vs Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"  Loss plot saved -> {save_path}")


# ==================================================
# 4. TRAIN / VALIDATE
# ==================================================
def train_one_epoch(model, dataloader, optimizer, scaler, device, vocab):
    model.train()
    total_loss = 0
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_token_id, label_smoothing=0.1)

    for batch in tqdm(dataloader, desc='  Training'):
        optimizer.zero_grad()
        images = batch['image'].to(device)
        questions = {
            'input_ids': batch['question_ids'].to(device),
            'attention_mask': batch['question_mask'].to(device)
        }
        answers = batch['answer_ids'].to(device)

        with torch.amp.autocast(device):
            logits = model(images, questions, answer_input_ids=answers)
            shifted_logits = logits[:, :-1, :]
            shifted_answers = answers[:, 1:]
            loss = criterion(
                shifted_logits.reshape(-1, shifted_logits.size(-1)),
                shifted_answers.reshape(-1)
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate_one_epoch(model, dataloader, device, vocab):
    model.eval()
    total_loss = 0
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_token_id)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='  Validating'):
            images = batch['image'].to(device)
            questions = {
                'input_ids': batch['question_ids'].to(device),
                'attention_mask': batch['question_mask'].to(device)
            }
            answers = batch['answer_ids'].to(device)
            logits = model(images, questions, answer_input_ids=answers)
            shifted_logits = logits[:, :-1, :]
            shifted_answers = answers[:, 1:]
            loss = criterion(
                shifted_logits.reshape(-1, shifted_logits.size(-1)),
                shifted_answers.reshape(-1)
            )
            total_loss += loss.item()

    return total_loss / len(dataloader)


# ==================================================
# 5. MAIN
# ==================================================
def main():
    print("\n# ==============================================")
    print("#   VQA Training — Feature Extraction Mode")
    print("# ==============================================\n")

    # --- Seed ---
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

   # --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists('/content'):
    DATA_DIR   = '/content/mini_vqa_v2'
    OUTPUT_DIR = '/content/drive/MyDrive/vqa_output'
else:
    DATA_DIR   = os.path.join(BASE_DIR, "mini_vqa_v2")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output", "feature_extraction")
CSV_PATH   = os.path.join(DATA_DIR, "metadata.csv")
CKPT_PATH  = os.path.join(OUTPUT_DIR, "vqa_checkpoint.pt")
LOG_CSV    = os.path.join(OUTPUT_DIR, "train_log.csv")
LOSS_GRAPH = os.path.join(OUTPUT_DIR, "loss_plot.png")
os.makedirs(OUTPUT_DIR, exist_ok=True)
    # --- Hyperparameters ---
    
BATCH_SIZE = 16
LR = 1e-4
NUM_EPOCHS = 10
PATIENCE = 5
QUESTION_MAX_LEN = 16
ANSWER_MAX_LEN = 10

device='cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
print(f"Data dir: {DATA_DIR}")
print(f"Output dir: {OUTPUT_DIR}\n")

    # --- Load data ---
if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"metadata.csv not found at:\n  {CSV_PATH}\n"
            "Make sure mini_vqa_v2 folder is on your Desktop."
        )

metadata = pd.read_csv(CSV_PATH)
print(f"Loaded {len(metadata)} rows from metadata.csv")

    # --- Vocabulary ---
vocab = Vocab()
vocab.build_vocab(metadata, min_freq=2)
print(f"Vocabulary size: {vocab.vocab_size}")

    # --- Split: 80 / 10 / 10 ---
train_df, test_df = train_test_split(metadata, test_size=0.2, random_state=42)
val_df,   test_df = train_test_split(test_df,  test_size=0.5, random_state=42)
print(f"Train: {len(train_df)}  |  Val: {len(val_df)}  |  Test: {len(test_df)}\n")

    # --- Model ---
model = VQAModel(
        vocab_size=vocab.vocab_size,
        device=device,
        question_max_len=QUESTION_MAX_LEN,
        answer_max_len=ANSWER_MAX_LEN,
        pad_token_id=vocab.pad_token_id,
        bos_token_id=vocab.bos_token_id,
        eos_token_id=vocab.eos_token_id,
        unk_token_id=vocab.unk_token_id
    ).to(device)

    # --- Tokenizer ---
question_tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
if question_tokenizer.pad_token is None:
        question_tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.gpt2_model.resize_token_embeddings(len(question_tokenizer))

clip_processor = model.clip_preprocess

    # --- Datasets ---
train_dataset = VQADataset(train_df, DATA_DIR, question_tokenizer, vocab,
                               clip_processor, QUESTION_MAX_LEN, ANSWER_MAX_LEN)
val_dataset   = VQADataset(val_df,   DATA_DIR, question_tokenizer, vocab,
                               clip_processor, QUESTION_MAX_LEN, ANSWER_MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # --- Optimizer & scheduler ---
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
scaler    = torch.amp.GradScaler(device)

    # --- Training loop ---
best_val_loss = float('inf')
patience_counter = 0
logs = []

for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 40)

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, vocab)
        val_loss   = validate_one_epoch(model, val_loader, device, vocab)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"  Train Loss : {train_loss:.4f}")
        print(f"  Val Loss   : {val_loss:.4f}")
        print(f"  LR         : {current_lr:.6f}")

        scheduler.step()
        logs.append([epoch + 1, train_loss, val_loss, current_lr])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, epoch, vocab, CKPT_PATH)
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print("\n  Early stopping triggered!")
                break

    # --- Save logs & plot ---
log_df = pd.DataFrame(logs, columns=['epoch', 'train_loss', 'val_loss', 'lr'])
log_df.to_csv(LOG_CSV, index=False)
plot_losses([x[1] for x in logs], [x[2] for x in logs], LOSS_GRAPH)

print("\n Training complete!")
print(f"  Best checkpoint : {CKPT_PATH}")
print(f"  Training log    : {LOG_CSV}")
print(f"  Loss plot       : {LOSS_GRAPH}")


if __name__ == "__main__":
    main()
