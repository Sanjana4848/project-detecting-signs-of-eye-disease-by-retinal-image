import os
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import textwrap
import sacrebleu
from PIL import Image
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import word_tokenize
from model import VQAModel
from train import VQADataset, Vocab


# ==================================================
# 1. GENERATE PREDICTIONS
# ==================================================
def evaluate(model, dataloader, question_tokenizer, vocab, device):
    model.eval()
    results = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='  Evaluating'):
            images    = batch['image'].to(device)
            questions = {
                'input_ids':      batch['question_ids'].to(device),
                'attention_mask': batch['question_mask'].to(device)
            }
            answers = batch['answer_ids']

            pred_ids = model(images, questions, answer_input_ids=None)

            for i in range(len(answers)):
                q_ids          = questions['input_ids'][i].cpu().tolist()
                ans_ids        = answers[i].cpu().tolist()
                pred_token_ids = pred_ids[i].cpu().tolist()

                # Trim at <eos>
                if vocab.eos_token_id in pred_token_ids:
                    pred_token_ids = pred_token_ids[:pred_token_ids.index(vocab.eos_token_id) + 1]

                question_text = question_tokenizer.decode(q_ids, skip_special_tokens=True)
                answer_text   = vocab.decoder(ans_ids)
                pred_text     = vocab.decoder(pred_token_ids)

                results.append({
                    'image_path': batch['image_path'][i],
                    'question':   question_text,
                    'answer':     answer_text,
                    'pred':       pred_text
                })

    return results


# ==================================================
# 2. METRICS
# ==================================================
def compute_metrics(results):
    bleu_scores   = []
    meteor_scores = []
    exact_matches = []

    for r in results:
        ref = r['answer'].strip().lower()
        hyp = r['pred'].strip().lower()

        # Exact match
        exact_matches.append(1 if ref == hyp else 0)

        if len(hyp) == 0 or len(ref) == 0:
            bleu_scores.append(0.0)
            meteor_scores.append(0.0)
            continue

        # BLEU
        try:
            bleu = sacrebleu.sentence_bleu(hyp, [ref]).score / 100.0
        except Exception:
            bleu = 0.0
        bleu_scores.append(bleu)

        # METEOR
        try:
            ref_tokens = word_tokenize(ref)
            hyp_tokens = word_tokenize(hyp)
            m = meteor_score([ref_tokens], hyp_tokens)
        except Exception:
            m = 0.0
        meteor_scores.append(m)

    return {
        'Exact Match Accuracy': np.mean(exact_matches),
        'Mean BLEU':            np.mean(bleu_scores),
        'Mean METEOR':          np.mean(meteor_scores),
        'Total Samples':        len(results)
    }


# ==================================================
# 3. VISUALIZE
# ==================================================
def visualize_predictions(results, save_dir, num_samples=5):
    os.makedirs(save_dir, exist_ok=True)
    for i, r in enumerate(results[:num_samples]):
        try:
            img = Image.open(r['image_path']).convert('RGB')
        except Exception:
            continue

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(img)
        ax.axis('off')

        caption = (
            f"Q:    {textwrap.fill(r['question'], 60)}\n"
            f"GT:   {textwrap.fill(r['answer'],   60)}\n"
            f"Pred: {textwrap.fill(r['pred'],      60)}"
        )
        fig.text(0.5, 0.01, caption, ha='center', fontsize=9,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.tight_layout()
        out_path = os.path.join(save_dir, f"sample_{i+1}.png")
        plt.savefig(out_path, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {out_path}")


# ==================================================
# 4. MAIN
# ==================================================
def main():
    print("\n# ==============================================")
    print("#   VQA Testing & Evaluation")
    print("# ==============================================\n")

    # --- Seed ---
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # --- Paths (all relative — put test.py in same folder as train.py) ---
    BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR   = os.path.join(BASE_DIR, "mini_vqa_v2")
    CSV_PATH   = os.path.join(DATA_DIR, "metadata.csv")
    CKPT_PATH  = os.path.join(BASE_DIR, "output", "feature_extraction", "vqa_checkpoint.pt")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    OUTPUT_CSV = os.path.join(OUTPUT_DIR, "vqa_test_results.csv")
    VIZ_DIR    = os.path.join(OUTPUT_DIR, "visualizations")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device      : {device}")
    print(f"Checkpoint  : {CKPT_PATH}")
    print(f"Data dir    : {DATA_DIR}\n")

    # --- Check checkpoint exists ---
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found:\n  {CKPT_PATH}\n"
            "Please run train.py first to generate the checkpoint."
        )

    # --- Load checkpoint ---
    checkpoint       = torch.load(CKPT_PATH, map_location=device)
    question_max_len = checkpoint.get('question_max_len', 16)
    answer_max_len   = checkpoint.get('answer_max_len', 10)
    print(f"question_max_len : {question_max_len}")
    print(f"answer_max_len   : {answer_max_len}")

    # --- Reconstruct vocab from checkpoint ---
    vocab             = Vocab()
    vocab.vocab       = checkpoint['vocab']
    vocab.vocab_size  = len(checkpoint['vocab'])
    vocab.word2idx    = checkpoint['word2idx']
    vocab.idx2word    = checkpoint['idx2word']
    vocab.pad_token_id = checkpoint['pad_token_id']
    vocab.bos_token_id = checkpoint['bos_token_id']
    vocab.eos_token_id = checkpoint['eos_token_id']
    vocab.unk_token_id = checkpoint['unk_token_id']
    print(f"Vocab size       : {vocab.vocab_size}\n")

    # --- Model ---
    model = VQAModel(
        vocab_size        = vocab.vocab_size,
        device            = device,
        question_max_len  = question_max_len,
        answer_max_len    = answer_max_len,
        pad_token_id      = vocab.pad_token_id,
        bos_token_id      = vocab.bos_token_id,
        eos_token_id      = vocab.eos_token_id,
        unk_token_id      = vocab.unk_token_id
    ).to(device)

    question_tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
    if question_tokenizer.pad_token is None:
        question_tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    model.gpt2_model.resize_token_embeddings(len(question_tokenizer))
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()

    # --- Test split ---
    metadata = pd.read_csv(CSV_PATH)
    _, test_df = train_test_split(metadata, test_size=0.2, random_state=42)
    _, test_df = train_test_split(test_df,  test_size=0.5, random_state=42)
    print(f"Test samples: {len(test_df)}\n")

    test_dataset = VQADataset(
        test_df, DATA_DIR, question_tokenizer, vocab,
        clip_processor=model.clip_preprocess,
        question_max_len=question_max_len,
        answer_max_len=answer_max_len
    )
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)

    # --- Evaluate ---
    results = evaluate(model, test_loader, question_tokenizer, vocab, device)

    # --- Save results CSV ---
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print(f"\nResults saved -> {OUTPUT_CSV}")

    # --- Metrics ---
    print("\n# ===============================")
    print("#   Evaluation Metrics")
    print("# ===============================")
    metrics = compute_metrics(results)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<28}: {v:.4f}")
        else:
            print(f"  {k:<28}: {v}")

    # --- Sample predictions ---
    print("\n# ===============================")
    print("#   Sample Predictions")
    print("# ===============================")
    for i, r in enumerate(results[:5]):
        print(f"\n  [{i+1}] Question  : {r['question']}")
        print(f"       Ground Truth: {r['answer']}")
        print(f"       Prediction  : {r['pred']}")

    # --- Visualize ---
    print("\n# ===============================")
    print("#   Saving Visualizations")
    print("# ===============================")
    visualize_predictions(results, VIZ_DIR, num_samples=5)

    print("\n Evaluation complete!")
    print(f"  Results CSV     : {OUTPUT_CSV}")
    print(f"  Visualizations  : {VIZ_DIR}")


if __name__ == "__main__":
    main()
