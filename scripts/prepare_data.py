"""
Data Preparation Script
======================
Explores the MagicBrush dataset and prepares analysis visualizations.

Usage:
    python scripts/prepare_data.py --cache_dir ./data/cache
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset


def analyze_dataset(cache_dir: str = "./data/cache", output_dir: str = "./outputs/analysis"):
    """Analyze MagicBrush dataset and generate visualizations."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Loading MagicBrush dataset...")
    train = load_dataset("osunlp/MagicBrush", split="train", cache_dir=cache_dir)
    dev = load_dataset("osunlp/MagicBrush", split="dev", cache_dir=cache_dir)

    print(f"Train: {len(train)} samples")
    print(f"Dev: {len(dev)} samples")
    print(f"Columns: {train.column_names}")

    # ── 1. Instruction Length Distribution ──
    instructions = train["instruction"]
    word_counts = [len(inst.split()) for inst in instructions]
    char_counts = [len(inst) for inst in instructions]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("MagicBrush Instruction Analysis", fontsize=14, fontweight='bold')

    axes[0].hist(word_counts, bins=30, color='#6c63ff', alpha=0.8, edgecolor='#4a42d4')
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Instruction Word Count Distribution")
    axes[0].axvline(np.mean(word_counts), color='#ff5252', linestyle='--', label=f'Mean: {np.mean(word_counts):.1f}')
    axes[0].legend()

    axes[1].hist(char_counts, bins=30, color='#00d2ff', alpha=0.8, edgecolor='#0099cc')
    axes[1].set_xlabel("Character Count")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Instruction Character Count Distribution")
    axes[1].axvline(np.mean(char_counts), color='#ff5252', linestyle='--', label=f'Mean: {np.mean(char_counts):.1f}')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "instruction_distributions.png"), dpi=150,bbox_inches='tight')
    plt.close()
    print(f"  Saved instruction distributions")

    # ── 2. Turn Index Distribution ──
    if "turn_index" in train.column_names:
        turns = train["turn_index"]
        turn_counts = Counter(turns)

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(
            [str(k) for k in sorted(turn_counts.keys())],
            [turn_counts[k] for k in sorted(turn_counts.keys())],
            color=['#6c63ff', '#00d2ff', '#00e676', '#ffab00', '#ff5252'][:len(turn_counts)],
            edgecolor='white',
            linewidth=0.5,
        )
        ax.set_xlabel("Turn Index")
        ax.set_ylabel("Number of Samples")
        ax.set_title("Multi-Turn Edit Distribution")
        
        for bar, count in zip(bars, [turn_counts[k] for k in sorted(turn_counts.keys())]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                    str(count), ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "turn_distribution.png"), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved turn distribution")

    # ── 3. Common Words in Instructions ──
    all_words = ' '.join(instructions).lower().split()
    # Filter stopwords
    stopwords = {'the', 'a', 'an', 'to', 'of', 'in', 'and', 'is', 'it', 'on', 'with', 'for', 'as', 'at', 'by', 'from', 'that', 'this'}
    filtered_words = [w for w in all_words if w not in stopwords and len(w) > 2]
    word_freq = Counter(filtered_words).most_common(20)

    fig, ax = plt.subplots(figsize=(12, 6))
    words, counts = zip(*word_freq)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(words)))
    ax.barh(range(len(words)), counts, color=colors)
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    ax.invert_yaxis()
    ax.set_xlabel("Frequency")
    ax.set_title("Top 20 Words in Edit Instructions")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "word_frequency.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved word frequency chart")

    # ── 4. Print Summary Statistics ──
    print("\n" + "=" * 60)
    print("📊 DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total training samples:     {len(train)}")
    print(f"  Total dev samples:          {len(dev)}")
    print(f"  Avg instruction length:     {np.mean(word_counts):.1f} words")
    print(f"  Min instruction length:     {min(word_counts)} words")
    print(f"  Max instruction length:     {max(word_counts)} words")
    if "turn_index" in train.column_names:
        print(f"  Multi-turn distribution:")
        for turn in sorted(turn_counts.keys()):
            pct = turn_counts[turn] / len(train) * 100
            print(f"    Turn {turn}: {turn_counts[turn]} ({pct:.1f}%)")
    print(f"\n  Top 10 instruction words:")
    for word, count in word_freq[:10]:
        print(f"    {word:20s} {count}")
    print("=" * 60)
    print(f"\n  Analysis saved to: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Analyze MagicBrush dataset")
    parser.add_argument("--cache_dir", type=str, default="./data/cache")
    parser.add_argument("--output_dir", type=str, default="./outputs/analysis")
    args = parser.parse_args()

    analyze_dataset(args.cache_dir, args.output_dir)


if __name__ == "__main__":
    main()
