import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# This module is AI generated

def plot_macro_f1_boxplot(baseline_f1s, variant_f1s, output_path, title='Macro F1-Score Stability Comparison (N = 5 Runs)', ylim=(0.25, 0.45)):
    """
    Plots a boxplot comparing the Macro F1-Score distributions of Baseline vs Variant.
    Uses 'tick_labels' to address the Matplotlib 3.9+ deprecation warning.
    """
    plt.figure(figsize=(7, 6))
    
    data = [baseline_f1s, variant_f1s]
    tick_labels = ['Baseline MLP', 'Variant MLP\n(Logit-Adj + Weighted Loss)']
    
    # Create the boxplot with custom aesthetics
    box = plt.boxplot(data, patch_artist=True, tick_labels=tick_labels, showmeans=True, widths=0.4,
                      meanprops={"marker":"o", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":"8"})
    
    colors = ['#8c8c8c', '#1f4e79'] # Gray for Baseline, Navy for Variant
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        
    for median in box['medians']:
        median.set(color='red', linewidth=2)
        
    plt.title(title, fontsize=13, fontweight='bold', pad=15)
    plt.ylabel('Macro F1-Score', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.ylim(ylim[0], ylim[1])
    
    # Add mean label to legend
    plt.plot([], [], 'o', color='white', markeredgecolor='black', markersize=8, label='Mean')
    plt.plot([], [], '-', color='red', linewidth=2, label='Median')
    plt.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Boxplot to: {output_path}")

def plot_per_class_f1_bar(base_mean, base_std, var_mean, var_std, class_names, output_path, title='Per-Class F1-Score Performance Comparison with Standard Deviation Error Bars'):
    """
    Plots a grouped bar chart with error bars showing the Per-Class F1-Scores.
    """
    plt.figure(figsize=(12, 6.5))
    
    x = np.arange(len(class_names))
    width = 0.35  # width of the bars
    
    # Plot bars with yerr (error bars representing standard deviation)
    plt.bar(x - width/2, base_mean, width, yerr=base_std, label='Baseline MLP', 
            color='#8c8c8c', edgecolor='black', alpha=0.85, capsize=4, error_kw={'elinewidth':1.5, 'capthick':1.5})
    plt.bar(x + width/2, var_mean, width, yerr=var_std, label='Variant MLP (Proposed)', 
            color='#1f4e79', edgecolor='black', alpha=0.9, capsize=4, error_kw={'elinewidth':1.5, 'capthick':1.5})
    
    plt.xlabel('Intrusion Detection Categories (Classes 0-9)', fontsize=12, labelpad=10)
    plt.ylabel('F1-Score', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    plt.xticks(x, class_names, rotation=30, ha='right', fontsize=10)
    plt.ylim(0.0, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', fontsize=11, frameon=True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Per-Class F1-Score Bar Chart to: {output_path}")

def plot_confusion_matrices(base_cm_avg, var_cm_avg, class_names, output_path, 
                            suptitle='Row-Normalized Confusion Matrix Heatmaps (Recall by Class)',
                            baseline_title='Baseline MLP: Normalized Confusion Matrix',
                            variant_title='Variant MLP: Normalized Confusion Matrix'):
    """
    Plots a row-normalized confusion matrix heatmap subplot (1x2) for both models.
    Adjusts layout parameters to prevent overlapping suptitle and clipped labels.
    """
    # Normalize row-wise (by true label)
    base_cm_norm = base_cm_avg / (base_cm_avg.sum(axis=1, keepdims=True) + 1e-12)
    var_cm_norm = var_cm_avg / (var_cm_avg.sum(axis=1, keepdims=True) + 1e-12)
    
    # Increased figure height to 10 to provide plenty of vertical space
    fig, axes = plt.subplots(1, 2, figsize=(18, 10))
    
    # 1. Baseline Heatmap
    sns.heatmap(base_cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], cbar=True, square=True, annot_kws={"size": 9})
    axes[0].set_title(baseline_title, fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel('Predicted Label', fontsize=12, labelpad=15)
    axes[0].set_ylabel('True Label', fontsize=12, labelpad=15)
    axes[0].tick_params(axis='x', rotation=30, labelsize=10)
    axes[0].tick_params(axis='y', rotation=0, labelsize=10)
    
    # 2. Variant Heatmap
    sns.heatmap(var_cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], cbar=True, square=True, annot_kws={"size": 9})
    axes[1].set_title(variant_title, fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel('Predicted Label', fontsize=12, labelpad=15)
    axes[1].set_ylabel('True Label', fontsize=12, labelpad=15)
    axes[1].tick_params(axis='x', rotation=30, labelsize=10)
    axes[1].tick_params(axis='y', rotation=0, labelsize=10)
    
    # Render suptitle higher up (y=0.98) but subplots adjusted to start lower (top=0.85) to avoid overlap
    fig.suptitle(suptitle, fontsize=18, fontweight='bold', y=0.98)
    
    # Adjust layout manually to guarantee zero overlap and no clipping
    # top=0.85 leaves 15% space at the top for the suptitle (at y=0.98)
    # bottom=0.20 leaves 20% space at the bottom for rotated labels and x-axis labels
    fig.subplots_adjust(top=0.85, bottom=0.20, left=0.08, right=0.98, wspace=0.18)
    
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Normalized Confusion Matrix Heatmaps to: {output_path}")
