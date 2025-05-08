import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns 
import os
from matplotlib.colors import to_rgb, to_hex

metrics=['accuracy', 'balanced_accuracy', 'sensitivity', 'precision', 'specificity', 'NPV', 'f1_score']
# read results dataframe for each of the models
df_0attr = pd.read_csv('/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/NoAttrArch32_k7_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr0/Test/TestResultsLungAmbition_Model7May_LungAmbSD1_B256_crop32NoAttrArch32_k9_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr0_split1_val_pat20LungAmbition_bootstrap_metrics_ci.csv')
df_1attr = pd.read_csv('/home/ubuntu/tenerife/data/ZZ_ICH_PrognosisMICCAI/Results/BinaryGCS_BinaryAge_Prognosis/fold_metrics_df_BinaryGCSBinaryAge_Prognosis_MulticlassOutput.csv')
df_10attr = pd.read_csv('/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/1AttrArch32_k7_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3/Test/TestResultsLungAmbition_Model8May_LungAmbSD1_B256_1PercAttrcrop32Arch32_k9_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3_split1_val_pat20LungAmbition_bootstrap_metrics_ci.csv')
df_100attr = pd.read_csv('/gpfs/projects/computacion/cobom/data/protoCapsExtension/OrdCaps_crop32_fromMarch25/Arch32_k9_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3/Test/TestResultsLungAmbition_Model15April_LungAmbSD1_B256_crop32Arch32_k9_BN2RoutCyclicLR_AdamW_BetaCrossEntropyLosseta05_lambdaAttr3_split1_val_pat20LungAmbition_bootstrap_metrics_ci.csv')

models = ['0 \% attr labels', '1 \% attr labels', '10 \% attr labels', '100 \% attr labels']
dataframes = [df_0attr, df_1attr, df_10attr, df_100attr]

mean_ci_data = {}
# Extract Mean, CI Lower, and CI Upper for each model
for model_name, df in zip(models, dataframes):
    df_filtered = df[df['Metric'].isin(metrics)].set_index('Metric')
    means = df_filtered['Mean']
    ci_lower = df_filtered['CI Lower']
    ci_upper = df_filtered['CI Upper']
    mean_ci_data[model_name] = (means, ci_lower, ci_upper)

# Construct DataFrames for plotting
mean_df = pd.DataFrame({model: data[0] for model, data in mean_ci_data.items()}, index=metrics)
ci_lower_df = pd.DataFrame({model: data[1] for model, data in mean_ci_data.items()}, index=metrics)
ci_upper_df = pd.DataFrame({model: data[2] for model, data in mean_ci_data.items()}, index=metrics)

# Plot the performance of each model in a grouped bar plot with error bars
def darken_color(color, amount=0.5):
    """
    Darkens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.
    
    Examples:
    >> darken_color('blue', 0.3)
    >> darken_color('#F034A3', 0.6)
    >> darken_color((.3,.55,.1), 0.5)
    """
    try:
        c = np.array(to_rgb(color))
        return to_hex(c * (1 - amount))
    except ValueError:
        raise ValueError("Invalid color format")

fig, ax = plt.subplots(figsize=(14, 6))
bar_width = 0.12
index = np.arange(len(metrics)) * 1.05
colors = sns.color_palette("colorblind", len(models))

# Plot bars with actual asymmetric CI error bars
for i, model in enumerate(mean_df.columns):
    lower_errors = mean_df[model] - ci_lower_df[model]
    upper_errors = ci_upper_df[model] - mean_df[model]
    error_bars = [lower_errors, upper_errors]
    
    bars = ax.bar(index + i * bar_width, mean_df[model], bar_width, label=model, color=colors[i])
    dark_color = darken_color(colors[i], 0.34)
    ax.errorbar(index + i * bar_width, mean_df[model], yerr=error_bars, fmt='none',
                ecolor=dark_color, capsize=5, capthick=2)

# Adjust labels and layout
metrics_labels = ['Accuracy', 'Balanced Accuracy', 'Sensitivity', 'Precision', 'Specificity', 'NPV', 'F1-score']
ax.set_xticks(index + bar_width * (len(models) - 1) / 2)
ax.set_xticklabels(metrics_labels, fontsize=18)
ax.legend(title='Models', fontsize=16, title_fontsize=18, loc='lower left', ncol=3)
ax.tick_params(axis='both', which='major', labelsize=18)
plt.xlim([min(index) - bar_width, max(index + bar_width * len(models))])
plt.ylim([0, 1])
plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.2)
plt.tight_layout()

plt.savefig(os.path.join('/gpfs/projects/computacion/cobom/data/ZZ_miriam/ProtoCapsExtension/AblationStudyAttr/figs', 'ablation_study.pdf'), bbox_inches="tight")
plt.show()