from helper.utils import *
from data_postmod import *
from plotter import *

# payment_col = ["Pay00", "Pay01", "PayX"]
# payment_col = ["Pay_tot"]
payment_col = ["Pay00", "Pay01", "Pay02", "Pay03", "Pay04", "Pay05", "Pay06",
               "Pay07", "Pay08", "Pay09", "Pay10", "Pay11"]
open_col = ["Open00", "Open01", "Open02", "Open03", "Open04", "Open05", "Open06",
            "Open07", "Open08", "Open09", "Open10", "Open11"]

real_file = "./data/real_world/claims/train.csv"
syn_file = "./results/CausalTGAN_syn_data.csv"
# syn_file = "./results/syn_data_4.csv"
real_data = pd.read_csv(real_file)
real_data = payment_transform_inverse(real_data, payment_col, drop_new=True, mode='root', root=4, cumul=False)
syn_data = pd.read_csv(syn_file)
syn_data = payment_transform_inverse(syn_data, payment_col, drop_new=True, mode='root', root=4, cumul=False)


# syn_data = update_CY_column(syn_data)
# real_data = update_CY_column(real_data)
real_data = add_close_year(real_data, open_col)
syn_data = add_close_year(syn_data, open_col)

# syn_data = enforce_zero(syn_data)

# syn_data = impose_bounds(real_data, syn_data, "Pay00")
syn_data = impose_bounds(real_data, syn_data, "age")
syn_data = impose_bounds(real_data, syn_data, "AY")

real_data, syn_data = reduce_dataframe_size(real_data, syn_data, 1000000)

syn_data.to_csv("./results/syn_data.csv", index=False)
real_data.to_csv("./results/real_data.csv", index=False)
syn_data.to_csv(r"C:\Users\u0149886\OneDrive - KU Leuven\Documents\R code\syn_data.csv", index=False)
real_data.to_csv(r"C:\Users\u0149886\OneDrive - KU Leuven\Documents\R code\real_data.csv", index=False)

################################################################
# Continuous

print(percentage_of_specific_values(real_data))
print(percentage_of_specific_values(syn_data))

calculate_column_statistics(real_data, "Pay00", exclude_percent=1)
calculate_column_statistics(syn_data, "Pay00", exclude_percent=1)

calculate_column_statistics(real_data, "Pay01", exclude_percent=1)
calculate_column_statistics(syn_data, "Pay01", exclude_percent=1)

real_data["Pay_Sum"] = real_data[["Pay00", "Pay01", "Pay02", "Pay03", "Pay04", "Pay05", "Pay06",
               "Pay07", "Pay08", "Pay09", "Pay10", "Pay11"]].sum(axis=1)
syn_data["Pay_Sum"] = syn_data[["Pay00", "Pay01", "Pay02", "Pay03", "Pay04", "Pay05", "Pay06",
               "Pay07", "Pay08", "Pay09", "Pay10", "Pay11"]].sum(axis=1)
real_data["log_Pay_Sum"] = np.log(real_data["Pay_Sum"]+1e-6)
syn_data["log_Pay_Sum"] = np.log(syn_data["Pay_Sum"]+1e-6)

calculate_column_statistics(real_data, "Pay_Sum", exclude_percent=1)
calculate_column_statistics(syn_data, "Pay_Sum", exclude_percent=1)

calculate_column_statistics(real_data, "Pay02", exclude_percent=1)
calculate_column_statistics(syn_data, "Pay02", exclude_percent=1)

calculate_column_statistics(real_data, "Pay03", exclude_percent=1)
calculate_column_statistics(syn_data, "Pay03", exclude_percent=1)

calculate_column_statistics(real_data, "Pay04", exclude_percent=1)
calculate_column_statistics(syn_data, "Pay04", exclude_percent=1)

def plot_real_vs_synthetic_histograms_v2(
    real_df,
    synth_df,
    continuous_cols,
    discrete_cols=None,
    bins=15,
    take_log=True,
    remove_zeros=False,
    kde=True,
    kde_bw_adjust=1.5,   # <-- increase to smooth more (reduces tall spikes)
    figsize=(15, 10),
):
    """
    Compare real vs. synthetic distributions for continuous (and optional discrete) columns.

    Notes on KDE height:
    - KDE is a probability *density* (area=1), so its *peak* can exceed 1. This is normal for concentrated data
      or small bandwidths. Increase `kde_bw_adjust` to smooth more and reduce peak height.
    - We set `cut=0` so the KDE doesn't extend beyond the data range.

    Parameters
    ----------
    real_df, synth_df : pandas.DataFrame
    continuous_cols : list[str]
    discrete_cols : list[str] | None
    bins : int
    take_log : bool
        If True, apply log(x + 1e-6) to non-negative values for continuous columns (drop negatives in log mode).
    remove_zeros : bool
        If True, drop exact zeros before any transforms/plots.
    kde : bool
        If True, overlay KDE for continuous columns.
    kde_bw_adjust : float
        Multiplier for the default bandwidth (Scott's rule). Larger => smoother (lower peaks).
    figsize : tuple

    Returns
    -------
    fig, axes
    """
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    discrete_cols = discrete_cols or []
    all_cols = continuous_cols + discrete_cols
    n = len(all_cols)
    cols = 3
    rows = (n + cols - 1) // cols

    # Aesthetic
    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=1.1)
    palette = {"Real": "#4C72B0", "Synthetic": "#DD8452"}

    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i, col in enumerate(all_cols):
        ax = axes[i]

        # Extract original columns
        r_orig = real_df[col].copy()
        s_orig = synth_df[col].copy()

        # Optionally drop zeros from the original data (before any other handling)
        if remove_zeros:
            r_orig = r_orig[r_orig != 0]
            s_orig = s_orig[s_orig != 0]
            # To treat near-zeros as zero, consider np.isclose:
            # r_orig = r_orig[~np.isclose(r_orig, 0)]
            # s_orig = s_orig[~np.isclose(s_orig, 0)]

        # Transform / clean
        if col in continuous_cols:
            if take_log:
                # Keep only non-negative values for log and transform
                r = r_orig[r_orig >= 0].astype(float)
                s = s_orig[s_orig >= 0].astype(float)
                r = np.log(r + 1e-6)
                s = np.log(s + 1e-6)
                xlabel = f"Log {col}"
            else:
                r = r_orig.dropna()
                s = s_orig.dropna()
                xlabel = col
        else:
            # Discrete column: no log
            r = r_orig.dropna()
            s = s_orig.dropna()
            xlabel = col

        # Compute shared bin edges
        combined = pd.concat([r, s])
        if combined.empty:
            ax.set_visible(False)
            continue

        lo, hi = combined.min(), combined.max()
        if lo == hi:  # avoid seaborn errors on constant data
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, bins + 1)

        # Histograms (density) with fill
        sns.histplot(
            r, bins=edges, stat="density", element="step",
            fill=True, alpha=0.4, color=palette["Real"], label="Real", ax=ax
        )
        sns.histplot(
            s, bins=edges, stat="density", element="step",
            fill=True, alpha=0.4, color=palette["Synthetic"], label="Synthetic", ax=ax
        )

        # KDE overlays — same data as histograms (continuous only)
        if kde and (col in continuous_cols):
            r_kde = r[np.isfinite(r)]
            s_kde = s[np.isfinite(s)]

            def _can_kde(x):
                return len(x) > 1 and np.nanstd(x) > 0

            if _can_kde(r_kde):
                sns.kdeplot(
                    r_kde, lw=2, ax=ax, color=palette["Real"],
                    bw_adjust=kde_bw_adjust, cut=0, common_norm=False
                )
            if _can_kde(s_kde):
                sns.kdeplot(
                    s_kde, lw=2, ax=ax, color=palette["Synthetic"],
                    bw_adjust=kde_bw_adjust, cut=0, common_norm=False
                )

        # Titles & labels
        ax.set_title(col, pad=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")

    # Turn off any unused axes
    for j in range(n, rows * cols):
        axes[j].set_visible(False)

    # Shared legend
    legend_handles = [
        Patch(facecolor=palette["Real"], edgecolor="black", alpha=0.4, label="Real"),
        Patch(facecolor=palette["Synthetic"], edgecolor="black", alpha=0.4, label="Synthetic")
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=True,
        fontsize=12,
        bbox_to_anchor=(0.9, 0.95),
    )

    plt.tight_layout()
    return fig, axes


plot_real_vs_synthetic_histograms_v2(real_data, syn_data,  ["Pay00", "Pay01", "Pay02", "Pay03", "Pay04", "Pay_Sum"], [], remove_zeros=True)
plot_real_vs_synthetic_histograms_v2(real_data, syn_data,  ["Pay00", "Pay01", "Pay02", "Pay03", "Pay04", "Pay_Sum"], [], kde_bw_adjust=3, kde=False)
plot_real_vs_synthetic_histograms_v2(real_data, syn_data,  ["age", "AY"],
                                  ["AQ", "cc", "inj_part", "RepDel"], take_log=False, kde_bw_adjust=3)


syn_data["log(Pay_Sum)"] = np.log(syn_data["Pay_Sum"]+1)
real_data["log(Pay_Sum)"] = np.log(real_data["Pay_Sum"]+1)

plot_barplots_new(syn_data, "Pay_Sum", ["age", "AY", "AQ", "cc", "inj_part"],
                  save_filename="syn_barplots", plot_title="Synthetic data payment dependencies", font_size=15)

plot_barplots_new(real_data, "Pay_Sum", ["age", "AY", "AQ", "cc", "inj_part"],
                  save_filename="real_barplots", plot_title="Real data payment dependencies", font_size=15)

plot_barplots_new(syn_data, "log(Pay_Sum)", ["age", "AY", "AQ", "cc", "inj_part"],
                  save_filename="syn_barplots", plot_title="Synthetic data payment dependencies", font_size=15)

plot_barplots_new(real_data, "log(Pay_Sum)", ["age", "AY", "AQ", "cc", "inj_part"],
                  save_filename="syn_barplots", plot_title="Synthetic data payment dependencies", font_size=15)

qq_plot_multiple(real_data, syn_data, column_names=["Pay00", "Pay01", "Pay_Sum"], log=True, font_size=13)
pp_plot_multiple(real_data, syn_data, column_names=["Pay00", "Pay01", "Pay_Sum"], log=True, font_size=13)

# Payment

plot_real_vs_synthetic_histograms(real_data, syn_data, ["age", "AY", "log_Pay00", "log_Pay01", "log_Pay02", "log_Pay_Sum"], discrete_columns=[], nb_bins=30)

plot_real_vs_synthetic_histograms(real_data, syn_data, continuous_columns=[],
                                  discrete_columns=["AQ", "cc", "inj_part"])

plot_real_vs_synthetic_histograms(real_data, syn_data, ["age", "AY", "log_Pay00", "log_Pay01", "log_total"],
                                  ["AQ", "cc", "inj_part", "RepDel"], nb_bins=10)


plot_distribution(real_data, syn_data, "Pay00", max_bins=20, log_scale=True, compare=True)

# Age
plot_distribution(real_data, syn_data, "age", max_bins=None, compare=True)
plot_distribution(real_data, syn_data, "age", max_bins=None)
print_bounds(real_data, syn_data, "age")

# AY
plot_distribution(real_data, syn_data, "AY", compare=True)
print_bounds(real_data, syn_data, "AY")

# Discrete

plot_distribution(real_data, syn_data, "cc")
plot_distribution(real_data, syn_data, "inj_part")
plot_distribution(real_data, syn_data, "AQ")
plot_distribution(real_data, syn_data, "RepDel")

sns.set(style="darkgrid")
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.countplot(x="AY", data=real_data, ax=axes[0])
sns.countplot(x="AY", data=syn_data, ax=axes[1])
fig.show()
#
# ###############################################################
# # AQ okay as categorical
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.countplot(x="AQ", data=real_data, ax=axes[0])
# sns.countplot(x="AQ", data=syn_data, ax=axes[1])
# fig.show()
#
# ###############################################################
# # inj_part OK
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.countplot(x="inj_part", data=real_data, ax=axes[0])
# sns.countplot(x="inj_part", data=syn_data, ax=axes[1])
# fig.show()
#
# ###############################################################
# # rep_del okayish on a log scale
# sns.set(style="darkgrid")
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# a = sns.countplot(x="RepDel", data=real_data, ax=axes[0])
# a.set_yscale("log")
# a = sns.countplot(x="RepDel", data=syn_data, ax=axes[1])
# a.set_yscale("log")
#
# real_data["RepDel"].value_counts()
# syn_data["RepDel"].value_counts()
#
# ###############################################################
# # total claim amount
# # plots of real data are seriously affected by low amount of high RepDel values
#
# sns.barplot(x="RepDel", y="Tot_claims", data=real_data)
# sns.barplot(x="RepDel", y="Tot_claims", data=syn_data)
#
# ###############################################################
# # Raw data fitted by the model (no exp transform to use this)
#
# # fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# # sns.distplot(real_data["Pay00"], bins=20, ax=axes[0])
# # sns.distplot(syn_data["Pay00"], bins=20, ax=axes[1])
# # fig.show()
#
# ###############################################################
# # Payment distributions, logarithmic
# # If you remove the 0-cases, do they all look the same?
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.distplot(np.log(real_data["Pay00"]+1), bins=40, ax=axes[0])
sns.distplot(np.log(syn_data["Pay00"]+1), bins=40, ax=axes[1])
fig.show()
count_payments(real_data, "Pay00")
count_payments(syn_data, "Pay00")
#
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.distplot(np.log(real_data["Pay01"]+1), bins=20, ax=axes[0])
# sns.distplot(np.log(syn_data["Pay01"]+1), bins=20, ax=axes[1])
# fig.show()
# count_payments(real_data, "Pay01")
# count_payments(syn_data, "Pay01")
#
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.distplot(np.log(real_data["PayX"]+1), bins=20, ax=axes[0])
# sns.distplot(np.log(syn_data["PayX"]+1), bins=20, ax=axes[1])
# fig.show()
# count_payments(real_data, "PayX")
# count_payments(syn_data, "PayX")
#
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.distplot(np.log(real_data["Pay_tot"]+1), bins=20, ax=axes[0])
# syn_data.loc[syn_data['Pay_tot'] < 0, 'Pay_tot'] = 0
# sns.distplot(np.log(syn_data["Pay_tot"]+1), bins=20, ax=axes[1])
# fig.show()
# print_bounds(real_data, syn_data, column_name="Pay_tot")
# print_bounds(real_data, syn_data, column_name="Pay00")
# # TODO: how to solve to many non-zero claims?
# # TODO: either round down post sampling (ugly), only generate 0 or 1 (whether payment is done), or look at distributions that can handle this
# sns.barplot(x="RepDel", y="Nb_claims", data=real_data)
# sns.barplot(x="RepDel", y="Nb_claims", data=syn_data)
#
#
# ###############################################################
#
# # TODO: QQ plots?
#
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(x="age", y="Pay00", data=real_data, ax=axes[0])
sns.barplot(x="age", y="Pay00", data=syn_data, ax=axes[1])
fig.show()
#
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(x="cc", y="Pay00", data=real_data, ax=axes[0])
sns.barplot(x="cc", y="Pay00", data=syn_data, ax=axes[1])
fig.show()
#
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.barplot(x="AY", y="Pay00", data=real_data, ax=axes[0])
# sns.barplot(x="AY", y="Pay00", data=syn_data, ax=axes[1])
# fig.show()
#
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.barplot(x="AQ", y="Pay00", data=real_data, ax=axes[0])
# sns.barplot(x="AQ", y="Pay00", data=syn_data, ax=axes[1])
# fig.show()
#
# fig, axes = plt.subplots(1, 2, figsize=(15, 5))
# sns.barplot(x="inj_part", y="Pay00", data=real_data, ax=axes[0])
# sns.barplot(x="inj_part", y="Pay00", data=syn_data, ax=axes[1])
# fig.show()

pay00_real_sorted = real_data["Pay00"].sort_values()
exclude_rows = int(0.025 * len(pay00_real_sorted))

# Calculate the sum of the inner 90% of values
inner_sum = pay00_real_sorted.iloc[exclude_rows:-exclude_rows].sum()

print("Sum of inner 95% of values:", inner_sum)

print(real_data["Pay00"].sum())
print(syn_data["Pay00"].sum())
print(real_data["Pay01"].sum())
print(syn_data["Pay01"].sum())
# check the bottom 95% of the data
#####################################################################
#####################################################################


from scipy.stats import gaussian_kde

plt.rcdefaults()       # restore default rcParams
plt.style.use("default")  # ensure default style

payments = real_data["Pay00"]
payments = payments[payments > 0]
# payments = np.random.lognormal(mean=0, sigma=1, size=5000)

# Box–Cox transform
def box_cox(x, lam, eps=1e-6):
    if np.isclose(lam, 0.0):
        return np.log(x + eps)
    return ((x + eps) ** lam - 1) / lam

top_p = 99
lambdas = [0, 0.25, 0.33]

fig, ax = plt.subplots(figsize=(8, 5))
color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]

legend_handles, legend_labels = [], []

# Determine common zoom window (1–99th percentile across all λ)
all_transformed = np.concatenate([box_cox(payments, lam) for lam in lambdas])
left, right = np.percentile(all_transformed, [1, top_p])

for lam, color in zip(lambdas, color_cycle):
    transformed = box_cox(payments, lam)

    # Histogram (transparent fill)
    ax.hist(
        transformed,
        bins="auto",
        density=True,
        alpha=0.25,
        color=color
    )

    # KDE line
    kde = gaussian_kde(transformed)
    xs = np.linspace(left, right, 400)
    line, = ax.plot(xs, kde(xs), color=color, lw=2)

    # Collect handle/label for legend
    legend_handles.append(line)
    legend_labels.append(fr"$\lambda={lam}$")

ax.set_xlim(left, right)
ax.set_xlabel(r"Transformed payment $T_{\lambda}(x)$", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Box–Cox transformed distributions", fontsize=14)
ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax.legend(legend_handles, legend_labels, title="Power parameter", fontsize=10)

fig.tight_layout()

# Save PDF
path = "/results/boxcox_overlay_matched.pdf"
fig.savefig(path, format="pdf", bbox_inches="tight")
plt.show()
