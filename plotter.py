import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import norm
import statsmodels.api as sm
import math
import os

FONT = "Calibri"
def plot_distribution(df_real, df_synthetic, column_name, max_bins=None, log_scale=False, compare=False):
    """
    Plot the distribution of a specified column in both real and synthetic DataFrames.

    Parameters:
    - df_real (pd.DataFrame): The DataFrame containing real data.
    - df_synthetic (pd.DataFrame): The DataFrame containing synthetic data.
    - column_name (str): The name of the column to plot.
    - max_bins (int, optional): The maximum number of bins to use in the histogram. Defaults to None.
    - log_scale (bool, optional): Whether to take the log scale of values. Defaults to False.

    Returns:
    - None
    """
    # Get unique values from both DataFrames
    unique_values_real = df_real[column_name].unique()
    unique_values_synthetic = df_synthetic[column_name].unique()
    df_real_temp = df_real.copy()
    df_synthetic_temp = df_synthetic.copy()

    # Apply log transformation if specified and handle zero values
    if log_scale:
        df_real_temp[column_name] = df_real_temp[column_name].replace(0, 1e-2)  # Replace 0 with a small value to avoid log(0)
        df_real_temp[column_name] = np.log(df_real_temp[column_name])
        df_synthetic_temp[column_name] = df_synthetic_temp[column_name].replace(0, 1e-2)
        df_synthetic_temp[column_name] = np.log(df_synthetic_temp[column_name])

    # Calculate the number of bins based on the minimum of max_bins and unique values count
    if max_bins is None:
        num_bins = min(len(unique_values_real), len(unique_values_synthetic))
    else:
        num_bins = min(max_bins, len(unique_values_real), len(unique_values_synthetic))

    # Calculate histogram for real data (without plotting)
    hist_real, bins_real = np.histogram(df_real_temp[column_name], bins=num_bins, density=True)

    # Calculate histogram for synthetic data (without plotting)
    hist_synthetic, bins_synthetic = np.histogram(df_synthetic_temp[column_name], bins=num_bins, density=True)

    # Determine the range for the y-axis
    y_min = 0
    y_max = max(max(hist_real), max(hist_synthetic))*1.05

    if compare:
        fig, ax = plt.subplots()
        # Plot the histograms

        sns.histplot(df_real_temp[column_name], kde=True, ax=ax, label='Real data', color='blue', alpha=0.5)
        sns.histplot(df_synthetic_temp[column_name], kde=True, ax=ax, label='Syn data', color='orange', alpha=0.5)
        ax.set_xlabel(column_name)
        ax.set_ylabel('Frequency')
        fig.suptitle(f'Distribution of {column_name}', fontsize=16)
        ax.set_xlim(0, 15)
        fig.show()

    else:
        # Create a figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        # Plot the distribution of real data
        ax1.hist(df_real_temp[column_name], bins=num_bins, color='blue', alpha=0.7, density=True)
        ax1.set_title('Real Data Distribution')
        ax1.set_xlabel(column_name)
        ax1.set_ylabel('Frequency')
        ax1.set_ylim(y_min, y_max)

        # Plot the distribution of synthetic data
        ax2.hist(df_synthetic_temp[column_name], bins=num_bins, color='green', alpha=0.7, density=True)
        ax2.set_title('Synthetic Data Distribution')
        ax2.set_xlabel(column_name)
        ax2.set_ylabel('Frequency')
        ax2.set_ylim(y_min, y_max)

        # Set a common y-axis label for both subplots
        fig.text(0.5, 0.04, column_name, ha='center')
        fig.suptitle(f'Distribution of {column_name}', fontsize=16)

    plt.tight_layout()
    plt.show()


def qq_plot_multiple(data1, data2, column_names=None, log=True, font_size=15):
    """
    Generates side-by-side QQ‐plots for each column in `column_names`,
    comparing data1 vs. data2 with optional log‐transformation. Styling is
    tailored for academic publication (serif fonts, thin spines, outward ticks,
    hollow markers, subtle reference line, etc.).
    """
    # Validate input
    if not isinstance(column_names, list):
        raise ValueError("Column names should be provided as a list.")

    # === Apply a consistent publication style ===
    plt.style.use('seaborn-whitegrid')
    plt.rcParams.update({
        'font.family': FONT,
        'font.size': font_size,
        'axes.labelsize': font_size+1,
        'axes.titlesize': font_size+4,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'lines.linewidth': 1.0,
        'axes.grid': False,
    })

    num_columns = len(column_names)
    # Make each subplot roughly 5×5 inches
    fig_width = 5 * num_columns
    fig_height = 5

    fig, axes = plt.subplots(1, num_columns, figsize=(fig_width, fig_height), squeeze=False)
    axes = axes.flatten()

    for ax, column_name in zip(axes, column_names):
        # Extract and (optionally) log‐transform each column
        if log:
            x = np.log(data1[column_name] + 1e-9).clip(lower=1)
            y = np.log(data2[column_name] + 1e-9).clip(lower=1)
        else:
            x = data1[column_name].copy()
            y = data2[column_name].copy()

        # 1) Draw the default QQ‐plot (with a 45° line)
        sm.qqplot_2samples(
            x,
            y,
            line='45',
            ax=ax,
            xlabel=f'Log {column_name} (Real)' if log else f'{column_name} (Real)',
            ylabel=f'Log {column_name} (Synthetic)' if log else f'{column_name} (Synthetic)'
        )

        # 2) The artist order is: [points_as_Line2D, reference_line_as_Line2D].
        #    Grab both so we can restyle them.
        lines = ax.get_lines()
        if len(lines) >= 2:
            scatter_line = lines[0]
            ref_line = lines[1]

            # 2a) Tweak the scatter (hollow circles, black edge, no connecting line)
            scatter_line.set_linestyle('')           # remove any connecting line
            scatter_line.set_marker('o')
            scatter_line.set_markerfacecolor('none')
            scatter_line.set_markeredgecolor('black')
            scatter_line.set_markersize(2)

            # 2b) Tweak the 45° reference line (light gray, dashed, thin)
            ref_line.set_color('gray')
            ref_line.set_linestyle('--')
            ref_line.set_linewidth(1)

        # Title, aspect, and tick label size
        ax.set_title(f'QQ Plot — {column_name}', pad=8)
        ax.set_aspect('equal', 'box')
        ax.tick_params(axis='both', which='major', labelsize=font_size)

    plt.tight_layout()

    save_path = os.path.join("results", "QQ-plot")
    plt.savefig(save_path, bbox_inches='tight')

    plt.show()



def pp_plot_multiple(data1, data2, column_names=None, log=True, font_size=15):
    """
    Generates side‐by‐side PP‐plots for each column in `column_names`,
    comparing data1 vs. data2 with optional log‐transformation. Styling is
    tailored for academic publication (serif fonts, thin spines, outward ticks,
    hollow markers, subtle reference line, etc.).

    For each column:
      1. (Optional) log‐transform both samples (floor at 1 after log).
      2. Compute a combined sorted array of all observed values.
      3. Compute F1(z) = proportion of data1 ≤ z, and F2(z) = proportion of data2 ≤ z.
      4. Plot (F1, F2) as hollow circles and draw a 45° gray dashed reference line.
    """

    # 1) Input validation
    if not isinstance(column_names, list):
        raise ValueError("Column names should be provided as a list.")

    # 2) Publication‐style rcParams (same as qq_plot_multiple)
    plt.style.use('seaborn-whitegrid')
    plt.rcParams.update({
        'font.family': FONT,
        'font.size': font_size,
        'axes.labelsize': font_size+1,
        'axes.titlesize': font_size+4,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'lines.linewidth': 1.0,
        'axes.grid': False,
    })

    num_columns = len(column_names)
    fig_width = 5 * num_columns
    fig_height = 5
    fig, axes = plt.subplots(1, num_columns, figsize=(fig_width, fig_height), squeeze=False)
    axes = axes.flatten()

    for ax, column_name in zip(axes, column_names):
        # 3) Extract and (optionally) log‐transform
        if log:
            x = np.log(data1[column_name] + 1e-9).clip(lower=1)
            y = np.log(data2[column_name] + 1e-9).clip(lower=1)
        else:
            x = data1[column_name].copy()
            y = data2[column_name].copy()

        # 4) Build combined sorted values
        combined = np.sort(np.concatenate([x.values, y.values]))

        # 5) Compute empirical CDFs at each point in "combined"
        #    For efficiency, use searchsorted on sorted arrays:
        x_sorted = np.sort(x.values)
        y_sorted = np.sort(y.values)
        n1 = len(x_sorted)
        n2 = len(y_sorted)

        # For each z in combined, F1 = (# of x_sorted ≤ z) / n1
        #                     F2 = (# of y_sorted ≤ z) / n2
        # np.searchsorted returns an index i where combined[i] would be inserted,
        # so (i) = count of values ≤ combined[i] if side='right'.
        cdf1 = np.searchsorted(x_sorted, combined, side='right') / n1
        cdf2 = np.searchsorted(y_sorted, combined, side='right') / n2

        # 6) Plot PP points
        ax.plot(
            cdf1,
            cdf2,
            marker='o',
            linestyle='',
            markerfacecolor='none',
            markeredgecolor='black',
            markersize=2
        )

        # 7) Plot the 45° reference line
        ax.plot(
            [0, 1],
            [0, 1],
            color='gray',
            linestyle='--',
            linewidth=1,
            zorder=0
        )

        # 8) Labels, title, aspect, ticks
        xlabel = f'F Real(log {column_name})' if log else f'F Real({column_name})'
        ylabel = f'F Synthetic(log {column_name})' if log else f'F Synthetic({column_name})'
        ax.set_xlabel(xlabel, labelpad=6)
        ax.set_ylabel(ylabel, labelpad=6)
        ax.set_title(f'PP Plot — {column_name}', pad=8)
        ax.set_aspect('equal', 'box')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(axis='both', which='major', labelsize=font_size)

    plt.tight_layout()

    save_path = os.path.join("results", "PP-plot")
    plt.savefig(save_path, bbox_inches='tight')

    plt.show()

def plot_real_vs_synthetic_histograms(real_data, synthetic_data, continuous_columns=[], discrete_columns=[], nb_bins=20):
    num_continuous = len(continuous_columns)
    num_discrete = len(discrete_columns)
    num_rows_continuous = (num_continuous + 2) // 3
    num_rows_discrete = (num_discrete + 2) // 3

    # Calculate the total number of rows needed for subplots
    num_rows = num_rows_continuous + num_rows_discrete

    # Create subplots
    fig, axes = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))

    # Flatten the 2D array of axes
    axes = axes.flatten()

    # Loop through all columns (continuous and discrete) and create histograms
    for i, column in enumerate(continuous_columns + discrete_columns):
        if i >= len(axes):
            break  # Break the loop if we don't have enough subplots for all columns

        ax = axes[i]
        kde_flag = True
        if column in continuous_columns:
            # Calculate bin edges individually for each continuous variable
            combined_data = pd.concat([real_data[column], synthetic_data[column]])
            min_value = combined_data.min()
            max_value = combined_data.max()
            bin_edges = [min_value + j * (max_value - min_value) / nb_bins for j in range(nb_bins+1)]  # 30 bins
            print(bin_edges)
            if column == "AY":
                kde_flag = False
            else:
                kde_flag = True
            sns.histplot(real_data[column], bins=bin_edges, kde=kde_flag,  kde_kws={'bw_adjust': 2}, ax=ax, label='Real Data', color='blue')
            sns.histplot(synthetic_data[column], bins=bin_edges, kde=kde_flag,  kde_kws={'bw_adjust': 2}, ax=ax, label='Synthetic Data', color='orange')
        else:
            sns.histplot(real_data[column], bins=nb_bins, ax=ax, label='Real Data', color='blue', discrete=True)
            sns.histplot(synthetic_data[column], bins=nb_bins, ax=ax, label='Synthetic Data', color='orange', discrete=True)
        ax.set_title(f'Histogram for {column}', fontsize=14)  # Bigger font size
        ax.set_xlabel('', fontsize=12)  # Bigger font size
        ax.legend(fontsize=12)  # Bigger font size

    # Remove empty subplots
    for j in range(num_continuous + num_discrete, len(axes)):
        fig.delaxes(axes[j])

    # Adjust layout and show the plot
    plt.tight_layout()

    # Save the figure
    plt.savefig('results/density_comparison.png')
    plt.show()

def plot_real_vs_synthetic_histograms_exclude_negative(real_data, synthetic_data, continuous_columns, discrete_columns, nb_bins=15, take_log=True):
    num_continuous = len(continuous_columns)
    num_discrete = len(discrete_columns)
    num_rows_continuous = (num_continuous + 2) // 3
    num_rows_discrete = (num_discrete + 2) // 3
    nb_bins = nb_bins

    # Calculate the total number of rows needed for subplots
    num_rows = num_rows_continuous + num_rows_discrete

    # Create subplots
    fig, axes = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))

    # Flatten the 2D array of axes
    axes = axes.flatten()

    # Loop through all columns (continuous and discrete) and create histograms
    for i, column in enumerate(continuous_columns + discrete_columns):
        if i >= len(axes):
            break  # Break the loop if we don't have enough subplots for all columns

        ax = axes[i]

        if column in continuous_columns:
            # Exclude negative values
            non_negative_real_data = real_data[real_data[column] >= 0.01][column]
            non_negative_synthetic_data = synthetic_data[synthetic_data[column] >= 0.01][column]

            if take_log:
                non_negative_real_data = np.log(non_negative_real_data + 1e-6)
                non_negative_synthetic_data = np.log(non_negative_synthetic_data + 1e-6)

            # Calculate bin edges individually for each continuous variable
            combined_data = pd.concat([non_negative_real_data, non_negative_synthetic_data])
            min_value = combined_data.min()
            max_value = combined_data.max()
            bin_edges = [min_value + j * (max_value - min_value) / nb_bins for j in range(nb_bins+1)]  # 30 bins

            sns.histplot(non_negative_real_data, bins=bin_edges, kde=True, ax=ax, label='Real Data', color='blue')
            sns.histplot(non_negative_synthetic_data, bins=bin_edges, kde=True, ax=ax, label='Synthetic Data', color='orange')
        else:
            # Exclude negative values
            non_negative_real_data = real_data[real_data[column] >= 0][column]
            non_negative_synthetic_data = synthetic_data[synthetic_data[column] >= 0][column]

            sns.histplot(non_negative_real_data, bins=nb_bins, ax=ax, label='Real Data', color='blue', discrete=True)
            sns.histplot(non_negative_synthetic_data, bins=nb_bins, ax=ax, label='Synthetic Data', color='orange', discrete=True)
        ax.set_title(f'Histogram for {column}', fontsize=14)  # Bigger font size
        ax.set_xlabel('Log value', fontsize=12)  # Bigger font size
        ax.legend(fontsize=12)  # Bigger font size

    # Remove empty subplots
    for j in range(num_continuous + num_discrete, len(axes)):
        fig.delaxes(axes[j])

    # Adjust layout and show the plot
    plt.tight_layout()

    # Save the figure
    plt.savefig('results/density_comparison_exclude_negative.png')
    plt.show()


def plot_barplots_new(
    dataset,
    y_column,
    x_columns,
    save_filename=None,
    font_size=15,
    plot_title="Synthetic data payment dependencies"
):
    """
    Generates a grid of barplots (up to 3 columns per row), plotting each
    x_column against y_column. Styling is tailored for academic publication:
      • Serif fonts (e.g., Times)
      • Thin spines (no top/right), ticks pointing outward
      • Bars in light grey
      • Consistent font sizes for titles and tick labels
      • Subplots of ~5×5 inches each
      • X‐tick labels rotated 45°
      • If there are many categories on the x‐axis, some labels are skipped
        (only every nth label is shown) to prevent overlap.
      • A customizable figure‐level title (default: "Synthetic data payment dependencies")

    Parameters
    ----------
    dataset : pandas.DataFrame
        The DataFrame containing all columns.
    y_column : str
        Name of the numeric column to plot on the y‐axis.
    x_columns : list of str
        List of categorical columns to plot on the x‐axis (one subplot per column).
    save_filename : str or None, default None
        If provided, the figure is saved under "results/<save_filename>". Must end
        with a valid image extension (e.g., ".png", ".pdf").
    font_size : int, default 10
        Base font size for titles and y‐axis labels; x‐tick labels will be slightly smaller.
    plot_title : str, default "Synthetic data payment dependencies"
        The overall title placed above all subplots.
    """

    # Validate input
    if not isinstance(x_columns, list):
        raise ValueError("`x_columns` must be provided as a list of column names.")

    num_x_columns = len(x_columns)
    if num_x_columns == 0:
        raise ValueError("At least one column name must be provided in `x_columns`.")

    # === Publication‐style rcParams ===
    plt.style.use('seaborn-whitegrid')  # light background with subtle grid
    plt.rcParams.update({
        'font.family': FONT,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'axes.titlesize': font_size + 2,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': True,
        'axes.spines.bottom': True,
        'lines.linewidth': 1.0,
        'axes.grid': False,
    })

    # Determine grid layout: up to 3 columns per row
    num_cols = min(num_x_columns, 3)
    num_rows = math.ceil(num_x_columns / 3)

    # Each subplot ~5×5 inches => figure dimensions (+ extra for title)
    fig_width = 5 * num_cols
    fig_height = 5 * num_rows + 0.5  # a little extra vertical space
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height), squeeze=False)

    # Add the overall title (suptitle)
    fig.suptitle(plot_title, fontsize=font_size + 4)

    axes = axes.ravel()

    # Define a light grey for bars
    bar_color = "#BDBDBD"
    edge_color = "black"

    # Slightly smaller size for x‐tick labels
    xtick_label_size = max(font_size - 2, 6)

    for i, x_column in enumerate(x_columns):
        ax = axes[i]

        # Plot barplot: categorical x_column vs. numeric y_column
        sns.barplot(
            x=x_column,
            y=y_column,
            data=dataset,
            ax=ax,
            color=bar_color,
            edgecolor=edge_color
        )

        # Title for each subplot (slightly larger than base)
        ax.set_title(f'{x_column} vs. {y_column}', pad=8, fontsize=font_size + 2)

        # Rotate x‐tick labels 45°, smallest reasonable font
        labels = ax.get_xticklabels()
        plt.setp(labels, rotation=45, ha='right', fontsize=xtick_label_size)

        # If too many labels, show only every nth label
        n_labels = len(labels)
        if n_labels > 10:
            skip = math.ceil(n_labels / 10)
            for idx, lab in enumerate(labels):
                if idx % skip != 0:
                    lab.set_visible(False)

        # Y‐tick labels with base font size
        ax.tick_params(axis='y', labelsize=font_size)

        # Axis labels (slightly larger than base)
        ax.set_xlabel(x_column, fontsize=font_size + 1)
        ax.set_ylabel(y_column, fontsize=font_size + 1)

        # Ensure bars aren’t cut off
        ax.margins(x=0.01)

    # Remove any unused subplots if x_columns < num_rows * num_cols
    for j in range(num_x_columns, num_rows * num_cols):
        fig.delaxes(axes[j])

    # Leave room at the top (5% of figure height) for the suptitle
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Save if requested
    if save_filename:
        save_path = os.path.join("results", save_filename)
        plt.savefig(save_path, bbox_inches='tight')
        print(f'Plot saved as {save_path}')

    plt.show()


def plot_real_vs_synthetic_histograms_v2(
    real_df,
    synth_df,
    continuous_cols,
    discrete_cols=None,
    bins=15,
    take_log=True,
    figsize=(15, 10),
):
    """
    Compare real vs synthetic distributions for continuous (and optional discrete) columns.
    - Uses Seaborn's 'whitegrid' style and 'talk' context for presentation.
    - Overlays histograms (density normalized), KDEs, and mean lines.
    """
    discrete_cols = discrete_cols or []
    all_cols = continuous_cols + discrete_cols
    n = len(all_cols)
    cols = 3
    rows = (n + cols - 1) // cols

    # Set up aesthetic
    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=1.1)
    palette = {"Real": "#4C72B0", "Synthetic": "#DD8452"}

    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()

    for i, col in enumerate(all_cols):
        ax = axes[i]
        # select & filter
        if col in continuous_cols:
            r = real_df[real_df[col] >= 0.01][col]
            s = synth_df[synth_df[col] >= 0.01][col]
            if take_log:
                r = np.log(r + 1e-6)
                s = np.log(s + 1e-6)
            xlabel = f"{'Log ' if take_log else ''}{col}"
        else:
            # discrete
            r = real_df[real_df[col] >= 0][col]
            s = synth_df[synth_df[col] >= 0][col]
            xlabel = col

        # global bin edges for fair comparison
        combined = pd.concat([r, s])
        lo, hi = combined.min(), combined.max()
        edges = np.linspace(lo, hi, bins + 1)

        # histogram (density) as step + fill
        sns.histplot(
            r,
            bins=edges,
            stat="density",
            element="step",
            fill=True,
            alpha=0.4,
            color=palette["Real"],
            label="Real",
            ax=ax,
        )
        sns.histplot(
            s,
            bins=edges,
            stat="density",
            element="step",
            fill=True,
            alpha=0.4,
            color=palette["Synthetic"],
            label="Synthetic",
            ax=ax,
        )

        # KDE overlays
        sns.kdeplot(r, lw=2, ax=ax, color=palette["Real"])
        sns.kdeplot(s, lw=2, ax=ax, color=palette["Synthetic"])

        # mean lines
        ax.axvline(r.mean(), color=palette["Real"], ls="--", lw=1.5)
        ax.axvline(s.mean(), color=palette["Synthetic"], ls="--", lw=1.5)

        # titles & labels
        ax.set_title(col, pad=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(frameon=True)

    # turn off unused axes
    for j in range(n, rows * cols):
        axes[j].set_visible(False)

    plt.tight_layout()
    return fig, axes