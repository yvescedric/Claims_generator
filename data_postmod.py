import pandas as pd

def filter_dataframe_by_range(df, column_name, lower_bound, upper_bound):
    """
    Filter a DataFrame based on a specified column and range.

    Parameters:
    - df (pd.DataFrame): The input DataFrame.
    - column_name (str): The name of the column to filter.
    - lower_bound (int or float): The lower bound of the range.
    - upper_bound (int or float): The upper bound of the range.

    Returns:
    - pd.DataFrame: The filtered DataFrame.
    """
    filtered_df = df[(df[column_name] >= lower_bound) & (df[column_name] <= upper_bound)]
    return filtered_df


def get_column_bounds(df, column_name):
    """
    Get the minimum and maximum bounds of a specified column in a DataFrame.

    Parameters:
    - df (pd.DataFrame): The input DataFrame.
    - column_name (str): The name of the column.

    Returns:
    - tuple: A tuple containing the minimum and maximum bounds of the column.
    """
    min_value = df[column_name].min()
    max_value = df[column_name].max()
    return min_value, max_value


def impose_bounds(original_df, synthetic_df, column_name):
    """
    Impose the bounds of a specified column from the original DataFrame onto the synthetic DataFrame.

    Parameters:
    - original_df (pd.DataFrame): The original DataFrame containing the bounds.
    - synthetic_df (pd.DataFrame): The synthetic DataFrame to be modified.
    - column_name (str): The name of the column for which bounds will be imposed.

    Returns:
    - pd.DataFrame: The modified synthetic DataFrame with bounds imposed.
    """
    # Get the bounds from the original DataFrame
    min_bound, max_bound = get_column_bounds(original_df, column_name)

    # Impose the bounds on the synthetic DataFrame
    synthetic_df = filter_dataframe_by_range(synthetic_df, column_name, min_bound, max_bound)

    return synthetic_df


def reduce_dataframe_size(df1, df2, size=None):
    """
    Reduce the size of two DataFrames by random sampling to the minimum of specified size,
    size of the first DataFrame, and size of the second DataFrame.

    Parameters:
    - df1 (pd.DataFrame): The first DataFrame.
    - df2 (pd.DataFrame): The second DataFrame.
    - size (int, optional): The desired size for the resulting DataFrames. If None, the size is determined
      by the minimum of the specified size, size of df1, and size of df2.

    Returns:
    - pd.DataFrame: Reduced first DataFrame.
    - pd.DataFrame: Reduced second DataFrame.
    """
    if size is None:
        size = min(len(df1), len(df2))
    else:
        size = min(size, len(df1), len(df2))

    # Randomly sample rows to reduce the size
    df1_sampled = df1.sample(n=size, random_state=42)
    df2_sampled = df2.sample(n=size, random_state=42)

    return df1_sampled, df2_sampled


def enforce_zero(data):
    def update_values(row):
        columns = ["Pay00", "Pay01", "PayX"]
        conditions = ['Pay00_is_zero', 'Pay01_is_zero', 'PayX_is_zero']
        for column, condition in zip(columns, conditions):
            if row[condition]:
                row[column] = 0
        return row

    # Apply the function to each row in the DataFrame
    data = data.apply(update_values, axis=1)
    return data

def update_CY_column(df):
    # Conditions for updating 'CY' column
    condition_1 = (df[['Open00', 'Open01', 'OpenX']] == 0).all(axis=1)
    condition_2 = (df['Open00'] == 1) & (df[['Open01', 'OpenX']] == 0).all(axis=1)
    condition_3 = (df['Open00'] == 1) & (df['Open01'] == 1) & (df['OpenX'] == 0)

    # Update 'CY' column based on conditions, but only for rows where 'OpenX' is not 1
    df.loc[condition_1 & (df['OpenX'] != 1), 'CY'] = 0
    df.loc[condition_2 & (df['OpenX'] != 1), 'CY'] = 1
    df.loc[condition_3 & (df['OpenX'] != 1), 'CY'] = 2

    df['CY'] = df['CY'] + df['AY']

    return df

def add_close_year(df, boolean_columns):
    # Iterate over each row in the DataFrame
    for index, row in df.iterrows():
        last_zero_index = -1  # Initialize to -1 (no 0's found yet)
        # Iterate over boolean columns in reverse order
        for col in reversed(boolean_columns):
            if row[col] == 0:
                last_zero_index = boolean_columns.index(col)
            else:
                break
        # Calculate the new value and update the 'CY' column
        if last_zero_index != -1:
            df.at[index, 'CY'] = last_zero_index
        else:
            # If no 0's found, set 'CY' to the length of boolean_columns
            df.at[index, 'CY'] = len(boolean_columns) - 1

    # for some reason it outputs non-integers otherwise
    df['CY'] = df['CY'].astype(int)
    df['CY'] = df['CY'] + df['AY']
    return df


