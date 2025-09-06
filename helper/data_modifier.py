import pandas as pd
import numpy as np
from helper.utils import payment_transform

PAYMENT_COL = ["Pay00", "Pay01", "Pay02", "Pay03", "Pay04", "Pay05", "Pay06",
               "Pay07", "Pay08", "Pay09", "Pay10", "Pay11"]
OPEN_COL = ["Open00", "Open01", "Open02", "Open03", "Open04", "Open05", "Open06",
            "Open07", "Open08", "Open09", "Open10", "Open11"]

save_file = "../data/real_world/claims/train.csv"


def log_transform(data, columns, constant=1e-6):
    data[columns] = np.log(data[columns]+constant)
    return data
    # for column in columns:
    #     data[column] = np.where(data[column] <= 0, 0, np.log(data[column] + constant))
    # return data


def exp_transform(data, columns, constant=1e-6):
    data[columns] = np.round(np.exp(data[columns]) - constant)
    return data
    # for column in columns:
    #     data[column] = np.where(data[column] == 0, 0, np.floor(np.exp(data[column]) - constant))
    # return data


def load_data(large=False, n=200000, limit_cat=False):
    if not large:
        real_file = "../data/real_world/claims/claims.csv"
        return pd.read_csv(real_file)
    else:
        real_file = "../data/real_world/claims/claims_1m.txt"
        data = pd.read_csv(real_file, sep=";")
        if limit_cat:
            data = data.drop(data[(data.cc > 6) |
                                  (data.inj_part > 16)].index)
        return data.sample(min(n, len(data)))


def drop_negative(data):
    data = data.drop(data[(data.Pay00 < 0) |
                          (data.Pay01 < 0) |
                          (data.Pay02 < 0) |
                          (data.Pay03 < 0) |
                          (data.Pay04 < 0) |
                          (data.Pay05 < 0) |
                          (data.Pay06 < 0) |
                          (data.Pay07 < 0) |
                          (data.Pay08 < 0) |
                          (data.Pay09 < 0) |
                          (data.Pay10 < 0) |
                          (data.Pay11 < 0)
                          ].index)
    return data


def transform_Pay3(data, open=True):
    # take together pay2+ cols
    pay2plus_col = ["Pay02", "Pay03", "Pay04", "Pay05", "Pay06", "Pay07", "Pay08", "Pay09", "Pay10", "Pay11"]
    data["PayX"] = data.loc[:,pay2plus_col].sum(axis=1)
    # reduce 2+ reporting delays
    data.loc[data['RepDel'] > 2, 'RepDel'] = 2

    OPEN_EXTRA = ["Open02", "Open03", "Open04", "Open05", "Open06", "Open07", "Open08", "Open09",
                  "Open10", "Open11"]
    if open:
        data = standard_drop(data, open=open)
        data = create_new_column(data, OPEN_EXTRA, "OpenX")
        data = add_close_year(data, OPEN_COL)
        data = data.drop(OPEN_EXTRA, axis=1)
    else:
        data = standard_drop(data)

    log_transform(data, ["Pay00", "Pay01", "PayX"])
    data = data.drop(pay2plus_col, axis=1)
    data = split_pay(data, ["Pay00", "Pay01", "PayX"])
    return data

def split_pay(data, columns_to_check):
    # Iterate through the columns and add boolean columns for zero check
    for column in columns_to_check:
        # Create a new boolean column with 'True' if the value is zero, 'False' otherwise
        data[f'{column}_is_zero'] = data[column] <= 0
    return data


def standard_drop(data, open=False):
    data = drop_negative(data)
    data = data.drop("ClNr", axis=1)
    data = data.drop("LoB", axis=1)
    if not open:
        data = data.drop(OPEN_COL, axis=1)
    return data

def standard_transform(data, open=True, mode="root", root=2, cumul=False):
    data = standard_drop(data, open=open)
    data = payment_transform(data, PAYMENT_COL, mode=mode, root=root, cumul=cumul)
    # We do this step afterwards, so the model doesn't use CY as variable
    # data = add_close_year(data, OPEN_COL)
    data = split_pay(data, PAYMENT_COL)
    return data

def create_new_column(dataset, column_names, new_column_name):
    # Create a new column filled with zeros
    dataset[new_column_name] = 0

    # Check if there are any 1's in the specified columns
    dataset[new_column_name] = dataset[column_names].apply(lambda row: 1 if 1 in row.values else 0, axis=1)

    return dataset

def reorder_columns(dataset, new_order):
    """
    Reorder the columns of a DataFrame based on the specified order.

    Parameters:
    - dataset: pandas DataFrame
    - new_order: list of column names in the desired order

    Returns:
    - pandas DataFrame with columns reordered
    """
    # Check if all specified columns exist in the DataFrame
    missing_columns = set(new_order) - set(dataset.columns)
    if missing_columns:
        raise ValueError(f"Columns {missing_columns} not found in the DataFrame.")

    # Reorder the columns
    new_dataset = dataset[new_order]

    return new_dataset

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

real_data = load_data(large=True, n=1000000, limit_cat=False)
# real_data = reorder_columns(real_data, ['cc', 'AY', 'AQ', 'age', 'inj_part', 'RepDel', 'Pay00', 'Pay01', 'PayX', 'Pay00_is_zero', 'Pay01_is_zero', 'PayX_is_zero', 'Open00', 'Open01', 'OpenX', 'CY'])
real_data = standard_transform(real_data, mode="root", root=4, cumul=False)
real_data.to_csv(save_file, index=False)