def detect_task(df, target_column=None):

    if target_column is None:
        return "clustering"

    target = df[target_column]

    if target.dtype == 'object':
        return "classification"

    unique_values = target.nunique()

    if unique_values <= 10:
        return "classification"

    return "regression"