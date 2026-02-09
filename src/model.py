from sklearn.ensemble import RandomForestRegressor

def get_model(config):
    return RandomForestRegressor(
        n_estimators= config['n_estimators'],
        max_depth= config['max_depth'],
        random_state= 42,
        n_jobs= -1
    )