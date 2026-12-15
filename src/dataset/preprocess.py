import numpy as np
from sklearn import preprocessing


def no_preprocessing(X):
    return X

def feature_scaling_0_1(X):
    scaler = preprocessing.StandardScaler()
    X_processed = scaler.fit_transform(X)
    scaler = preprocessing.MinMaxScaler(feature_range=(0,1))
    X_processed = scaler.fit_transform(X_processed)
    return X_processed


def feature_scaling_m1_1(X):
    scaler = preprocessing.MinMaxScaler(feature_range=(-1,1))
    X_processed = scaler.fit_transform(X)
    return X_processed

def feature_standardization(X):
    scaler = preprocessing.StandardScaler()
    X_processed = scaler.fit_transform(X)
    return X_processed


def horizontal_scaling_0_1(X):
    scaler = preprocessing.MinMaxScaler(feature_range=(0, 1)).fit(X.T)
    X_processed = scaler.transform(X.T).T
    return X_processed


def horizontal_scaling_m1_1(X):
    scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1)).fit(X.T)
    X_processed = scaler.transform(X.T).T
    return X_processed


def horizontal_standardization(X):
    mn = np.repeat(np.mean(X, axis=1, keepdims=True), X.shape[1], axis=1)
    std = np.repeat(np.std(X, axis=1, keepdims=True), X.shape[1], axis=1)
    X_processed = (X - mn)/std
    
    return X_processed

def shift(traces, max_delay=50):
    sample_len = traces.shape[1]
    shifted_traces = []
    for i in range(traces.shape[0]):
        random_int = np.random.randint(0, max_delay, size=1)
        trace_i = traces[i]
        paddings = np.zeros(abs(random_int))
        trace_i = list(paddings) + list(trace_i)
        trace_i = trace_i[:sample_len]
        shifted_traces.append(trace_i)

    shifted_traces = np.array(shifted_traces)
    return shifted_traces