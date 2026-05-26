import numpy as np


class NaiveBayes:

    def __init__(self):
        self.classes = None
        self.mean = {}
        self.var = {}
        self.prior = {}

    def fit(self, X, y):
        self.classes = np.unique(y)
        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0)
            self.prior[c] = len(X_c) / len(y)

    def _gaussian_log_likelihood(self, x, mean, var):
        return -0.5 * np.sum(np.log(2 * np.pi * var + 1e-9) + ((x - mean) ** 2) / (var + 1e-9))

    def _predict_single(self, x):
        log_posteriors = {}
        for c in self.classes:
            log_posteriors[c] = np.log(self.prior[c]) + \
                                 self._gaussian_log_likelihood(x, self.mean[c], self.var[c])
        return max(log_posteriors, key=log_posteriors.get)

    def predict(self, X):
        return np.array([self._predict_single(x) for x in X])

    def score(self, X, y):
        return np.mean(self.predict(X) == y)