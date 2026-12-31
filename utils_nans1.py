'''
Pomoćne funkcije 
- rezidual je stvarna - predviđena vrednost, ne abs(stvarna) - abs(predviđena), što je isto za pozitivne veličine (cena, plata), ali ne i za razliku u poenima, koja može biti negativna;

- uzeto da su greške nezavisne ako je Durbin-Watson između 1.5 i 2.5, zbog predavanja, d ide od 0 do 4, a 2 znači da nema autokorelacije, pa je raspon simetričan oko 2;

- Goldfeld-Quandt test poredi utakmice sa malom i velikom predviđenom razlikom, pa se reziduali prvo sortiraju po predviđenoj vrednosti.
'''

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb
import statsmodels.api as sm
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.stats.stattools import durbin_watson

matplotlib.rcParams['figure.figsize'] = (8, 4)
sb.set(font_scale=1.)

def get_fitted_model(x, y):
    x_with_const = sm.add_constant(x, has_constant='add')
    return sm.OLS(y, x_with_const).fit()


def get_predictions(model, x):
    return model.predict(sm.add_constant(x, has_constant='add'))


def get_rmse(model, x, y):
    return np.sqrt(np.mean((y - get_predictions(model, x)) ** 2))


def get_conf_interval(model, feature_name, alpha=0.05):
    min_value, max_value = model.conf_int(alpha).loc[feature_name]
    return min_value, max_value


def get_pred_interval(model, x, alpha=0.05):
    x_with_const = sm.add_constant(x, has_constant='add')
    pred_intervals = model.get_prediction(x_with_const).summary_frame(alpha=alpha)
    return pred_intervals['obs_ci_lower'], pred_intervals['obs_ci_upper']

def check_for_missing_values(df):
    missing_values = df.isna().sum()
    non_zero_missing = missing_values[missing_values != 0]
    return pd.DataFrame({'N missing': non_zero_missing,
                         '% missing': non_zero_missing / len(df) * 100})


def calculate_residuals(model, x, y):
    y_pred = get_predictions(model, x)
    return pd.DataFrame({'Actual': y, 'Predicted': y_pred, 'Residuals': y - y_pred})


def linear_assumption(model, x, y, p_value_thresh=0.05, plot=True):
    if plot:
        df_results = calculate_residuals(model, x, y)
        plt.scatter(df_results['Predicted'], df_results['Residuals'], s=3, alpha=.2)

        grupe = df_results.groupby(pd.qcut(df_results['Predicted'], 20))[['Predicted', 'Residuals']].mean()
        plt.plot(grupe['Predicted'], grupe['Residuals'], 'o-', color='darkorange', label='prosek reziduala')
        plt.axhline(y=0, color='black', linestyle='--')
        plt.xlabel('Predviđeno')
        plt.ylabel('Rezidual')
        plt.legend()
        plt.show()

    p_value = model.f_pvalue
    is_linearity_found = p_value < p_value_thresh
    return is_linearity_found, p_value


def independence_of_errors_assumption(model, x, y):
    dw_value = durbin_watson(calculate_residuals(model, x, y)['Residuals'])
    autocorrelation = None
    if dw_value < 1.5: autocorrelation = 'positive'
    elif dw_value > 2.5: autocorrelation = 'negative'
    return autocorrelation, dw_value


def normality_of_errors_assumption(model, x, y, p_value_thresh=0.05, plot=True):
    residuals = calculate_residuals(model, x, y)['Residuals']
    if plot:
        sb.histplot(residuals, kde=True)
        plt.title('Raspodela reziduala')
        plt.show()
    p_value = normal_ad(residuals)[1]
    dist_type = 'normal' if p_value >= p_value_thresh else 'non-normal'
    return dist_type, p_value


def equal_variance_assumption(model, x, y, p_value_thresh=0.05):
    df_results = calculate_residuals(model, x, y).sort_values('Predicted')
    x_sorted = sm.add_constant(df_results[['Predicted']])
    p_value = sm.stats.het_goldfeldquandt(df_results['Residuals'], x_sorted, alternative='two-sided')[1]
    dist_type = 'equal' if p_value >= p_value_thresh else 'non-equal'
    return dist_type, p_value


def perfect_collinearity_assumption(x, plot=True):
    correlation_matrix = x.corr()
    if plot:
        plt.figure(figsize=(11, 7))
        sb.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.1)
        plt.title('Matrica korelacije')
        plt.show()
    corr = correlation_matrix.abs().to_numpy(copy=True)
    np.fill_diagonal(corr, 0)
    return (corr > 0.999).any()
