'''
Podela podataka, obeležja za svaki model i ocena modela.
'''

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from obelezja import A, B, OZNAKE
from utils_nans1 import get_fitted_model, get_predictions, get_rmse

KORELISANA = ['forma', 'sez_razlika', 'srs_prosla']
KVADRATI = ['orb']

MODELI = {
    'samo forma': ['forma'],
    '(1) A: tim': A + OZNAKE,
    '(2) B: igrači': B + OZNAKE,
    '(3) A+B': A + B + OZNAKE,
    '(3b) A+B, izabrana obeležja': ['forma', 'sez_razlika', 'ortg', 'drtg', 'srs_prosla', 'b2b',
                                    'sastav', 'gubitak', 'kontinuitet', 'bez_publike'],
    '(4) A+B, PCA': ['ortg', 'drtg', 'efg', 'tov', 'orb', 'ft', 'odmor', 'b2b', 'pc1', 'pc2'] + B + OZNAKE,
    '(5) A+B, kvadratni': A + B + OZNAKE + ['orb^2'],
}


def podela(tabela, sezona):
    odigrane = tabela[tabela['y'].notna()]
    trening = odigrane[odigrane['sezona'] < sezona].copy()
    skup = odigrane[odigrane['sezona'] == sezona].copy()
    return trening, skup


def dodaj_pca(trening, skup):
    trening, skup = trening.copy(), skup.copy()
    scaler = StandardScaler()
    pca_model = PCA(n_components=2, random_state=42)
    trening[['pc1', 'pc2']] = pca_model.fit_transform(scaler.fit_transform(trening[KORELISANA]))
    skup[['pc1', 'pc2']] = pca_model.transform(scaler.transform(skup[KORELISANA]))
    return trening, skup, pca_model


def dodaj_kvadrate(df, kolone):
    df = df.copy()
    for kolona in kolone:
        df[kolona + '^2'] = df[kolona] ** 2
    return df


def verovatnoca_domacina(model, x):
    sigma = np.sqrt(model.mse_resid)
    return norm.cdf(get_predictions(model, x) / sigma)


def get_mae(model, x, y):
    return np.mean(np.abs(y - get_predictions(model, x)))


def get_tacnost(model, x, y):
    return np.mean((get_predictions(model, x) > 0) == (y > 0))


def uporedi_modele(trening, skup):
    trening, skup, _ = dodaj_pca(trening, skup)
    trening, skup = dodaj_kvadrate(trening, KVADRATI), dodaj_kvadrate(skup, KVADRATI)
    redovi = []
    for ime, kolone in MODELI.items():
        model = get_fitted_model(trening[kolone], trening['y'])
        redovi.append({'model': ime, 'broj obeležja': len(kolone),
                       'prilagođeni r^2 (trening)': model.rsquared_adj,
                       'RMSE': get_rmse(model, skup[kolone], skup['y']),
                       'MAE': get_mae(model, skup[kolone], skup['y']),
                       'tačnost': get_tacnost(model, skup[kolone], skup['y'])})

    greska = skup['y'] - trening['y'].mean()
    redovi.append({'model': 'uvek domaćin', 'broj obeležja': 0, 'prilagođeni r^2 (trening)': 0,
                   'RMSE': np.sqrt(np.mean(greska ** 2)), 'MAE': np.mean(np.abs(greska)),
                   'tačnost': np.mean(skup['y'] > 0)})
    return pd.DataFrame(redovi).set_index('model')


def kalibracija(y, verovatnoca):
    df = pd.DataFrame({'predvidjeno': verovatnoca, 'stvarno': (y > 0).astype(int)})
    grupe = df.groupby(pd.cut(df['predvidjeno'], np.linspace(0, 1, 11)), observed=True)
    rezultat = grupe.mean()
    rezultat['broj utakmica'] = grupe.size()
    return rezultat
