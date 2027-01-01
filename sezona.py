'''
Predikcija broja pobeda po timovima: predsezonska regresija i Monte Carlo simulacija.
'''

import numpy as np
import pandas as pd

from obelezja import bpm_pre_sezone
from podaci import IME_TIMA, ISTOK, ZAPAD
from utils_nans1 import get_fitted_model, get_predictions

PREDSEZONSKA = ['sastav_pre', 'srs_prosla', 'kontinuitet_pre']


def predsezonska_tabela(utakmice, igraci, srs, bpm):
    bpm = {(i, s): (b, m) for i, s, b, m in zip(bpm['igrac'], bpm['sezona'], bpm['bpm'], bpm['minuti'])}
    srs = {(t, s): vrednost for t, s, vrednost in zip(srs['teamId'], srs['sezona'], srs['srs'])}
    minuti_igraca = igraci.groupby(['igrac', 'sezona'])['minuti'].sum().to_dict()
    minuti_u_timu = igraci.groupby(['teamId', 'sezona', 'igrac'])['minuti'].sum().to_dict()
    minuti_tima = igraci.groupby(['teamId', 'sezona'])['minuti'].sum().to_dict()
    igraci_tima = dict(list(igraci.groupby(['teamId', 'sezona'])))

    redovi = []
    for (tim, sezona), utakmice_tima in utakmice.groupby(['teamId', 'sezona']):
        if sezona < 2005:
            continue
        prvih_pet = utakmice_tima.sort_values('datum')['gameId'].head(5)
        zapisnici = igraci_tima[tim, sezona]
        sastav = zapisnici[zapisnici['gameId'].isin(prvih_pet)]['igrac'].unique()

        tezine = [max(minuti_igraca.get((igrac, sezona - 1), 0), 300) for igrac in sastav]
        bpm_igraca = [bpm_pre_sezone(bpm, igrac, sezona) for igrac in sastav]
        zadrzani = sum(minuti_u_timu.get((tim, sezona - 1, igrac), 0) for igrac in sastav)

        redovi.append({'sezona': sezona, 'teamId': tim,
                       'sastav_pre': np.average(bpm_igraca, weights=tezine),
                       'srs_prosla': srs.get((tim, sezona - 1), 0),
                       'kontinuitet_pre': zadrzani / minuti_tima.get((tim, sezona - 1), 1),
                       'procenat': np.mean(utakmice_tima['razlika'] > 0)})
    return pd.DataFrame(redovi)


def predsezonska_predikcija(tabela, sezona, broj_utakmica=82):
    trening = tabela[tabela['sezona'] < sezona]
    nova = tabela[tabela['sezona'] == sezona].set_index('teamId')
    model = get_fitted_model(trening[PREDSEZONSKA], trening['procenat'])
    return model, get_predictions(model, nova[PREDSEZONSKA]) * broj_utakmica


def broj_pobeda(utakmice, sezona):
    pobede = utakmice[(utakmice['sezona'] == sezona) & (utakmice['razlika'] > 0)]
    return pobede['teamId'].value_counts().reindex(list(IME_TIMA), fill_value=0)


def preseci_sezonu(utakmice, igraci, sezona, datum):
    pre = utakmice[utakmice['datum'] < datum]
    igraci_pre = igraci[igraci['datum'] < datum]
    posle = utakmice[(utakmice['sezona'] == sezona) & (utakmice['datum'] >= datum) & (utakmice['domacin'] == 1)]
    raspored = posle[['gameId', 'datum', 'sezona', 'teamId', 'teamId_p']]
    raspored = raspored.rename(columns={'teamId': 'domacin_id', 'teamId_p': 'gost_id'})
    return pre, igraci_pre, raspored


def monte_carlo(odigrano, preostale, verovatnoca, n=10000):
    rng = np.random.default_rng(42)
    timovi = list(odigrano.index)

    pobede = pd.DataFrame(np.tile(odigrano.to_numpy(), (n, 1)), columns=timovi)
    for domacin, gost, p in zip(preostale['domacin_id'], preostale['gost_id'], verovatnoca):
        pobedio_domacin = rng.random(n) < p
        pobede[domacin] += pobedio_domacin
        pobede[gost] += ~pobedio_domacin

    zreb = pobede + rng.random(pobede.shape)
    mesto = pd.concat([zreb[list(ISTOK)].rank(axis=1, ascending=False),
                       zreb[list(ZAPAD)].rank(axis=1, ascending=False)], axis=1)

    rezultat = pd.DataFrame({'tim': pd.Series(IME_TIMA), 'odigrano pobeda': odigrano})
    rezultat['konferencija'] = ['Istok' if tim in ISTOK else 'Zapad' for tim in rezultat.index]
    rezultat['očekivano'] = pobede.mean()
    rezultat['p10'] = pobede.quantile(0.1)
    rezultat['p90'] = pobede.quantile(0.9)
    rezultat['plej-of'] = (mesto <= 6).mean()
    rezultat['plej-in'] = ((mesto >= 7) & (mesto <= 10)).mean()
    return rezultat


def oceni_timove(predvidjeno, stvarno):
    greska = predvidjeno - stvarno
    plejof, plejin = 0, 0
    for konferencija in [ISTOK, ZAPAD]:
        timovi = list(konferencija)
        poredak_p = predvidjeno[timovi].sort_values(ascending=False).index
        poredak_s = stvarno[timovi].sort_values(ascending=False).index
        plejof += len(set(poredak_p[:6]) & set(poredak_s[:6]))
        plejin += len(set(poredak_p[6:10]) & set(poredak_s[6:10]))
    return {'MAE': np.mean(np.abs(greska)), 'RMSE': np.sqrt(np.mean(greska ** 2)),
            'plej-of (od 12)': plejof, 'plej-in (od 8)': plejin}
