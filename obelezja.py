'''
Pravljenje obeležja za svaku utakmicu, isključivo iz podataka PRE te utakmice.
'''

import numpy as np
import pandas as pd

K = 20                 # težina prošle sezone na početku nove, izabrana u svesci 2
BPM_NOVAJLIJA = -2   # igrač koji nema BPM iz prethodnih sezona

# A: timske performanse, B: igrači u sastavu, OZNAKE: sezone u posebnim uslovima (0 ili 1)
A = ['forma', 'sez_razlika', 'ortg', 'drtg', 'efg', 'tov', 'orb', 'ft', 'srs_prosla', 'odmor', 'b2b']
B = ['sastav', 'gubitak', 'kontinuitet']
OZNAKE = ['bubble', 'bez_publike']


# A

def statistika_utakmica(utakmice):
    u = utakmice
    df = u[['gameId', 'datum', 'sezona', 'teamId', 'domacin']].copy()
    df['sez_razlika'] = u['razlika']

    # broj poseda
    posedi = u['fga'] - u['orb'] + u['tov'] + 0.44 * u['fta']
    posedi_p = u['fga_p'] - u['orb_p'] + u['tov_p'] + 0.44 * u['fta_p']
    broj_poseda = (posedi + posedi_p) / 2
    df['ortg'] = 100 * u['poeni'] / broj_poseda      
    df['drtg'] = 100 * u['poeni_p'] / broj_poseda   

    # 1. efektivni procenat šuta
    efg = (u['fgm'] + 0.5 * u['tpm']) / u['fga']
    efg_p = (u['fgm_p'] + 0.5 * u['tpm_p']) / u['fga_p']
    df['efg'] = 100 * (efg - efg_p)
    # 2. izgubljene lopte
    tov = u['tov'] / (u['fga'] + 0.44 * u['fta'] + u['tov'])
    tov_p = u['tov_p'] / (u['fga_p'] + 0.44 * u['fta_p'] + u['tov_p'])
    df['tov'] = 100 * (tov - tov_p)
    # 3. skokovi u napadu
    orb = u['orb'] / (u['orb'] + u['drb_p'])
    orb_p = u['orb_p'] / (u['orb_p'] + u['drb'])
    df['orb'] = 100 * (orb - orb_p)
    # 4. slobodna bacanja
    df['ft'] = 100 * (u['ftm'] / u['fga'] - u['ftm_p'] / u['fga_p'])
    return df


def dodaj_raspored(stat, raspored):
    domacini = raspored.rename(columns={'domacin_id': 'teamId'}).assign(domacin=1)
    gosti = raspored.rename(columns={'gost_id': 'teamId'}).assign(domacin=0)
    kolone = ['gameId', 'datum', 'sezona', 'teamId', 'domacin']
    return pd.concat([stat, domacini[kolone], gosti[kolone]], ignore_index=True)


def timska_obelezja(stat, srs, k):
    proseci = ['sez_razlika', 'ortg', 'drtg', 'efg', 'tov', 'orb', 'ft']
    df = stat.sort_values(['datum', 'gameId']).reset_index(drop=True)
    tim_sezona = [df['teamId'], df['sezona']]

    prosla = stat.groupby(['teamId', 'sezona'], as_index=False)[proseci].mean()
    prosla['sezona'] += 1
    prosla = df[['teamId', 'sezona']].merge(prosla, on=['teamId', 'sezona'], how='left')
    prosla = prosla.fillna(prosla.groupby('sezona').transform('mean'))

    odigrana = df['sez_razlika'].notna().astype(int)
    n = odigrana.groupby(tim_sezona).cumsum() - odigrana

    rezultat = df[['gameId', 'datum', 'sezona', 'teamId', 'domacin']].copy()
    rezultat['razlika'] = df['sez_razlika']
    for kolona in proseci:
        vrednost = df[kolona].fillna(0)
        zbir_pre = vrednost.groupby(tim_sezona).cumsum() - vrednost
        rezultat[kolona] = (zbir_pre + k * prosla[kolona]) / (n + k)

    # forma: prosečna razlika u poslednjih 10 utakmica
    # ako ih nema 10, ostatak se popunjava prosekom 
    
    odigrane = df[odigrana == 1]
    zbir_10 = odigrane.groupby(['teamId', 'sezona'])['sez_razlika'].rolling(10, min_periods=1).sum()
    zbir_10 = zbir_10.droplevel([0, 1]).reindex(df.index)
    zbir_10 = zbir_10.groupby(tim_sezona).shift(1)          
    zbir_10 = zbir_10.groupby(tim_sezona).ffill().fillna(0)
    rezultat['forma'] = (zbir_10 + (10 - n.clip(upper=10)) * prosla['sez_razlika']) / 10

    # SRS pret sezone 
    srs_prosla = srs.rename(columns={'srs': 'srs_prosla'})
    srs_prosla['sezona'] += 1
    rezultat = rezultat.merge(srs_prosla, on=['teamId', 'sezona'], how='left')
    rezultat['srs_prosla'] = rezultat['srs_prosla'].fillna(0)

    odmor = df['datum'].groupby(tim_sezona).diff().dt.days - 1
    rezultat['odmor'] = odmor.fillna(3).clip(upper=3)
    rezultat['b2b'] = (rezultat['odmor'] == 0).astype(int)
    return rezultat


# B

def bpm_pre_sezone(bpm, igrac, sezona):
    '''
    BPM iz poslednje sezone koju je igrač odigrao, najviše 3 unazad. Novi dobija -2.

    `bpm` je forma (igrac, sezona) -> (bpm, minuti). BPM iz malo minuta nije pouzdan, pa se svakom igraču dodaje 250 minuta sa BPM = -2.
    '''
    for prethodna in [sezona - 1, sezona - 2, sezona - 3]:
        if (igrac, prethodna) in bpm:
            vrednost, minuti = bpm[igrac, prethodna]
            return (vrednost * minuti + BPM_NOVAJLIJA * 250) / (minuti + 250)
    return BPM_NOVAJLIJA


def oceni_sastav(prisutni, odsutni):
    minuti_prisutnih = sum(minuti for minuti, bpm, ostao in prisutni)
    minuti_odsutnih = sum(minuti for minuti, bpm, ostao in odsutni)
    if minuti_prisutnih == 0:
        return BPM_NOVAJLIJA, 0, 0
    sastav = sum(minuti * bpm for minuti, bpm, ostao in prisutni) / minuti_prisutnih
    kontinuitet = sum(minuti * ostao for minuti, bpm, ostao in prisutni) / minuti_prisutnih
    gubitak = sum(minuti * (bpm - BPM_NOVAJLIJA) for minuti, bpm, ostao in odsutni)
    gubitak = gubitak / (minuti_prisutnih + minuti_odsutnih)
    return sastav, gubitak, kontinuitet


def igracka_obelezja(stat, igraci, bpm):
    bpm = {(i, s): (b, m) for i, s, b, m in zip(bpm['igrac'], bpm['sezona'], bpm['bpm'], bpm['minuti'])}
    zapisnici = {}         # (gameId, teamId) -> lista (igrac, minuti, prisutan)
    for gameId, teamId, igrac, minuti, prisutan in zip(igraci['gameId'], igraci['teamId'], igraci['igrac'],
                                                       igraci['minuti'].fillna(0), igraci['prisutan']):
        zapisnici.setdefault((gameId, teamId), []).append((igrac, minuti, prisutan))

    minuti_igraca = {}     
    tim_igraca = {}       
    igrali = {}            

    redovi = []
    stat = stat.sort_values(['datum', 'gameId'])
    for gameId, teamId, sezona in zip(stat['gameId'], stat['teamId'], stat['sezona']):
        zapisnik = zapisnici.get((gameId, teamId), [])
        dosadasnje = igrali.setdefault((teamId, sezona), [])

        skoro_igrali = set()
        for sastav_utakmice in dosadasnje[-10:]:
            for igrac in sastav_utakmice:
                if tim_igraca[igrac] == teamId:
                    skoro_igrali.add(igrac)

        if zapisnik:
            prisutni = [igrac for igrac, minuti, prisutan in zapisnik if prisutan]
            odsutni = [igrac for igrac, minuti, prisutan in zapisnik if not prisutan]
            odsutni += list(skoro_igrali - set(prisutni) - set(odsutni))
        else:             
            prisutni, odsutni = list(skoro_igrali), []

        prosla_sezona = set().union(*igrali.get((teamId, sezona - 1), []))
        opis = {}
        for igrac in prisutni + odsutni:
            poslednji_minuti = minuti_igraca.get(igrac, [0])[-10:]
            prosek = sum(poslednji_minuti) / len(poslednji_minuti)
            opis[igrac] = (prosek, bpm_pre_sezone(bpm, igrac, sezona), igrac in prosla_sezona)
        prisutni = [opis[igrac] for igrac in prisutni]
        odsutni = [opis[igrac] for igrac in odsutni]
        sastav, gubitak, kontinuitet = oceni_sastav(prisutni, odsutni)

        prisutni.sort(key=lambda igrac: igrac[0] * (igrac[1] - BPM_NOVAJLIJA))
        sastav_bez, gubitak_bez, kontinuitet_bez = oceni_sastav(prisutni[:-1], odsutni + prisutni[-1:])
        redovi.append([gameId, teamId, sastav, gubitak, kontinuitet, sastav_bez, gubitak_bez, kontinuitet_bez])

        if zapisnik:
            for igrac, minuti, prisutan in zapisnik:
                if minuti > 0:
                    minuti_igraca.setdefault(igrac, []).append(minuti)
                    tim_igraca[igrac] = teamId
            dosadasnje.append([igrac for igrac, minuti, prisutan in zapisnik if minuti > 0])

    return pd.DataFrame(redovi, columns=['gameId', 'teamId', 'sastav', 'gubitak', 'kontinuitet',
                                         'sastav_bez', 'gubitak_bez', 'kontinuitet_bez'])


def tabela_utakmica(timska, igracka):
    df = timska.merge(igracka, on=['gameId', 'teamId'])
    domacin = df[df['domacin'] == 1].set_index('gameId')
    gost = df[df['domacin'] == 0].set_index('gameId')

    tabela = domacin[['datum', 'sezona']].copy()
    tabela['domacin_id'] = domacin['teamId']
    tabela['gost_id'] = gost['teamId']
    for kolona in A + B:
        tabela[kolona] = domacin[kolona] - gost[kolona]
    for kolona in B:      
        tabela[kolona + '_bez'] = domacin[kolona + '_bez'] - gost[kolona]
    tabela['b2b_domacin'] = domacin['b2b']
    tabela['b2b_gost'] = gost['b2b']

    tabela['bubble'] = ((tabela['sezona'] == 2020) & (tabela['datum'] >= '2020-07-01')).astype(int)
    tabela['bez_publike'] = (tabela['sezona'] == 2021).astype(int)
    tabela['y'] = domacin['razlika']
    tabela = tabela[tabela['sezona'] >= 2005]
    return tabela.sort_values(['datum', 'gameId']).reset_index()


def napravi_obelezja(utakmice, igraci, srs, bpm, raspored, k=K):
    stat = dodaj_raspored(statistika_utakmica(utakmice), raspored)
    timska = timska_obelezja(stat, srs, k)
    igracka = igracka_obelezja(stat, igraci, bpm)
    return tabela_utakmica(timska, igracka)
