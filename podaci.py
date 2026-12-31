'''
Preuzimanje, čišćenje i spajanje dva Kaggle skupa podataka.
'''
import unicodedata

import pandas as pd

PRVA_SEZONA = 2005   # 2004/05
TEKUCA_SEZONA = 2027

# teamId

ISTOK = {1610612737: 'Hawks', 1610612738: 'Celtics', 1610612739: 'Cavaliers', 1610612741: 'Bulls',
         1610612748: 'Heat', 1610612749: 'Bucks', 1610612751: 'Nets', 1610612752: 'Knicks',
         1610612753: 'Magic', 1610612754: 'Pacers', 1610612755: '76ers', 1610612761: 'Raptors',
         1610612764: 'Wizards', 1610612765: 'Pistons', 1610612766: 'Hornets'}
ZAPAD = {1610612740: 'Pelicans', 1610612742: 'Mavericks', 1610612743: 'Nuggets', 1610612744: 'Warriors',
         1610612745: 'Rockets', 1610612746: 'Clippers', 1610612747: 'Lakers', 1610612750: 'Timberwolves',
         1610612756: 'Suns', 1610612757: 'Blazers', 1610612758: 'Kings', 1610612759: 'Spurs',
         1610612760: 'Thunder', 1610612762: 'Jazz', 1610612763: 'Grizzlies'}
IME_TIMA = {**ISTOK, **ZAPAD}

# Igrači koji se u dva skupa zovu različito

RUCNO = {'Nene Hilario': 'Nenê', 'Omer Asik': 'Ömer Aşık', 'Flip Murray': 'Ronald Murray',
         'Jianlian Yi': 'Yi Jianlian', 'Ronald Holland II': 'Ron Holland', 'Michael Sweetney': 'Mike Sweetney',
         'Jeffery Taylor': 'Jeff Taylor', 'Pooh Jeter': 'Eugene Jeter', 'Steven Smith': 'Steve Smith',
         'Clar. Weatherspoon': 'Clarence Weatherspoon', 'Slava Medvedenko': 'Stanislav Medvedenko',
         'Vitor Faverani': 'Vítor Luiz Faverani', 'Hansen Yang': 'Yang Hansen', 'Cam Reynolds': 'Cameron Reynolds'}


def preuzmi_podatke():
    import kagglehub
    folder_nba = kagglehub.dataset_download('eoinamoore/historical-nba-data-and-player-box-scores')
    folder_bref = kagglehub.dataset_download('sumitrodatta/nba-aba-baa-stats')
    return folder_nba, folder_bref


# prvi skup: utakmice, igrači, raspored

def samo_regularni_deo(df):
    tip = df['gameId'] // 10_000_000
    godina = df['gameId'] // 100_000 % 100
    df = df.assign(sezona=2000 + godina + 1)
    return df[(tip == 2) & (godina >= 3) & (godina < 40)]


def ucitaj_utakmice(folder):
    kolone = {'gameId': 'gameId', 'gameDateTimeEst': 'datum', 'teamId': 'teamId', 'home': 'domacin',
              'teamScore': 'poeni', 'fieldGoalsAttempted': 'fga', 'fieldGoalsMade': 'fgm',
              'threePointersMade': 'tpm', 'freeThrowsAttempted': 'fta', 'freeThrowsMade': 'ftm',
              'reboundsOffensive': 'orb', 'reboundsDefensive': 'drb', 'turnovers': 'tov'}
    df = pd.read_csv(f'{folder}/TeamStatistics.csv', usecols=list(kolone), low_memory=False)
    df = samo_regularni_deo(df.rename(columns=kolone))
    df = df[df['poeni'] > 0]   # otkazane utakmice nemaju poene
    df['datum'] = pd.to_datetime(df['datum'].str[:10])

    # svakom timu dajem i statistiku protivnika
    protivnik = df.drop(columns=['datum', 'sezona', 'domacin'])
    df = df.merge(protivnik, on='gameId', suffixes=('', '_p'))
    df = df[df['teamId'] != df['teamId_p']]
    df['razlika'] = df['poeni'] - df['poeni_p']
    return df.sort_values(['datum', 'gameId', 'domacin']).reset_index(drop=True)

def ucitaj_igrace(folder, utakmice):
    kolone = {'gameId': 'gameId', 'personId': 'igrac', 'firstName': 'ime', 'lastName': 'prezime',
              'home': 'domacin', 'numMinutes': 'minuti', 'comment': 'komentar'}
    df = pd.read_csv(f'{folder}/PlayerStatistics.csv', usecols=list(kolone), low_memory=False)
    df = df.rename(columns=kolone)
    df = df.dropna(subset=['igrac']).astype({'igrac': int})
    df['minuti'] = pd.to_numeric(df['minuti'], errors='coerce')
    df['ime'] = df['ime'] + ' ' + df['prezime']
   
    trener = df['komentar'].fillna('').str.contains("Coach's Decision")
    df['prisutan'] = (df['minuti'].notna() | trener).astype(int)
    # tim, datum i sezona dolaze iz tabele utakmica
    df = df.merge(utakmice[['gameId', 'domacin', 'teamId', 'datum', 'sezona']], on=['gameId', 'domacin'])
    # za nekoliko utakmica 2026/27 minuti još nisu uneti ni za jednog igrača, njih izostavljam
    df = df[df.groupby('gameId')['minuti'].transform('sum') > 0]
    df = df.sort_values(['datum', 'gameId', 'teamId']).reset_index(drop=True)
    return df[['gameId', 'datum', 'sezona', 'teamId', 'igrac', 'ime', 'minuti', 'prisutan']]

def ucitaj_raspored(folder, utakmice):
    kolone = {'gameId': 'gameId', 'gameDateTimeEst': 'datum', 'homeTeamId': 'domacin_id', 'awayTeamId': 'gost_id'}
    df = pd.read_csv(f'{folder}/LeagueSchedule26_27.csv', usecols=list(kolone))
    df = samo_regularni_deo(df.rename(columns=kolone))
    df['datum'] = pd.to_datetime(df['datum'].str[:10])
    df = df[~df['gameId'].isin(utakmice['gameId'])]
    return df.sort_values(['datum', 'gameId']).reset_index(drop=True)


# drugi skup: SRS tima i BPM igrača

def nadji_tim(ime, sezona):
    nadimak = ime.replace('*', '').split()[-1]
    if nadimak == 'SuperSonics':                      # Seattle, danas Oklahoma City Thunder
        nadimak = 'Thunder'
    if nadimak == 'Hornets' and sezona <= 2013:       # New Orleans Hornets, danas Pelicans
        nadimak = 'Pelicans'
    if nadimak == 'Bobcats':                          # Charlotte Bobcats, danas Hornets
        nadimak = 'Hornets'
    for team_id in IME_TIMA:
        if IME_TIMA[team_id] == nadimak:
            return team_id


def ucitaj_srs(folder):
    '''SRS (jačina tima) za svaki tim i sezonu.'''
    df = pd.read_csv(f'{folder}/Team Summaries.csv')
    df = df[(df['lg'] == 'NBA') & (df['season'] >= 2004) & (df['team'] != 'League Average')]
    df['teamId'] = [nadji_tim(ime, sezona) for ime, sezona in zip(df['team'], df['season'])]
    df = df.rename(columns={'season': 'sezona'})
    return df[['teamId', 'sezona', 'srs']].reset_index(drop=True)


def ucitaj_bpm(folder):
    '''BPM i minuti za svakog igrača i sezonu.'''
    df = pd.read_csv(f'{folder}/Advanced.csv')
    df = df[(df['lg'] == 'NBA') & (df['season'] >= 2001)].dropna(subset=['bpm', 'mp'])
    # igrač koji je menjao tim ima i zbirni red, to je onaj sa najviše minuta
    df = df.sort_values('mp').drop_duplicates(['player_id', 'season'], keep='last')
    df = df.rename(columns={'season': 'sezona', 'player': 'ime', 'mp': 'minuti'})
    return df[['player_id', 'ime', 'sezona', 'minuti', 'bpm']].reset_index(drop=True)

def sredi_ime(ime):
    ime = RUCNO.get(ime, ime)
    ime = unicodedata.normalize('NFKD', ime)              
    ime = ime.encode('ascii', 'ignore').decode().lower()   
    for znak in ".'*,":
        ime = ime.replace(znak, '')
    reci = ime.replace('-', ' ').split()
    return ' '.join(rec for rec in reci if rec not in ['jr', 'sr', 'ii', 'iii', 'iv', 'v'])


def povezi_igrace(igraci, bpm):
    nba = igraci.groupby(['igrac', 'ime', 'sezona'], as_index=False)['minuti'].sum()
    nba['kljuc'] = nba['ime'].map(sredi_ime)
    bref = bpm.assign(kljuc=bpm['ime'].map(sredi_ime))

    parovi = nba.merge(bref, on=['kljuc', 'sezona'], suffixes=('', '_bref'))
    parovi['zajednicki'] = parovi[['minuti', 'minuti_bref']].min(axis=1)
    parovi = parovi.groupby(['igrac', 'player_id'], as_index=False)['zajednicki'].sum()
    parovi = parovi.sort_values('zajednicki').drop_duplicates('igrac', keep='last')
    return parovi[['igrac', 'player_id']]
