import pandas as pd

from database import get_user_history

# Funkcja do wyliczania baseline i odchyleń
def calculate_baseline_deviation(user_id: str, curr_hrv: float, curr_rhr: float, target_data = None):
    # Pobieranie historii danego uzytkownika z bazy
    df_history = get_user_history(user_id)

    # Do wyliczenia potrzebne są co najmniej 3 dni w bazie danych
    if len(df_history) < 3:                                     # W przypadku zbyt małej ilości danych funkcja nic nie zwraca
        return None

    # Porządkujemy dane chronologicznie względem tabeli daty
    df_history['date'] = pd.to_datetime(df_history['date'])
    df_history = df_history.sort_values(by = 'date').reset_index(drop = True)   # Resetujemy dodatkowo indeksy pomiarów przy sortowaniu

    # Tworzymy tabele zawierającą pomiary przed docelową datą
    if target_data is not None:
        target_dt = pd.to_datetime(target_data)
        df_target_date = df_history[df_history['date'] < target_dt]
    else:
        df_target_date = df_history

    # Obliczamy baseline ze stałego okna dni poprzedzających
    if len(df_target_date) >= 30:                                    # Co miesiąc baseline jest aktualizowany jako średnia z 30 dni
        hrv_baseline = df_target_date['hrv'].tail(30).mean()
        rhr_baseline = df_target_date['resting_heart_rate'].tail(30).mean()
    elif len(df_target_date) >= 3:
        hrv_baseline = df_target_date['hrv'].mean()
        rhr_baseline = df_target_date['resting_heart_rate'].mean()
    else:
        first_3 = df_history.head(3)
        hrv_baseline = first_3['hrv'].mean()        # Po 3 dniach obliczane są odchylenia od baseline z poprzednich dni
        rhr_baseline = first_3['resting_heart_rate'].mean()

    # Obliczanie odchyleń od baseline'u
    hrv_deviation = curr_hrv - hrv_baseline
    rhr_deviation = curr_rhr - rhr_baseline

    # Zwracamy odchylenia do dalszych obliczeń oraz baseline do zapisu w bazie
    return hrv_deviation, rhr_deviation, hrv_baseline, rhr_baseline

# Funkcja służąca obliczaniu stosunku ACWR
def calculate_acwr(user_id: str, curr_day_strain: float) -> float:
    df_history = get_user_history(user_id)              # Pobieranie historii pomiarów

    # Pobranie historii z walidacją brakujących wierszy
    if not df_history.empty and 'day_strain' in df_history.columns:
        past_strain = df_history['day_strain'].dropna().tolist()
    else:
        past_strain = []

    # Dołączenie aktualnego day_strain do zestawienia
    past_strain.append(curr_day_strain)
    all_strain = pd.Series(past_strain)

    acute_strain = all_strain.tail(7).mean()            # Obciążenie ostre - średnia z 7 dni
    chronic_strain = all_strain.tail(28).mean()         # Obciążenie przewlekłe - średnia z 28 dni

    acwr = acute_strain / chronic_strain if chronic_strain > 0 else 1.0
    return round(float(acwr), 3)                        # Wynik zaokrąglamy do 3 miejsc po przecinku

# Intepretacja wyników ACWR
def interpret_acwr(acwr_value: float):
    if acwr_value < 0.8:
        return "Zbyt mało treningów", "info", "🔵"
    elif acwr_value <= 1.29:
        return "Optymalne obciążenie", "success", "🟢"
    elif acwr_value <= 1.49:
        return "Ostrzeżenie (wysokie obciążenie)", "warning", "🟡"
    else:
        return "Wysokie ryzyko przetrenowania!", "error", "🔴"

# Przetwarzanie cech do tabeli dla modelu uczącego
def input_features_table(user_id: str, current_data: dict) -> pd.DataFrame:
    # Pobieranie historii danego użytkownika z bazy danych
    df_history = get_user_history(user_id)
    df_current = pd.DataFrame([current_data])

    # Połączenie danych historycznych z dzisiejszymi
    if not df_history.empty:
        df_combined = pd.concat([df_history, df_current], ignore_index = True)
    else:
        df_combined = df_current

    if 'date' in df_combined.columns:
        # Usuwanie duplikatów daty z zachowaniem najnowszego wpisu
        df_combined = df_combined.drop_duplicates(subset = ['date'], keep = 'last')

        # Sortowanie danych chronologiczne według daty
        df_combined['date'] = pd.to_datetime(df_combined['date'])
        df_combined = df_combined.sort_values(by = 'date')

    # Obliczanie średnich z ostatniego tygodnia
    recent_7 = df_combined.tail(7)
    hrv_7d_mean = recent_7['hrv'].mean()
    rhr_7d_mean = recent_7['resting_heart_rate'].mean()
    sleep_hours_7d_mean = recent_7['sleep_hours'].mean()

    # Wyliczenie stosunku ACWR
    acwr_val = calculate_acwr(user_id, current_data['day_strain'])

    # Wyliczenie cech strefowych dla obciążenia (Rozwiązanie 2)
    curr_day_strain = current_data['day_strain']
    curr_workout = current_data['workout_completed']
    strain_recovery_zone = max(0.0, 8.0 - curr_day_strain)  # wsparcie dni odpoczynku
    strain_overload = max(0.0, curr_day_strain - 13.0)      # kara za przeciążenie
    rest_day = 1 if curr_workout == 0 else 0                # flaga dnia wolnego

    # Wektor 17 cech przeznaczony do trenowania i predykcji w modelu
    feature_dict = {
        'hrv': current_data['hrv'],
        'hrv_7d_mean': hrv_7d_mean,
        'resting_heart_rate': current_data['resting_heart_rate'],
        'rhr_7d_mean': rhr_7d_mean,
        'skin_temp_deviation': current_data['skin_temp_deviation'],
        'hrv_deviation': current_data['hrv_deviation'],
        'rhr_deviation': current_data['rhr_deviation'],
        'sleep_hours': current_data['sleep_hours'],
        'sleep_hours_7d_mean': sleep_hours_7d_mean,
        'sleep_efficiency': current_data['sleep_efficiency'],
        'deep_sleep_hours': current_data['deep_sleep_hours'],
        'rem_sleep_hours': current_data['rem_sleep_hours'],
        'day_strain': current_data['day_strain'],
        'activity_strain': current_data['activity_strain'],
        'strain_recovery_zone': strain_recovery_zone,
        'strain_overload': strain_overload,
        'rest_day': rest_day,
        'calories_burned': current_data['calories_burned'],
        'workout_completed': current_data['workout_completed'],
        'acwr': acwr_val
    }
    return pd.DataFrame([feature_dict])
