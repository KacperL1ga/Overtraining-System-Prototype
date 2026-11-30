import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

from analytics import calculate_baseline_deviation, input_features_table, calculate_acwr, interpret_acwr
from database import init_db, get_user_history, save_daily_logs, get_all_users
from dialogs import show_delete_dialog, show_edit_dialog, show_delete_profile_dialog, show_rename_profile_dialog
from charts import charts_tab_section
from shap_analysis import shap_section
from datetime import date, timedelta

# Inicjalizacja bazy danych
init_db()

# Konfiguracja układu strony
st.set_page_config(
    page_title = "Predykcja przetrenowania i regeneracji organizmu",
    page_icon = "📊📉",
    layout = "wide"
)

# Wczytanie zapisanego modelu z pamięci podręcznej
@st.cache_resource
def load_model():
    return joblib.load('recovery_model.pkl')

model = load_model()

# Tytuł strony i struktura kolumnowa
st.title("Kalkulator Regeneracji Organizmu i Niwelowania Przetrenowania")
st.write("Wprowadź dane biometryczne oraz parametry snu i treningu aby wyznaczyć prognozowany wskaźnik regeneracji")

with st.sidebar:
    st.header("👤 Profil Sportowca")

    # Wykonujemy zapytanie do bazy o istniejące profile zawodników
    existing_user = get_all_users()

    # W przypadku braku jakichkolwiek danych jedyna opcja jest dodanie
    if not existing_user:
        options = ["➕ Dodaj nowy profil"]
    else:
        options = existing_user + ["➕ Dodaj nowy profil"]

    # Lista rozwijana z profilami do wyboru
    selected_option = st.selectbox("Wybierz profil:", options)

    # W przypadku wyboru opcji do tworzenia możemy wpisać nową nazwę, która poddana jest usuwaniu białych znaków
    if selected_option == "➕ Dodaj nowy profil":
        new_name = st.text_input("Wpisz nazwę nowego użytkownika: ", max_chars = 30).strip()

        # Gdy miejsce na nazwę zostanie puste, zatrzymywane jest działanie aplikacji do czasu uzupełnienia
        if not new_name:
            st.warning("⚠️ Nazwa profilu nie może być pusta. Wpisz nazwę i zatwierdź ENTER.")
            st.stop()

        # Gdy podamy istniejący już profil, zatrzymywane jest działanie aplikacji do czasu wpisania poprawnego.
        elif new_name in existing_user:
            st.error(f"❌ Profil o nazwie **{new_name}** już istnieje w bazie! Wybierz go z listy")
            st.stop()

        else:
            user_id = new_name
            st.info(f"Tworzysz nowy profil: **{user_id}**")
    else:
        user_id = selected_option
        st.success(f"Aktywny profil: **{user_id}**")

        with st.expander("⚙️ Zarządzanie profilem"):
            col_ren, col_del = st.columns(2)

            with col_ren:
                if st.button("🔄 Edytuj nazwę", width = "stretch"):
                    show_rename_profile_dialog(user_id)
            with col_del:
                if st.button("🗑️ Usuń nazwę", width = "stretch"):
                    show_delete_profile_dialog(user_id)

st.write(f"Witaj, **{user_id}**! 👋")
st.divider()

# Pobranie historii z bazy danych dla aktualnego użytkownika
df_history = get_user_history(user_id)

# Sprawdzenie warunku, czy użytkownik ma w bazie przynajmniej 3 wpisy
if len(df_history) < 3:
    st.info("Zanim zaczniesz korzystać z kalkulatora, musisz ustalić swoje wstępne Baseline. Wprowadź parametry z ostatnich 3 dni.")

    # Tworzenie interaktywnego formularza
    with st.form("onboarding_form"):
        st.subheader("Inicjalizacja danych z 3 dni")

        # Podział formularza na części dla każdego dnia
        col_d1, col_d2, col_d3 = st.columns(3)

        today = date.today()
        with col_d1:
            st.markdown("Dzień 1")
            date1 = st.date_input(  "Data (Dzień 1)",
                                    value = today - timedelta(days = 2),
                                    max_value = today
                                    )
            hrv1 = st.number_input( "HRV (Dzień 1)",
                                    min_value = 10.0,
                                    max_value = 250.0,
                                    value = 75.0,
                                    step = 1.0
                                    )
            rhr1 = st.number_input( "RHR (Dzień 1)",
                                    min_value = 10.0,
                                    max_value = 250.0,
                                    value = 75.0,
                                    step = 1.0
                                    )
        with col_d2:
            st.markdown("Dzień 2")
            date2 = st.date_input(  "Data (Dzień 2)",
                                    value = today - timedelta(days = 1),
                                    max_value = today
                                    )
            hrv2 = st.number_input("HRV (Dzień 2)",
                                   min_value = 10.0,
                                   max_value = 250.0,
                                   value = 75.0,
                                   step = 1.0
                                   )
            rhr2 = st.number_input("RHR (Dzień 2)",
                                   min_value = 10.0,
                                   max_value = 250.0,
                                   value = 75.0,
                                   step = 1.0
                                   )
        with col_d3:
            st.markdown("Dzień 3")
            date3 = st.date_input( "Data (Dzień 3)",
                                    value = today,
                                    max_value = today
                                    )
            hrv3 = st.number_input("HRV (Dzień 3)",
                                   min_value = 10.0,
                                   max_value = 250.0,
                                   value = 75.0,
                                   step = 1.0
                                   )
            rhr3 = st.number_input("RHR (Dzień 3)",
                                   min_value = 10.0,
                                   max_value = 250.0,
                                   value = 75.0,
                                   step = 1.0
                                   )

        # Przycisk do zatwierdzenia formularza
        submitted = st.form_submit_button("Aktualizacja bazy danych", type = "primary")

        if submitted:

            # Walidacja danych, sprawdzanie, czy daty idą rosnąco i chronologicznie
            if not (date1 < date2 < date3):
                st.error("Błąd: Daty muszą iść w porządku chronologicznym i bez powtarzania!")

            # Walidacja danych, sprawdzanie, czy odstęp pomiędzy Dzień1 i Dzień3 nie są zbyt odległe
            elif (date3 - date1).days > 7:
                st.error("Błąd: Wpisane dane nie mogą być na przestrzeni większej niż 7 dni!")

            # Przy bezbłędnej walidacji inicjalizujemy zapis do bazy danych
            else:
                base_data_template = {
                    "user_id": user_id,
                    "skin_temp_deviation": None, "hrv_baseline": None, "rhr_baseline": None,
                    "hrv_deviation": None, "rhr_deviation": None, "sleep_hours": None,
                    "sleep_efficiency": None, "deep_sleep_hours": None,
                    "rem_sleep_hours": None, "day_strain": None, "activity_strain": None, "calories_burned": None,
                    "workout_completed": None, "recovery_score": None
                }

                # Zapisujemy dane do bazy danych
                data1 = base_data_template.copy()
                data1.update({"date": date1, "hrv": hrv1, "resting_heart_rate": rhr1})
                save_daily_logs(data1)

                data2 = base_data_template.copy()
                data2.update({"date": date2, "hrv": hrv2, "resting_heart_rate": rhr2})
                save_daily_logs(data2)

                data3 = base_data_template.copy()
                data3.update({"date": date3, "hrv": hrv3, "resting_heart_rate": rhr3})
                save_daily_logs(data3)

                # Po zapisaniu 3 wpisów obliczamy baseline na ich podstawie i wyświetlamy użytkownikowi
                baseline_result = calculate_baseline_deviation(user_id, hrv3, rhr3)
                if baseline_result is not None:
                    _, _, hrv_bl, rhr_bl = baseline_result
                    data3.update({
                        "hrv_baseline": hrv_bl,
                        "rhr_baseline": rhr_bl,
                    })
                    save_daily_logs(data3)
                    st.success("✅ Dane zostały zapisane! Twój wstępny baseline:")
                    col_bl1, col_bl2 = st.columns(2)
                    with col_bl1:
                        st.metric("HRV Baseline", f"{hrv_bl:.1f} ms")
                    with col_bl2:
                        st.metric("RHR Baseline", f"{rhr_bl:.1f} bpm")
                else:
                    st.success("Gotowe! Odświeżanie strony aby używać pełnego kalkulatora")
                time.sleep(4)
                st.rerun()

else:
    st.subheader("🗓️ Wybierz dzień pomiaru")
    curr_date = st.date_input("Data pomiaru")

    # Przygotowywanie formularzu wejściowego
    col1, col2, col3 = st.columns(3)

    # Lewa kolumna przechowująca wartości kardiologiczne i fizjologiczne
    with col1:
        st.subheader("🫀 Układ krążenia i fizjologia")
        hrv = st.number_input("Aktualne HRV (ms)",
                              min_value = 10.0,
                              max_value = 250.0,
                              value = 75.0,
                              step = 1.0
                              )
        rhr = st.number_input("Aktualne RHR (bpm)",
                              min_value = 10.0,
                              max_value = 250.0,
                              value = 60.0,
                              step = 1.0
                              )
        skin_temp_deviation = st.number_input("Odchylenie temp. ciała (°C)",
                                              min_value = -3.0,
                                              max_value = 5.0,
                                              value = 0.0,
                                              step = 0.1
                                              )

    # Środkowa kolumna przechowująca wartości snu
    with col2:
        st.subheader("🛏️ Sen i wypoczynek")

        col_sh, col_sm = st.columns(2)
        with col_sh:
            sleep_h = st.number_input("Czas snu (h)",
                                      min_value = 0,
                                      max_value = 15,
                                      value = 7,
                                      step = 1
                                      )
        with col_sm:
            sleep_m = st.number_input("Czas snu (m)",
                                      min_value = 0,
                                      max_value = 59,
                                      value = 30,
                                      step = 1
                                      )

        sleep_hours = round(sleep_h + (sleep_m / 60.0), 2)
        st.caption(f"Przeliczenie: **{sleep_h}h {sleep_m}min** = **{sleep_hours:.2f} h**")

        sleep_efficiency = st.slider("Efektywność snu (%)",
                                     min_value = 50.0,
                                     max_value = 100.0,
                                     value = 88.0,
                                     step = 1.0
                                     )

        col_dsh, col_dsm = st.columns(2)
        with col_dsh:
            deep_sleep_h = st.number_input("Czas snu głębokiego (h)",
                                      min_value = 0,
                                      max_value = 5,
                                      value = 1,
                                      step = 1
                                      )
        with col_dsm:
            deep_sleep_m = st.number_input("Czas snu głębokiego (m)",
                                      min_value = 0,
                                      max_value = 59,
                                      value = 30,
                                      step = 1
                                      )

        deep_sleep_hours = round(deep_sleep_h + (deep_sleep_m / 60.0), 2)
        st.caption(f"Przeliczenie: **{deep_sleep_h}h {deep_sleep_m}min** = **{deep_sleep_hours:.2f} h**")

        col_rsh, col_rsm = st.columns(2)
        with col_rsh:
            rem_sleep_h = st.number_input("Czas snu REM (h)",
                                      min_value = 0,
                                      max_value = 5,
                                      value = 1,
                                      step = 1
                                      )
        with col_rsm:
            rem_sleep_m = st.number_input("Czas snu REM (m)",
                                      min_value = 0,
                                      max_value = 59,
                                      value = 30,
                                      step = 1
                                      )

        rem_sleep_hours = round(rem_sleep_h + (rem_sleep_m / 60.0), 2)
        st.caption(f"Przeliczenie: **{rem_sleep_h}h {rem_sleep_m}min** = **{rem_sleep_hours:.2f} h**")

    # Prawa kolumna przechowująca wartośći obciążenia i aktywności
    with col3:
        st.subheader("💪 Obciążenia i Aktywność")
        day_strain = st.slider("Obciążenie dnia (Day Strain)",
                               min_value = 0.0,
                               max_value = 21.0,
                               value = 12.0,
                               step = 0.1,
                               help = """
                               **Skala Day Strain (0 - 21):**
                               * **0 - 9 (Lekki):** Standardowy odpoczynek, regeneracja, spacer, praca biurowa.
                               * **10 - 13 (Umiarkowany):** Standardowy dzień z lekką aktywnością fizyczną.
                               * **14 - 17 (Ciężki):** Dzień z mocnym treningiem (1h biegu interwałowego, crossfit)
                               * **18 - 21 (Ekstremalny):** Zawody sportowe, maraton, ultra-ciężki wysiłek.
                               """
                               )
        activity_strain = st.slider("Obciążenie treningowe (Activity Strain)",
                                    min_value = 0.0,
                                    max_value = 21.0,
                                    value = 8.0,
                                    step = 0.1,
                                    help = """
                                    **Skala Activity Strain (0 - 21) dotyczy SAMEGO treningu:**
                                    * **0.0:** Brak treningu (dzień wolny).
                                    * **4 - 8 (Lekki):** Lekka joga, regeneracyjny trucht, spacer.
                                    * **9 - 13 (Umiarkowany):** Standardowy trening na siłowni lub 45-60 min biegu.
                                    * **14 - 17 (Ciężki):** Bardzo wymagająca sesja interwałowa, sparingi.
                                    * **18 - 21 (Ekstremalny):** Bieg maratoński, zawody triatlonowe.
                                    """
                                    )
        calories_burned = st.number_input("Spalone kalorie (kcal)",
                                          min_value = 0,
                                          max_value = 6000,
                                          value = 1000,
                                          step = 50
                                          )

    # Automatyczne wyznaczanie odbytego treningu na podstawie obciążenia treningowego
    workout_completed = 1 if activity_strain >= 4 else 0

    result = calculate_baseline_deviation(user_id, hrv, rhr, target_data = curr_date)

    if result is None:
        st.info("Wskaźnik regeneracji wymaga co najmniej 3 dni pomiarów.")
    else:
        hrv_deviation, rhr_deviation, hrv_baseline, rhr_baseline = result

        current_data = {
            'hrv': hrv,
            'resting_heart_rate': rhr,
            'hrv_baseline': hrv_baseline,
            'rhr_baseline': rhr_baseline,
            'skin_temp_deviation': skin_temp_deviation,
            'hrv_deviation': hrv_deviation,
            'rhr_deviation': rhr_deviation,
            'sleep_hours': sleep_hours,
            'sleep_efficiency': sleep_efficiency,
            'deep_sleep_hours': deep_sleep_hours,
            'rem_sleep_hours': rem_sleep_hours,
            'day_strain': day_strain,
            'activity_strain': activity_strain,
            'calories_burned': calories_burned,
            'workout_completed': workout_completed
        }

        # Checkbox ze zgodą na zapis parametrów do bazy
        save_do_db = st.checkbox("Chcę zapisać powyższe parametry do historii pomiarów", value = True)

        # Funkcja dodająca 3 parametry średnich i przygotowująca Tabele do predykcji w modelu
        input_data = input_features_table(user_id, current_data)

        # Przycisk akcji i wyświetlanie wyniku
        if st.button("Wyznacz wskaźnik regeneracji", type = "primary", width = "stretch"):
            start_time = time.time()

            # Walidacja wprowadzanych danych, aby uniknąć wpisów z tą sama data
            df_history = get_user_history(user_id)
            date_exist = False
            if not df_history.empty and 'date' in df_history.columns:
                date_exist = str(curr_date) in df_history['date'].astype(str).values

            if date_exist and save_do_db:
                st.warning(f"Wpis dla daty **{curr_date}** już istnieje w bazie danych! Aby go zmodyfikować skorzystaj z modyfikacji w sekcji historii pomiarów")
            else:
                prediction = model.predict(input_data)[0]
                score = float(np.clip(prediction, 0.0, 100.0))

                if save_do_db:
                    log_data = {
                        "user_id": user_id,
                        "date": str(curr_date),
                        "hrv": hrv,
                        "resting_heart_rate": rhr,
                        "skin_temp_deviation": round(skin_temp_deviation, 2),
                        "hrv_baseline": hrv_baseline,
                        "rhr_baseline": rhr_baseline,
                        "hrv_deviation": hrv_deviation,
                        "rhr_deviation": rhr_deviation,
                        "sleep_hours": sleep_hours,
                        "sleep_efficiency": sleep_efficiency,
                        "deep_sleep_hours": deep_sleep_hours,
                        "rem_sleep_hours": rem_sleep_hours,
                        "day_strain": day_strain,
                        "activity_strain": activity_strain,
                        "calories_burned": calories_burned,
                        "workout_completed": workout_completed,
                        "recovery_score": score
                    }
                    save_daily_logs(log_data)
                    st.info(f"Zapisano pomiary z dnia {curr_date} w bazie danych.")

                acwr_value = calculate_acwr(user_id, day_strain)
                status_text, status_type, status_emoji = interpret_acwr(acwr_value)

                col_res1, col_res2, col_res3 = st.columns([1,1,1.2])

                with col_res1:
                    st.metric(label = "Przewidywany Recovery Score", value = f"{score:.2f}%")
                    if score >= 67:
                        st.success("🟢 **Strefa Zielona (67-100%)**")
                    elif score >= 34:
                        st.warning("🟡 **Strefa Żółta (34-66%)**")
                    else:
                        st.error("🔴 **Strefa Czerwona (0-33%)**")

                with col_res2:
                    st.metric(label = "Wskaźnik ACWR (7d / 28d)", value = f"{acwr_value}")
                    st.caption("Stosunek obciążenia ostrego do przewlekłego")

                with col_res3:
                    st.markdown("**Ocena ryzyka przetrenowania**")
                    if status_type == "info":
                        st.info(f"{status_emoji} {status_text}")
                    elif status_type == "success":
                        st.success(f"{status_emoji} {status_text}")
                    elif status_type == "warning":
                        st.warning(f"{status_emoji} {status_text}")
                    else:
                        st.error(f"{status_emoji} {status_text}")

                # Sekcja od analizy SHAP
                train_time = time.time() - start_time
                print(f"Predykcja regeneracji w czasie: {train_time:.3f} s")
                st.divider()
                shap_section(model, input_data)

    st.divider()
    st.markdown("### 📊 Twoja historia pomiarów")
    st.caption("Przeglądaj dotychczasowe wpisy biometryczne, filtruj zakresy dat oraz edytuj i usuwaj wybrane dni pomiarowe.")

    # Kafelki podsumowujące
    df_history = get_user_history(user_id)

    if df_history.empty:
        st.info("Brak wpisów w bazie dla tego użytkownika.")
    else:
        # Konwersja w przypadku braku dat
        df_history['date'] = pd.to_datetime(df_history['date'])
        df_history = df_history.sort_values(by='date', ascending=False)

    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

    total_records = len(df_history)  # Liczba wszystkich wpisów
    avg_rec_score = df_history['recovery_score'].dropna().mean()  # Średnia wartość regeneracji
    latest_row = df_history.iloc[0]  # Data ostatniego wpisu
    latest_score = latest_row['recovery_score'] if pd.notnull(latest_row.get('recovery_score')) else 0.0

    with col_kpi1:
        st.metric("Liczba wpisów: ", f"{total_records}")
    with col_kpi2:
        st.metric("Średni Recovery Score: ", f"{avg_rec_score:.2f}%" if pd.notnull(avg_rec_score) else "-")
    with col_kpi3:
        st.metric("Ostatni pomiar: ", f"{latest_row['date'].strftime('%Y-%m-%d')}")
    with col_kpi4:
        st.metric("Ostatni Recovery Score: ", f"{latest_score:.2f}")

    with st.expander("Baza Pomiarów", expanded = False):
        df_history = get_user_history(user_id)

        if df_history.empty:
            st.info("Brak wpisów w bazie dla tego użytkownika.")
        else:
            # Konwersja w przypadku braku dat
            df_history['date'] = pd.to_datetime(df_history['date'])
            df_history = df_history.sort_values(by = 'date', ascending = False)

            # Filtry dat
            col_f1, col_f2 = st.columns(2)

            with col_f1:
                start_date = st.date_input("Data od", value = df_history['date'].min())
            with col_f2:
                end_date = st.date_input("Data do", value = df_history['date'].max())

            # Filtrowanie
            mask = (df_history['date'].dt.date >= start_date) & (df_history['date'].dt.date <= end_date)
            df_filtered = df_history.loc[mask].copy()

            # Formatowanie daty do wyświetlenia
            df_filtered['date'] = df_filtered['date'].dt.strftime('%Y-%m-%d')
            st.dataframe(df_filtered, width = "stretch")

            # Sekcja modyfikacji danych
            st.markdown("**🛠️ Modyfikacja wybranego wpisu**")
            action_date = st.date_input("Wybierz datę do edycji lub usunięcia", key = "action_date")

            col_del, col_edit = st.columns(2)

            with col_del:
                if st.button("🗑️ Usuń wpis", width = "stretch"):
                    show_delete_dialog(user_id, action_date)

            with col_edit:
                if st.button("✏️️ Edytuj wpis", type = "primary", width = "stretch"):
                    show_edit_dialog(user_id, action_date, model)
    st.divider()

    # Sekcja generująca wykresy z filtracją
    charts_tab_section(df_history)
