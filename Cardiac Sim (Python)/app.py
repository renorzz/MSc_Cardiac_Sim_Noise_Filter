import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from scipy.fft import fft, fftfreq

# --- KONFIGURASI HALAMAN ---
st.set_page_config(layout="wide", page_title="Cardiac Multi-Sensor & Actuator Simulator")

st.title("🫀 Multi-Sensor Cardiac Signal & Actuator Simulator")
st.markdown("""
Aplikasi ini mensimulasikan **6 Sensor** dan **6 Aktuator** kardiak sesuai spesifikasi dokumen.
Ilustrasi keterkaitan: **Aktuator mengubah parameter fisik (misal: Pacemaker mengubah Heart Rate) -> Sensor mengukur perubahannya.**
""")

# --- FUNGSI UTILITAS (Signal Generation) ---

def generate_ecg(t, heart_rate, noise_level):
    """
    Simulasi sederhana gelombang ECG P-QRS-T.
    Model: Orde-satu dengan bandpass[cite: 69, 25].
    """
    # Konversi BPM ke Hz
    freq = heart_rate / 60.0
    # Gelombang sintetis sederhana
    ecg = 1.0 * np.sin(2 * np.pi * freq * t)  # Gelombang dasar
    ecg += 0.3 * np.sin(2 * np.pi * 2 * freq * t) # Harmonik
    # Menambahkan spike QRS
    qrs_period = int(1/freq * 1000) if freq > 0 else 10000
    ecg += 2.0 * (np.mod(t * 1000, 1/freq*1000) < 50) * np.sin(np.pi * (t % (1/freq)) * 20)
    
    # Noise (EMG, Baseline Wander) [cite: 30, 35]
    noise = np.random.normal(0, noise_level, len(t))
    baseline = 0.2 * np.sin(2 * np.pi * 0.2 * t) # Respirasi modulation
    return ecg + noise + baseline

def generate_pcg(t, heart_rate):
    """
    Simulasi PCG (Suara Jantung S1/S2).
    Model: Orde-dua resonansi mekanik[cite: 92].
    """
    freq = heart_rate / 60.0
    # Simulasi burst suara ("Lub-Dub")
    s1 = np.exp(-100 * (np.mod(t, 1/freq))**2) * np.sin(2 * np.pi * 50 * t)
    s2 = np.exp(-100 * (np.mod(t - 0.3/freq, 1/freq))**2) * np.sin(2 * np.pi * 70 * t)
    return s1 + s2

def generate_ppg(t, heart_rate, respiration):
    """
    Simulasi PPG (Volume Darah).
    Model: Low-pass filter < 20Hz[cite: 27].
    """
    freq = heart_rate / 60.0
    # Gelombang pulse yang lebih halus dari ECG
    ppg = (np.sin(2 * np.pi * freq * t - 0.5) + 1) ** 2
    # Modulasi respirasi
    ppg = ppg * (1 + 0.2 * respiration)
    return ppg

def step_response(t, trigger_time, tau):
    """Fungsi respon orde satu untuk aktuator (Pump, LED) [cite: 288, 307]"""
    resp = np.zeros_like(t)
    idx = t >= trigger_time
    resp[idx] = 1 - np.exp(-(t[idx] - trigger_time) / tau)
    return resp

# --- SIDEBAR: KONTROL INTERAKTIF ---

with st.sidebar:
    st.header("1. Parameter Fisik Pasien (Intrinsik)")
    base_hr = st.slider("Base Heart Rate (BPM)", 40, 180, 70, help="Laju jantung alami pasien")
    resp_rate = st.slider("Respiration Rate (Hz)", 0.1, 0.5, 0.25, help="Frekuensi napas (0.25Hz = 15 napas/menit)")
    
    st.markdown("---")
    st.header("2. Kontrol Aktuator (Input)")
    
    # Aktuator 1: Pacemaker 
    st.subheader("a. Implantable Pacemaker")
    pace_amp = st.slider("Pacing Amplitude (mA)", 0.0, 10.0, 0.0)
    pace_rate = st.number_input("Pacing Rate (BPM)", 50, 150, 80)
    
    # Aktuator 2: Vagal Stimulator 
    st.subheader("b. Vagal Stimulator")
    vagal_status = st.checkbox("Aktifkan Vagal Stimulation")
    vagal_intensity = st.slider("Intensitas Vagal", 0.0, 1.0, 0.5) if vagal_status else 0
    
    # Aktuator 3: External Defibrillator 
    st.subheader("c. Defibrillator Trigger")
    defib_trigger = st.button("TRIGGER SHOCK ⚡")
    defib_energy = st.slider("Energy (Joules)", 0, 360, 200)
    
    # Aktuator 4: Drug Pump 
    st.subheader("d. Drug Delivery Pump")
    drug_flow = st.slider("Drug Flow Rate (ml/h)", 0.0, 10.0, 0.0)
    
    # Aktuator 5: Audible Alarm 
    st.subheader("e. Audible Alarm")
    alarm_level = st.select_slider("Alarm Level", options=["OFF", "LOW", "HIGH"])
    
    # Aktuator 6: LED Indicator 
    st.subheader("f. LED Indicator")
    led_status = st.color_picker("Status LED", "#00FF00")

    st.markdown("---")
    st.header("3. Gangguan Lingkungan (Noise)")
    noise_level = st.slider("Level Noise Sensor (Motion/EMG)", 0.0, 1.0, 0.1, help="Simulasi Motion Artifact [cite: 32]")

# --- LOGIKA UTAMA (SENSOR-ACTUATOR LOOP) ---

# 1. Menentukan parameter fisik aktual berdasarkan intervensi aktuator
# Logika: Jika Pacemaker aktif (Amp > 2mA) dan Pace Rate > Base HR -> Jantung mengikuti Pacemaker
actual_hr = base_hr

# Efek Pacemaker
is_pacing = pace_amp > 2.0
if is_pacing and pace_rate > base_hr:
    actual_hr = pace_rate
    st.toast(f"Pacing Capture! Heart Rate dikendalikan ke {actual_hr} BPM")

# Efek Vagal Stimulator (Menurunkan HR)
if vagal_status:
    drop = 20 * vagal_intensity
    actual_hr = max(30, actual_hr - drop)
    st.toast(f"Vagal Inhibition: HR turun sebesar {int(drop)} BPM")

# Setup Waktu
duration = 5.0 # detik
fs = 500 # Hz
t = np.linspace(0, duration, int(duration*fs))

# --- GENERASI SINYAL SENSOR (Output) ---

# Sinyal Fisik Dasar
respiration_signal = np.sin(2 * np.pi * resp_rate * t) # Digunakan untuk modulasi

# 1. ECG [cite: 61]
sensor_ecg = generate_ecg(t, actual_hr, noise_level)
if defib_trigger: # Artefak Defib (Saturasi sesaat)
    sensor_ecg[int(len(t)/2):int(len(t)/2)+50] = 5.0 

# 2. PCG 
sensor_pcg = generate_pcg(t, actual_hr) + np.random.normal(0, 0.01 * noise_level, len(t))

# 3. PPG [cite: 108]
sensor_ppg = generate_ppg(t, actual_hr, respiration_signal)
if noise_level > 0.5: # Motion artifact berat pada PPG
    sensor_ppg += 0.5 * np.random.normal(0, noise_level, len(t))

# 4. Accelerometer 
# Jika noise (motion) tinggi, accelerometer mendeteksi gerakan
sensor_acc = np.zeros_like(t)
if noise_level > 0.1:
    sensor_acc = noise_level * np.sin(2 * np.pi * 2.0 * t) + np.random.normal(0, 0.1*noise_level, len(t))

# 5. Thoracic Impedance 
# Berkorelasi dengan volume paru (respirasi)
sensor_imp = 50 + 2 * respiration_signal + 0.1 * sensor_ecg # 50 Ohm base + variasi napas

# 6. Respiration Belt 
# Mengukur strain mekanik dinding dada
sensor_resp = respiration_signal + 0.05 * np.random.normal(0, noise_level, len(t))


# --- GENERASI SINYAL AKTUATOR (Respon) ---

# 1. Pacemaker Output (Pulses)
act_pace = np.zeros_like(t)
if is_pacing:
    pace_freq = pace_rate / 60.0
    # Membuat pulse train
    pulse_indices = np.arange(0, duration, 1/pace_freq) * fs
    for idx in pulse_indices:
        if int(idx) < len(t):
            act_pace[int(idx):int(idx)+5] = pace_amp # Pulse width ~10ms

# 2. Vagal Output (Burst)
act_vagal = np.zeros_like(t)
if vagal_status:
    # Burst 20Hz modulated
    act_vagal = vagal_intensity * np.sin(2 * np.pi * 20 * t) * (np.sin(2 * np.pi * 1 * t) > 0)

# 3. Defibrillator Output (Step/Impulse)
act_defib = np.zeros_like(t)
if defib_trigger:
    # Trigger di tengah durasi
    act_defib[int(len(t)/2):] = np.exp(-(t[int(len(t)/2):] - t[int(len(t)/2)]) * 10) * defib_energy

# 4. Drug Pump (1st Order Response)
tau_pump = 1.0 
act_pump = drug_flow * (1 - np.exp(-t / tau_pump))

# 5. Alarm (Sound Wave)
act_alarm = np.zeros_like(t)
if alarm_level == "HIGH":
    act_alarm = np.sin(2 * np.pi * 1000 * t) # 1kHz tone
elif alarm_level == "LOW":
    act_alarm = 0.5 * np.sin(2 * np.pi * 500 * t) # 500Hz tone

# 6. LED (DC Level)
act_led = np.ones_like(t) # Visualisasi warna di plot nanti lebih mudah pakai bar/text

# --- VISUALISASI ---

st.header("Visualisasi Real-Time")

tab1, tab2, tab3 = st.tabs(["📉 Sinyal Sensor (Waktu)", "📊 Spektrum Frekuensi", "⚡ Respon Aktuator"])

with tab1:
    st.subheader("Domain Waktu: 6 Channel Sensor")
    fig, axs = plt.subplots(6, 1, figsize=(10, 12), sharex=True)
    
    # Plotting
    axs[0].plot(t, sensor_ecg, 'g'); axs[0].set_ylabel("ECG (mV)"); axs[0].set_title(f"ECG (HR Aktual: {int(actual_hr)} BPM)")
    axs[1].plot(t, sensor_pcg, 'b'); axs[1].set_ylabel("PCG (Pa)"); axs[1].set_title("Phonocardiogram")
    axs[2].plot(t, sensor_ppg, 'r'); axs[2].set_ylabel("PPG (au)"); axs[2].set_title("Photoplethysmogram")
    axs[3].plot(t, sensor_acc, 'k'); axs[3].set_ylabel("Accel (g)"); axs[3].set_title("Accelerometer")
    axs[4].plot(t, sensor_imp, 'm'); axs[4].set_ylabel("Imp (Ohm)"); axs[4].set_title("Thoracic Impedance")
    axs[5].plot(t, sensor_resp, 'c'); axs[5].set_ylabel("Strain"); axs[5].set_title("Respiration Belt")
    
    plt.xlabel("Waktu (detik)")
    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader("Domain Frekuensi (FFT)")
    fig_fft, axs_fft = plt.subplots(3, 2, figsize=(10, 8))
    axs_fft = axs_fft.flatten()
    
    sensors = [sensor_ecg, sensor_pcg, sensor_ppg, sensor_acc, sensor_imp, sensor_resp]
    labels = ["ECG", "PCG", "PPG", "Accel", "Impedance", "Resp Belt"]
    
    for i, (sig, label) in enumerate(zip(sensors, labels)):
        N = len(sig)
        yf = fft(sig)
        xf = fftfreq(N, 1/fs)[:N//2]
        axs_fft[i].plot(xf, 2.0/N * np.abs(yf[0:N//2]))
        axs_fft[i].set_title(f"Spektrum {label}")
        axs_fft[i].set_xlim(0, 50) # Zoom di frekuensi fisiologis
        axs_fft[i].grid(True)
        
    plt.tight_layout()
    st.pyplot(fig_fft)

with tab3:
    st.subheader("Status & Respon Aktuator")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Visualisasi Sinyal Kontrol")
        fig_act, axs_act = plt.subplots(4, 1, figsize=(6, 8), sharex=True)
        axs_act[0].plot(t, act_pace, 'r'); axs_act[0].set_ylabel("Pace (mA)"); axs_act[0].set_title("Pacemaker Pulse")
        axs_act[1].plot(t, act_vagal, 'purple'); axs_act[1].set_ylabel("Vagal (mA)"); axs_act[1].set_title("Vagal Stimulator")
        axs_act[2].plot(t, act_defib, 'orange'); axs_act[2].set_ylabel("Energy (J)"); axs_act[2].set_title("Defibrillator Discharge")
        axs_act[3].plot(t, act_pump, 'b'); axs_act[3].set_ylabel("Flow (ml/h)"); axs_act[3].set_title("Drug Pump Flow")
        plt.tight_layout()
        st.pyplot(fig_act)
        
    with col2:
        st.markdown("#### Indikator Status Aktuator")
        st.info(f"🔊 **Alarm Status:** {alarm_level} (Level Suara: {np.max(np.abs(act_alarm)):.2f})")
        
        # Simulasi LED Visual
        st.markdown(f"💡 **LED Indicator:**")
        st.markdown(
            f"""<div style="width: 50px; height: 50px; background-color: {led_status}; border-radius: 50%; border: 2px solid black;"></div>""",
            unsafe_allow_html=True
        )
        
        st.markdown("---")
        st.markdown("#### Keterkaitan Sensor-Aktuator")
        if is_pacing:
            st.success(f"**Intervensi Aktif:** Pacemaker mengambil alih ritme jantung ({pace_rate} BPM). Sensor ECG dan PPG kini merefleksikan laju dari aktuator, bukan laju dasar pasien.")
        elif vagal_status:
            st.warning(f"**Intervensi Aktif:** Stimulasi Vagal menekan Heart Rate. Sinyal sensor melambat.")
        else:
            st.write("Sistem dalam kondisi monitoring pasif (Observing).")