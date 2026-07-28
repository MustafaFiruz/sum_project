import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Sayfa Konfigürasyonu
st.set_page_config(
    page_title="BUSUAP 2050 - İleri Düzey Trafik ve Karbon Karar Destek Paneli",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Özel CSS ile Kurumsal Tasarım
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    h1, h2, h3 { color: #2c502d; }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df_s = pd.read_excel('Sayim_Genel_Rapor.xlsx')
    df_d = pd.read_excel('Doluluk_Genel_Rapor.xlsx')
    
    # Tarih formatı
    df_s['tarih_dt'] = pd.to_datetime(df_s['tarih'])
    df_s['gun'] = df_s['tarih_dt'].dt.day_name()
    
    vehicle_cols = [c for c in df_s.columns if c not in ['kesitadi', 'tarih', 'zamandilimi', 'kolnumarasi', 'akimnumarasi', 'tarih_dt', 'gun']]
    df_s['toplam_arac'] = df_s[vehicle_cols].sum(axis=1)
    
    return df_s, df_d, vehicle_cols

df_sayim, df_doluluk, vehicle_cols = load_data()

# 1. Proje: Makine Öğrenmesi Modelini Eğitme (Random Forest)
@st.cache_resource
def train_traffic_model(df):
    df_model = df.copy()
    df_model['gun_hafta'] = df_model['tarih_dt'].dt.dayofweek
    df_model['ay'] = df_model['tarih_dt'].dt.month
    
    zaman_map = {val: idx for idx, val in enumerate(df_model['zamandilimi'].unique())}
    kesit_map = {val: idx for idx, val in enumerate(df_model['kesitadi'].unique())}
    
    df_model['zaman_kod'] = df_model['zamandilimi'].map(zaman_map)
    df_model['kesit_kod'] = df_model['kesitadi'].map(kesit_map)
    
    features = ['gun_hafta', 'ay', 'zaman_kod', 'kesit_kod', 'kolnumarasi', 'akimnumarasi']
    X = df_model[features]
    y = df_model['toplam_arac']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=12, n_jobs=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    return model, zaman_map, kesit_map, r2, mae

model, zaman_map, kesit_map, model_r2, model_mae = train_traffic_model(df_sayim)

# Kenar Çubuğu (Sidebar) Navigasyon
st.sidebar.image("https://img.icons8.com/color/96/traffic-jam.png", width=80)
st.sidebar.title("BUSUAP 2050 Paneli")
st.sidebar.markdown("---")

menu = st.sidebar.radio("Modül Seçimi", [
    "📊 Yönetici Özet Paneli", 
    "📈 Zaman ve Pik Saat Analizi", 
    "📍 Koridor ve Kesit (Bottleneck) Analizi", 
    "👥 Yolcu Doluluğu ve Yön Denge Matrisi",
    "🤖 Yapay Zeka Trafik Projeksiyonu",
    "🍃 Karbon Salınımı & Çevreci Senaryolar",
    "🛡️ Veri Kalitesi ve Otomatik Denetim Boru Hattı"
])

# Global Filtreler
kesit_listesi = sorted(df_sayim['kesitadi'].unique())
secilen_kesitler = st.sidebar.multiselect("Kesit Filtresi (Tümü için boş bırakın)", kesit_listesi, default=[])

filtered_sayim = df_sayim.copy()
if secilen_kesitler:
    filtered_sayim = filtered_sayim[filtered_sayim['kesitadi'].isin(secilen_kesitler)]

# 1. YÖNETİCİ ÖZETİ
if menu == "📊 Yönetici Özet Paneli":
    st.title("🚗 Şehir İçi Ulaşım ve Trafik Karar Destek Paneli")
    st.markdown("Bu panel; tüm projelerinize ait veri setlerini makro düzeyde birleştirerek sunar.")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Toplam Trafik Hacmi", f"{filtered_sayim['toplam_arac'].sum():,.0f}")
    with col2:
        st.metric("Toplam Gözlem Kaydı", f"{len(filtered_sayim):,}")
    with col3:
        st.metric("İncelenen Kesit Sayısı", f"{filtered_sayim['kesitadi'].nunique()}")
    with col4:
        st.metric("Toplam Doluluk Kaydı", f"{df_doluluk['sayi'].sum():,.0f}")
        
    st.markdown("---")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Araç Sınıflarına Göre Dağılım")
        totals = filtered_sayim[vehicle_cols].sum().sort_values(ascending=False).reset_index()
        totals.columns = ['Araç Sınıfı', 'Toplam Geçiş']
        fig = px.bar(totals.head(8), x='Toplam Geçiş', y='Araç Sınıfı', orientation='h', color='Toplam Geçiş', color_continuous_scale='Blues')
        fig.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, width='stretch')
        
    with c2:
        st.subheader("Haftalık Gün Bazlı Trafik Yükü")
        gun_sirasi = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        gun_df = filtered_sayim.groupby('gun')['toplam_arac'].sum().reindex(gun_sirasi).reset_index()
        fig2 = px.bar(gun_df, x='gun', y='toplam_arac', color='toplam_arac', color_continuous_scale='Tealgrn')
        fig2.update_layout(xaxis_title="Gün", yaxis_title="Toplam Araç Sayısı")
        st.plotly_chart(fig2, width='stretch')

# 2. ZAMAN VE PİK SAAT
elif menu == "📈 Zaman ve Pik Saat Analizi":
    st.title("📈 Zamansal Dinamikler ve Pik Saat Analizi")
    
    zaman_df = filtered_sayim.groupby('zamandilimi')['toplam_arac'].sum().reset_index().sort_values(by='toplam_arac', ascending=False)
    
    fig = px.line(zaman_df, x='zamandilimi', y='toplam_arac', markers=True, title="Zaman Dilimlerine Göre Toplam Araç Hacmi")
    fig.update_traces(line_color='#e74c3c', line_width=3)
    st.plotly_chart(fig, width='stretch')
    
    st.subheader("En Yoğun 10 Zaman Dilimi")
    st.dataframe(zaman_df.head(10), width='stretch')

# 3. KORİDOR VE KESİT ANALİZİ
elif menu == "📍 Koridor ve Kesit (Bottleneck) Analizi":
    st.title("📍 Coğrafi Koridor ve Kesit Yoğunluk Analizi")
    
    kesit_df = filtered_sayim.groupby('kesitadi')['toplam_arac'].sum().reset_index().sort_values(by='toplam_arac', ascending=False)
    
    fig = px.bar(kesit_df.head(15), x='kesitadi', y='toplam_arac', color='toplam_arac', color_continuous_scale='Reds', title="En Yoğun 15 Kesit (Bottleneck Noktaları)")
    st.plotly_chart(fig, width='stretch')
    
    st.subheader("Kesit Bazlı Detay Tablosu")
    st.dataframe(kesit_df, width='stretch')

# 4. YOLCU DOLULUĞU VE YÖN DENGE MATRİSİ (2. Projenin Doluluk Ayağı)
elif menu == "👥 Yolcu Doluluğu ve Yön Denge Matrisi":
    st.title("👥 Araç İçi Doluluk ve Yönsel Denge Analizi")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Araç Türüne Göre Toplam Yolcu/Gözlem")
        doluluk_arac = df_doluluk.groupby('arac')['sayi'].sum().reset_index().sort_values(by='sayi', ascending=False)
        fig = px.pie(doluluk_arac, names='arac', values='sayi', hole=0.4, title="Doluluk Dağılımı")
        st.plotly_chart(fig, width='stretch')
        
    with c2:
        st.subheader("Yön Dağılımı (Merkez - Dış)")
        doluluk_yon = df_doluluk.groupby('yon')['sayi'].sum().reset_index()
        fig2 = px.pie(doluluk_yon, names='yon', values='sayi', title="Yönsel Simetri", color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig2, width='stretch')

# 5. YAPAY ZEKA TRAFİK PROJEKSİYONU (1. Proje)
elif menu == "🤖 Yapay Zeka Trafik Projeksiyonu":
    st.title("🤖 Makine Öğrenmesi Trafik Projeksiyonu & Simülasyonu")
    st.markdown("Random Forest Regressor algoritması kullanılarak eğitilen model ile geleceğe dönük trafik yoğunluğu tahmini yapın.")
    
    st.info(f"Model Performans Metrikleri -> **R² Score:** {model_r2:.4f} | **Ortalama Mutlak Hata (MAE):** {model_mae:.2f} araç")
    
    st.markdown("---")
    st.subheader("Gelecek Zaman / Senaryo Parametreleri")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        sec_kesit = st.selectbox("Kesit Seçin", options=sorted(df_sayim['kesitadi'].unique()))
    with col2:
        sec_tarih = st.date_input("Simülasyon Tarihi", value=pd.to_datetime("2026-07-05"))
    with col3:
        sec_zaman = st.selectbox("Zaman Dilimi Seçin", options=sorted(df_sayim['zamandilimi'].unique()))
        
    col4, col5 = st.columns(2)
    with col4:
        kol_no = st.number_input("Kol Numarası", min_value=1, max_value=5, value=1)
    with col5:
        akim_no = st.number_input("Akım Numarası", min_value=1, max_value=5, value=2)
        
    if st.button("Trafik Projeksiyonu Çalıştır", type="primary"):
        dt = pd.to_datetime(sec_tarih)
        gun_hafta = dt.dayofweek
        ay = dt.month
        zaman_kod = zaman_map.get(sec_zaman, 0)
        kesit_kod = kesit_map.get(sec_kesit, 0)
        
        input_data = pd.DataFrame([[gun_hafta, ay, zaman_kod, kesit_kod, kol_no, akim_no]], 
                                  columns=['gun_hafta', 'ay', 'zaman_kod', 'kesit_kod', 'kolnumarasi', 'akimnumarasi'])
        
        predicted_volume = model.predict(input_data)[0]
        
        if predicted_volume > 1000:
            st.error(f"🔴 **KRİTİK TIKANIKLIK RİSKİ (KIRMIZI ALARM)**\n\nTahmini Araç Geçiş Hacmi: **{predicted_volume:,.0f} araç**")
        else:
            st.success(f"🟢 **NORMAL AKIŞ (YEŞİL SEVİYE)**\n\nTahmini Araç Geçiş Hacmi: **{predicted_volume:,.0f} araç**")

# 6. KARBON SALINIMI & ÇEVRECİ SENARYOLAR (3. Proje)
elif menu == "🍃 Karbon Salınımı & Çevreci Senaryolar":
    st.title("🍃 Çevresel Etki ve Karbon Emisyon Analitiği")
    st.markdown("Uluslararası standartlara göre araç sınıflarının CO2 salınım faktörleri hesaplanmıştır.")
    
    emission_factors = {
        'otomobil_kamyonet_panelvan': 120, 'servis_midibus': 500, 'agir_tasit': 850,
        'motosiklet': 70, 'taksi': 130, 'minibus_sari': 400, 'otobus_uzun': 700,
        'minibus': 350, 'sehirlerarasi_otobus': 900, 'servis_otobus': 650,
        'otobus_kisa': 600, 'bisiklet_skuter': 0, 'sehirlerarasi_midibus': 550,
        'taksi_dolmus': 150, 'otobus_koruklu': 800, 'sehirlerarasi_minibus': 400
    }
    
    avg_distance_km = 2.5
    total_emissions_kg = 0
    emissions_by_vehicle = {}
    
    for col in vehicle_cols:
        factor = emission_factors.get(col, 150)
        total_count = df_sayim[col].sum()
        emission_kg = (total_count * avg_distance_km * factor) / 1000.0
        emissions_by_vehicle[col] = emission_kg
        total_emissions_kg += emission_kg
        
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Toplam Karbon Salınımı (CO2)", f"{total_emissions_kg/1000:,.2f} Ton")
    with col2:
        car_count = df_sayim['otomobil_kamyonet_panelvan'].sum()
        shifted_cars = car_count * 0.20
        current_car_emissions = (car_count * avg_distance_km * emission_factors['otomobil_kamyonet_panelvan']) / 1000.0
        new_car_emissions = ((car_count - shifted_cars) * avg_distance_km * emission_factors['otomobil_kamyonet_panelvan']) / 1000.0
        saved_emissions_tonnes = (current_car_emissions - new_car_emissions) / 1000.0
        st.metric("Senaryo Tasarrufu (%20 Otomobil Azaltımı)", f"{saved_emissions_tonnes:,.2f} Ton CO2")
        
    st.markdown("---")
    st.subheader("Araç Sınıflarına Göre Karbon Salınım Dağılımı")
    em_df = pd.DataFrame(list(emissions_by_vehicle.items()), columns=['Araç Sınıfı', 'Salınım (kg)']).sort_values(by='Salınım (kg)', ascending=False)
    fig = px.bar(em_df, x='Salınım (kg)', y='Araç Sınıfı', orientation='h', color='Salınım (kg)', color_continuous_scale='Oranges')
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig, width='stretch')

# 7. VERİ KALİTESİ VE OTOMATİK DENETİM BORU HATTI (2. Proje Tam Entegrasyon)
elif menu == "🛡️ Veri Kalitesi ve Otomatik Denetim Boru Hattı":
    st.title("🛡️ Trafik Veri Denetim ve Anomali Boru Hattı (Audit Pipeline)")
    st.markdown("İkinci projenize ait **Z-Skoru tabanlı anomali (şok dalgası)** ve **eksik veri kontrol** motorunun interaktif arayüzüdür.")
    
    # 1. Sayım Veri Seti Denetimi
    st.subheader("1. Trafik Sayım Veri Seti Denetim Raporu")
    total_records = len(df_sayim)
    missing_vals = df_sayim.isnull().sum().sum()
    zero_traffic = (df_sayim['toplam_arac'] == 0).sum()
    
    mean_val = df_sayim['toplam_arac'].mean()
    std_val = df_sayim['toplam_arac'].std()
    df_sayim['z_score'] = (df_sayim['toplam_arac'] - mean_val) / std_val
    outliers = df_sayim[df_sayim['z_score'] > 3.5]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Toplam Kayıt", f"{total_records:,}")
    with col2:
        st.metric("Eksik Değer", f"{missing_vals:,}")
    with col3:
        st.metric("Sıfır Trafik Kayıtları", f"{zero_traffic:,}")
    with col4:
        st.metric("Marjinal Sıçramalar (Z>3.5)", f"{len(outliers):,} adet")
        
    st.markdown("#### En Yüksek Marjinal Sıçramalar / Şok Dalgaları (Top Outliers)")
    if not outliers.empty:
        top_outliers = outliers.sort_values(by='toplam_arac', ascending=False).head(10)
        st.dataframe(top_outliers[['kesitadi', 'tarih', 'zamandilimi', 'toplam_arac', 'z_score']], width='stretch')
    else:
        st.success("Belirlenen eşik üzerinde anomali bulunamadı.")
        
    st.markdown("---")
    
    # 2. Yolcu Doluluk Veri Seti Denetimi
    st.subheader("2. Yolcu Doluluk Veri Seti Denetim Raporu")
    total_dol_records = len(df_doluluk)
    missing_dol = df_doluluk.isnull().sum().sum()
    
    mean_dol = df_doluluk['sayi'].mean()
    std_dol = df_doluluk['sayi'].std()
    df_doluluk['z_score'] = (df_doluluk['sayi'] - mean_dol) / std_dol
    outliers_dol = df_doluluk[df_doluluk['z_score'] > 5]
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Toplam Gözlem", f"{total_dol_records:,}")
    with c2:
        st.metric("Eksik Değer", f"{missing_dol:,}")
    with c3:
        st.metric("Aşırı Doluluk (Z>5)", f"{len(outliers_dol):,} adet")
        
    if not outliers_dol.empty:
        st.markdown("#### En Yüksek Doluluk Anomalileri")
        top_dol_outliers = outliers_dol.sort_values(by='sayi', ascending=False).head(10)
        st.dataframe(top_dol_outliers[['kesit', 'yon', 'zamandilimi', 'arac', 'sayi', 'z_score']], width='stretch')
        
    st.success("[SUCCESS] Otomatik Veri Denetim Boru Hattı başarıyla çalıştırıldı ve raporlandı.")