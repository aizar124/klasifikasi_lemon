import pandas as pd
import streamlit as st
import joblib

model=joblib.load("klasifikasi_lemon.joblib")
st.set_page_config(
	page_title="Klasifikasi Lemon",
	page_icon=":tangerine:"
)	

st.title("Klasifikasi Lemon")

diameter = st.slider("diameter",30,70,50)
berat = st.slider("berat",75,150,100)
tebal_kulit= st.slider("tebal_kulit",3.0,6.5,3.5)
kadar_gula = st.slider("kadar_gula",6.5,8.5,6.9)
asal_daerah = st.pills("asal_daerah",["California","Malang","Medan"], default="Medan")
musim_panen = st.pills("musim_panen",["Puncak","Akhir","Awal"],default="Awal")
warna = st.pills("warna",["Hijau pekat","Kuning cerah","Kuning kehijauan"],default="Kuning cerah")

if st.button("prediksi",type="primary") :
	data_baru = pd.DataFrame([[diameter , berat, tebal_kulit, kadar_gula , asal_daerah, musim_panen, warna]] ,columns = ["diameter" , 		"berat" , "tebal_kulit" , "kadar_gula" , "asal_daerah" , "musim_panen" , "warna"])
	prediksi = model.predict(data_baru)[0]
	persentase = max(model.predict_proba(data_baru)[0])
	st.success(f"model memprediksi {prediksi} dengan persentase {persentase*100:.2f}%")
