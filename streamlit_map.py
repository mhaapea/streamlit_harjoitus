import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium

url = "https://raw.githubusercontent.com/mhaapea/streamlit_harjoitus/main/Location.csv"
url2 = "https://raw.githubusercontent.com/mhaapea/streamlit_harjoitus/main/Acceleration.csv"
df = pd.read_csv(url, sep=",")
df2 = pd.read_csv(url2, sep=",")

def addDistance (df, lat_col='Latitude (°)', lon_col='Longitude (°)', time_col='Time (s)'):
    # Lasketaan ja lisätään dataframeen kuljettu matka haversinen kaavalla
    df = df.copy()
    df = df.sort_values(time_col)

    R=6371000

    lat = np.radians(df[lat_col])
    lon = np.radians(df[lon_col])
    lat_prev = lat.shift(1)
    lon_prev = lon.shift(1)

    # Haversine
    lat_diff = lat - lat_prev
    lon_diff = lon - lon_prev
    a = np.sin(lat_diff / 2)**2 + np.cos(lat_prev) * np.cos(lat) * np.sin(lon_diff / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    s = R * c # matka

    df['distance_m'] = s
    df['total_distance'] = s.fillna(0).cumsum() 

    return df

def step_count(df, acc_col='Linear Acceleration x (m/s^2)', time_col = 'Time (s)'):
    # Askelmäärä
    signal = df[acc_col]
    t = df[time_col]
    N = len(signal)
    dt = np.max(t)/N

    # Fourier analyysi
    fourier = np.fft.fft(signal, N)
    psd = fourier*np.conj(fourier)/N
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, int(N/2))
    f_max = freq[L][psd[L] == np.max(psd[L])][0]
    steps = f_max*np.max(t)

    return steps

df = addDistance(df)

def step_length(df, df2):
    l = df['total_distance'].max()
    n = step_count(df2)
    length = l / n
    return length


st.title('Matka')
st.write("Keskinopeus on: ", df['Velocity (m/s)'].mean(), 'm/s' )
st.write("Kokonaismatka on: ", df['total_distance'].max(), 'm')
st.write("Askelmäärä: ", step_count(df2))
st.write("Askelpituus: ", step_length(df, df2)) 
st.line_chart(df, x = 'Time (s)', y = 'total_distance', x_label='Time', y_label='Distance')

'''
x = 'Linear Acceleration x (m/s^2)'
df2['x_squared'] = df2[x] ** 2
y = 'Time (s)'
df2['Hz'] = 1 / df2[y]

st.line_chart(df2, x = 'Hz', y='x_squared', x_label='Hz', y_label='(m/s^2)^2')
'''
lat1 = df['Latitude (°)'].mean()
lon1 = df['Longitude (°)'].mean()

my_map = folium.Map(location = [lat1, lon1],zoom_start=15) # keskipiste ja zoomi
folium.PolyLine(df[['Latitude (°)', 'Longitude (°)']], color = 'blue', weight = 3.5,opacity = 1).add_to(my_map) # reitti
st_map = st_folium(my_map, width = 900, height = 450)