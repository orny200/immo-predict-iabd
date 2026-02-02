import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
import torch
import torch.nn as nn

# --- 1. CONFIGURATION ET STYLE ---
st.set_page_config(page_title="Immo Predictor IABD", page_icon="🏠", layout="wide")

# --- 2. DÉFINITION DE L'ARCHITECTURE PYTORCH ---
class HouseNet(nn.Module):
    def __init__(self):
        super(HouseNet, self).__init__()
        self.layer1 = nn.Linear(7, 64)
        self.layer2 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
        self.relu = nn.ReLU()
    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        return self.output(x)

# --- 3. CHARGEMENT DES RESSOURCES (CACHE) ---
@st.cache_resource
def load_assets():
    # Chargement des scalers
    with open('scaler_X.pkl', 'rb') as f: s_X = pickle.load(f)
    with open('scaler_y.pkl', 'rb') as f: s_y = pickle.load(f)
    
    # Chargement TensorFlow
    m_tf = tf.keras.models.load_model('model_local.h5')
    
    # Chargement PyTorch
    m_pt = HouseNet()
    m_pt.load_state_dict(torch.load('model_pytorch.pth'))
    m_pt.eval()
    
    return s_X, s_y, m_tf, m_pt

# --- 4. NAVIGATION LATÉRALE ---
st.sidebar.title("🎓 CC Deep Learning")
st.sidebar.markdown("**Master IABD**")
menu = st.sidebar.radio("Navigation", ["🔮 Prédiction", "📊 Comparaison & Métriques"])

# --- 5. PAGE DE PRÉDICTION ---
if menu == "🔮 Prédiction":
    st.title("🏠 Système Expert d'Estimation Immobilière")
    st.write("Entrez les caractéristiques du bien pour obtenir une estimation via Deep Learning.")
    
    # Choix du framework (Exigence du devoir)
    framework = st.selectbox("Choisir le moteur d'IA", ["TensorFlow (Keras)", "PyTorch"])
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        bed = st.number_input("Nombre de chambres", 1, 10, 3)
        bath = st.number_input("Nombre de salles de bain", 1.0, 8.0, 2.0, step=0.25)
        sqft = st.number_input("Surface habitable (sqft)", 500, 15000, 2000)
        floor = st.slider("Nombre d'étages", 1.0, 3.5, 1.0, step=0.5)

    with col2:
        water = st.selectbox("Vue sur l'eau ?", ["Non", "Oui"])
        grade = st.slider("Qualité de construction (Grade)", 1, 13, 7)
        yr = st.number_input("Année de construction", 1900, 2024, 2000)

    if st.button("💰 ESTIMER LE PRIX"):
        try:
            s_X, s_y, m_tf, m_pt = load_assets()
            
            # Préparation des données
            w_val = 1 if water == "Oui" else 0
            raw_input = np.array([[bed, bath, sqft, floor, w_val, grade, yr]])
            scaled_input = s_X.transform(raw_input)
            
            # Inférence selon le framework
            if framework == "TensorFlow (Keras)":
                pred_scaled = m_tf.predict(scaled_input, verbose=0)
            else:
                with torch.no_grad():
                    tensor_in = torch.FloatTensor(scaled_input)
                    pred_scaled = m_pt(tensor_in).numpy()
            
            # Inverse scaling pour le prix réel
            final_price = s_y.inverse_transform(pred_scaled)[0][0]
            
            st.success(f"### Prix estimé ({framework}) : {final_price:,.2f} $")
            st.balloons()
            
        except Exception as e:
            st.error(f"Erreur de chargement : Vérifiez que les fichiers .h5, .pth et .pkl sont dans le dossier. ({e})")

# --- 6. PAGE DE COMPARAISON ---
else:
    st.title("📊 Rapport de Performance & Optimisation")
    st.write("Comparaison des résultats obtenus après entraînement sur le dataset King County.")
    
    c1, c2 = st.columns(2)
    with c1:
        st.metric("R² TensorFlow", "0.6851", delta="Stable")
        st.info("**MAE :** 122,372 $")
    with c2:
        st.metric("R² PyTorch", "0.6893", delta="Optimisé")
        st.info("**MAE :** 124,241 $")
    
    st.markdown("---")
    st.subheader("🛠️ Démarche d'Optimisation")
    st.write("""
    1.  **Nettoyage :** Traitement des valeurs manquantes (Moyenne pour les variables continues, Mode pour le Grade).
    2.  **Architecture :** Réseaux de neurones à 3 couches (64, 32, 1) avec activation ReLU.
    3.  **Ajustement PyTorch :** Augmentation du Learning Rate à 0.005 et passage à 100 époques pour égaliser les performances avec TensorFlow.
    4.  **Scaling :** Standardisation des entrées et Normalisation (MinMax) de la cible pour stabiliser la convergence.
    """)
    
    # Graphique de comparaison rapide
    chart_data = pd.DataFrame({
        'Score R2': [0.6851, 0.6893]
    }, index=['TensorFlow', 'PyTorch'])
    st.bar_chart(chart_data)