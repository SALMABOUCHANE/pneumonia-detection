"""
Pneumonia Detection from Chest X-Ray Images - Streamlit Frontend
================================================================
A web application for detecting pneumonia from chest X-ray images
using a trained ResNet18 PyTorch model.
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Configuration
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pneumonia_results", "pneumonia_model_best.pth")
IMG_SIZE = 224
CLASSES = ['NORMAL', 'PNEUMONIA']

# Page configuration
st.set_page_config(
    page_title="Pneumonia Detection Scanner",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        padding: 1rem 0;
    }
    .sub-header {
        text-align: center;
        color: #6c757d;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .result-normal {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        box-shadow: 0 10px 40px rgba(17, 153, 142, 0.3);
        margin: 1rem 0;
    }
    .result-pneumonia {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        box-shadow: 0 10px 40px rgba(235, 51, 73, 0.3);
        margin: 1rem 0;
    }
    .confidence-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin-top: 1rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .upload-section {
        border: 3px dashed #667eea;
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        background: rgba(102, 126, 234, 0.05);
        transition: all 0.3s ease;
    }
    .upload-section:hover {
        border-color: #764ba2;
        background: rgba(118, 75, 162, 0.1);
    }
    .stats-card {
        background: white;
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        color: #6c757d;
        font-size: 0.9rem;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    .legal-notice {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 2rem 0;
        box-shadow: 0 10px 30px rgba(245, 87, 108, 0.3);
        border-left: 5px solid #fff;
    }
    .legal-notice h3 {
        color: white;
        margin-bottom: 1rem;
        font-size: 1.3rem;
    }
    .legal-notice p {
        color: white;
        margin: 0.5rem 0;
        line-height: 1.6;
    }
    .metrics-section {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 1rem;
        margin: 2rem 0;
    }
    .section-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #667eea;
        margin-bottom: 1.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained PyTorch model."""
    # Create model architecture (matching training script)
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 1),
        nn.Sigmoid()
    )
    
    # Load trained weights
    if os.path.exists(MODEL_PATH):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        return model, device
    else:
        return None, None


def preprocess_image(image):
    """Preprocess image for model input."""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    return transform(image).unsqueeze(0)


def predict(model, device, image):
    """Make prediction on the image."""
    with torch.no_grad():
        image_tensor = preprocess_image(image).to(device)
        output = model(image_tensor).item()
        
        # output > 0.5 means PNEUMONIA (class 1)
        prediction = CLASSES[1] if output > 0.5 else CLASSES[0]
        confidence = output if output > 0.5 else 1 - output
        
        # Calculate probabilities for both classes
        prob_pneumonia = output
        prob_normal = 1 - output
        
        return prediction, confidence, prob_normal, prob_pneumonia


def create_probability_chart(prob_normal, prob_pneumonia):
    """Create a bar chart for probability visualization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar chart
    classes = ['Normal', 'Pneumonie']
    probs = [prob_normal * 100, prob_pneumonia * 100]
    colors = ['#38ef7d', '#f45c43']
    
    bars = ax1.bar(classes, probs, color=colors, alpha=0.8, edgecolor='white', linewidth=2)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel('Probabilité (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Distribution des Probabilités', fontsize=14, fontweight='bold', pad=20)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{prob:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Pie chart
    sizes = [prob_normal * 100, prob_pneumonia * 100]
    explode = (0.05, 0.05) if prob_pneumonia > 0.5 else (0.05, 0.05)
    
    ax2.pie(sizes, explode=explode, labels=classes, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    ax2.set_title('Répartition des Probabilités', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


def create_metrics_display():
    """Create a visual display of model performance metrics."""
    metrics = {
        'Accuracy': 89.26,
        'Precision': 86.62,
        'Recall': 97.95,
        'F1-Score': 91.94,
        'AUC': 96.83
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    colors_bar = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe']
    
    bars = ax.barh(metric_names, metric_values, color=colors_bar, alpha=0.8, edgecolor='white', linewidth=2)
    ax.set_xlim(0, 100)
    ax.set_xlabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Métriques de Performance du Modèle', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, metric_values)):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                f'{value:.2f}%', ha='left', va='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🫁 Détection de Pneumonie par IA</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Interface web développée avec Streamlit - Analyse automatique par modèle ResNet18</p>', unsafe_allow_html=True)
    
    # Legal notice at the top
    st.markdown("""
    <div class="legal-notice">
        <h3>⚠️ MENTION LÉGALE ÉDUCATIVE</h3>
        <p><strong>Cette application est destinée uniquement à des fins éducatives et de recherche.</strong></p>
        <p>Les résultats fournis par ce modèle d'intelligence artificielle ne constituent <strong>PAS un diagnostic médical</strong> et ne doivent en aucun cas remplacer l'avis d'un professionnel de santé qualifié.</p>
        <p>Pour tout problème de santé, consultez toujours un médecin ou un professionnel de santé autorisé. Ne prenez aucune décision médicale basée uniquement sur les résultats de cette application.</p>
        <p><strong>Les développeurs et opérateurs de cette application ne peuvent être tenus responsables de l'utilisation des résultats fournis.</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/lung.png", width=80)
        st.markdown("## À propos du Modèle")
        st.markdown("---")
        
        st.markdown("### 📊 Métriques de Performance")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Précision Globale", "89.26%", delta="Excellente")
            st.metric("Précision", "86.62%", delta="Très bonne")
        with col2:
            st.metric("Rappel", "97.95%", delta="Excellent")
            st.metric("F1-Score", "91.94%", delta="Très bon")
        
        st.metric("AUC Score", "96.83%", delta="Excellent")
        
        st.markdown("---")
        st.markdown("### 🔧 Détails Techniques")
        st.markdown("""
        - **Architecture**: ResNet18
        - **Framework**: PyTorch
        - **Taille d'entrée**: 224×224 pixels
        - **Méthode**: Transfer Learning
        - **Type**: Classification binaire
        """)
        
        st.markdown("---")
        st.markdown("### 📈 Visualisation des Métriques")
        metrics_fig = create_metrics_display()
        st.pyplot(metrics_fig)
        plt.close()
    
    # Load model
    model, device = load_model()
    
    if model is None:
        st.error(f"❌ Modèle non trouvé à l'emplacement: {MODEL_PATH}")
        st.info("Veuillez vous assurer que le fichier du modèle entraîné existe dans le dossier pneumonia_results.")
        return
    
    # Main content
    st.markdown('<div class="section-title">📤 Importation d\'Image Radiographique Thoracique</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        uploaded_file = st.file_uploader(
            "Glissez-déposez ou cliquez pour importer une image",
            type=['jpg', 'jpeg', 'png'],
            help="Importez une image radiographique thoracique (format JPG, JPEG ou PNG)"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Image Radiographique Importée", use_container_width=True)
        else:
            st.info("👆 Importez une image radiographique thoracique pour commencer l'analyse")
            st.markdown("---")
            st.markdown("#### 💡 Conseils pour de Meilleurs Résultats")
            st.markdown("""
            - Utilisez des images radiographiques de haute qualité
            - Assurez-vous que l'image est bien éclairée et claire
            - Les vues frontales (PA ou AP) fonctionnent le mieux
            - Évitez les images avec des textes superposés
            - Format recommandé: JPG, JPEG ou PNG
            """)
    
    with col2:
        st.markdown('<div class="section-title">🔍 Résultats de l\'Analyse Automatique</div>', unsafe_allow_html=True)
        
        if uploaded_file is not None:
            with st.spinner("🔄 Analyse de l'image radiographique en cours..."):
                prediction, confidence, prob_normal, prob_pneumonia = predict(model, device, image)
            
            # Display result
            if prediction == "NORMAL":
                st.markdown(f"""
                <div class="result-normal">
                    ✅ {prediction}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-pneumonia">
                    ⚠️ {prediction}
                </div>
                """, unsafe_allow_html=True)
            
            # Confidence display
            st.markdown(f"""
            <div class="confidence-box">
                <div style="font-size: 1rem; opacity: 0.9; margin-bottom: 0.5rem;">Score de Confiance</div>
                <div style="font-size: 3rem; font-weight: 700;">{confidence*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Probability visualization
            st.markdown("#### 📈 Visualisation des Probabilités")
            prob_fig = create_probability_chart(prob_normal, prob_pneumonia)
            st.pyplot(prob_fig)
            plt.close()
            
            # Additional info
            st.markdown("---")
            st.markdown("#### ℹ️ Guide d'Interprétation")
            if prediction == "NORMAL":
                st.success("""
                Le modèle prédit que cette radiographie montre une **apparence pulmonaire normale**. 
                Aucun signe de pneumonie n'a été détecté.
                """)
            else:
                st.error("""
                Le modèle prédit des signes de **pneumonie** dans cette radiographie. 
                Veuillez consulter un professionnel de santé pour un diagnostic approprié.
                """)
        else:
            st.info("👆 Importez une image pour voir les résultats ici")
    
    # Performance metrics section
    st.markdown("---")
    st.markdown('<div class="section-title">📊 Métriques de Performance du Modèle</div>', unsafe_allow_html=True)
    
    metrics_col1, metrics_col2, metrics_col3, metrics_col4, metrics_col5 = st.columns(5)
    
    with metrics_col1:
        st.metric("Précision Globale", "89.26%", help="Pourcentage de prédictions correctes")
    with metrics_col2:
        st.metric("Précision", "86.62%", help="Capacité à éviter les faux positifs")
    with metrics_col3:
        st.metric("Rappel", "97.95%", help="Capacité à détecter tous les cas de pneumonie")
    with metrics_col4:
        st.metric("F1-Score", "91.94%", help="Moyenne harmonique de précision et rappel")
    with metrics_col5:
        st.metric("AUC", "96.83%", help="Aire sous la courbe ROC")
    
    # Additional legal notice at the bottom
    st.markdown("---")
    st.markdown("""
    <div class="legal-notice">
        <h3>📋 Rappel Important</h3>
        <p><strong>Cette application utilise un modèle d'intelligence artificielle (ResNet18) pour l'analyse d'images radiographiques thoraciques.</strong></p>
        <p>Les résultats sont fournis à titre informatif et éducatif uniquement. Ils ne remplacent pas l'expertise médicale professionnelle.</p>
        <p><strong>En cas de symptômes ou de préoccupations médicales, consultez immédiatement un professionnel de santé qualifié.</strong></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
