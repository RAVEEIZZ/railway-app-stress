import joblib
import pandas as pd
import numpy as np
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="TA Stress Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load Aset Model
model = joblib.load('model_stress_voting.joblib')
scaler = joblib.load('scaler_stress_FIXED.joblib')
features_list = joblib.load('feature_names.joblib')
background_data = joblib.load('shap_background_data.joblib')

def get_recommendations(top_factors):
    recommendations = []
    mapping = {
        'Academic_Pressure': "Coba teknik pernapasan 4-7-8 saat merasa tegang dan bagi target belajar jadi bagian kecil.",
        'GPA_Pressure': "Ingat bahwa nilai bukan satu-satunya penentu masa depan. Fokuslah pada pemahaman materi.",
        'Overwhelmed_Feeling': "Gunakan teknik Eisenhower Matrix untuk menentukan prioritas tugas yang paling mendesak.",
        'Workload_Stress': "Coba metode Pomodoro (25 menit kerja, 5 menit istirahat) agar beban tugas terasa lebih ringan.",
        'Lack_of_Control': "Mulailah membuat jadwal harian yang realistis di Notion atau Google Calendar.",
        'Personal_Issues': "Jangan ragu untuk bercerita kepada teman kepercayaan atau konselor jika masalah pribadi terasa berat.",
        'Academic_Changes_Stress': "Berikan waktu bagi diri sendiri untuk beradaptasi dengan sistem baru.",
        'Unhealthy_Habits': "Coba perbaiki jam tidur secara bertahap dan kurangi kafein di malam hari.",
        'Cumulative_Difficulty': "Jangan ragu untuk berdiskusi dengan dosen atau teman mengenai materi yang sulit.",
        'External_Frustration': "Fokuslah pada hal yang bisa dikontrol dan jangan biarkan masalah teknis mengganggu mood.",
        'Expectation_Alignment': "Evaluasi kembali targetmu agar lebih sesuai dengan realita perkuliahan."
    }
    for factor in top_factors:
        if factor in mapping:
            recommendations.append(mapping[factor])
    if not recommendations:
        recommendations.append("Tetap jaga kesehatan mental dan jangan lupa beristirahat sejenak.")
    return recommendations

def model_predict(data):
    return model.predict(data)

explainer = shap.Explainer(model_predict, background_data)

FACULTY_FREQ_MAP = {
    "FIT": 175, "FEB": 17, "FIF": 14, "FTE": 12, "FRI": 11, "FKS": 8, "FIK": 6
}

class StressRequest(BaseModel):
    faculty: str
    p1: int; p2: int; p3: int; p4: int; p5: int; p6: int 
    p7: int; p8: int; p9: int; p10: int; p11: int; p12: int; p13: int  

@app.post("/predict")
async def predict(data: StressRequest):
    try:
        # A. Feature Engineering & Score Calculation
        acc_stress_score = (data.p1 + data.p2 + data.p3 + data.p4 + data.p5 + data.p6) / 6
        total_score = (sum([data.p1, data.p2, data.p3, data.p4, data.p5, data.p6, data.p7, data.p8, data.p9, data.p10, data.p11, data.p12, data.p13]) / 65) * 100

        # B. Kategori Breakdown (Agar Histori tidak 0%)
        categories = {
            "akademik": round(((data.p1 + data.p2 + data.p3 + data.p4 + data.p5 + data.p6) / 30) * 100, 2),
            "fisik": round(((data.p7 + data.p8) / 10) * 100, 2),
            "psikologis": round(((data.p9 + data.p10 + data.p11) / 15) * 100, 2),
            "sosial": round(((data.p12 + data.p13) / 10) * 100, 2)
        }
        
        # C. Frequency Encoding
        fac_encoded = FACULTY_FREQ_MAP.get(data.faculty.upper(), 1)

        # D. Susun DataFrame
        input_data = pd.DataFrame([[
            acc_stress_score, data.p1, data.p2, data.p3, data.p4, data.p5, data.p6,
            data.p7, data.p8, data.p9, data.p10, data.p11, data.p12, data.p13, fac_encoded
        ]], columns=features_list)

        # E. Scaling & Real Probabilities
        scaled_input = scaler.transform(input_data)
        prediction = int(model.predict(scaled_input)[0])
        
        # Ambil probabilitas asli dari model
        probs = model.predict_proba(scaled_input)[0]
        confidence = float(np.max(probs) * 100)

        # F. SHAP (XAI)
        shap_values = explainer(scaled_input)
        top_indices = np.argsort(np.abs(shap_values.values[0]))[-3:][::-1]
        top_factors = [features_list[i] for i in top_indices]

        # G. Rekomendasi
        rekomendasi_user = get_recommendations(top_factors)

        return {
            "status": "success",
            "prediction": prediction,
            "confidence": round(confidence, 2), # Real probability
            "score": round(total_score, 2),     # Dynamic score
            "categories": categories,           # Data untuk bar progres histori
            "top_factors": top_factors,
            "recommendations": rekomendasi_user,
            "raw_input": data.dict()            # Untuk log terminal mobile
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}