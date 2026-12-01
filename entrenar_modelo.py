"""
PASO 2 — Entrenamiento del modelo con scikit-learn
Compara 3 clasificadores, elige el mejor por validación cruzada,
lo evalúa con accuracy_score y lo exporta a modelo.pkl.

Uso:  python entrenar_modelo.py
"""
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ETIQUETAS, FEATURES, NOMBRE_CLASES, RUTA_DATOS_LIMPIOS, RUTA_MODELO

SEMILLA = 42


def main():
    df = pd.read_csv(RUTA_DATOS_LIMPIOS)
    X = df[FEATURES]
    y = df["riesgo_alto"]
    print(f"\n📊 Datos: {len(df)} filas | X = {len(FEATURES)} variables | y = riesgo_alto")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA, stratify=y)

    candidatos = {
        "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3,
                                                random_state=SEMILLA),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                                        random_state=SEMILLA),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    print("\n🔁 Validación cruzada (5 folds, sobre entrenamiento):")
    resultados = {}
    for nombre, modelo in candidatos.items():
        scores = cross_val_score(modelo, X_train, y_train, cv=cv, scoring="accuracy")
        resultados[nombre] = scores
        print(f"   {nombre:<22} {scores.mean():.1%} ± {scores.std():.1%}")

    mejor = max(resultados, key=lambda n: resultados[n].mean())
    modelo = candidatos[mejor].fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n🏆 Mejor modelo: {mejor}")
    print(f"🎯 accuracy_score en prueba (20%): {acc:.1%}  {'✅ cumple ≥ 80%' if acc >= 0.8 else '⚠️ menor a 80%'}")
    print(classification_report(y_test, y_pred, target_names=list(NOMBRE_CLASES.values())))

    # Importancia de variables
    estimador = modelo[-1] if hasattr(modelo, "steps") else modelo
    if hasattr(estimador, "feature_importances_"):
        importancias = estimador.feature_importances_
    else:
        importancias = np.abs(estimador.coef_[0])
        importancias = importancias / importancias.sum()
    importancia = dict(sorted(zip(FEATURES, map(float, importancias)), key=lambda t: -t[1]))
    print("🔎 Importancia de variables:")
    for f, v in importancia.items():
        print(f"   {ETIQUETAS[f]:<50} {v:.1%}")

    # Se reentrena con todos los datos para la app
    modelo_final = candidatos[mejor].fit(X, y)

    paquete = {
        "modelo": modelo_final,
        "features": FEATURES,
        "nombre_modelo": mejor,
        "accuracy_test": float(acc),
        "cv_media": float(resultados[mejor].mean()),
        "cv_std": float(resultados[mejor].std()),
        "comparacion": {n: float(s.mean()) for n, s in resultados.items()},
        "matriz_confusion": confusion_matrix(y_test, y_pred).tolist(),
        "importancia": importancia,
        "n_filas": int(len(df)),
        "sklearn_version": sklearn.__version__,
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    joblib.dump(paquete, RUTA_MODELO)
    print(f"\n💾 Modelo guardado en {RUTA_MODELO}")

    fijar_version_sklearn()


def fijar_version_sklearn():
    """Streamlit Cloud debe usar la MISMA versión de scikit-learn que entrenó el .pkl."""
    with open("requirements.txt", encoding="utf-8") as f:
        texto = f.read()
    nuevo = re.sub(r"(?im)^scikit-learn.*$", f"scikit-learn=={sklearn.__version__}", texto)
    if nuevo != texto:
        with open("requirements.txt", "w", encoding="utf-8") as f:
            f.write(nuevo)
    print(f"📌 requirements.txt fijado a scikit-learn=={sklearn.__version__}")


if __name__ == "__main__":
    main()