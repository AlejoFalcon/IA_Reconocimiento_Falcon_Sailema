"""
Etapa previa en la laptop: entrenamiento y evaluación de modelos.

1. Carga los rostros registrados (datos/rostros/<persona>/*.png).
2. Extrae características con Sobel y con Prewitt.
3. Entrena y compara: KNN, Árbol de decisión, Random Forest, SVM y ANN (MLP).
4. Elige el mejor (F1 macro en el conjunto de prueba), lo reentrena con todos los datos
   y calibra el umbral de distancia para rechazar personas NO registradas.
5. Guarda el modelo, una tabla CSV y gráficas en resultados/.
"""
import csv
import time

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from sistema.preprocesamiento import caracteristicas_reconocimiento, caracteristicas_textura, leer_imagen


def _log(msg, callback=None):
    print(msg)
    if callback:
        callback(msg)


# ----------------------------------------------------------------------------
# Carga de datos
# ----------------------------------------------------------------------------
def personas_registradas():
    return sorted(d.name for d in config.DIR_ROSTROS.iterdir() if d.is_dir() and any(d.glob("*.png")))


def cargar_rostros():
    imagenes, etiquetas = [], []
    for persona in personas_registradas():
        for archivo in sorted((config.DIR_ROSTROS / persona).glob("*.png")):
            img = leer_imagen(archivo)
            if img is not None:
                imagenes.append(img)
                etiquetas.append(persona)
    return imagenes, np.array(etiquetas)


def _aumentar(imagenes, etiquetas):
    """Aumento de datos simple: espejo horizontal y pequeños cambios de brillo."""
    nuevas, nuevas_et = list(imagenes), list(etiquetas)
    for img, et in zip(imagenes, etiquetas):
        nuevas.append(cv2.flip(img, 1)); nuevas_et.append(et)
        nuevas.append(cv2.convertScaleAbs(img, alpha=1.0, beta=np.random.randint(-30, 30))); nuevas_et.append(et)
    return nuevas, np.array(nuevas_et)


# ----------------------------------------------------------------------------
# Modelos candidatos
# ----------------------------------------------------------------------------
def modelos_candidatos():
    pca = lambda: PCA(n_components=0.95, random_state=config.SEMILLA)
    return {
        "KNN": (Pipeline([("escala", StandardScaler()), ("pca", pca()), ("clf", KNeighborsClassifier())]),
                {"clf__n_neighbors": [1, 3, 5], "clf__weights": ["distance"]}),
        "Arbol de decision": (Pipeline([("escala", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=config.SEMILLA))]),
                              {"clf__max_depth": [None, 10, 20], "clf__criterion": ["gini", "entropy"]}),
        "Random Forest": (Pipeline([("escala", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=config.SEMILLA, n_jobs=-1))]),
                          {"clf__max_depth": [None, 20]}),
        "SVM": (Pipeline([("escala", StandardScaler()), ("pca", pca()), ("clf", SVC(probability=True, random_state=config.SEMILLA))]),
                {"clf__kernel": ["rbf", "linear"], "clf__C": [1, 10]}),
        "ANN (MLP)": (Pipeline([("escala", StandardScaler()), ("pca", pca()), ("clf", MLPClassifier(max_iter=800, early_stopping=False, random_state=config.SEMILLA))]),
                      {"clf__hidden_layer_sizes": [(128,), (256, 64), (128, 64)], "clf__alpha": [1e-3, 1e-2, 0.1, 0.5]}),
    }


# ----------------------------------------------------------------------------
# Calibración del umbral para "Desconocido"
# ----------------------------------------------------------------------------
def _calibrar_umbral(Z, y):
    """
    En el espacio de características estandarizado se mide, para cada muestra:
      - distancia genuina: de la 2da mitad de las fotos de una persona a la 1ra mitad
        (y viceversa). Como las fotos se tomaron en orden mientras la persona se movía,
        así se evita comparar frames consecutivos casi idénticos.
      - distancia impostora: a la muestra más cercana de OTRA persona
    Las distancias impostoras simulan a alguien no registrado. Se elige el umbral
    que mejor separa ambos grupos (máxima exactitud balanceada).
    """
    genuinas, impostoras = [], []
    for clase in np.unique(y):
        propias, otras = Z[y == clase], Z[y != clase]
        mitad = len(propias) // 2
        if mitad >= 1:
            a, b = propias[:mitad], propias[mitad:]
            genuinas.extend(NearestNeighbors(n_neighbors=1).fit(a).kneighbors(b)[0][:, 0])
            genuinas.extend(NearestNeighbors(n_neighbors=1).fit(b).kneighbors(a)[0][:, 0])
        d, _ = NearestNeighbors(n_neighbors=1).fit(otras).kneighbors(propias)
        impostoras.extend(d[:, 0])
    genuinas, impostoras = np.array(genuinas), np.array(impostoras)

    candidatos = np.linspace(genuinas.min(), impostoras.max(), 500)
    scores = np.array([((genuinas <= t).mean() + (impostoras > t).mean()) / 2 for t in candidatos])
    mejor_score = float(scores.max())
    # Si varios umbrales empatan (zona de separación), se toma el del centro de esa zona
    mejor_umbral = float(np.median(candidatos[scores >= mejor_score - 1e-9]))
    return mejor_umbral, mejor_score, genuinas, impostoras


# ----------------------------------------------------------------------------
# Entrenamiento del reconocedor
# ----------------------------------------------------------------------------
def entrenar_reconocedor(callback=None):
    imagenes, etiquetas = cargar_rostros()
    clases = np.unique(etiquetas)
    if len(clases) < 2:
        raise ValueError("Se necesitan al menos 2 personas registradas para entrenar.")
    _log(f"Personas: {', '.join(clases)} | imágenes: {len(imagenes)}", callback)

    idx_train, idx_test = train_test_split(np.arange(len(imagenes)), test_size=config.PROPORCION_PRUEBA,
                                           stratify=etiquetas, random_state=config.SEMILLA)
    img_train, y_train = _aumentar([imagenes[i] for i in idx_train], etiquetas[idx_train])
    img_test, y_test = [imagenes[i] for i in idx_test], etiquetas[idx_test]

    resultados, mejor, mejor_ann = [], None, None
    for filtro in ("sobel", "prewitt"):
        _log(f"\n== Extrayendo características con filtro {filtro.upper()} ==", callback)
        X_train = np.array([caracteristicas_reconocimiento(im, filtro) for im in img_train])
        X_test = np.array([caracteristicas_reconocimiento(im, filtro) for im in img_test])

        for nombre, (pipe, grid) in modelos_candidatos().items():
            t0 = time.time()
            busqueda = GridSearchCV(pipe, grid, cv=3, scoring="f1_macro", n_jobs=-1)
            busqueda.fit(X_train, y_train)
            pred = busqueda.predict(X_test)
            fila = {
                "filtro": filtro, "modelo": nombre,
                "accuracy": accuracy_score(y_test, pred),
                "f1_macro": f1_score(y_test, pred, average="macro"),
                "tiempo_s": time.time() - t0,
                "parametros": busqueda.best_params_,
            }
            resultados.append(fila)
            _log(f"  {nombre:<18} acc={fila['accuracy']:.3f}  f1={fila['f1_macro']:.3f}  ({fila['tiempo_s']:.1f}s)", callback)
            candidato = {**fila, "estimador": busqueda.best_estimator_, "pred": pred, "y_test": y_test}
            if mejor is None or (fila["f1_macro"], fila["accuracy"]) > (mejor["f1_macro"], mejor["accuracy"]):
                mejor = candidato
            if nombre == "ANN (MLP)" and (mejor_ann is None or (fila["f1_macro"], fila["accuracy"]) > (mejor_ann["f1_macro"], mejor_ann["accuracy"])):
                mejor_ann = candidato

    if config.PRIORIZAR_RED_NEURONAL and mejor_ann is not None:
        if mejor["f1_macro"] - mejor_ann["f1_macro"] <= config.MARGEN_ANN:
            if mejor["modelo"] != "ANN (MLP)":
                _log(f"\n>> Priorizando Red Neuronal ANN (MLP) (f1={mejor_ann['f1_macro']:.3f} vs mejor={mejor['f1_macro']:.3f})", callback)
            mejor = mejor_ann

    _log(f"\n>> Modelo seleccionado: {mejor['modelo']} + {mejor['filtro'].upper()} "
         f"(acc={mejor['accuracy']:.3f}, f1={mejor['f1_macro']:.3f})", callback)

    _guardar_reportes(resultados, mejor)

    # --- Reentrenar el mejor modelo con TODOS los datos
    img_all, y_all = _aumentar(imagenes, etiquetas)
    X_all = np.array([caracteristicas_reconocimiento(im, mejor["filtro"]) for im in img_all])
    modelo_final = mejor["estimador"]
    modelo_final.fit(X_all, y_all)

    # --- Espacio de distancias para rechazar desconocidos (solo imágenes originales)
    X_orig = np.array([caracteristicas_reconocimiento(im, mejor["filtro"]) for im in imagenes])
    # Sin PCA: el PCA ajustado solo con personas registradas "acerca" a los desconocidos
    # al descartar justo las direcciones en que se diferencian.
    espacio = Pipeline([("escala", StandardScaler())])
    Z = espacio.fit_transform(X_orig)
    umbral, score, gen, imp = _calibrar_umbral(Z, etiquetas)
    _log(f"Umbral de distancia para 'Desconocido': {umbral:.2f} (exactitud balanceada {score:.3f})", callback)
    _grafica_umbral(gen, imp, umbral)

    paquete = {
        "modelo": modelo_final, "nombre_modelo": mejor["modelo"], "filtro": mejor["filtro"],
        "clases": list(modelo_final.classes_), "espacio": espacio, "referencias": Z,
        "etiquetas_ref": etiquetas, "umbral_distancia": umbral,
        "metricas": {"accuracy": mejor["accuracy"], "f1_macro": mejor["f1_macro"]},
    }
    joblib.dump(paquete, config.MODELO_RECONOCIMIENTO)
    _log(f"Modelo guardado en {config.MODELO_RECONOCIMIENTO}", callback)
    _log(f"Reportes en {config.DIR_RESULTADOS}", callback)
    return resultados, mejor


def _guardar_reportes(resultados, mejor):
    with open(config.DIR_RESULTADOS / "comparacion_modelos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filtro", "modelo", "accuracy", "f1_macro", "tiempo_s", "parametros"])
        w.writeheader()
        for r in resultados:
            w.writerow({**r, "accuracy": f"{r['accuracy']:.4f}", "f1_macro": f"{r['f1_macro']:.4f}",
                        "tiempo_s": f"{r['tiempo_s']:.2f}"})

    # Gráfica comparativa
    modelos = list(dict.fromkeys(r["modelo"] for r in resultados))
    x = np.arange(len(modelos))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, filtro in enumerate(("sobel", "prewitt")):
        vals = [next(r["f1_macro"] for r in resultados if r["modelo"] == m and r["filtro"] == filtro) for m in modelos]
        barras = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=filtro.capitalize())
        ax.bar_label(barras, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, modelos)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 macro (prueba)")
    ax.set_title("Comparación de modelos candidatos")
    ax.legend(title="Filtro de bordes")
    fig.tight_layout()
    fig.savefig(config.DIR_RESULTADOS / "comparacion_modelos.png", dpi=130)
    plt.close(fig)

    # Matriz de confusión del mejor
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(mejor["y_test"], mejor["pred"], ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de confusión: {mejor['modelo']} + {mejor['filtro']}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(config.DIR_RESULTADOS / "matriz_confusion.png", dpi=130)
    plt.close(fig)


def _grafica_umbral(genuinas, impostoras, umbral):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(genuinas, bins=40, alpha=0.6, label="Misma persona")
    ax.hist(impostoras, bins=40, alpha=0.6, label="Otra persona (simula desconocido)")
    ax.axvline(umbral, color="k", linestyle="--", label=f"Umbral = {umbral:.1f}")
    ax.set_xlabel("Distancia al vecino más cercano")
    ax.set_ylabel("Frecuencia")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.DIR_RESULTADOS / "umbral_desconocido.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Entrenamiento del anti-spoofing por textura
# ----------------------------------------------------------------------------
def entrenar_antispoofing(callback=None):
    X, y = [], []
    for clase in ("real", "falso"):
        for archivo in (config.DIR_SPOOF / clase).glob("*.png"):
            img = leer_imagen(archivo)
            if img is not None:
                X.append(caracteristicas_textura(img))
                y.append(clase)
    X, y = np.array(X), np.array(y)
    if len(set(y)) < 2 or min((y == "real").sum(), (y == "falso").sum()) < 10:
        raise ValueError("Se necesitan al menos 10 imágenes 'real' y 10 'falso' para entrenar el anti-spoofing.")
    _log(f"Anti-spoofing: {(y == 'real').sum()} reales, {(y == 'falso').sum()} falsas", callback)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.PROPORCION_PRUEBA, stratify=y,
                                              random_state=config.SEMILLA)
    pipe = Pipeline([("escala", StandardScaler()), ("clf", SVC(probability=True, class_weight="balanced"))])
    busqueda = GridSearchCV(pipe, {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01]}, cv=3, n_jobs=-1)
    busqueda.fit(X_tr, y_tr)
    pred = busqueda.predict(X_te)
    acc = accuracy_score(y_te, pred)
    _log(f"SVM de textura: accuracy de prueba = {acc:.3f}  {busqueda.best_params_}", callback)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, cmap="Greens", colorbar=False)
    ax.set_title("Anti-spoofing (textura)")
    fig.tight_layout()
    fig.savefig(config.DIR_RESULTADOS / "matriz_antispoofing.png", dpi=130)
    plt.close(fig)

    modelo = busqueda.best_estimator_.fit(X, y)
    joblib.dump({"modelo": modelo, "accuracy": acc}, config.MODELO_TEXTURA)
    _log(f"Modelo anti-spoofing guardado en {config.MODELO_TEXTURA}", callback)
    return acc
